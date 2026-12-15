# SPDX-License-Identifier: Apache-2.0
"""Summarize one eight-rank benchmark or check frame order against a matching run."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def percentile(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = int(pos)
    return values[lo] + (pos - lo) * (values[math.ceil(pos)] - values[lo])


def read_run(directory):
    if not (directory / "complete").is_file():
        raise ValueError("Run was not completed")
    case = json.loads((directory / "case.json").read_text())
    windows, steps = [], []
    microbatch = None
    for rank in range(8):
        window = json.loads((directory / f"rank-{rank}.window.json").read_text())
        rows = [r for r in records(directory / f"rank-{rank}.steps.jsonl") if r["measured"]]
        if window["rank"] != rank or window["world_size"] != 8 or not rows:
            raise ValueError("Expected eight nonempty rank windows")
        if window["examples"] != sum(row["examples"] for row in rows):
            raise ValueError("Sample count disagrees with rank window")
        # Accelerate pads the last group of distributed microbatches, while
        # Trainer can finish an epoch with fewer accumulation steps.
        if microbatch is None:
            microbatch = rows[0]["examples"] // max(1, rows[0]["microbatches"])
            if microbatch not in (1, 2, 4):
                raise ValueError("Expected a benchmark microbatch of 1, 2 or 4")
        per_rank = math.ceil(window["dataset_size"] / (8 * microbatch)) * microbatch
        epoch_steps = math.ceil(per_rank / 8)
        for row in rows:
            offset = (row["step"] - 1) % epoch_steps
            expected = min(8, per_rank - 8 * offset)
            if (
                row["rank"] != rank
                or row["examples"] != expected
                or row["microbatches"] * microbatch != expected
            ):
                raise ValueError("Unexpected rank, sample count or accumulation length")
        if [r["step"] for r in rows] != list(range(window["first_step"], window["last_step"] + 1)):
            raise ValueError("Missing or unordered optimizer steps")
        if windows and any(
            window[k] != windows[0][k] for k in ("first_step", "last_step", "dataset_size")
        ):
            raise ValueError("Rank windows disagree")
        windows.append(window)
        steps.append(rows)
    return case, windows, steps


def compare_frames(left, right):
    total = 0
    for rank, (a, b) in enumerate(zip(left, right, strict=True)):
        for x, y in zip(a, b, strict=True):
            if not x["fingerprints"] or len(x["fingerprints"]) != x["examples"]:
                raise ValueError("Missing frame evidence. Launch both runs with --audit")
            if x["step"] != y["step"] or x["fingerprints"] != y["fingerprints"]:
                raise ValueError(
                    f"Different input order or frame selection on rank {rank}, step {x['step']}"
                )
            total += len(x["fingerprints"])
    return total


def effective_frames(steps):
    """Reconstruct three global PAI sampler passes in microbatch/rank order."""
    if len(steps) != 8 or any(len(rows) != 69 for rows in steps):
        raise ValueError("Effective frame comparison requires 69 steps on eight ranks")
    frames = []
    epoch = []
    for batch in zip(*steps, strict=True):
        for row in batch:
            if not row["fingerprints"] or len(row["fingerprints"]) != row["examples"]:
                raise ValueError("Missing frame evidence. Launch both runs with --audit")
        count = batch[0]["microbatches"]
        size = batch[0]["examples"] // count
        for micro in range(count):
            for row in batch:
                epoch.extend(row["fingerprints"][micro * size : (micro + 1) * size])
        if batch[0]["step"] % 23 == 0:
            if len(epoch) < 1443 or epoch[1443:] != epoch[: len(epoch) - 1443]:
                raise ValueError("Epoch padding does not match the start of the sampler")
            frames.extend(epoch[:1443])
            epoch = []
    return frames


def summarize(directory, reference=None, effective_reference=None):
    case, windows, steps = read_run(directory)
    result = dict(case)
    result["updates"] = len(steps[0])
    if reference:
        result["matched_slots"] = compare_frames(steps, read_run(reference)[2])
    if effective_reference:
        ref_case, ref_windows, ref_steps = read_run(effective_reference)
        if ref_case["mode"] != "full" or ref_windows[0]["dataset_size"] != 1443:
            raise ValueError("Expected a full PAI reference")
        frames = effective_frames(steps)
        if frames != effective_frames(ref_steps):
            raise ValueError("Different effective sample order or frame selection")
        result["matched_effective_samples"] = len(frames)
    if case["mode"] in ("trace", "gradients"):
        return result
    start = min(w["start_unix_ns"] for w in windows)
    end = max(w["end_unix_ns"] for w in windows)
    seconds = (end - start) / 1e9
    processed = sum(w["examples"] for w in windows)
    if case["mode"] == "full":
        metrics = json.loads((directory / "training/train_results.json").read_text())
        seconds = metrics["train_runtime"]
        if result["updates"] != 69 or windows[0]["dataset_size"] != 1443:
            raise ValueError("Full-run metric requires the 1,443-example, 69-update PAI schedule")
        result["effective_samples_s"] = 3 * windows[0]["dataset_size"] / seconds
        result["train_loss"] = metrics["train_loss"]
    telemetry = [r for r in records(directory / "hardware.jsonl") if start <= r["ns"] <= end]
    if len(telemetry) < 2 or any({i for i, _, _ in r["gpu"]} != set(range(8)) for r in telemetry):
        raise ValueError("Incomplete monitoring window")
    ticks, idle = (y - x for x, y in zip(telemetry[0]["cpu"], telemetry[-1]["cpu"], strict=True))
    waits = [max(r["dataloader_wait_ms"] for r in batch) for batch in zip(*steps, strict=True)]
    result.update(
        seconds=seconds,
        mean_step_s=seconds / result["updates"],
        processed_samples_s=processed / seconds,
        gpu_pct=mean(busy for row in telemetry for _, busy, _ in row["gpu"]),
        host_cpu_pct=100 * (1 - idle / ticks),
        nvml_peak_gib=max(mem for row in telemetry for _, _, mem in row["gpu"]) / 1024,
        allocated_peak_gib=max(w["cuda_peak"]["allocated_bytes"] for w in windows) / 2**30,
        raw_next_p50_ms=percentile(waits, 0.50),
        raw_next_p95_ms=percentile(waits, 0.95),
    )
    if case["mode"] == "full":
        result["transition_wait_ms"] = waits[23] + waits[46]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compare-frames", type=Path)
    parser.add_argument(
        "--compare-effective", type=Path, help="compare full PAI runs across microbatch sizes"
    )
    args = parser.parse_args()
    print(
        json.dumps(summarize(args.directory, args.compare_frames, args.compare_effective), indent=2)
    )
