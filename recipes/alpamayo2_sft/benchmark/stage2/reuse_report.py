# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reproduce the five-epoch Stage 2 tables for 897 clips, eight ranks and global batch 256."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

from alpamayo2_sft.benchmark.stage2.report import collect, events, write_tables


def steady(name, rows):
    """Pool complete updates within epochs, weighting GPU usage and rates by elapsed time."""
    rows = [r for r in rows if r["window"] == "steady"]
    times = [r["seconds"] for r in rows]
    elapsed = sum(times)
    result = {
        "configuration": name,
        "n": len(rows),
        "mean_s": mean(times),
        "median_s": median(times),
        "sd_s": stdev(times),
        "min_s": min(times),
        "max_s": max(times),
        "clips_s": sum(r["samples"] for r in rows) / elapsed,
        "gpu_pct": sum(r["seconds"] * r["gpu_pct"] for r in rows) / elapsed,
        "fetch_mean_max_s": mean(r["fetch_max_s"] for r in rows),
        "peak_gib": max(r["peak_gib"] for r in rows),
    }
    if "kv_bytes" in rows[0]:
        result.update(
            kv_GBps=sum(r["kv_bytes"] for r in rows) / 1e9 / elapsed,
            physical_GBps=sum(r["read_bytes"] for r in rows) / 1e9 / elapsed,
        )
    return result


def epoch_io(path, epoch, rows):
    """Verify the file state set before each controlled epoch, or once for natural reuse."""
    mode = path.name.split("-")[0]
    pages = {}
    if mode != "natural" or epoch == 1:
        if mode == "natural":
            source = path.parent / "natural-cold.json"
            mode = "cold"
        else:
            source = path / f"pages-before-step-{rows[0]['step']}.json"
        pages = json.loads(source.read_text())
        expected = 0 if mode == "cold" else pages["pages"]
        if (pages["mode"], pages["samples"], pages["resident"]) != (mode, 897, expected):
            raise ValueError(f"Unexpected page state in {source}")
    seconds = sum(r["seconds"] for r in rows[1:3])
    size = sum(r["kv_bytes"] for r in rows[1:3])
    disk = sum(r["read_bytes"] for r in rows[1:3])
    return {
        "trial": path.name,
        "epoch": epoch,
        "resident_pages": pages.get("resident", ""),
        "pages": pages.get("pages", ""),
        "epoch_train_s": sum(r["seconds"] for r in rows),
        "kv_bytes": sum(r["kv_bytes"] for r in rows),
        "read_bytes": sum(r["read_bytes"] for r in rows),
        "steady_train_s": seconds,
        "steady_kv_bytes": size,
        "steady_physical_bytes": disk,
        "steady_kv_GBps": size / 1e9 / seconds,
        "steady_physical_GBps": disk / 1e9 / seconds,
    }


def comparison(root, cache):
    trials = [f"{mode}-{i}" for mode in ("cold", "warm") for i in range(1, 4)]
    paths = [root / name for name in ["online-1", *trials, "natural-1"]]
    data = collect(paths, cache)  # also checks ordered training poses and validation shards
    groups = defaultdict(list)
    runs, steps, epochs = [], [], []
    cumulative = [{} for _ in range(20)]
    reference = None
    schedule = None
    for path, summary in zip(paths, data["summary"], strict=True):
        mode = path.name.split("-")[0]
        rows = [r.copy() for r in data["steps"] if r["run"] == summary["run"]]
        if [r["step"] for r in rows] != list(range(1, 21)) or [r["samples"] for r in rows] != [
            256,
            256,
            256,
            136,
        ] * 5:
            raise ValueError(f"Expected five complete epochs in {path}")
        ranks = [events(path / f"rank{rank}.jsonl") for rank in range(8)]
        rates = [ranks[0][step]["learning_rate"] for step in range(1, 21)]
        if schedule is not None and rates != schedule:
            raise ValueError(f"Learning rate schedule changed in {path}")
        schedule = rates
        if mode != "online":
            order = [[i for rank in ranks for i in rank[r["step"]]["kv_indices"]] for r in rows]
            if reference is not None and order != reference:
                raise ValueError(f"KV order changed in {path}")
            reference = order
            for i in range(0, 20, 4):
                if {idx for batch in order[i : i + 4] for idx in batch} != set(range(897)):
                    raise ValueError(f"Incomplete KV epoch in {path}")
                epochs.append(epoch_io(path, i // 4 + 1, rows[i : i + 4]))
        if mode in {"online", "natural"}:
            if summary["min_ade_m"] == "" or summary["eval_loss"] == "":
                raise ValueError(f"Missing validation in {path}")
            start = root / ("online-1.start" if mode == "online" else "build.start")
            launch = float(start.read_text())
        for i, row in enumerate(rows):
            step = row["step"]
            row.pop("run")
            row.pop("poses_sha256")
            ordered = "".join(h for rank in ranks for h in rank[step]["poses"])
            row["rank_order_sha256"] = hashlib.sha256(ordered.encode()).hexdigest()
            row["lr"] = ranks[0][step]["learning_rate"]
            window = ("start", "steady", "steady", "tail")[i % 4]
            rows[i] = {"trial": path.name, "epoch": i // 4 + 1, "window": window, **row}
            steps.append(rows[i])
            if mode in {"online", "natural"}:
                key = "online" if mode == "online" else "kv"
                item = cumulative[i]
                item.update(step=step, epoch=i // 4 + 1)
                item[f"{key}_s"] = row["seconds"]
                item[f"{key}_cumulative_s"] = ranks[0][step]["end"] - launch
                item[f"{key}_loss"] = row["loss"]
                if key == "kv":
                    item.update(kv_bytes=row["kv_bytes"], read_bytes=row["read_bytes"])
                    item["speedup"] = item["online_cumulative_s"] / item["kv_cumulative_s"]
        groups[mode].extend(rows)
        run = steady(path.name, rows)
        run.update(
            train_s=summary["elapsed_s"],
            train_loss=summary["train_loss"],
            eval_loss=summary["eval_loss"],
        )
        if summary["min_ade_m"] != "":
            run["min_ade_m"] = summary["min_ade_m"]
        runs.append(run)
    pooled = []
    for mode, rows in groups.items():
        result = steady(mode, rows)
        means = [r["mean_s"] for r in runs if r["configuration"].startswith(mode + "-")]
        result["run_means_sd_s"] = stdev(means) if len(means) > 1 else ""
        pooled.append(result)
    return {
        "steady": pooled,
        "steady-runs": runs,
        "steady-steps": steps,
        "kv-epochs": epochs,
        "reuse": cumulative,
        "reuse-shards": data["trajectory"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_tables(args.output, comparison(args.root, args.cache))
