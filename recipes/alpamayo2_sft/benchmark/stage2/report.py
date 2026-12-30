# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Combine eight-rank Stage 2 runs and check the training order and validation split."""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from statistics import mean


def events(path):
    steps = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        row.update(row.pop("logs", {}))
        steps.setdefault(row["step"], {}).update(row)
    return steps


def generation(path):
    files = sorted((path / "trajectory").glob("shard-*.json"))
    if not files:
        return []
    rows = [json.loads(p.read_text()) for p in files]
    if len(rows) != 8 or len({r["dataset_sha256"] for r in rows}) != 1:
        raise ValueError(f"Incomplete or inconsistent validation shards in {path}")
    for i, row in enumerate(rows):
        if (row["shard"], row["seed"], row["clips"], row["total"]) != (
            i,
            42 + i,
            len(range(i, 100, 8)),
            100,
        ):
            raise ValueError(f"Wrong shard assignment in {files[i]}")
    return rows


def update(rows, samples, cache):
    first = rows[0]
    usage = [
        mean(util for t, gpu, util in samples if gpu == i and first["start"] <= t < first["end"])
        for i in range(8)
    ]
    poses = [digest for row in rows for digest in row["poses"]]
    if len(poses) != sum(row["batch"] for row in rows):
        raise ValueError("Training batch size and pose count differ")
    seconds = first["seconds"]
    result = {
        "step": first["step"],
        "seconds": seconds,
        "samples": len(poses),
        "gpu_pct": mean(usage),
        "fetch_max_s": max(row["fetch_s"] for row in rows),
        "peak_gib": max(row["peak_gib"] for row in rows),
        "loss": first["loss"],
        "grad_norm": first["grad_norm"],
        "eval_loss": first.get("eval_loss", ""),
        "poses_sha256": hashlib.sha256("".join(sorted(poses)).encode()).hexdigest(),
    }
    indices = [idx for row in rows for idx in row.get("kv_indices", [])]
    if indices:
        if cache is None or len(indices) != len(poses):
            raise ValueError("Supply --cache and complete per-rank KV indices for cached training")
        size = sum(
            (cache / f"{i}.{ext}").stat().st_size
            for i in indices
            for ext in ("bf16", "safetensors")
        )
        physical = sum(row["read_bytes"] for row in rows)
        result.update(
            kv_bytes=size,
            read_chars=sum(row["read_chars"] for row in rows),
            read_bytes=physical,
            kv_GBps=size / 1e9 / seconds,
            physical_GBps=physical / 1e9 / seconds,
        )
    return result


def summarize(steps, train_loss, shards):
    elapsed = sum(row["seconds"] for row in steps)
    clips = sum(row["samples"] for row in steps)
    steady = [row for row in steps[1:] if row["samples"] == steps[0]["samples"]]
    return {
        "clips": clips,
        "elapsed_s": elapsed,
        "samples_s": clips / elapsed,
        "gpu_pct": sum(r["seconds"] * r["gpu_pct"] for r in steps) / elapsed,
        "full_s": mean(r["seconds"] for r in steady) if steady else "",
        "peak_gib": max(r["peak_gib"] for r in steps),
        "train_loss": train_loss,
        "eval_loss": steps[-1]["eval_loss"],
        "min_ade_m": sum(r["clips"] * r["min_ade_m"] for r in shards) / 100 if shards else "",
    }


def collect(paths, cache):
    summaries, updates, trajectories = [], [], []
    reference = None
    digest = None
    for path in paths:
        name = f"s2-{path.name}"
        ranks = [events(path / f"rank{i}.jsonl") for i in range(8)]
        ids = sorted(s for s, row in ranks[0].items() if "seconds" in row)
        order = [[rank[s]["poses"] for s in ids] for rank in ranks]
        if reference is not None and order != reference:
            raise ValueError(f"Training sample order changed in {path}")
        reference = order
        with (path / "gpu.csv").open() as stream:
            samples = [
                (datetime.strptime(ts, "%Y/%m/%d %H:%M:%S.%f").timestamp(), int(gpu), int(util))
                for ts, gpu, util, _ in csv.reader(stream, skipinitialspace=True)
            ]
        steps = [update([rank[s] for rank in ranks], samples, cache) for s in ids]
        shards = generation(path)
        if shards:
            if digest is not None and shards[0]["dataset_sha256"] != digest:
                raise ValueError(f"Validation split changed in {path}")
            digest = shards[0]["dataset_sha256"]
        summary = summarize(steps, ranks[0][ids[-1]]["train_loss"], shards)
        summaries.append({"run": name, **summary})
        updates.extend({"run": name, **row} for row in steps)
        trajectories.extend({"run": name, **row} for row in shards)
    return {"summary": summaries, "steps": updates, "trajectory": trajectories}


def write_tables(output, tables):
    output.mkdir(parents=True, exist_ok=False)
    for table, rows in tables.items():
        if rows:
            with (output / f"{table}.csv").open("w", newline="") as stream:
                fields = dict.fromkeys(key for row in rows for key in row)
                writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tables = collect(args.runs, args.cache)
    write_tables(args.output, tables)
