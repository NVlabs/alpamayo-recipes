# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure a synchronized rank-zero KV update captured with SUPER_TRACE=1 KV_TRACE=1."""

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from alpamayo2_sft.benchmark.timeline import duration, union


def overlap(a, b):
    return duration(a) + duration(b) - duration(a + b)


def measure(db):
    spans = defaultdict(list)
    for a, b, label in db.execute(
        "SELECT n.start,n.end,COALESCE(n.text,s.value) FROM NVTX_EVENTS n "
        "LEFT JOIN StringIds s ON n.textId=s.id WHERE n.end>n.start ORDER BY n.start"
    ):
        spans[label].append((a, b))
    if len(spans["kv/update"]) != 1:
        raise ValueError("Expected exactly one KV update in the capture")
    start, end = spans["kv/update"][0]
    reads, checks, takes = (spans[key] for key in ("kv/read_and_check", "kv/crc32", "kv/take"))
    if not reads or not len(reads) == len(checks) == len(takes) == len(spans["expert"]):
        raise ValueError("Incomplete KV, checksum, consumer or expert ranges")
    if any(a < start or b > end for a, b in reads + checks + takes):
        raise ValueError("Prefix ranges extended beyond the captured update")

    def clip(a, b):
        return max(start, a), min(b, end)

    for a, b, name in db.execute(
        "SELECT start,end,value FROM CUPTI_ACTIVITY_KIND_KERNEL "
        "JOIN StringIds ON shortName=StringIds.id WHERE start < ? AND end > ?",
        (end, start),
    ):
        spans["nccl" if "nccl" in name.lower() else "compute"].append(clip(a, b))
    for a, b, kind in db.execute(
        "SELECT start,end,copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start < ? AND end > ?",
        (end, start),
    ):
        spans["copy"].append(clip(a, b))
        if kind == 1:  # CUDA_MEMCPY_KIND_HTOD
            spans["h2d"].append(clip(a, b))
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_MEMSET'").fetchone():
        for a, b in db.execute(
            "SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMSET WHERE start < ? AND end > ?",
            (end, start),
        ):
            spans["copy"].append(clip(a, b))

    compute, comm, h2d = (union(spans[key]) for key in ("compute", "nccl", "h2d"))
    if not compute or not h2d:
        raise ValueError("Missing kernel or host-to-device activity")
    busy = union(compute + comm + spans["copy"])
    bounds = [(start, start), *busy, (end, end)]
    gaps = [(x[1], y[0]) for x, y in zip(bounds, bounds[1:]) if x[1] < y[0]]
    spans["idle"] = gaps
    # Per-record CPU times add across threads. Other times are unions on a single clock.
    crc = sum(b - a for a, b in checks)
    read = sum(b - a for a, b in reads) - crc
    times = {
        "update": end - start,
        "fetch": duration(spans["fetch"]),
        "mean_read_incl_alloc": read / len(reads),
        "mean_crc": crc / len(reads),
        "take": duration(takes),
        "idle_during_take": overlap(gaps, takes),
        "idle": duration(gaps),
        "compute": duration(compute),
        "h2d": duration(h2d),
        "h2d_with_compute": overlap(h2d, compute),
        "nccl": duration(comm),
        "nccl_with_compute": overlap(comm, compute),
    }
    times.update(
        max_idle=max((b - a for a, b in gaps), default=0),
        idle_during_fetch=overlap(spans["fetch"], gaps),
        expert_nvtx=duration(spans["expert"]),
        idle_during_forward=overlap(gaps, spans["forward"]),
        idle_during_expert=overlap(gaps, spans["expert"]),
        idle_during_first_take=overlap(gaps, takes[:1]),
        idle_outside_forward=duration(gaps) - overlap(gaps, spans["forward"]),
        nccl_without_compute=duration(comm) - overlap(comm, compute),
    )
    for label, low, high in (
        ("lt_100us", 0, 1e5),
        ("100us_to_1ms", 1e5, 1e6),
        ("1ms_to_10ms", 1e6, 1e7),
        ("ge_10ms", 1e7, float("inf")),
    ):
        times[f"idle_{label}"] = sum(b - a for a, b in gaps if low <= b - a < high)
    return {
        "prefixes": len(reads),
        **{f"{k}_ms": v / 1e6 for k, v in times.items()},
        "other_kernels": len(spans["compute"]),
        "nccl_kernels": len(spans["nccl"]),
        "h2d_overlap_pct": 100 * times["h2d_with_compute"] / times["h2d"],
        "nccl_overlap_pct": 100 * times["nccl_with_compute"] / times["nccl"] if comm else None,
        "idle_during_take_pct": 100 * times["idle_during_take"] / times["idle"] if gaps else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    args = parser.parse_args()
    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as db:
        print(json.dumps(measure(db), indent=2))
