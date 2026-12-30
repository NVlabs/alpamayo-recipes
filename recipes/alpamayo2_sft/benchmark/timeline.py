# SPDX-License-Identifier: Apache-2.0
"""Measure unions of CUDA intervals inside rank-zero host NVTX windows."""

import argparse
import itertools
import json
import sqlite3


def union(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = result[-1][0], max(end, result[-1][1])
        else:
            result.append((start, end))
    return result


def duration(intervals):
    return sum(end - start for start, end in union(intervals))


def analyze(operations, start, end):
    groups = {"compute": [], "nccl": [], "copy": []}
    for a, b, kind in operations:
        if a < end and b > start:
            groups[kind].append((max(start, a), min(end, b)))
    compute, nccl, copies = groups.values()
    busy = union(compute + nccl + copies)
    overlap = duration(compute) + duration(nccl) - duration(compute + nccl)
    gaps = [b[0] - a[1] for a, b in itertools.pairwise(busy)]
    return {
        "wall_ms": (end - start) / 1e6,
        "compute_ms": duration(compute) / 1e6,
        "nccl_ms": duration(nccl) / 1e6,
        "nccl_with_compute_ms": overlap / 1e6,
        "idle_ms": (end - start - duration(busy)) / 1e6,
        "max_inner_gap_ms": max(gaps, default=0) / 1e6,
        "kernels": len(compute),
        "nccl_kernels": len(nccl),
    }


def timeline(db):
    ops = [
        (a, b, "nccl" if "nccl" in name.lower() else "compute")
        for a, b, name in db.execute(
            "SELECT start,end,value FROM CUPTI_ACTIVITY_KIND_KERNEL "
            "JOIN StringIds ON shortName=StringIds.id"
        )
    ]
    if not ops:
        raise ValueError("No CUDA kernels in capture")
    for kind in ("MEMCPY", "MEMSET"):
        table = f"CUPTI_ACTIVITY_KIND_{kind}"
        if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
            ops.extend((a, b, "copy") for a, b in db.execute(f"SELECT start,end FROM {table}"))
    windows = db.execute(
        "SELECT n.start,n.end,COALESCE(n.text,s.value) AS label FROM NVTX_EVENTS n "
        "LEFT JOIN StringIds s ON n.textId=s.id WHERE n.end>n.start ORDER BY n.start"
    )
    result = []
    for a, b, label in windows:
        if label in {"micro/3", "micro/4", "forward", "vision", "text", "head", "expert"}:
            result.append(dict(phase=label, **analyze(ops, a, b)))
    if not any(row["phase"] == "forward" for row in result):
        raise ValueError("Missing forward NVTX ranges")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite")
    args = parser.parse_args()
    with sqlite3.connect(f"file:{args.sqlite}?mode=ro", uri=True) as db:
        print(json.dumps(timeline(db), indent=2))
