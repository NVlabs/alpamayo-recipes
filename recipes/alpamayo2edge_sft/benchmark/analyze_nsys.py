# SPDX-License-Identifier: Apache-2.0
"""Summarize CUDA activity in Alpamayo 2 Edge optimizer-step NVTX ranges."""

import argparse
import bisect
import collections
import dataclasses
import itertools
import json
import re
import sqlite3
import sys
from pathlib import Path

STEP_LABEL = r"edge/optimizer_step:(?P<step>\d+)/rank:(?P<rank>\d+)"
LOADER_WAIT = "edge/loader/raw_next"
PHASES = (
    LOADER_WAIT,
    "edge/loader/prepared_next",
    "edge/loader/accelerate_h2d",
    "edge/trainer/prepare_inputs",
    "edge/forward_loss",
    "edge/backward",
    "edge/optimizer",
)
GPU_TABLES = {
    "CUPTI_ACTIVITY_KIND_KERNEL": "compute",
    "CUPTI_ACTIVITY_KIND_MEMCPY": "memcpy",
    "CUPTI_ACTIVITY_KIND_MEMSET": "memset",
}


@dataclasses.dataclass(frozen=True)
class Marker:
    start: int
    end: int
    tid: int
    label: str
    step: int = -1
    rank: int = -1


@dataclasses.dataclass(frozen=True)
class Operation:
    start: int
    end: int
    device: int
    process: int
    correlation: int
    kind: str
    name: str


def columns(db, table):
    return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}


def require_columns(table, present, required):
    missing = set(required) - present
    if missing:
        raise ValueError(f"{table} missing required columns {sorted(missing)}")


def load_markers(db, label_pattern):
    table = "NVTX_EVENTS"
    fields = columns(db, table)
    require_columns(table, fields, ("start", "end", "globalTid"))
    text = "n.text" if "text" in fields else "NULL"
    join = ""
    if "textId" in fields and columns(db, "StringIds"):
        join = "LEFT JOIN StringIds AS s ON n.textId = s.id"
        text = f"COALESCE(s.value, {text})"
    same_thread = ""
    if "endGlobalTid" in fields:
        same_thread = "AND (endGlobalTid IS NULL OR endGlobalTid = globalTid)"
    query = f"""
        SELECT start, end, globalTid, {text}
        FROM {table} AS n {join}
        WHERE end > start AND globalTid IS NOT NULL {same_thread}
        ORDER BY start
    """
    steps, phases = [], collections.defaultdict(list)
    for start, end, tid, label in db.execute(query):
        match = label_pattern.fullmatch(label or "")
        if match:
            steps.append(Marker(start, end, tid, label, int(match["step"]), int(match["rank"])))
        elif label in PHASES:
            phases[tid].append(Marker(start, end, tid, label))
    return steps, phases


def validate_steps(steps, gpu_count, step_count):
    step_ids = sorted({marker.step for marker in steps})
    ranks = set(range(gpu_count))
    if (
        not step_ids
        or len(step_ids) != step_count
        or step_ids != list(range(step_ids[0], step_ids[0] + step_count))
    ):
        raise ValueError(f"Expected {step_count} consecutive optimizer steps, got {step_ids}")
    by_rank = collections.defaultdict(list)
    for marker in steps:
        by_rank[marker.rank].append(marker)
    if by_rank.keys() != ranks:
        raise ValueError(f"Expected ranks {sorted(ranks)}, got {sorted(by_rank)}")
    for rank, assigned in by_rank.items():
        if [marker.step for marker in assigned] != step_ids:
            raise ValueError(
                f"Rank {rank} has missing, duplicate, or out-of-order NVTX step markers"
            )
        if len({marker.tid for marker in assigned}) != 1:
            raise ValueError(f"Rank {rank} changed its step NVTX thread")
        if any(left.end > right.start for left, right in itertools.pairwise(assigned)):
            raise ValueError(f"Rank {rank} has overlapping host step markers")
    if len({markers[0].tid >> 24 for markers in by_rank.values()}) != gpu_count:
        raise ValueError("Optimizer step NVTX markers do not identify distinct rank processes")
    return step_ids, by_rank


def load_correlations(db, steps):
    steps_by_thread = collections.defaultdict(list)
    for marker in steps:
        steps_by_thread[marker.tid].append(marker)
    starts_by_thread = {
        thread: [marker.start for marker in markers] for thread, markers in steps_by_thread.items()
    }
    host_start = min(marker.start for marker in steps)
    host_end = max(marker.end for marker in steps)
    correlations = collections.defaultdict(set)
    used_tables = []
    for api in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        fields = columns(db, api)
        if not fields:
            continue
        require_columns(api, fields, ("start", "end", "globalTid", "correlationId"))
        used_tables.append(api)
        for start, end, tid, correlation in db.execute(
            f"""SELECT start, end, globalTid, correlationId FROM {api}
                WHERE start >= ? AND start < ? AND correlationId > 0""",
            (host_start, host_end),
        ):
            candidates = starts_by_thread.get(tid)
            if candidates is None:
                continue
            index = bisect.bisect_right(candidates, start) - 1
            if index >= 0 and end is not None:
                marker = steps_by_thread[tid][index]
                if end <= marker.end:
                    correlations[(tid >> 24, correlation)].add(marker)
    if not correlations:
        raise ValueError("No CUDA API correlation IDs found inside optimizer-step NVTX ranges")
    return correlations, used_tables


def load_operations(db):
    operations = collections.defaultdict(list)
    used_tables = []
    for table, category in GPU_TABLES.items():
        fields = columns(db, table)
        if not fields:
            continue
        require_columns(table, fields, ("start", "end", "deviceId", "globalPid", "correlationId"))
        name = "''"
        join = ""
        if category == "compute":
            if not columns(db, "StringIds"):
                raise ValueError("StringIds table needed to identify NCCL kernels")
            names = [key for key in ("demangledName", "shortName", "mangledName") if key in fields]
            if not names:
                raise ValueError(f"{table} has no kernel-name ID column")
            join = " ".join(
                f"LEFT JOIN StringIds AS s{i} ON a.{key} = s{i}.id" for i, key in enumerate(names)
            )
            name = "COALESCE(" + ", ".join(f"s{i}.value" for i in range(len(names))) + ", '')"
        query = f"""
            SELECT start, end, deviceId, globalPid, correlationId, {name}
            FROM {table} AS a {join}
            WHERE end > start AND deviceId IS NOT NULL AND globalPid IS NOT NULL
        """
        used_tables.append(table)
        for start, end, device, pid, correlation, label in db.execute(query):
            kind = "nccl" if category == "compute" and "nccl" in label.lower() else category
            operations[device].append(
                Operation(start, end, device, pid >> 24, correlation, kind, label)
            )
    if GPU_TABLES.keys().isdisjoint(used_tables) or not operations:
        raise ValueError("No CUDA kernel, memcpy or memset events found")
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in used_tables:
        raise ValueError("Kernel table missing from Nsight export")
    return operations, used_tables


def project_steps(steps, operations, correlations):
    projected = collections.defaultdict(list)
    ambiguous = 0
    for device_ops in operations.values():
        for event in device_ops:
            markers = correlations.get((event.process, event.correlation), ())
            if len(markers) == 1:
                projected[next(iter(markers))].append(event)
            elif len(markers) > 1:
                ambiguous += 1
    if ambiguous:
        raise ValueError(
            f"{ambiguous} GPU operations match CUDA APIs from multiple optimizer steps"
        )
    devices_by_rank = {}
    projections = {}
    for marker in steps:
        matched = projected[marker]
        devices = {event.device for event in matched}
        if len(devices) != 1:
            raise ValueError(f"{marker.label} projected to {sorted(devices)} GPUs, expected one")
        device = devices.pop()
        if devices_by_rank.setdefault(marker.rank, device) != device:
            raise ValueError(f"Rank {marker.rank} changed CUDA device during the capture")
        projections[marker] = (
            min(op.start for op in matched),
            max(op.end for op in matched),
            len(matched),
        )
    if len(set(devices_by_rank.values())) != len(devices_by_rank):
        raise ValueError("Multiple training rank processes project to the same GPU")
    if set(operations) != set(devices_by_rank.values()):
        raise ValueError(
            f"Traced CUDA devices {sorted(operations)} differ from mapped rank devices"
        )
    return devices_by_rank, projections


def merge(intervals):
    combined = []
    for start, end in sorted(intervals):
        if combined and start <= combined[-1][1]:
            combined[-1] = combined[-1][0], max(combined[-1][1], end)
        else:
            combined.append((start, end))
    return combined


def complement(busy, start, end):
    previous = start
    for busy_start, busy_end in busy:
        if previous < busy_start:
            yield previous, busy_start
        previous = busy_end
    if previous < end:
        yield previous, end


def duration(intervals):
    return sum(end - start for start, end in intervals)


def intersection(left, right):
    left_index = right_index = 0
    while left_index < len(left) and right_index < len(right):
        left_start, left_end = left[left_index]
        right_start, right_end = right[right_index]
        start, end = max(left_start, right_start), min(left_end, right_end)
        if start < end:
            yield start, end
        left_index += left_end <= right_end
        right_index += right_end <= left_end


def clip(events, start, end):
    return [
        (max(event.start, start), min(event.end, end))
        for event in events
        if event.start < end and event.end > start
    ]


def gap_stats(gaps, start, end):
    idle = duration(gaps)
    return {
        "window_start_ns": start,
        "window_end_ns": end,
        "window_duration_ns": end - start,
        "idle_ns": idle,
        "idle_pct": 100 * idle / (end - start),
        "longest_idle_ns": max((right - left for left, right in gaps), default=0),
        "idle_gap_count": len(gaps),
    }


def describe_gpu(operations, start, end, phases):
    by_kind = collections.defaultdict(list)
    nccl_kernels = collections.Counter()
    for event in operations:
        if event.start < end and event.end > start:
            by_kind[event.kind].append((max(start, event.start), min(end, event.end)))
            if event.kind == "nccl":
                nccl_kernels[event.name] += 1
    activity = {name: merge(by_kind[name]) for name in ("compute", "nccl", "memcpy", "memset")}
    non_nccl = merge(activity["compute"] + activity["memcpy"] + activity["memset"])
    combined = merge(non_nccl + activity["nccl"])
    idle = list(complement(combined, start, end))
    nccl_only = duration(activity["nccl"]) - duration(intersection(activity["nccl"], non_nccl))
    cpu_wait = phases.get(LOADER_WAIT, [])
    longest = sorted(idle, key=lambda gap: gap[1] - gap[0], reverse=True)[:5]
    metrics = gap_stats(idle, start, end)
    metrics.update(
        activity_ns=end - start - metrics["idle_ns"],
        activity_by_kind_ns={key: duration(value) for key, value in activity.items()},
        nccl_only_ns=nccl_only,
        nccl_only_pct=100 * nccl_only / (end - start),
        busiest_nccl_kernel_names=nccl_kernels.most_common(3),
        loader_raw_next_overlap_with_gpu_idle_ns=duration(intersection(idle, cpu_wait)),
        loader_raw_next_overlap_with_gpu_idle_pct=100
        * duration(intersection(idle, cpu_wait))
        / (end - start),
        longest_idle_gaps=[
            {
                "start_ns": left,
                "end_ns": right,
                "duration_ns": right - left,
                "overlapping_cpu_phase_ns": {
                    phase: duration(intersection([(left, right)], spans))
                    for phase, spans in phases.items()
                    if spans
                },
            }
            for left, right in longest
        ],
    )
    return metrics


def all_gpu_idle(operations, start, end):
    busy = merge(interval for ops in operations.values() for interval in clip(ops, start, end))
    gaps = list(complement(busy, start, end))
    report = gap_stats(gaps, start, end)
    report["longest_simultaneous_idle_gaps_ns"] = sorted(
        gaps, key=lambda gap: gap[1] - gap[0], reverse=True
    )[:5]
    return report


def analyze(db, label_pattern, gpu_count, step_count):
    steps, all_phases = load_markers(db, label_pattern)
    step_ids, by_rank = validate_steps(steps, gpu_count, step_count)
    correlations, api_tables = load_correlations(db, steps)
    operations, gpu_tables = load_operations(db)
    rank_devices, projections = project_steps(steps, operations, correlations)
    rows, all_gpu_steps = [], []
    for index, step_id in enumerate(step_ids):
        group = [markers[step_id - step_ids[0]] for _, markers in sorted(by_rank.items())]
        group_start = min(marker.start for marker in group)
        group_end = max(max(marker.end, projections[marker][1]) for marker in group)
        # Disjoint host-step windows, including the gap before the next step.
        if index + 1 < len(step_ids):
            group_end = min(markers[index + 1].start for markers in by_rank.values())
        all_gpu_steps.append({"step": step_id, **all_gpu_idle(operations, group_start, group_end)})
        for marker in group:
            device = rank_devices[marker.rank]
            phase_spans = {
                label: merge(
                    (max(marker.start, phase.start), min(marker.end, phase.end))
                    for phase in all_phases[marker.tid]
                    if phase.label == label
                    and phase.start < marker.end
                    and phase.end > marker.start
                )
                for label in PHASES
            }
            projected_start, projected_end, operation_count = projections[marker]
            step_start = min(marker.start, projected_start)
            step_end = max(marker.end, projected_end)
            rows.append(
                {
                    "step": marker.step,
                    "rank": marker.rank,
                    "device": device,
                    "pid": (marker.tid >> 24) & 0xFFFFFF,
                    "host_duration_ns": marker.end - marker.start,
                    "host_start_ns": marker.start,
                    "host_end_ns": marker.end,
                    "projected_start_ns": projected_start,
                    "projected_end_ns": projected_end,
                    "projected_operation_count": operation_count,
                    "cpu_phase_ns": {
                        label: duration(spans) for label, spans in phase_spans.items()
                    },
                    "host_plus_gpu": describe_gpu(
                        operations[device], step_start, step_end, phase_spans
                    ),
                    "gpu_projection": describe_gpu(
                        operations[device], projected_start, projected_end, phase_spans
                    ),
                }
            )
    return {
        "step_ids": step_ids,
        "rank_devices": rank_devices,
        "gpu_operation_tables": gpu_tables,
        "cuda_api_tables": api_tables,
        "device_steps": rows,
        "all_gpu_steps": all_gpu_steps,
        "all_gpu_capture": all_gpu_idle(
            operations,
            min(marker.start for marker in steps),
            max(max(marker.end, projections[marker][1]) for marker in steps),
        ),
        "metric_notes": [
            "All-GPU steps run between successive earliest rank starts. The last ends after the last correlated operation.",
            "CUDA activity is the time union of traced kernels, memory copies and memsets, not SM utilization.",
            "Physical device activity is clipped to each interval and includes overlapping neighboring steps.",
            "GPU projection uses CUDA APIs on the NVTX step thread, matched by process and correlation ID.",
            "Other-thread GPU launches count as physical activity but do not extend the projected end boundary.",
            "Host-plus-GPU starts at the host NVTX range and includes the last correlated GPU operation.",
            "The projected interval omits the gap before the first correlated launch. Compare both intervals.",
            "Per-step envelopes may overlap due to async launch. Do not sum their durations or idle times.",
            "NCCL is classified from kernel names. NCCL-only excludes time overlapping other recorded CUDA activity.",
            "Loader overlap uses raw_next NVTX and GPU idle time on the same rank. Overlap alone does not prove causality.",
            "Interpreting an idle gap requires checking CPU threads, CUDA API waits and cross-rank stragglers in the trace.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path, help="SQLite export from nsys export")
    parser.add_argument("--output", type=Path, help="write JSON to this path instead of stdout")
    parser.add_argument("--gpu-count", type=int, default=8)
    parser.add_argument("--step-count", type=int, default=3)
    parser.add_argument(
        "--step-regex", default=STEP_LABEL, help="full match with step and rank named groups"
    )
    args = parser.parse_args()
    if args.gpu_count < 1 or args.step_count < 1:
        parser.error("GPU and step counts must be positive")
    try:
        label_pattern = re.compile(args.step_regex)
        if not {"step", "rank"} <= label_pattern.groupindex.keys():
            raise ValueError("--step-regex needs named groups step and rank")
        source = args.sqlite.resolve()
        with sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True) as db:
            results = analyze(db, label_pattern, args.gpu_count, args.step_count)
        results["source_sqlite"] = source.name
        payload = json.dumps(results, indent=2, ensure_ascii=False) + "\n"
        if args.output:
            if args.output.resolve() == source:
                raise ValueError("output path must differ from the input SQLite")
            args.output.write_text(payload, encoding="utf-8")
        else:
            sys.stdout.write(payload)
    except (OSError, re.error, sqlite3.Error, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
