# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Control and verify file residency on Linux or replay an eight-rank training read order."""

import argparse
import ctypes
import json
import mmap
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

MINCORE = ctypes.CDLL(None, use_errno=True).mincore
MINCORE.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]


def residency(path):
    """Count resident pages without touching the mapping. Run as the file owner."""
    size = path.stat().st_size
    if not size or path.stat().st_uid != os.geteuid():
        raise ValueError(f"Expected a nonempty, user-owned cache file: {path}")
    pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    vec = (ctypes.c_ubyte * pages)()
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as buf:
        addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        if MINCORE(addr, size, vec) != 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err), path)
    return pages, bytes(vec).count(b"\x01")


def read_stream(paths, buf=None):
    if buf is None:
        buf = bytearray(8 * 1024**2)
    total = 0
    for path in paths:
        with path.open("rb", buffering=0) as stream:
            count = 0
            while n := stream.readinto(buf):
                count += n
            if count != os.fstat(stream.fileno()).st_size:
                raise EOFError(path)
            total += count
    return total


def read_bytes():
    lines = Path("/proc/self/io").read_text().splitlines()
    return int(dict(line.split(": ") for line in lines)["read_bytes"])


def replay_rank(streams):
    """One process per rank, with reusable whole-prefix buffers and a pool of readers."""
    buffers = [bytearray(max(p.stat().st_size for p in paths)) for paths in streams]
    with ThreadPoolExecutor(max_workers=len(streams)) as pool:
        before = read_bytes()
        start = time.perf_counter()
        size = sum(pool.map(read_stream, streams, buffers))
        end = time.perf_counter()
    return size, read_bytes() - before, start, end


def prepare(path, mode):
    if mode == "cold":
        with path.open("rb") as stream:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    pages, resident = residency(path)
    if mode == "cold" and resident:
        # A newly published sidecar can still be dirty. Flush only this file and retry.
        with path.open("rb") as stream:
            os.fdatasync(stream.fileno())
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        pages, resident = residency(path)
    if mode == "warm" and pages != resident:
        read_stream([path])
        pages, resident = residency(path)
    return pages, resident


def order(run, count):
    if run is None:
        return [list(range(rank, count, 8)) for rank in range(8)]
    streams = []
    for rank in range(8):
        events = (run / f"rank{rank}.jsonl").read_text().splitlines()
        streams.append([idx for line in events for idx in json.loads(line).get("kv_indices", [])])
    ids = [idx for stream in streams for idx in stream]
    if not all(streams) or len(set(ids)) != len(ids) or not 0 <= min(ids) <= max(ids) < count:
        raise ValueError("Expected one nonempty pass over distinct, in-range training indices")
    return streams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("mode", choices=["cold", "warm", "status"])
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--replay", type=Path, help="Time reads from the recorded rank order")
    subset.add_argument("--subset", type=Path, help="Prepare only files from this run")
    parser.add_argument("--readers-per-rank", type=int, choices=[1, 3], default=1)
    parser.add_argument(
        "--rank-processes",
        action="store_true",
        help="Replay in eight processes with whole-file buffers (about 34 GB with 24 readers)",
    )
    args = parser.parse_args()
    if args.rank_processes and not args.replay:
        parser.error("Rank processes require --replay")
    if args.readers_per_rank != 1 and not args.replay:
        parser.error("Additional readers are only used for replay")
    count = json.loads((args.cache / "manifest.json").read_text())["samples"]
    ids = order(args.replay or args.subset, count)
    readers = args.readers_per_rank
    ids = [group[i::readers] for group in ids for i in range(readers)]
    streams = [
        [args.cache / f"{idx}.{ext}" for idx in group for ext in ("safetensors", "bf16")]
        for group in ids
    ]
    files = [p for group in streams for p in group]
    total = sum(p.stat().st_size for p in files)
    with ThreadPoolExecutor(max_workers=len(streams)) as pool:
        # Read the entire working set again to promote it on the page LRU.
        if args.mode == "warm" and sum(pool.map(read_stream, streams)) != total:
            raise RuntimeError("Incomplete cache warmup")
        states = list(pool.map(lambda p: prepare(p, args.mode), files))
        if args.mode == "warm":
            for _ in range(3):
                states = list(pool.map(residency, files))
                missing = [p for p, (n, m) in zip(files, states, strict=True) if n != m]
                if not missing:
                    break
                list(pool.map(lambda p: read_stream([p]), missing))
            if missing:
                states = list(pool.map(residency, files))
        pages = sum(p for p, _ in states)
        resident = sum(n for _, n in states)
        result = {
            "mode": args.mode,
            "samples": len(files) // 2,
            "bytes": total,
            "pages": pages,
            "resident": resident,
        }
        if args.mode != "status" and resident != (0 if args.mode == "cold" else pages):
            raise RuntimeError(f"Could not establish requested page residency: {result}")
        if args.replay:
            if args.rank_processes:
                if not all(streams):
                    parser.error("Not enough records to fill each stream")
                groups = [streams[i : i + readers] for i in range(0, len(streams), readers)]
                with ProcessPoolExecutor(
                    max_workers=8, mp_context=multiprocessing.get_context("spawn")
                ) as ranks:
                    measurements = list(ranks.map(replay_rank, groups))
                sizes, disk, starts, ends = zip(*measurements, strict=True)
                size = sum(sizes)
                physical = sum(disk)
                seconds = max(ends) - min(starts)
                result.update(processes=8, whole_prefix=True)
            else:
                before = read_bytes()
                start = time.perf_counter()
                size = sum(pool.map(read_stream, streams))
                seconds = time.perf_counter() - start
                physical = read_bytes() - before
            if size != total:
                raise RuntimeError("Incomplete replay")
            result.update(
                readers=len(streams),
                seconds=seconds,
                read_bytes=physical,
                GBps=size / 1e9 / seconds,
            )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
