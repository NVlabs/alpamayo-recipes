# SPDX-License-Identifier: Apache-2.0
"""Read one eight-GPU run. Run in the same timezone as the sampler."""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from statistics import mean


def summarize(path):
    ranks = []
    for rank in range(8):
        events = [
            json.loads(line) for line in (path / f"rank{rank}.jsonl").read_text().splitlines()
        ]
        steps = {}
        for row in events:
            if "logs" in row:
                row.update(row.pop("logs"))
            steps.setdefault(row["step"], {}).update(row)
        ranks.append(steps)
    with (path / "gpu.csv").open() as stream:
        samples = [
            (datetime.strptime(ts, "%Y/%m/%d %H:%M:%S.%f").timestamp(), int(gpu), int(util))
            for ts, gpu, util, _ in csv.reader(stream, skipinitialspace=True)
        ]
    for step, event in ranks[0].items():
        if not step:
            continue
        rows = [rank[step] for rank in ranks]
        start, end = event["start"], event["end"]
        usage = [
            mean(util for t, device, util in samples if device == gpu and start <= t < end)
            for gpu in range(8)
        ]
        hashes = sorted(h for row in rows for h in row["poses"])
        if len(hashes) != sum(row["batch"] for row in rows):
            raise ValueError(f"Missing samples in step {step}")
        yield {
            "step": step,
            "seconds": event["seconds"],
            "samples": sum(r["batch"] for r in rows),
            "gpu_pct": mean(usage),
            "fetch_max_s": max(r["fetch_s"] for r in rows),
            "peak_gib": max(r["peak_gib"] for r in rows),
            "loss": event["loss"],
            "grad_norm": event["grad_norm"],
            "eval_loss": event.get("eval_loss", ""),
            "poses_sha256": hashlib.sha256("".join(hashes).encode()).hexdigest(),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    rows = list(summarize(args.run))
    with (args.run / "steps.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    full = [row for row in rows[1:] if row["samples"] == rows[0]["samples"]]
    if full:
        elapsed = sum(r["seconds"] for r in full)
        print(
            "Full updates after startup:",
            elapsed / len(full),
            "s/step,",
            sum(r["samples"] for r in full) / elapsed,
            "samples/s,",
            sum(r["gpu_pct"] * r["seconds"] for r in full) / elapsed,
            "% GPU",
        )
