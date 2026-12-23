# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare one AlpaSim rollout per scene on a fixed list of requested scene keys."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

FIELDS = ("collision_at_fault", "offroad", "progress_clipped_rel")


def read_rollouts(path, expected):
    """Keep completed driving failures. Treat simulator errors as missing measurements."""
    data = json.loads(path.read_text())
    if data.get("schema_version") != 1:
        raise ValueError(f"Expected an AlpaSim schema 1 summary in {path}")
    seen, complete = set(), {}
    for row in data["rollouts"]:
        # Older summaries use the clip ID without a policy-start suffix.
        key = row.get("scene_key") or row.get("clipgt_id")
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected or duplicate scene {key!r} in {path}")
        seen.add(key)
        metrics = row["metrics"]
        if "error" in metrics:
            continue
        if not all(
            isinstance(metrics.get(k), (float, int)) and math.isfinite(metrics[k]) for k in FIELDS
        ):
            raise ValueError(f"Incomplete metrics for {key}")
        complete[key] = metrics
    return complete


def compare(scenes, edge, super_path):
    if not scenes or len(set(scenes)) != len(scenes):
        raise ValueError("Supply unique requested scene keys")
    expected = set(scenes)
    arms = {"a2e": read_rollouts(edge, expected), "a2s": read_rollouts(super_path, expected)}
    paired = sorted(arms["a2e"].keys() & arms["a2s"].keys())
    report = {"requested": len(expected), "paired": len(paired)}
    for rig, rows in arms.items():
        report[rig] = {
            "completed": len(rows),
            "missing_or_failed": sorted(expected - rows.keys()),
            "paired_means": {k: fmean(rows[key][k] for key in paired) for k in FIELDS}
            if paired
            else None,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, required=True, help="one exact scene key per line")
    parser.add_argument("--edge", type=Path, required=True)
    parser.add_argument("--super", type=Path, required=True)
    args = parser.parse_args()
    keys = [s.strip() for s in args.scenes.read_text().splitlines() if s.strip()]
    print(json.dumps(compare(keys, args.edge, args.super), indent=2))


if __name__ == "__main__":
    main()
