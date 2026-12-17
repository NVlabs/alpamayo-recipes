# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare online and cached sharded Stage 2 checkpoints bit for bit on CPU."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open


def compare(paths):
    maps = [
        json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        for path in paths
    ]
    if any(index.keys() != maps[0].keys() for index in maps):
        raise ValueError("Checkpoint keys differ")
    pairs = [(i, j) for i in range(len(paths)) for j in range(i + 1, len(paths))]
    differing = {
        f"{i}-{j}": {"by_module": {}, "max_abs_delta": 0.0, "unequal_values": 0} for i, j in pairs
    }
    counts = {}
    with ExitStack() as stack:
        files = [
            {
                name: stack.enter_context(safe_open(path / name, framework="pt", device="cpu"))
                for name in set(index.values())
            }
            for path, index in zip(paths, maps, strict=True)
        ]
        for key in sorted(maps[0], key=lambda k: (maps[0][k], k)):
            tensors = [
                table[index[key]].get_tensor(key) for table, index in zip(files, maps, strict=True)
            ]
            ref = tensors[0]
            if any(t.shape != ref.shape or t.dtype != ref.dtype for t in tensors):
                raise ValueError(f"Incompatible tensor {key}")
            group = key.partition(".")[0]
            counts[group] = counts.get(group, 0) + ref.numel()
            raw = [t.reshape(-1).view(torch.uint8) for t in tensors]
            for i, j in pairs:
                if not torch.equal(raw[i], raw[j]):
                    diff = differing[f"{i}-{j}"]
                    groups = diff["by_module"]
                    groups[group] = groups.get(group, 0) + 1
                    x, y = tensors[i], tensors[j]
                    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
                        raise ValueError(f"Nonfinite values in {key}")
                    diff["unequal_values"] += (x != y).sum().item()
                    delta = (x.float() - y.float()).abs().max().item()
                    diff["max_abs_delta"] = max(diff["max_abs_delta"], delta)
    return {"tensors": len(maps[0]), "elements": counts, "different_tensors": differing}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    if len(args.checkpoints) < 2:
        parser.error("Supply at least two sharded checkpoint paths")
    result = compare(args.checkpoints)
    print(json.dumps(result))
    if any(entry["by_module"] for entry in result["different_tensors"].values()):
        raise SystemExit(1)
