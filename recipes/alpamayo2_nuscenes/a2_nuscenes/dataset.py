# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read a fixed subset of the window index in either public SFT recipe."""

import json
import random
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq

from .inputs import VARIANTS, edge_sample, super_sample


@lru_cache(maxsize=16)
def read_scene(path: Path):
    return json.loads(path.read_text())


class NuScenesDataset:
    """Map-style dataset. Generation reads only the history columns from disk."""

    def __init__(
        self,
        index,
        root,
        rig,
        variant,
        split,
        every=1,
        limit=None,
        model_config=None,
        preprocess=None,
    ):
        if rig not in ("a2e", "a2s") or variant not in VARIANTS:
            raise ValueError(f"Unknown model or camera layout: {rig}, {variant}")
        if split not in ("train", "holdout", "val"):
            raise ValueError(f"Unknown split: {split}")
        if every < 1 or (limit is not None and limit < 1):
            raise ValueError("every and limit must be positive")
        self.index = Path(index)
        self.root = Path(root)
        self.variant = variant
        self.rig = rig
        columns = ["uuid", "window_idx", "t0_cam_us", "scene", "present_pose_ego"]
        if split != "val":
            columns.append("future_pose_ego")
        table = pq.read_table(self.index / f"windows_{split}.parquet", columns=columns)
        keep = [i for i, w in enumerate(table["window_idx"].to_pylist()) if w % every == 0]
        if not keep:
            raise ValueError(f"No windows in {split}")
        if limit is not None and len(keep) > limit:
            keep = sorted(random.Random(42).sample(keep, limit))
        self.table = table.take(keep)
        self.clip_ids = self.table["uuid"].to_pylist()
        self.preprocess = None
        if preprocess is not None:
            from hydra.utils import instantiate

            self.preprocess = instantiate(preprocess, _partial_=True)(model_config=model_config)

    def __len__(self):
        return len(self.table)

    def raw(self, index):
        row = self.table.slice(index, 1).to_pylist()[0]
        scene = read_scene(self.index / "scenes" / f"{row['scene']}.json")
        build = edge_sample if self.rig == "a2e" else super_sample
        return build(row, scene, self.root, self.variant)

    def __getitem__(self, index):
        sample, _ = self.raw(index)
        if self.preprocess is not None:
            sample["tokenized_data"] = self.preprocess(data=sample)
        return sample
