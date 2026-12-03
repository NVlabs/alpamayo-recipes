# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Cosmos3-Edge datasets over qualified public manifests and reviewed text targets.

The public preparation reader owns media/source checks and persistent indexing.
This wrapper owns fresh model prompts. Generation never receives supplied CoC,
navigation or future poses, although targets remain available for scoring.
"""

from __future__ import annotations

import json
import sqlite3
from collections import OrderedDict
from pathlib import Path

from torch.utils.data import Dataset

MAX_TOKENS = 32768
DATA_PROTOCOL = "moe_edge_public_native20_v1"
OBSERVATION_KEYS = frozenset(
    {
        "sample_id",
        "clip_id",
        "anchor_timestamp_us",
        "requested_t0_us",
        "t0_us",
        "source_images",
        "ego_history_xyz",
        "ego_history_rot",
    }
)


def observation_only(sample):
    """Construct a fresh whitelist rather than deleting a few known answer keys."""
    required = {
        "sample_id",
        "anchor_timestamp_us",
        "source_images",
        "ego_history_xyz",
        "ego_history_rot",
    }
    if not required <= set(sample):
        raise ValueError("Cosmos3-Edge observations require source cameras, history and identity")
    return {key: value for key, value in sample.items() if key in OBSERVATION_KEYS}


def _validate_config(config):
    if (
        getattr(config, "vlm_class", None) != "Cosmos3EdgeForConditionalGeneration"
        or getattr(config, "history_num_steps", None) != 20
        or getattr(config, "tokens_per_history_traj", None) != 57
        or getattr(config, "tokens_per_future_traj", None) != 128
    ):
        raise ValueError(
            "Cosmos3-Edge data requires the native 20-pose/57-history-token/64-future protocol"
        )


class EdgeDataset(Dataset):
    def __init__(self, source, processor):
        self.source, self.processor = source, processor
        self.manifest, self.index_path = source.manifest, source.index_path
        self.split, self.reasoning, self.generation = (
            source.split,
            source.reasoning,
            source.generation,
        )
        self._sample_ids = None

    def __len__(self):
        return len(self.source)

    @property
    def sample_ids(self):
        if self._sample_ids is None:
            self._sample_ids = tuple(row["sample_id"] for row in metadata_rows(self))
        return self._sample_ids

    def __getitem__(self, index):
        sample = dict(self.source[index])
        if self.generation:
            observed = observation_only(sample)
            tokens = self.processor.preprocess(
                data=observed, generation_mode=True, reasoning=self.reasoning
            )
            # Keep future tensors only as scoring targets; supplied text is removed.
            sample = {
                **observed,
                **{
                    key: sample[key]
                    for key in ("ego_future_xyz", "ego_future_rot")
                    if key in sample
                },
            }
        else:
            tokens = self.processor.preprocess(
                data=sample, generation_mode=False, reasoning=self.reasoning
            )
        sample["tokenized_data"] = tokens
        return sample


def build_dataset(
    manifest,
    index_path,
    split,
    model_config,
    labels=None,
    reasoning=True,
    generation_mode=False,
    allow_partial_camera_pilot=False,
    other_manifest=None,
):
    """Hydra-compatible factory; use distinct immutable index paths per mode.

    Reasoning SFT requires exact reviewed-label joins. Trajectory-only training
    or validation is explicit (reasoning=False). Generation builds an answer-free
    prompt and does not load supplied labels. Source qualification/holdout releases
    must be selected by the caller; this adapter does not certify unreviewed data.
    """
    _validate_config(model_config)
    from .prepared_dataset import PreparedPublicDataset, validate_training_manifests
    from .source_processor import ExpandedEdgeProcessor

    if other_manifest:
        train, evaluation = (
            (manifest, other_manifest) if split == "train" else (other_manifest, manifest)
        )
        validate_training_manifests(train, evaluation)
    source = PreparedPublicDataset(
        manifest,
        index_path,
        split,
        labels=None if generation_mode else labels,
        reasoning=reasoning,
        generation_mode=generation_mode,
        allow_partial_camera_pilot=allow_partial_camera_pilot,
    )
    return EdgeDataset(source, ExpandedEdgeProcessor(model_config, max_tokens=MAX_TOKENS))


def metadata_rows(dataset):
    """Yield indexed population metadata without opening or decoding image media."""
    source = dataset.source if isinstance(dataset, EdgeDataset) else dataset
    from .prepared_dataset import _file_identity

    if _file_identity(source.manifest) != source.manifest_identity:
        raise ValueError("Prepared manifest changed after indexing")
    handles = OrderedDict()
    try:
        with sqlite3.connect(f"file:{source.index_path}?mode=ro", uri=True) as db:
            count = 0
            for index, source_id, offset in db.execute(
                "SELECT n,source,offset FROM samples ORDER BY n"
            ):
                if index != count:
                    raise ValueError("Prepared population index is not contiguous")
                item = source.sources[source_id]
                if _file_identity(item["path"]) != item["identity"]:
                    raise ValueError("Prepared manifest shard changed after indexing")
                if source_id not in handles:
                    if len(handles) >= 8:
                        _, old = handles.popitem(last=False)
                        old.close()
                    handles[source_id] = Path(item["path"]).open("rb")
                handle = handles[source_id]
                handles.move_to_end(source_id)
                handle.seek(offset)
                row = json.loads(handle.readline())
                if row["split"] != source.split:
                    raise ValueError("Indexed source split changed")
                recording = row["source_recording_id"]
                group = row.get("split_group_id") or row.get("group_id") or recording
                if not isinstance(group, str) or not group:
                    raise ValueError("Nonempty source group identity required")
                yield dict(
                    index=index,
                    sample_id=row["sample_id"],
                    dataset=row["dataset"],
                    group_id=group,
                    source_recording_id=recording,
                    split=row["split"],
                    anchor_timestamp_us=row["anchor_timestamp_us"],
                )
                count += 1
            if count != len(source):
                raise ValueError("Indexed population count changed")
    finally:
        for handle in handles.values():
            handle.close()
