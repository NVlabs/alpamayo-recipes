# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The recipe fits routers on Tartan training groups and keeps PAI evaluation-only."""

from unittest.mock import patch

import pytest

from alpamayo2edge_moe.trajectory import TrajectoryPipeline


def test_build_uses_tartan_training_proxies_without_auxiliary_manifests(tmp_path):
    pipeline = TrajectoryPipeline.__new__(TrajectoryPipeline)
    pipeline.world = 1
    pipeline.domains = ("tartan",)
    pipeline.plan = dict(
        proxy_fit_per_domain=1,
        proxy_validation_per_domain=1,
        seed=43,
        rank=64,
        diagnostic_only=True,
    )
    pipeline.model = object()
    pipeline.readers = {"base": object(), "tartan": object()}
    pipeline.device = "cpu"
    pipeline.fingerprint = "test"
    pipeline.root = tmp_path
    pipeline.load_model = lambda: None
    records = [
        dict(
            sample_id=f"tartan:{i}",
            dataset="tartan",
            split="train",
            group_id=f"recording-{i}",
        )
        for i in range(2)
    ]
    pipeline.dataset = lambda domain, **kwargs: records
    saved = {}
    pipeline.save = lambda name, payload: saved.update({name: payload})
    with (
        patch("alpamayo2edge_moe.data.metadata_rows", side_effect=lambda rows: rows),
        patch("alpamayo2edge_moe.composition.build_banks", return_value={}),
    ):
        pipeline.build()
    rows = saved["proxies"]["rows"]
    assert len(rows) == 2
    assert {row["dom"] for row in rows} == {"tartan"}
    assert {row["role"] for row in rows} == {"fit", "probe"}
    assert len({row["group_id"] for row in rows}) == 2
    assert all(row["split"] == "train" for row in rows)


def test_pai_cannot_be_used_as_a_router_training_source():
    with pytest.raises(ValueError, match="PAI is evaluation-only"):
        TrajectoryPipeline(
            dict(
                reasoning=False,
                domains=["tartan"],
                proxy_datasets={"pai": {"train_manifest": "unused.jsonl"}},
            )
        )
    with pytest.raises(ValueError, match="PAI is evaluation-only"):
        TrajectoryPipeline(dict(reasoning=False, domains=["pai"]))
