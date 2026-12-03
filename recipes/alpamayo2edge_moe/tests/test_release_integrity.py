# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU regressions for release review: immutable inputs and reliable completion."""

import copy
import hashlib
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from alpamayo2edge_moe.composition import (
    CheckpointReader,
    bank_digest,
    install_banks,
)
from alpamayo2edge_moe.evaluate_pai import finish_evaluation
from alpamayo2edge_moe.media import FrameReader
from alpamayo2edge_moe.pipeline import Pipeline, choose_proxies, input_bindings
from alpamayo2edge_moe.prepared_dataset import validate_training_manifests
from alpamayo2edge_moe.selection_provenance import validate_selection
from alpamayo2edge_moe.trajectory import TrajectoryPipeline

from .test_composition import fixture as bank_fixture
from .test_selection_provenance import fixture as selection_fixture
from .test_training_control import CONTROL, history


def test_checkpoint_config_mutation_during_read_is_rejected(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text("{}")
    save_file({"weight": torch.ones(1)}, tmp_path / "model.safetensors")
    read = Path.read_text

    def racing_read(path, *args, **kwargs):
        result = read(path, *args, **kwargs)
        if path == config and result == "{}":
            config.write_text('{"changed": true}')
        return result

    monkeypatch.setattr(Path, "read_text", racing_read)
    with pytest.raises(ValueError, match="changed during configuration read"):
        CheckpointReader(tmp_path)


def test_checkpoint_config_mutation_after_read_is_rejected(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    save_file({"weight": torch.ones(1)}, tmp_path / "model.safetensors")
    reader = CheckpointReader(tmp_path)
    reader.verify()
    (tmp_path / "config.json").write_text('{"changed": true}')
    with pytest.raises(ValueError, match="changed during composition"):
        reader.verify()


def test_calibration_cannot_move_to_another_factor_basis():
    model, _, _, bank = bank_fixture(1)
    other_model = copy.deepcopy(model)
    source = install_banks(model, bank)
    changed = copy.deepcopy(bank)
    next(iter(changed["factors"].values()))["left"].neg_()
    with pytest.raises(ValueError, match="fingerprint"):
        install_banks(other_model, changed)
    changed["bank_sha256"] = bank_digest(changed)
    target = install_banks(other_model, changed)
    with pytest.raises(ValueError, match="different Edge assembly"):
        target.restore_calibration(source.calibration_state())


def test_indexed_tar_range_must_match_the_named_member(tmp_path):
    path = tmp_path / "frames.tar"
    with tarfile.open(path, "w") as archive:
        for name, color in (("a.png", "red"), ("b.png", "blue")):
            data = io.BytesIO()
            Image.new("RGB", (2, 2), color).save(data, format="PNG")
            member = tarfile.TarInfo(name)
            member.size = len(data.getvalue())
            archive.addfile(member, io.BytesIO(data.getvalue()))
    with tarfile.open(path, "r:") as archive:
        a, b = archive.getmembers()
    stat = path.stat()
    ref = dict(
        archive_path=str(path),
        archive_member="a.png",
        archive_identity=dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns),
    )
    reader = FrameReader()
    try:
        assert reader.read(ref).getpixel((0, 0)) == (255, 0, 0)
        assert reader.read(dict(ref, archive_offset=a.offset_data, archive_size=a.size)).getpixel(
            (0, 0)
        ) == (255, 0, 0)
        with pytest.raises(ValueError, match="differs from named"):
            reader.read(dict(ref, archive_offset=b.offset_data, archive_size=b.size))
    finally:
        reader.close()


def test_proxy_reservation_keeps_enough_training_capacity(monkeypatch):
    rows = [
        dict(
            sample_id=f"tartan:{i}",
            dataset="tartan",
            split="train",
            group_id="a" if i < 200 else "b",
        )
        for i in range(212)
    ]
    monkeypatch.setattr("alpamayo2edge_moe.pipeline.digest", lambda values: str(values[-1]))
    chosen = choose_proxies(rows, "tartan", fit_count=188, validation_count=12, seed=43)
    assert sum(row["role"] == "fit" for row in chosen) == 188
    assert {row["group_id"] for row in chosen if row["role"] == "probe"} == {"tartan:b"}


def population(tmp_path, split, recording, group):
    path = tmp_path / f"{split}.jsonl"
    path.write_text(
        json.dumps(
            dict(dataset="tartan", split=split, source_recording_id=recording, split_group_id=group)
        )
        + "\n"
    )
    return path


def test_separate_manifests_cannot_share_a_source_group(tmp_path):
    train = population(tmp_path, "train", "recording-a", "day-1")
    val = population(tmp_path, "val", "recording-b", "day-1")
    with pytest.raises(ValueError, match="Source group crosses"):
        validate_training_manifests(train, val)
    val = population(tmp_path, "val", "recording-b", "day-2")
    validate_training_manifests(train, val)
    val = population(tmp_path, "val", "recording-a", "day-2")
    with pytest.raises(ValueError, match="Recording crosses"):
        validate_training_manifests(train, val)


def test_cached_artifacts_reject_changed_shard_bytes(tmp_path):
    shard = population(tmp_path, "train", "recording-a", "day-1")
    manifest = tmp_path / "manifest.json"
    document = dict(
        complete=True,
        counts={"train": 1},
        manifests={
            "train": [
                dict(path=shard.name, rows=1, sha256=hashlib.sha256(shard.read_bytes()).hexdigest())
            ]
        },
    )
    manifest.write_text(json.dumps(document))
    pipe = Pipeline.__new__(Pipeline)
    pipe.plan = {"datasets": {"tartan": {"train_manifest": str(manifest)}}}
    pipe.identity = {"inputs": input_bindings(pipe.plan)}
    pipe.root = tmp_path
    pipe.verify_inputs()
    shard.write_text(shard.read_text().replace("day-1", "day-2"))
    with pytest.raises(ValueError, match="shard checksum changed"):
        pipe.load("banks")
    document["manifests"]["train"][0]["sha256"] = hashlib.sha256(shard.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="inputs changed"):
        pipe.verify_inputs()


@pytest.mark.parametrize("alias", [False, True])
def test_validation_binding_handles_same_filename(tmp_path, alias):
    args = selection_fixture()
    config = args[0]
    config["data"]["val_dataset"]["manifest"] = "/data/val/manifest.jsonl"
    config["edge_provenance"]["input_bindings"] = [
        dict(path="/data/train/manifest.jsonl", sha256="training"),
        dict(path=("/alias" if alias else "/data") + "/val/manifest.jsonl", sha256="validation"),
    ]
    assert validate_selection(*args)["selected_step"] == 832


def test_later_improvement_clears_stop_and_queued_exports_defer_it(tmp_path):
    plateau = CONTROL.decision(history([1, 0.9, 0.9, 0.9, 0.9, 0.9]))
    CONTROL.sync_stop_request(tmp_path, plateau, 6)
    assert CONTROL.stop_request_active(tmp_path)
    ready = tmp_path / "ready"
    ready.mkdir()
    (ready / "00000007.json").write_text("{}")
    assert not CONTROL.stop_request_active(tmp_path)
    CONTROL.sync_stop_request(tmp_path, plateau, 6)
    assert not (tmp_path / "STOP.json").exists()
    improved = CONTROL.decision(history([1, 0.9, 0.9, 0.9, 0.9, 0.9, 0.8]))
    CONTROL.sync_stop_request(tmp_path, improved, 7)
    assert not (tmp_path / "STOP.json").exists()
    CONTROL.sync_stop_request(tmp_path, plateau, 7)
    assert CONTROL.stop_request_active(tmp_path)
    (tmp_path / "sft/checkpoint-8").mkdir(parents=True)
    CONTROL.sync_stop_request(tmp_path, plateau, 7)
    assert not (tmp_path / "STOP.json").exists()
    CONTROL.sync_stop_request(tmp_path, plateau, 8)
    assert CONTROL.stop_request_active(tmp_path)


@pytest.mark.parametrize("complete", [False, True])
def test_pai_completion_is_propagated_before_cleanup(complete):
    events = []
    with (
        patch(
            "torch.distributed.broadcast_object_list",
            side_effect=lambda completed, src: events.append("broadcast"),
        ),
        patch("torch.distributed.barrier", side_effect=lambda: events.append("barrier")),
        patch("torch.distributed.is_initialized", return_value=True),
        patch(
            "torch.distributed.destroy_process_group", side_effect=lambda: events.append("cleanup")
        ),
    ):
        if complete:
            finish_evaluation([complete], 2)
        else:
            with pytest.raises(RuntimeError, match="incomplete"):
                finish_evaluation([complete], 2)
    assert events == ["broadcast", "barrier", "cleanup"]


def test_dataset_uses_configured_test_split(tmp_path):
    pipe = TrajectoryPipeline.__new__(TrajectoryPipeline)
    pipe.datasets = {}
    pipe.plan = {
        "datasets": {
            "tartan": {
                "train_manifest": "train.jsonl",
                "eval_manifest": "val.json",
                "eval_split": "test",
            }
        }
    }
    pipe.model = SimpleNamespace(config=object())
    pipe.root = tmp_path
    with patch("alpamayo2edge_moe.data.build_dataset", return_value=object()) as build:
        pipe.dataset("tartan", generation=True, evaluation=True, cohort="eligible")
    assert build.call_args.args[2] == "test"


def test_sft_factory_rejects_cross_manifest_group_leakage_before_indexing(tmp_path):
    from alpamayo2edge_moe.data import build_dataset

    train = population(tmp_path, "train", "recording-a", "day-1")
    val = population(tmp_path, "val", "recording-b", "day-1")
    with patch("alpamayo2edge_moe.data._validate_config"):
        with pytest.raises(ValueError, match="Source group crosses"):
            build_dataset(
                train,
                tmp_path / "train.sqlite",
                "train",
                object(),
                reasoning=False,
                other_manifest=val,
            )
    assert not (tmp_path / "train.sqlite").exists()


def test_full_evaluation_derives_eligible_ids_from_dataset_not_raw_index(tmp_path):
    class Dataset:
        def __init__(self, ids, group, split):
            self.sample_ids = ids
            self.metadata = [
                dict(sample_id=sid, index=i, group_id=group, split=split)
                for i, sid in enumerate(ids)
            ]

        def __getitem__(self, index):
            return dict(sample_id=self.sample_ids[index])

    pipe = TrajectoryPipeline.__new__(TrajectoryPipeline)
    pipe.rank, pipe.world, pipe.domains = 0, 1, ("tartan",)
    pipe.plan = {
        "datasets": {
            "tartan": {
                "eval_manifest": str(tmp_path / "unopened-sharded-index.json"),
                "eval_split": "test",
            }
        }
    }
    full = Dataset(["tartan:0", "tartan:1"], "held-out", "test")
    eligible = Dataset(["tartan:0"], "held-out", "test")
    training = Dataset(["tartan:train"], "training", "train")
    pipe.dataset = lambda domain, generation, evaluation=False, cohort="eligible": (
        (full if cohort == "full_rule" else eligible) if evaluation else training
    )
    pipe.load_model = lambda **kwargs: None
    pipe.model = object()
    pipe.batch = lambda sample: {"traj_data": {"ego_future_xyz": torch.zeros(1, 64, 3)}}
    pipe.collect = lambda name, rows, ids: rows
    saved = {}
    pipe.save = lambda name, payload: saved.update({name: payload})
    with (
        patch("alpamayo2edge_moe.data.metadata_rows", side_effect=lambda dataset: dataset.metadata),
        patch(
            "alpamayo2edge_moe.trajectory_generation.predict_trajectory_only",
            return_value={"pred_xyz": torch.zeros(6, 64, 3), "trace": {}},
        ),
    ):
        pipe.evaluate_cohort("base", "full_rule")
    assert saved["eval_tartan_full_rule_base"]["count"] == 2
    assert saved["eval_tartan_eligible_base"]["count"] == 1
    assert saved["eval_tartan_eligible_base"]["rows"][0]["sample_id"] == "tartan:0"


@pytest.mark.parametrize(
    ("active", "already_stopping", "expected"),
    [(False, False, False), (False, True, False), (True, False, True), (True, True, False)],
)
def test_training_receipt_records_only_the_applied_validation_stop(
    tmp_path, active, already_stopping, expected
):
    (tmp_path / "STOP.json").write_text(json.dumps({"evaluated_step": 6}))
    if not active:
        (tmp_path / "ready").mkdir()
        (tmp_path / "ready/00000007.json").write_text("{}")
    callback = CONTROL.CheckpointHandoff(tmp_path)
    args = SimpleNamespace(device="cpu")
    state = SimpleNamespace(is_world_process_zero=True, global_step=7, epoch=7.0)
    control = SimpleNamespace(should_training_stop=already_stopping)
    result = callback.on_epoch_end(args, state, control)
    assert result is control
    assert control.should_training_stop is (active or already_stopping)
    assert callback.stopped_by_validation is expected
    if active:
        # Receipt stays truthful if the monitor withdraws the file after application.
        (tmp_path / "STOP.json").unlink()
    callback.on_train_end(args, state, control)
    receipt = json.loads((tmp_path / "TRAIN_DONE.json").read_text())
    assert receipt["stopped_by_validation"] is expected
