# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for both data layouts, public trainer configuration and scoring."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image
from scipy.spatial.transform import Rotation

from a2_nuscenes import inputs, virtual120
from a2_nuscenes.closed_loop import compare
from a2_nuscenes.dataset import NuScenesDataset
from a2_nuscenes.evaluate import candidate_seed, displacement, score
from a2_nuscenes.geometry import pick_frames, tele_crop_box, to_t0_frame
from a2_nuscenes.train import RECIPE, final_checkpoint, training_command, training_environment
from a2_nuscenes.windows import _write_windows, place_windows, split_scenes, window_frame_poses


@pytest.fixture
def scene(tmp_path):
    # All six cameras share an optical axis here so ties and uncovered pixels are predictable.
    times = np.arange(0, 10_000_000, 100_000)
    camera_to_ego = Rotation.from_matrix([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    calib = {
        "rotation_wxyz": np.roll(camera_to_ego.as_quat(), 1).tolist(),
        "intrinsic": [[40, 0, 31.5], [0, 40, 17.5], [0, 0, 1]],
    }
    Image.new("RGB", (64, 36), "red").save(tmp_path / "frame.png")
    return {
        "pose_ts": times,
        "pose_pos": np.column_stack([times / 1e6, times * 0, times * 0]),
        "pose_yaw": np.zeros(len(times)),
        "cams": {
            name: {"ts": times.tolist(), "files": ["frame.png"] * len(times)}
            for name in virtual120.SOURCES
        },
        "calib": dict.fromkeys(virtual120.SOURCES, calib),
        "size": [64, 36],
    }


def test_official_splits():
    for version, counts in [("v1.0-mini", [7, 1, 2]), ("v1.0-trainval", [672, 28, 150])]:
        splits = split_scenes(version)
        assert [len(v) for v in splits.values()] == counts
        assert len(set().union(*splits.values())) == sum(counts)


def test_picks_are_nearest_and_unique():
    assert pick_frames([0, 10, 21], [11, 20]) == ([1, 2], 1)
    # The nearest capture can follow its target. A tie goes to the earlier one.
    assert pick_frames([0, 11], [10]) == ([1], 1)
    assert pick_frames([0, 20], [10]) == ([0], 10)
    # A camera that skipped a frame supplies the next earlier capture, never one image twice.
    assert pick_frames([0, 10], [9, 10]) == ([0, 1], 9)
    with pytest.raises(ValueError, match="history"):
        pick_frames([11], [10, 11])
    with pytest.raises(ValueError, match="gap"):
        pick_frames([0], [150_001])


def test_pose_anchor_and_filters(scene):
    pose = window_frame_poses(scene, 2_000_000)
    xyz, rot = to_t0_frame(pose, pose[:20])
    np.testing.assert_allclose(xyz[[0, 19, 20, -1], 0], [-1.9, 0, 0.1, 6.4])
    np.testing.assert_allclose(rot[19], np.eye(3))
    scene["pose_yaw"][:] = np.pi / 2
    pose = window_frame_poses(scene, 2_000_000)
    xyz, _ = to_t0_frame(pose[20:], pose[:20])
    np.testing.assert_allclose(xyz[-1], [0, -6.4, 0], atol=1e-8)
    scene["pose_pos"][:] = 0
    windows, dropped = place_windows(scene, 500_000)
    assert not windows and dropped["no motion"]
    scene["pose_ts"] = np.delete(scene["pose_ts"], 31)
    with pytest.raises(ValueError, match="pose gap"):
        window_frame_poses(scene, 2_000_000)


def test_telephoto_and_wide_projection(scene):
    assert tele_crop_box(40, 30, 16, 64, 36, 30) == (19, 10, 41, 22)
    with pytest.raises(ValueError):
        tele_crop_box(40, 2, 16, 64, 36, 30)
    # The calibrated wide cameras look about 66 degrees left, ahead and 66 degrees right.
    for slot, yaw in {0: 66.5, 1: -0.9, 2: -66.0}.items():
        rays = virtual120.target_rays(slot, (65, 37))
        np.testing.assert_allclose(np.linalg.norm(rays, axis=-1), 1, atol=1e-6)
        np.testing.assert_allclose(np.degrees(np.arctan2(*rays[18, 32, 1::-1])), yaw, atol=0.1)
        assert 118 < np.degrees(np.arccos(rays[18, 0] @ rays[18, -1])) < 122
    mapping = virtual120.build_ray_map(scene["calib"], scene["size"], 1, (65, 37))
    assert mapping["source_id"][18, 32] == 0
    assert mapping["source_id"][0, 0] == 255
    assert mapping["u"][18, 32] == pytest.approx(31.5, abs=1)
    image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    samples = virtual120.bilinear(image, np.array([0.25, 3.0]), np.array([0.0, 1.0]))
    np.testing.assert_array_equal(samples, [[1, 2, 3], [21, 22, 23]])


@pytest.mark.parametrize("rig,frames", [("a2e", 22), ("a2s", 24)])
@pytest.mark.parametrize("variant", inputs.VARIANTS)
def test_camera_layout(scene, tmp_path, rig, frames, variant, monkeypatch):
    monkeypatch.setattr(inputs, "FRAME_SIZE", (65, 37))
    monkeypatch.setattr(virtual120, "FRAME_SIZE", (65, 37))
    monkeypatch.setattr(
        virtual120,
        "ray_map",
        lambda sc, slot: virtual120.build_ray_map(sc["calib"], sc["size"], slot, (65, 37)),
    )
    images, stamps, info = inputs.slot_frames(scene, 2_000_000, tmp_path, rig, variant)
    assert tuple(images) == (0, 1, 2, 3, 5, 6)
    assert sum(map(len, images.values())) == frames
    assert max(map(max, stamps.values())) == 2_000_000
    assert info["max_pick_err_us"] == 0
    if variant == "virtual120":
        assert tuple(images[1][-1][18, 32]) == (255, 0, 0)
        assert tuple(images[1][-1][0, 0]) == (128, 128, 128)
        assert 0 < info["render"]["slots"]["1"]["supported_pixel_fraction"] < 1


def test_displacement_minima_and_miss_threshold():
    paths = np.zeros((6, 64, 3))
    paths[0, -1, 0] = 4
    paths[1:, :, 0] = 2
    paths[:, :, 2] = 100
    metrics = displacement(paths, np.zeros((64, 3)))
    assert metrics["minADE_6.4s_m"] == 4 / 64
    assert metrics["minADE_5s_m"] == 0
    assert metrics["minFDE_6.4s_m"] == 2
    assert metrics["miss_2m_6.4s"] == 0
    paths[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        displacement(paths, np.zeros((64, 3)))


def test_scoring_uses_the_requested_subset(scene, tmp_path):
    windows, _ = place_windows(scene, 500_000)
    for split in ("train", "val"):
        _write_windows(tmp_path / f"windows_{split}.parquet", split, {"example": windows})
    train = NuScenesDataset(tmp_path, tmp_path, "a2s", "native", "train", every=2)
    assert len(train) == (len(windows) + 1) // 2
    assert "future_pose_ego" in train.table.column_names
    ds = NuScenesDataset(tmp_path, tmp_path, "a2e", "native", "val", limit=2)
    assert "future_pose_ego" not in ds.table.column_names
    assert (
        ds.clip_ids
        == NuScenesDataset(tmp_path, tmp_path, "a2s", "virtual120", "val", limit=2).clip_ids
    )
    with pytest.raises(FileNotFoundError):
        score(tmp_path, tmp_path, ds.clip_ids, 1, 42)
    for uuid in ds.clip_ids:
        np.savez(
            tmp_path / f"{uuid}.npz", xyz=np.zeros((1, 64, 3)), seeds=[candidate_seed(42, uuid, 0)]
        )
    assert score(tmp_path, tmp_path, ds.clip_ids, 1, 42)["metrics"][
        "minFDE_6.4s_m"
    ] == pytest.approx(6.4)
    with pytest.raises(ValueError, match="seeds"):
        score(tmp_path, tmp_path, ds.clip_ids, 1, 43)


def _training_config(monkeypatch, tmp_path, stage, steps):
    monkeypatch.syspath_prepend(str(RECIPE.parent))
    rig = "a2e" if stage == "joint" else "a2s"
    args = SimpleNamespace(
        rig=rig,
        steps=steps,
        gpus=8,
        index=tmp_path,
        root=tmp_path,
        out=tmp_path,
        base=tmp_path,
        variant="virtual120",
        every=8,
    )
    cmd = training_command(args, stage, tmp_path / "checkpoint-2")
    index = cmd.index("--config-name")
    with initialize_config_dir(config_dir=cmd[cmd.index("--config-path") + 1], version_base=None):
        return compose(config_name=cmd[index + 1], overrides=cmd[index + 2 :])


@pytest.mark.parametrize("stage", ["joint", "vlm", "expert"])
@pytest.mark.parametrize("steps", [0, 2])
def test_training_command_composes_with_public_recipe(monkeypatch, tmp_path, stage, steps):
    cfg = _training_config(monkeypatch, tmp_path, stage, steps)
    assert not OmegaConf.missing_keys(cfg)
    assert cfg.data.train_dataset.rig == ("a2e" if stage == "joint" else "a2s")
    assert cfg.data.train_dataset.variant == "virtual120"
    assert cfg.data.train_dataset.every == 8
    assert not cfg.data.train_dataset.preprocess.generation_mode
    assert cfg.data.train_dataset.preprocess.components_prompt == ["traj_future"]
    assert "chunk_ids" not in cfg.data.train_dataset
    assert cfg.model.training_stage == stage
    assert cfg.trainer.max_steps == (steps or -1)
    if stage == "expert":
        assert cfg.model.stage1_vlm_checkpoint_path.endswith("/checkpoint-2")


@pytest.mark.parametrize("stage", ["joint", "vlm", "expert"])
@pytest.mark.parametrize("steps, strategy", [(0, "epoch"), (2, "no")])
def test_holdout_evaluation_schedule(monkeypatch, tmp_path, stage, steps, strategy):
    cfg = _training_config(monkeypatch, tmp_path, stage, steps)
    assert cfg.data.val_dataset.split == "holdout"
    assert not cfg.data.val_dataset.preprocess.generation_mode
    assert cfg.trainer.get("eval_strategy", "no") == strategy
    assert cfg.trainer.get("eval_on_start", False) == (stage == "joint" and steps == 0)


def test_training_environment_puts_trainer_tools_on_path(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    env = training_environment("a2s")
    tools = RECIPE.parent / "alpamayo2_sft/.venv/bin"
    assert env["PATH"].split(os.pathsep) == [str(tools), "/usr/bin"]
    assert env["PYTHONPATH"] == str(RECIPE)


def test_incomplete_training_is_rejected(tmp_path):
    folder = tmp_path / "checkpoint-2"
    folder.mkdir()
    with pytest.raises(FileNotFoundError):
        final_checkpoint(tmp_path, 2)
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layer": "shard.safetensors"}})
    )
    with pytest.raises(FileNotFoundError):
        final_checkpoint(tmp_path, 2)
    (folder / "shard.safetensors").touch()
    assert final_checkpoint(tmp_path, 2) == folder


def test_closed_loop_keeps_driving_failures_and_reports_missing_scenes(tmp_path):
    edge, super_path = tmp_path / "edge.json", tmp_path / "super.json"
    fail = {
        "scene_key": "a",
        "status": "fail",
        "metrics": {"collision_at_fault": 1, "offroad": 0, "progress_clipped_rel": 0.7},
    }
    error = {"scene_key": "b", "status": "fail", "metrics": {"error": "route unavailable"}}
    edge.write_text(json.dumps({"schema_version": 1, "rollouts": [fail, error]}))
    super_path.write_text(
        json.dumps({"schema_version": 1, "rollouts": [fail, dict(fail, scene_key="b")]})
    )
    result = compare(["a", "b", "c"], edge, super_path)
    assert result["paired"] == 1
    assert result["a2e"]["paired_means"]["collision_at_fault"] == 1
    assert result["a2e"]["missing_or_failed"] == ["b", "c"]
    edge.write_text(json.dumps({"schema_version": 1, "rollouts": [fail, fail]}))
    with pytest.raises(ValueError, match="duplicate"):
        compare(["a", "b"], edge, super_path)
