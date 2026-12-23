# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Index a nuScenes Mini or trainval release for both models without decoding images."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .geometry import N_FUTURE, N_PAST, pick_frames
from .inputs import SCHEDULE_US, SLOT_CAMERA, SLOTS
from .virtual120 import SOURCES

CAMERAS = SOURCES
N_POSES = N_PAST + N_FUTURE
DT_US = 100_000
ANCHOR_OFFSET_US = (N_PAST - 1) * DT_US
MAX_NEIGHBOUR_US = 50_000
FROZEN_DISP_M = 0.01


def _stream(path: Path):
    import ijson

    with path.open("rb") as stream:
        yield from ijson.items(stream, "item", use_float=True)


def _load(path: Path):
    with open(path) as f:
        return json.load(f)


def quat_yaw_wxyz(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))


def load_scenes(meta: Path, scene_names: set) -> dict:
    """Per scene: the pose track (every sensor's ego pose, one row per time) and the six cameras."""
    scenes = {s["token"]: s["name"] for s in _load(meta / "scene.json") if s["name"] in scene_names}
    missing = scene_names - set(scenes.values())
    if missing:
        raise RuntimeError(f"{len(missing)} scenes not in scene.json, e.g. {sorted(missing)[:3]}")
    sample_scene = {
        s["token"]: s["scene_token"]
        for s in _load(meta / "sample.json")
        if s["scene_token"] in scenes
    }
    channel = {s["token"]: s["channel"] for s in _load(meta / "sensor.json")}
    calib = {c["token"]: c for c in _load(meta / "calibrated_sensor.json")}
    rows = {name: [] for name in scenes.values()}
    for r in _stream(meta / "sample_data.json"):
        scene_token = sample_scene.get(r["sample_token"])
        if scene_token is not None:
            rows[scenes[scene_token]].append(
                (
                    int(r["timestamp"]),
                    r["ego_pose_token"],
                    channel[calib[r["calibrated_sensor_token"]]["sensor_token"]],
                    r["filename"],
                    r["calibrated_sensor_token"],
                    int(r.get("width") or 0),
                    int(r.get("height") or 0),
                )
            )
    wanted = {tok for v in rows.values() for (_, tok, *_rest) in v}
    poses = {}
    for p in _stream(meta / "ego_pose.json"):
        if p["token"] in wanted:
            poses[p["token"]] = (int(p["timestamp"]), p["translation"], p["rotation"])
    if len(poses) != len(wanted):
        raise RuntimeError(f"{len(wanted) - len(poses)} ego_pose rows missing")
    out = {}
    for name in sorted(rows):
        rs = sorted(rows[name])
        if not rs:
            raise ValueError(f"{name} has no sample data")
        pose_ts = np.asarray([poses[r[1]][0] for r in rs], dtype=np.int64)
        pos = np.asarray([poses[r[1]][1] for r in rs], dtype=np.float64)
        quat = np.asarray([poses[r[1]][2] for r in rs], dtype=np.float64)
        order = np.argsort(pose_ts, kind="stable")
        pose_ts, pos, quat = pose_ts[order], pos[order], quat[order]
        keep = np.concatenate([[True], np.diff(pose_ts) > 0])
        cams, tokens, sizes = {cam: [] for cam in CAMERAS}, {cam: set() for cam in CAMERAS}, set()
        for ts, _, chan, fname, cs_token, width, height in rs:
            if chan in cams:
                cams[chan].append((ts, fname))
                tokens[chan].add(cs_token)
                sizes.add((width, height))
        if (
            len(sizes) != 1
            or any(not v for v in cams.values())
            or any(len(t) != 1 for t in tokens.values())
        ):
            raise RuntimeError(
                f"{name}: expected six cameras, one calibration each and one image size"
            )
        ((width, height),) = sizes
        out[name] = {
            "pose_ts": pose_ts[keep],
            "pose_pos": pos[keep],
            "pose_yaw": quat_yaw_wxyz(quat[keep]),
            "cams": {
                cam: {"ts": [t for t, _ in v], "files": [f for _, f in v]}
                for cam, v in cams.items()
            },
            "calib": {
                cam: {
                    "intrinsic": calib[next(iter(tokens[cam]))]["camera_intrinsic"],
                    "rotation_wxyz": calib[next(iter(tokens[cam]))]["rotation"],
                    "translation": calib[next(iter(tokens[cam]))]["translation"],
                }
                for cam in CAMERAS
            },
            "size": [width, height],
        }
    return out


def window_poses(sc: dict, t_ws: int):
    """(84, 3) positions and (84,) yaw on the 10 Hz grid from t_ws; a pose gap over 50 ms fails the window."""
    ts = sc["pose_ts"]
    want = t_ws + np.arange(N_POSES, dtype=np.int64) * DT_US
    if want[0] < ts[0] or want[-1] > ts[-1]:
        raise ValueError("window outside pose span")
    idx = np.clip(np.searchsorted(ts, want), 1, len(ts) - 1)
    near = np.minimum(np.abs(want - ts[idx - 1]), np.abs(ts[idx] - want))
    if near.max() > MAX_NEIGHBOUR_US:
        raise ValueError("pose gap")
    tf, pf = want.astype(np.float64), ts.astype(np.float64)
    pos = np.column_stack([np.interp(tf, pf, sc["pose_pos"][:, i]) for i in range(3)])
    yaw = np.arctan2(
        np.interp(tf, pf, np.sin(sc["pose_yaw"])), np.interp(tf, pf, np.cos(sc["pose_yaw"]))
    )
    return pos, yaw


def window_frame_poses(sc: dict, t0: int) -> np.ndarray:
    """(84, 7) poses (x, y, z, qx, qy, qz, qw), yaw-only, in the frame of the pose 1.9 s before t0."""
    i = int(np.searchsorted(sc["pose_ts"], t0))
    if i >= len(sc["pose_ts"]) or int(sc["pose_ts"][i]) != int(t0):
        raise ValueError("no exact pose row at anchor")
    pos, yaw = window_poses(sc, t0 - ANCHOR_OFFSET_US)
    rel = pos - pos[0]
    c0, s0 = np.cos(yaw[0]), np.sin(yaw[0])
    dyaw = yaw - yaw[0]
    dyaw = np.arctan2(np.sin(dyaw), np.cos(dyaw))
    pose = np.zeros((N_POSES, 7))
    pose[:, 0] = c0 * rel[:, 0] + s0 * rel[:, 1]
    pose[:, 1] = -s0 * rel[:, 0] + c0 * rel[:, 1]
    pose[:, 2] = rel[:, 2]
    pose[:, 5], pose[:, 6] = np.sin(dyaw / 2.0), np.cos(dyaw / 2.0)
    return pose


def check_frames(sc: dict, t0: int) -> int:
    """Largest frame-pick error (us) over both models' schedules, native slots and wide-view sources alike;
    raises ValueError when a pick fails."""
    worst = 0
    for schedule in SCHEDULE_US.values():
        for slot in SLOTS:
            ts = np.asarray(sc["cams"][SLOT_CAMERA[slot]]["ts"], dtype=np.int64)
            worst = max(worst, pick_frames(ts, t0 + np.asarray(schedule[slot], dtype=np.int64))[1])
        times = t0 + np.asarray(sorted({o for s in (0, 1, 2) for o in schedule[s]}), dtype=np.int64)
        for name in SOURCES:
            worst = max(
                worst, pick_frames(np.asarray(sc["cams"][name]["ts"], dtype=np.int64), times)[1]
            )
    return worst


def place_windows(sc: dict, stride_us: int):
    """[(t0, (84, 7) poses, displacement over the future)], anchors at least `stride_us` apart, plus drop reasons."""
    out, dropped, last = [], Counter(), None
    for t0 in sc["cams"]["CAM_FRONT"]["ts"]:
        if last is not None and t0 - last < stride_us:
            continue
        try:
            pose = window_frame_poses(sc, int(t0))
            check_frames(sc, int(t0))
        except ValueError as err:
            dropped[str(err)] += 1
            continue
        disp = float(np.linalg.norm(pose[-1, :2] - pose[N_PAST - 1, :2]))
        if disp < FROZEN_DISP_M:
            dropped["no motion"] += 1
            continue
        out.append((int(t0), pose, disp))
        last = t0
    return out, dropped


def _write_windows(path: Path, split: str, placed: dict) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    cols = {
        k: []
        for k in (
            "uuid",
            "window_idx",
            "scene",
            "t0_cam_us",
            "disp_6p4s_m",
            "present_pose_ego",
            "future_pose_ego",
        )
    }
    for scene in sorted(placed):
        for wi, (t0, pose, disp) in enumerate(placed[scene]):
            cols["uuid"].append(f"nusc-{split}-{scene}-{t0}")
            cols["window_idx"].append(wi)
            cols["scene"].append(scene)
            cols["t0_cam_us"].append(t0)
            cols["disp_6p4s_m"].append(disp)
            cols["present_pose_ego"].append(pose[:N_PAST].tolist())
            cols["future_pose_ego"].append(pose[N_PAST:].tolist())
    pq.write_table(pa.table(cols), str(path))
    return len(cols["uuid"])


def split_scenes(version: str) -> dict[str, list[str]]:
    """Hold out every 25th sorted train scene (starting at index 12), or one on Mini."""
    from nuscenes.utils.splits import create_splits_scenes

    official = create_splits_scenes()
    mini = version == "v1.0-mini"
    train = sorted(official["mini_train" if mini else "train"])
    val = sorted(official["mini_val" if mini else "val"])
    holdout = train[-1:] if mini else train[12::25]
    if set(train) & set(val):
        raise ValueError("train and validation scenes overlap")
    return {"train": sorted(set(train) - set(holdout)), "holdout": holdout, "val": val}


def prepare(root: Path, version: str, out: Path) -> dict:
    splits = split_scenes(version)
    scenes = load_scenes(root / version, set().union(*splits.values()))
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    report = {"version": version, "splits": {}}
    for split, names in splits.items():
        stride_us = 500_000 if split == "train" else 2_000_000
        placed, dropped = {}, Counter()
        for name in names:
            sc = scenes[name]
            placed[name], drops = place_windows(sc, stride_us)
            dropped.update(drops)
            (out / "scenes" / f"{name}.json").write_text(
                json.dumps({key: sc[key] for key in ("cams", "calib", "size")})
            )
        n = _write_windows(out / f"windows_{split}.parquet", split, placed)
        if not n:
            raise ValueError(f"No {split} windows. Check metadata and camera sweeps.")
        report["splits"][split] = {
            "scenes": len(names),
            "scenes_without_windows": sum(not v for v in placed.values()),
            "windows": n,
            "dropped_anchors": dict(dropped),
            "stride_us": stride_us,
        }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--version", choices=("v1.0-mini", "v1.0-trainval"), required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.version, args.out), indent=2))


if __name__ == "__main__":
    main()
