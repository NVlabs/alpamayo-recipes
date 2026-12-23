# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Camera frames and ego history for one nuScenes window, laid out as each model reads them.

Six input slots keep the camera IDs the models were trained with:
  0 front left, 1 front, 2 front right, 3 back left, 5 back right, 6 front tele.
nuScenes has no telephoto camera, so slot 6 is the principal-point 30-degree crop of CAM_FRONT, and CAM_BACK is unused
in the native layout.

Frame schedules, in seconds before the anchor time t0:
  a2e   front and tele at -2, -1, -0.5, -0.1, 0; the other slots at -1, -0.1, 0   (22 frames, 20 history poses)
  a2s   every slot at -0.3, -0.2, -0.1, 0                                         (24 frames, 16 history poses)

Camera variants:
  native      the measured nuScenes images
  virtual120  slots 0, 1 and 2 re-rendered as 120-degree wide views from all six cameras (virtual120.py);
              slots 3, 5 and 6 keep their measured content

nuScenes has no route instruction and no reasoning text, so samples carry neither.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .geometry import N_FUTURE, N_PAST, pick_frames, tele_crop_box, to_t0_frame

SLOT_CAMERA = {
    0: "CAM_FRONT_LEFT",
    1: "CAM_FRONT",
    2: "CAM_FRONT_RIGHT",
    3: "CAM_BACK_LEFT",
    5: "CAM_BACK_RIGHT",
    6: "CAM_FRONT",
}
SLOTS = (0, 1, 2, 3, 5, 6)
WIDE_SLOTS = (0, 1, 2)
TELE_SLOT, TELE_HFOV_DEG = 6, 30.0
_FRONT_US, _OTHER_US = (-2_000_000, -1_000_000, -500_000, -100_000, 0), (-1_000_000, -100_000, 0)
SCHEDULE_US = {
    "a2e": {s: (_FRONT_US if s in (1, 6) else _OTHER_US) for s in SLOTS},
    "a2s": {s: (-300_000, -200_000, -100_000, 0) for s in SLOTS},
}
HISTORY_STEPS = {"a2e": 20, "a2s": 16}
EDGE_PIXEL_BOUNDS = {s: ((163840, 196608) if s in (1, 6) else (81920, 98304)) for s in SLOTS}
VARIANTS = ("native", "virtual120")
FRAME_SIZE = (
    1056,
    594,
)  # width, height of every frame except Edge's native variant, which keeps 1600 x 900


def slot_frames(scene: dict, t0: int, nusc_root: Path, rig: str, variant: str):
    """Per slot: the frames as HWC uint8 arrays and their capture times, plus a record of what was read."""
    from PIL import Image

    if variant not in VARIANTS:
        raise ValueError(f"unknown camera variant {variant!r}")
    width, height = scene["size"]
    schedule = SCHEDULE_US[rig]
    # Edge's native variant passes full-size frames to the Edge processor, which resizes each to its slot's
    # pixel budget. Every other case uses one common frame size, the one the wide views are rendered at.
    out_size = None if (variant == "native" and rig == "a2e") else FRAME_SIZE
    wide, render = {}, None
    if variant == "virtual120":
        from .virtual120 import render_wide

        wide, render = render_wide(
            scene, {s: [t0 + o for o in schedule[s]] for s in WIDE_SLOTS}, nusc_root
        )
    frames, stamps, read, worst = {}, {}, [], 0
    for slot in SLOTS:
        targets = t0 + np.asarray(schedule[slot], dtype=np.int64)
        if wide and slot in WIDE_SLOTS:
            frames[slot] = [wide[(slot, int(t))] for t in targets]
            stamps[slot] = [
                int(t) for t in targets
            ]  # a wide view is stamped with its reference time
            continue
        cam = scene["cams"][SLOT_CAMERA[slot]]
        picks, err = pick_frames(np.asarray(cam["ts"], dtype=np.int64), targets)
        worst = max(worst, err)
        images = []
        for i in picks:
            with Image.open(Path(nusc_root) / cam["files"][i]) as im:
                im = im.convert("RGB")
                if im.size != (width, height):
                    raise ValueError(
                        f"{cam['files'][i]}: {im.size} is not the indexed {width}x{height}"
                    )
                if slot == TELE_SLOT:
                    k = scene["calib"]["CAM_FRONT"]["intrinsic"]
                    im = im.crop(
                        tele_crop_box(k[0][0], k[0][2], k[1][2], width, height, TELE_HFOV_DEG)
                    )
                    if out_size is None:  # all frames of a sample share one size
                        im = im.resize((width, height), Image.BICUBIC)
                if out_size is not None:
                    im = im.resize(out_size, Image.LANCZOS)
                images.append(np.asarray(im, dtype=np.uint8))
            read.append({"slot": slot, "file": cam["files"][i], "dt_us": int(cam["ts"][i]) - t0})
        frames[slot], stamps[slot] = images, [int(cam["ts"][i]) for i in picks]
    return (
        frames,
        stamps,
        {
            "read": read,
            "max_pick_err_us": max(worst, render["max_source_pick_err_us"] if render else 0),
            "render": render,
        },
    )


def _trajectories(row: dict, rig: str) -> dict:
    import torch

    present = np.asarray(row["present_pose_ego"], dtype=np.float64).reshape(N_PAST, 7)
    xyz, rot = to_t0_frame(present, present)
    steps = HISTORY_STEPS[rig]
    out = {
        "ego_history_xyz": torch.from_numpy(xyz[-steps:]).float().unsqueeze(0),
        "ego_history_rot": torch.from_numpy(rot[-steps:]).float().unsqueeze(0),
    }
    if row.get("future_pose_ego") is not None:
        future = np.asarray(row["future_pose_ego"], dtype=np.float64).reshape(N_FUTURE, 7)
        xyz, rot = to_t0_frame(future, present)
        out["ego_future_xyz"] = torch.from_numpy(xyz).float().unsqueeze(0)
        out["ego_future_rot"] = torch.from_numpy(rot).float().unsqueeze(0)
    return out


def edge_sample(row: dict, scene: dict, nusc_root: Path, variant: str):
    """One sample in the layout of the public Edge recipe's dataset (NVlabs/alpamayo-recipes), without the
    tokenized prompt. `row` holds uuid, t0_cam_us, present_pose_ego and, for targets, future_pose_ego."""
    import torch

    t0 = int(row["t0_cam_us"])
    frames, stamps, info = slot_frames(scene, t0, nusc_root, "a2e", variant)
    images = np.stack([f for s in SLOTS for f in frames[s]])
    times = torch.tensor([t for s in SLOTS for t in stamps[s]], dtype=torch.int64)
    sample = {
        "clip_id": row["uuid"],
        "requested_t0_us": t0,
        "t0_us": t0,
        "image_frames": torch.from_numpy(images).permute(0, 3, 1, 2).unsqueeze(1).contiguous(),
        "camera_indices": torch.tensor([s for s in SLOTS for _ in frames[s]], dtype=torch.int64),
        "absolute_timestamps": times,
        "relative_timestamps": ((times - t0).double() / 1e6).float(),
        "camera_pixel_bounds": dict(EDGE_PIXEL_BOUNDS),
        **_trajectories(row, "a2e"),
    }
    return sample, info


def super_sample(row: dict, scene: dict, nusc_root: Path, variant: str):
    """One sample in the layout the Super recipe's processor reads: six slots of four frames."""
    import torch

    t0 = int(row["t0_cam_us"])
    frames, stamps, info = slot_frames(scene, t0, nusc_root, "a2s", variant)
    images = np.stack([np.stack(frames[s]) for s in SLOTS])  # [6, 4, H, W, 3]
    times = np.asarray([stamps[s] for s in SLOTS], dtype=np.int64)  # [6, 4]
    sample = {
        "clip_id": row["uuid"],
        "requested_t0_us": t0,
        "t0_us": t0,
        "image_frames": torch.from_numpy(images).permute(0, 1, 4, 2, 3).contiguous(),
        "camera_indices": torch.tensor(SLOTS, dtype=torch.int64),
        "absolute_timestamps": torch.from_numpy(times),
        "relative_timestamps": torch.from_numpy(((times - times.min()) * 1e-6).astype(np.float32)),
        **_trajectories(row, "a2s"),
    }
    return sample, info
