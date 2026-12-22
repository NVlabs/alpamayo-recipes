# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pose frames, frame picking and crop boxes for nuScenes windows. NumPy only, so it runs without a GPU.

A window stores 20 history poses and 64 future poses at 10 Hz as (x, y, z, qx, qy, qz, qw), yaw-only, in the
frame of its first history pose (1.9 s before the anchor time t0). Both models read history and write
predictions in the ego frame at t0 (x forward, y left, z up), which is the last history pose.
"""

from __future__ import annotations

import numpy as np

N_PAST = 20
N_FUTURE = 64


def quat_xyzw_yaw(q: np.ndarray) -> np.ndarray:
    """Yaw of yaw-only (qx, qy, qz, qw) quaternions."""
    q = np.asarray(q, dtype=np.float64)
    return 2.0 * np.arctan2(q[..., 2], q[..., 3])


def _yaw_matrices(yaw: np.ndarray) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.zeros((len(yaw), 3, 3))
    rot[:, 0, 0], rot[:, 0, 1] = c, -s
    rot[:, 1, 0], rot[:, 1, 1] = s, c
    rot[:, 2, 2] = 1.0
    return rot


def to_t0_frame(poses: np.ndarray, present: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, 7) window-frame poses -> (n, 3) positions and (n, 3, 3) rotations in the ego frame at t0,
    where t0 is the last of the (20, 7) `present` poses."""
    poses, present = np.asarray(poses, dtype=np.float64), np.asarray(present, dtype=np.float64)
    if present.shape != (N_PAST, 7) or poses.ndim != 2 or poses.shape[1] != 7:
        raise ValueError(
            f"expected ({N_PAST}, 7) history and (n, 7) poses, got {present.shape} and {poses.shape}"
        )
    yaw0 = quat_xyzw_yaw(present[-1, 3:7])
    d = poses[:, :3] - present[-1, :3]
    c, s = np.cos(yaw0), np.sin(yaw0)
    xyz = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]])
    return xyz, _yaw_matrices(quat_xyzw_yaw(poses[:, 3:7]) - yaw0)


def pick_frames(ts: np.ndarray, targets: np.ndarray, max_err_us: int = 150_000):
    """Pick the capture nearest each increasing target time. Also return the largest offset.

    Work backwards and keep every pick earlier than the one after it, so a camera that skipped
    a frame contributes the next earlier capture instead of the same image twice. A tie goes to
    the earlier capture. The nearest capture can follow its target, the anchor included.
    """
    ts = np.asarray(ts, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)
    picks = []
    upper = len(ts)
    for target in targets[::-1]:
        if upper == 0:
            raise ValueError("insufficient camera history")
        pick = int(np.searchsorted(ts[:upper], target))
        if pick == upper or (pick > 0 and target - ts[pick - 1] <= ts[pick] - target):
            pick -= 1
        picks.append(pick)
        upper = pick
    picks.reverse()
    err = int(np.abs(ts[picks] - targets).max())
    if err > max_err_us:
        raise ValueError("camera gap")
    return picks, err


def tele_crop_box(fx: float, cx: float, cy: float, width: int, height: int, hfov_deg: float):
    """Pixel box (left, top, right, bottom) of a pinhole view with horizontal field `hfov_deg` centred on
    the principal point, with the image's own aspect."""
    crop_w = 2.0 * fx * np.tan(np.radians(hfov_deg) / 2.0)
    crop_h = crop_w * height / width
    left, top = round(cx - crop_w / 2.0), round(cy - crop_h / 2.0)
    right, bottom = round(cx + crop_w / 2.0), round(cy + crop_h / 2.0)
    if right <= left or bottom <= top or left < 0 or top < 0 or right > width or bottom > height:
        raise ValueError(
            f"tele crop {(left, top, right, bottom)} leaves the {width}x{height} image"
        )
    return left, top, right, bottom
