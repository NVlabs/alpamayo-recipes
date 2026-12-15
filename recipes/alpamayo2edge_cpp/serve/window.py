# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic requests for warming up and testing the server.

A request contains the newest frame of every camera and earlier frames at fixed offsets: 1.0 s and 0.1 s for cameras
with three frames, and 2.0 s, 1.0 s, 0.5 s, and 0.1 s for cameras with five frames.
"""
import numpy as np

AGES = {3: (10, 1, 0), 5: (20, 10, 5, 1, 0)}      # Frame ages in 0.1 s ticks, by the number of frames of a camera.


def synthetic(tick: int, size=(320, 576), navigation: str = "Continue straight.", held: set | None = None) -> dict:
    """Build the request at one step of a synthetic 10 Hz drive.

    Frames contain random noise that is seeded by camera and tick, so consecutive requests share frames in the same
    way as a real drive. The ego history is a straight line.

    Args:
        tick: Step of the drive in units of 0.1 s. Must be 20 or greater.
        size: Frame height and width in pixels.
        navigation: Navigation instruction.
        held: Set of (camera, tick) pairs that were already sent. Frames in the set are sent as None, and new
            frames are added to the set.

    Returns:
        A request dict in the layout that the server expects.
    """
    from alpamayo2_edge.sample import CAMERA_FRAME_COUNTS
    images, cameras, times = [], [], []
    for camera, count in sorted(CAMERA_FRAME_COUNTS.items()):
        for age in AGES[count]:
            at = (camera, tick - age)
            images.append(None if held is not None and at in held else np.random.default_rng(at).integers(0, 256, (*size, 3), dtype=np.uint8))
            cameras.append(camera)
            times.append(100_000 * (tick - age))
            if held is not None:
                held.add(at)
    xyz = np.zeros((20, 3), dtype=np.float32)
    xyz[:, 0] = -0.8 * np.arange(19, -1, -1)                       # 8 m/s straight ahead, ending at the origin.
    return {"images": images, "camera_ids": cameras, "timestamps_us": times, "navigation": navigation,
            "ego_history_xyz": xyz, "ego_history_rot": np.tile(np.eye(3, dtype=np.float32), (20, 1, 1))}
