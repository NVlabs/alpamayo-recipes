# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resample the six nuScenes pinholes into three calibrated 120-degree views at infinity."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .geometry import pick_frames
from .inputs import FRAME_SIZE

# Order is the tie-breaker when two cameras see a ray equally well.
SOURCES = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
)
FILL = 128


@lru_cache(maxsize=1)
def target_cameras() -> dict:
    """Slot -> the f-theta calibration of one wide camera on a PhysicalAI-AV recording rig."""
    return json.loads(Path(__file__).with_name("virtual120_cameras.json").read_text())["slots"]


def target_rays(slot: int, size: tuple[int, int]) -> np.ndarray:
    """[height, width, 3] unit rays in ego axes (x forward, y left, z up) at the pixel centres."""
    from scipy.spatial.transform import Rotation

    camera = target_cameras()[str(slot)]
    width, height = size
    # Pixel centres of the output grid, in the pixel units of the calibration.
    u = (np.arange(width, dtype=np.float64) + 0.5) * camera["width"] / width - 0.5
    v = (np.arange(height, dtype=np.float64) + 0.5) * camera["height"] / height - 0.5
    dx, dy = np.meshgrid(u - camera["cx"], v - camera["cy"])
    radius = np.hypot(dx, dy)
    theta = np.polynomial.polynomial.polyval(radius, camera["bw_poly"])
    scale = np.divide(np.sin(theta), radius, out=np.zeros_like(radius), where=radius > 0)
    rays = np.stack([dx * scale, dy * scale, np.cos(theta)], axis=-1).astype(np.float32)
    rotation = Rotation.from_quat(camera["rotation_xyzw"]).as_matrix().astype(np.float32)
    return (rays.reshape(-1, 3) @ rotation.T).reshape(height, width, 3)


def build_ray_map(calib: dict, source_size, slot: int, size=FRAME_SIZE) -> dict:
    """For each target pixel: the source camera (255 = none) and the source pixel to sample."""
    from scipy.spatial.transform import Rotation

    width, height = source_size
    directions = target_rays(slot, size).reshape(-1, 3)
    count = len(directions)
    best = np.full(count, -np.inf, dtype=np.float32)
    source_id = np.full(count, 255, dtype=np.uint8)
    map_u, map_v = np.zeros(count, dtype=np.float32), np.zeros(count, dtype=np.float32)
    for source, name in enumerate(SOURCES):
        c = calib[name]
        rotation = (
            Rotation.from_quat(np.roll(c["rotation_wxyz"], -1)).as_matrix().astype(np.float32)
        )
        camera = directions @ rotation  # camera frame: x right, y down, z forward
        z = camera[:, 2]
        k = np.asarray(c["intrinsic"], dtype=np.float32)
        safe_z = np.where(z > 1e-7, z, 1.0)
        u = (k[0, 0] * camera[:, 0] + k[0, 1] * camera[:, 1]) / safe_z + k[0, 2]
        v = (k[1, 0] * camera[:, 0] + k[1, 1] * camera[:, 1]) / safe_z + k[1, 2]
        valid = (z > 1e-7) & (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
        choose = valid & (z > best)
        source_id[choose], map_u[choose], map_v[choose], best[choose] = (
            source,
            u[choose],
            v[choose],
            z[choose],
        )
    shape = (size[1], size[0])
    return {
        "source_id": source_id.reshape(shape),
        "u": map_u.reshape(shape),
        "v": map_v.reshape(shape),
    }


@lru_cache(maxsize=6)
def _cached_map(calib_key: str, source_size: tuple, slot: int):
    return build_ray_map(json.loads(calib_key), source_size, slot)


def ray_map(scene: dict, slot: int) -> dict:
    return _cached_map(json.dumps(scene["calib"], sort_keys=True), tuple(scene["size"]), slot)


def coverage(mapping: dict) -> dict:
    ids = mapping["source_id"]
    return {
        "supported_pixel_fraction": float((ids != 255).mean()),
        "source_pixel_fractions": {
            name: float((ids == i).mean()) for i, name in enumerate(SOURCES)
        },
    }


def bilinear(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Sample an HWC uint8 image at in-bounds pixel coordinates, rounding to the nearest level."""
    height, width = image.shape[:2]
    x0 = np.minimum(np.floor(u).astype(np.int32), width - 2)
    y0 = np.minimum(np.floor(v).astype(np.int32), height - 2)
    dx, dy = (u - x0)[:, None], (v - y0)[:, None]
    pixels = (
        (1 - dx) * (1 - dy) * image[y0, x0]
        + dx * (1 - dy) * image[y0, x0 + 1]
        + (1 - dx) * dy * image[y0 + 1, x0]
        + dx * dy * image[y0 + 1, x0 + 1]
    )
    return np.clip(np.rint(pixels), 0, 255).astype(np.uint8)


def render_wide(scene: dict, requests: dict, nusc_root: Path):
    """requests: slot -> reference times (us). Returns {(slot, time): HWC uint8 image} and a render record.

    For each reference time every source camera contributes its capture nearest to that time, the rule the
    native slots use, and each JPEG is decoded once.
    """
    from PIL import Image

    maps = {slot: ray_map(scene, slot) for slot in requests}
    times = sorted({int(t) for values in requests.values() for t in values})
    width, height = scene["size"]
    picks, worst = {}, 0
    for name in SOURCES:
        cam = scene["cams"][name]
        picks[name], err = pick_frames(
            np.asarray(cam["ts"], dtype=np.int64), np.asarray(times, dtype=np.int64)
        )
        worst = max(worst, err)
    outputs = {}
    for n, timestamp in enumerate(times):
        active = [
            slot for slot, values in requests.items() if timestamp in [int(t) for t in values]
        ]
        canvases = {
            slot: np.full((FRAME_SIZE[1], FRAME_SIZE[0], 3), FILL, np.uint8) for slot in active
        }
        for source, name in enumerate(SOURCES):
            selected = {slot: maps[slot]["source_id"] == source for slot in active}
            if not any(mask.any() for mask in selected.values()):
                continue
            cam = scene["cams"][name]
            with Image.open(Path(nusc_root) / cam["files"][picks[name][n]]) as image:
                if image.size != (width, height):
                    raise ValueError(
                        f"{cam['files'][picks[name][n]]}: {image.size} is not {width}x{height}"
                    )
                pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
            for slot, mask in selected.items():
                if mask.any():
                    canvases[slot][mask] = bilinear(
                        pixels, maps[slot]["u"][mask], maps[slot]["v"][mask]
                    )
        for slot, image in canvases.items():
            outputs[(slot, timestamp)] = image
    return outputs, {
        "max_source_pick_err_us": worst,
        "slots": {str(slot): coverage(mapping) for slot, mapping in maps.items()},
    }
