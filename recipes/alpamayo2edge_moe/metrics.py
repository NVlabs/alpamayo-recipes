# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Best-of-six XY trajectory error over the first five seconds.

Compute float32 XY displacement at 0.1–5.0 s, average within each candidate,
then choose the lowest error among exactly six candidates for each observation.
"""

from __future__ import annotations

import torch

MINADE_PROTOCOL = {
    "version": "minade_5s_best6_xy_v1",
    "candidates": 6,
    "time_step": 0.1,
    "horizon_steps": 50,
    "coordinates": "xy",
    "units": "m",
}


def minade_at_horizon(
    pred_xyz: torch.Tensor,
    gt_xyz: torch.Tensor,
    horizon_steps: int = 50,
) -> torch.Tensor:
    """Return minADE per batch and set, with shape ``[B, N]``.

    Predictions have shape ``[B, N, 6, T, 3]`` and ground truth ``[B, T, 3]``.
    Average XY distances over the requested prefix, then minimize over the six
    candidates. No masking or truncation of incomplete ground truth is allowed.
    Coordinates beyond the scored horizon and the Z coordinate do not affect
    the score or its finiteness checks. Scoring uses float32 on the input device.
    """
    if isinstance(horizon_steps, bool) or not isinstance(horizon_steps, int) or horizon_steps <= 0:
        raise ValueError("horizon_steps must be a positive integer.")
    if not isinstance(pred_xyz, torch.Tensor) or not isinstance(gt_xyz, torch.Tensor):
        raise ValueError("Predictions and ground truth must be torch tensors.")
    if pred_xyz.ndim != 5 or pred_xyz.shape[-1] != 3:
        raise ValueError("pred_xyz must have shape [B, N, 6, T, 3].")
    if gt_xyz.ndim != 3 or gt_xyz.shape[-1] != 3:
        raise ValueError("gt_xyz must have shape [B, T, 3].")
    batch_size, num_sets, candidates, timesteps, _ = pred_xyz.shape
    if batch_size < 1 or num_sets < 1:
        raise ValueError("Predictions must contain at least one batch element and trajectory set.")
    if candidates != MINADE_PROTOCOL["candidates"]:
        raise ValueError("The MoE minADE protocol requires exactly six candidates per set.")
    if gt_xyz.shape[:2] != (batch_size, timesteps):
        raise ValueError(
            "Predictions and ground truth must have matching batch and timestep dimensions."
        )
    if timesteps < horizon_steps:
        raise ValueError(f"minADE requires at least {horizon_steps} timesteps; got {timesteps}.")
    if pred_xyz.device != gt_xyz.device:
        raise ValueError("Predictions and ground truth must be on the same device.")
    if not pred_xyz.is_floating_point() or not gt_xyz.is_floating_point():
        raise ValueError("Predictions and ground truth must use floating-point dtypes.")

    pred_xy = pred_xyz[..., :horizon_steps, :2].float()
    gt_xy = gt_xyz[:, None, None, :horizon_steps, :2].float()
    if not torch.isfinite(pred_xy).all() or not torch.isfinite(gt_xy).all():
        raise ValueError("Scored XY coordinates must be finite in float32.")
    displacement = torch.linalg.vector_norm(pred_xy - gt_xy, dim=-1)
    candidate_ade = displacement.mean(dim=-1)
    if not torch.isfinite(candidate_ade).all():
        raise ValueError("Scored candidate ADEs must be finite; float32 displacement overflowed.")
    return candidate_ade.amin(dim=2)


def minade_5s(pred_xyz: torch.Tensor, gt_xyz: torch.Tensor) -> torch.Tensor:
    """Return per-set best-of-six XY minADE over 50 future steps at 10 Hz."""
    return minade_at_horizon(pred_xyz, gt_xyz, horizon_steps=50)
