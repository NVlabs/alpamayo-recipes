# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np


def trajectory_metrics(predictions, target):
    predictions, target = np.asarray(predictions, dtype=float), np.asarray(target, dtype=float)
    if (
        predictions.ndim != 3
        or predictions.shape[:2] != (6, 64)
        or predictions.shape[-1] not in (2, 3)
    ):
        raise ValueError("Exactly six generated trajectories with 64 waypoints required")
    if (
        target.shape != (64, 3)
        or not np.isfinite(predictions).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Finite 64 x 3 ground-truth trajectory required")
    error = np.linalg.norm(predictions[:, :50, :2] - target[None, :50, :2], axis=-1)
    best = int(np.argmin(error.mean(1)))
    return dict(
        minade_5s_best6_xy_m=float(error.mean(1)[best]),
        fde_at_best_ade_5s_xy_m=float(error[best, -1]),
        minfde_5s_best6_xy_m=float(error[:, -1].min()),
        meanade_5s_all6_xy_m=float(error.mean()),
    )
