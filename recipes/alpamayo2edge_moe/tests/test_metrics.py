# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from alpamayo2edge_moe.metrics import minade_5s


def test_constant_offset_and_best_candidate():
    target = torch.zeros(2, 64, 3)
    pred = torch.ones(2, 1, 6, 64, 3) * 10
    pred[:, 0, 4, :, :2] = torch.tensor([3.0, 4.0])
    assert torch.equal(minade_5s(pred, target), torch.full((2, 1), 5.0))
    pred[:, :, :, 50:] = float("nan")
    pred[:, :, :, :, 2] = float("nan")
    assert torch.equal(minade_5s(pred, target), torch.full((2, 1), 5.0))


def test_missing_candidate_or_nonfinite_scored_prefix_is_rejected():
    target = torch.zeros(1, 64, 3)
    pred = torch.zeros(1, 1, 6, 64, 3)
    with pytest.raises(ValueError):
        minade_5s(pred[:, :, :5], target)
    pred[0, 0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        minade_5s(pred, target)
