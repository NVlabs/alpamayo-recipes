# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the repeated-measurement windows and Linux page-state controls."""

import json

import pytest
from alpamayo2_sft.benchmark.stage2.reuse_report import epoch_io, steady


def test_excludes_each_epoch_start_and_tail():
    rows = [
        dict(
            window=window,
            seconds=t,
            gpu_pct=gpu,
            samples=256,
            fetch_max_s=0,
            peak_gib=1,
            kv_bytes=6_000_000_000,
            read_bytes=0,
        )
        for window, t, gpu in [
            ("start", 12, 1),
            ("steady", 2, 60),
            ("steady", 4, 90),
            ("tail", 1, 20),
        ]
    ]
    result = steady("warm", rows * 5)
    assert result["n"] == 10
    assert result["mean_s"] == result["median_s"] == 3
    assert result["gpu_pct"] == 80
    assert result["kv_GBps"] == 2
    assert result["physical_GBps"] == 0


def test_page_control_covers_all_epochs_except_natural_reuse(tmp_path):
    rows = [dict(step=i, seconds=1, kv_bytes=10, read_bytes=0) for i in range(5, 9)]
    warm = tmp_path / "warm-1"
    warm.mkdir()
    state = warm / "pages-before-step-5.json"
    state.write_text(json.dumps(dict(mode="warm", samples=897, pages=10, resident=9)))
    with pytest.raises(ValueError, match="page state"):
        epoch_io(warm, 2, rows)
    state.write_text(json.dumps(dict(mode="warm", samples=897, pages=10, resident=10)))
    assert epoch_io(warm, 2, rows)["resident_pages"] == 10
    assert epoch_io(tmp_path / "natural-1", 2, rows)["resident_pages"] == ""
