# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks for pooling held-out clips and measuring KV reads in the Stage 2 report."""

import json

import pytest
from alpamayo2_sft.benchmark.stage2.report import generation, summarize, update


def test_generation_weights_clips_and_rejects_incomplete_shards(tmp_path):
    root = tmp_path / "trajectory"
    root.mkdir()
    for rank in range(8):
        result = {
            "total": 100,
            "clips": len(range(rank, 100, 8)),
            "shard": rank,
            "seed": 42 + rank,
            "dataset_sha256": "same-split",
            "min_ade_m": 1.0 if rank < 4 else 0.0,
        }
        path = root / f"shard-{rank}.json"
        path.write_text(json.dumps(result))

    step = {"seconds": 1, "samples": 8, "gpu_pct": 75, "peak_gib": 1, "eval_loss": 0.5}
    metrics = summarize([step], 0.4, generation(tmp_path))
    assert metrics["min_ade_m"] == 0.52
    assert metrics["full_s"] == ""
    path.write_text(json.dumps({**result, "seed": 50}))
    with pytest.raises(ValueError, match="assignment"):
        generation(tmp_path)
    path.unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        generation(tmp_path)


def test_kv_bytes_and_physical_reads_are_separate(tmp_path):
    rows = []
    for i in range(8):
        (tmp_path / f"{i}.bf16").write_bytes(b"abcd")
        (tmp_path / f"{i}.safetensors").write_bytes(b"ef")
        rows.append(
            {
                "step": 1,
                "batch": 1,
                "start": 0,
                "end": 2,
                "seconds": 2,
                "fetch_s": 0.1,
                "peak_gib": 1,
                "poses": [str(i)],
                "kv_indices": [i],
                "read_bytes": 0,
                "read_chars": 4,
                "loss": 1,
                "grad_norm": 1,
            }
        )
    samples = [(1, rank, 80) for rank in range(8)]
    result = update(rows, samples, tmp_path)
    assert result["kv_bytes"] == 48
    assert result["kv_GBps"] == pytest.approx(24e-9)
    assert result["physical_GBps"] == 0
    assert result["gpu_pct"] == 80
    rows[0]["kv_indices"] = []
    with pytest.raises(ValueError, match="KV indices"):
        update(rows, samples, tmp_path)
