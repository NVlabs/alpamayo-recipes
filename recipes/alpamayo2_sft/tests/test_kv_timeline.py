# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the Stage 2 Nsight analyzer with a tiny CUDA / NVTX trace."""

import sqlite3

import pytest
from alpamayo2_sft.benchmark.kv_timeline import measure


def test_prefix_timing():
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
            CREATE TABLE StringIds(id, value);
            INSERT INTO StringIds VALUES (1,'compute'),(2,'ncclKernel');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, shortName);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0,15,1),(40,70,1),(60,75,1),(70,80,2),(95,120,1);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start, end, copyKind);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (30,45,1),(90,92,8);
            CREATE TABLE NVTX_EVENTS(start, end, text, textId);
            INSERT INTO NVTX_EVENTS VALUES
                (10,100,'kv/update',NULL),(10,11,'fetch',NULL),
                (11,29,'kv/read_and_check',NULL),(23,28,'kv/crc32',NULL),
                (12,31,'kv/take',NULL),(41,55,'expert',NULL);
        """)
        times = measure(db)
        # The update spans [10,100]. The two boundary kernels extend beyond it.
        assert times["update_ms"] == 90 / 1e6
        assert times["compute_ms"] == 45 / 1e6
        assert times["mean_read_incl_alloc_ms"] == 13 / 1e6
        assert times["idle_ms"] == 28 / 1e6
        assert times["idle_during_take_ms"] == 15 / 1e6
        assert times["h2d_with_compute_ms"] == times["nccl_with_compute_ms"] == 5 / 1e6
        assert times["idle_lt_100us_ms"] == times["idle_ms"]
        assert times["nccl_without_compute_ms"] == 5 / 1e6
        db.execute("DELETE FROM NVTX_EVENTS WHERE text = 'kv/crc32'")
        with pytest.raises(ValueError, match="Incomplete"):
            measure(db)
