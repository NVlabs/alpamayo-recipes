# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the bounded ZIP feature cache used by the Alpamayo 1.x SFT recipes."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


class _Reader:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


@pytest.fixture(params=["alpamayo1_sft", "alpamayo1_5_sft"])
def cache_env(request, monkeypatch):
    """Load one recipe's module against a stub dataset interface that counts disk reads."""

    class Interface:
        def __init__(self) -> None:
            self.reads: list[tuple[str, str]] = []

        def get_clip_feature(self, clip_id, feature, maybe_stream=False):
            self.reads.append((clip_id, feature))
            return _Reader() if feature.startswith("camera") else {"clip": clip_id}

    pai_utils = types.ModuleType("alpamayo.data.pai_utils")
    pai_utils.PhysicalAIAVDatasetLocalInterface = Interface
    pai_utils.video = types.SimpleNamespace(VideoReader=_Reader)
    data = types.ModuleType("alpamayo.data")
    data.pai_utils = pai_utils
    alpamayo = types.ModuleType("alpamayo")
    alpamayo.data = data
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setitem(sys.modules, "alpamayo", alpamayo)
    monkeypatch.setitem(sys.modules, "alpamayo.data", data)
    monkeypatch.setitem(sys.modules, "alpamayo.data.pai_utils", pai_utils)

    path = ROOT / "recipes" / request.param / "performance" / "apply_optimizations.py"
    spec = importlib.util.spec_from_file_location(f"_{request.param}_apply_optimizations", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, Interface


def test_cache_is_bounded_and_closes_evicted_readers(cache_env):
    module, interface = cache_env
    module.enable_zip_cache(max_entries=4)
    dataset = interface()

    readers = [dataset.get_clip_feature(f"clip{i}", "camera_front") for i in range(50)]

    assert len(dataset._feature_cache) == 4
    assert all(reader.closed for reader in readers[:-4])
    assert not any(reader.closed for reader in readers[-4:])


def test_hit_avoids_read_and_refreshes_recency(cache_env):
    module, interface = cache_env
    module.enable_zip_cache(max_entries=2)
    dataset = interface()

    first = dataset.get_clip_feature("a", "camera_front")
    second = dataset.get_clip_feature("b", "camera_front")
    assert dataset.get_clip_feature("a", "camera_front") is first
    dataset.get_clip_feature("c", "camera_front")

    assert len(dataset.reads) == 3
    assert not first.closed
    assert second.closed


def test_non_video_features_are_evicted_without_close(cache_env):
    module, interface = cache_env
    module.enable_zip_cache(max_entries=1)
    dataset = interface()

    assert dataset.get_clip_feature("a", "egomotion") == {"clip": "a"}
    assert dataset.get_clip_feature("b", "egomotion") == {"clip": "b"}
    assert list(dataset._feature_cache) == [("b", "egomotion")]


def test_rejects_non_positive_limit(cache_env):
    module, _ = cache_env
    with pytest.raises(ValueError, match="zip_cache_max_entries"):
        module.enable_zip_cache(max_entries=0)
