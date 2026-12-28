# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime training optimizations toggled via Hydra ``performance`` config."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch

DEFAULT_ZIP_CACHE_MAX_ENTRIES = 16


def apply_runtime_optimizations(cfg: dict[str, Any]) -> dict[str, Any]:
    """Apply global PyTorch / CUDA knobs before model construction."""
    applied: dict[str, Any] = {}
    opt = cfg.get("optimizations") or {}

    tf32 = opt.get("tf32", False)
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    applied["tf32"] = tf32

    cudnn_benchmark = opt.get("cudnn_benchmark", False)
    torch.backends.cudnn.benchmark = cudnn_benchmark
    applied["cudnn_benchmark"] = cudnn_benchmark

    if opt.get("matmul_precision", None):
        precision = opt["matmul_precision"]
        torch.set_float32_matmul_precision(precision)
        applied["matmul_precision"] = precision

    return applied


def apply_model_optimizations(model: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    """Apply model-level optimizations after instantiation."""
    applied: dict[str, Any] = {}
    opt = cfg.get("optimizations") or {}

    if opt.get("channels_last", False):
        if hasattr(model, "vlm") and hasattr(model.vlm, "model"):
            visual = getattr(model.vlm.model, "visual", None)
            if visual is not None:
                converted = 0
                for module in visual.modules():
                    if isinstance(module, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
                        module.to(memory_format=torch.channels_last)
                        converted += 1
                applied["channels_last_visual_conv2d"] = converted

    return applied


def enable_zip_cache(max_entries: int = DEFAULT_ZIP_CACHE_MAX_ENTRIES) -> None:
    """Monkey-patch PAI chunk reader with a bounded per-dataset-instance LRU feature cache.

    Each entry is one ``(clip_id, feature)`` pair. Camera entries keep the whole encoded clip in
    memory, and every dataloader worker has its own cache, so the per-rank upper bound is
    ``dataloader_num_workers * max_entries`` entries.

    Evicted video readers are closed explicitly: PyAV containers and streams reference each other,
    so dropping the last reference does not release the clip until the cyclic GC runs. Callers must
    therefore finish with a reader before requesting ``max_entries`` further features.
    """
    from alpamayo.data import pai_utils

    if max_entries < 1:
        raise ValueError(f"zip_cache_max_entries must be >= 1, got {max_entries}")

    if getattr(pai_utils.PhysicalAIAVDatasetLocalInterface, "_zip_cache_enabled", False):
        return

    original = pai_utils.PhysicalAIAVDatasetLocalInterface.get_clip_feature

    def get_clip_feature_cached(self, clip_id: str, feature: str, maybe_stream: bool = False):
        cache = getattr(self, "_feature_cache", None)
        if cache is None:
            self._feature_cache = OrderedDict()
            cache = self._feature_cache
        key = (clip_id, feature)
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        value = original(self, clip_id, feature, maybe_stream=maybe_stream)
        cache[key] = value
        while len(cache) > max_entries:
            _, evicted = cache.popitem(last=False)
            if isinstance(evicted, pai_utils.video.VideoReader):
                evicted.close()
        return value

    pai_utils.PhysicalAIAVDatasetLocalInterface.get_clip_feature = get_clip_feature_cached  # type: ignore[method-assign]
    pai_utils.PhysicalAIAVDatasetLocalInterface._zip_cache_enabled = True
