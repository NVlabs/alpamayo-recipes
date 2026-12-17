# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disk representation of the frozen Super VLM prefix for one training clip."""

import hashlib
import json
import math
import os
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file


def _check_precision(cfg):
    """The v2 writer casts the entire module, including nonpersistent RoPE buffers."""
    path = cfg.trainer.deepspeed
    if not path or cfg.trainer.bf16 is not True or cfg.model.dtype != "bfloat16":
        raise ValueError("Offline KV requires a BF16 model and native DeepSpeed BF16")
    # Resolve relative paths exactly as train_hf.training_arguments does. A BF16
    # autocast context alone leaves the online VLM's RoPE frequencies in FP32.
    ds = json.loads((Path(__file__).parent / path).read_text())
    bf16 = ds.get("bf16", {}).get("enabled")
    if (
        ds.get("zero_optimization", {}).get("stage") != 2
        or (bf16 is not True and bf16 != "auto")
        or any(ds.get(key, {}).get("enabled") is True for key in ("fp16", "amp", "torch_autocast"))
    ):
        raise ValueError("Offline KV requires native DeepSpeed BF16 with ZeRO-2")


def check_config(cfg, model):
    if model.training_stage != "expert" or model.config.cotrain_expert_vlm:
        raise ValueError("Offline KV requires frozen-VLM expert training")
    if any(p.requires_grad for p in model.vlm.parameters()):
        raise ValueError("Cannot cache a trainable VLM")
    _check_precision(cfg)
    if cfg.trainer.per_device_train_batch_size != 1:
        raise ValueError("Cache requires one training clip per device")
    if not cfg.data.train_dataset.use_default_keyframe:
        raise ValueError("Cache requires deterministic default keyframes")
    if cfg.data.train_dataset.preprocess.generation_mode:
        raise ValueError("Use the supervised trajectory template")
    if not cfg.data.collator.expert_skip_vlm_lm_head:
        raise ValueError("Use the frozen VLM LM-head bypass")


def fingerprint(cfg, dataset):
    """Identify this local model snapshot, preprocessing and ordered split."""
    # Reserve the existing v2 identifier for its single supported precision mode.
    _check_precision(cfg)
    files = []
    for folder in (cfg.model.pretrained_model_name_or_path, cfg.model.stage1_vlm_checkpoint_path):
        if folder is None:
            continue
        directory = Path(folder).resolve()
        shards = sorted(directory.glob("model*.safetensors"))
        if not shards:
            raise ValueError(f"Cache requires local safetensors in {directory}")
        files.extend(shards)
        files.extend(sorted(directory.glob("*.json")))
        files.extend(sorted(directory.glob("*.jinja")))
    files.append(Path(cfg.data.train_dataset.local_dir) / "clip_index.parquet")
    payload = [
        "super-bf16-kv-v2",
        OmegaConf.to_container(cfg.model, resolve=True),
        OmegaConf.to_container(cfg.data.train_dataset, resolve=True),
        OmegaConf.to_container(cfg.data.collator, resolve=True),
        [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files],
        list(map(str, dataset.clip_ids)),
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def write_sample(root, index, packed, tensors):
    """Publish the small sidecar only after persisting the contiguous BF16 file."""
    if packed.dtype != torch.bfloat16 or packed.ndim != 6 or packed.shape[1:3] != (2, 1):
        raise ValueError("Expected BF16 [layers, 2, 1, heads, prefix, dim]")
    raw = memoryview(packed.contiguous().view(torch.uint8).numpy()).cast("B")
    path = root / f"{index}.bf16"
    with path.open("wb") as f:
        if f.write(raw) != len(raw):
            raise OSError("Short KV write")
        f.flush()
        os.fdatasync(f.fileno())
    meta = root / f"{index}.safetensors"
    tmp = meta.with_suffix(".tmp")
    save_file(
        {**tensors, "kv_shape": torch.tensor(packed.shape), "crc32": torch.tensor(zlib.crc32(raw))},
        str(tmp),
    )
    tmp.replace(meta)
    return len(raw) + meta.stat().st_size


def sample_complete(root, index):
    """A missing sidecar or truncated payload needs regeneration after interruption."""
    meta = root / f"{index}.safetensors"
    path = root / f"{index}.bf16"
    if not meta.is_file() or not path.is_file():
        return False
    shape = load_file(str(meta), device="cpu")["kv_shape"].tolist()
    return path.stat().st_size == 2 * math.prod(shape)


class CachedExpertDataset(torch.utils.data.Dataset):
    """Keep only paths and small tensors in the Trainer's accumulation group."""

    def __init__(self, cfg, dataset):
        self.root = Path(cfg.expert_cache_dir)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError("Incomplete KV cache. Finish precomputation before training.")
        manifest = json.loads(manifest_path.read_text())
        self.count = len(dataset)
        self.kv_fingerprint = fingerprint(cfg, dataset)
        if manifest["samples"] != self.count or manifest["fingerprint"] != self.kv_fingerprint:
            raise ValueError("Cache fingerprint mismatch. Rebuild for this model and data split.")

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        meta = load_file(str(self.root / f"{index}.safetensors"), device="cpu")
        shape = tuple(meta.pop("kv_shape").tolist())
        check = int(meta.pop("crc32"))
        tokens = {key: meta.pop(key) for key in ("attention_mask", "rope_deltas")}
        return {
            "labels_mask": meta.pop("labels_mask"),
            "tokenized_data": tokens,
            "traj_data": meta,
            "cache_ref": (str(self.root / f"{index}.bf16"), shape, check),
            "expert_skip_vlm_lm_head": True,
        }


class CacheCollator:
    """Training records are already batched. Validation uses online preprocessing."""

    def __init__(self, original):
        self.original = original

    def __call__(self, samples):
        if "cache_ref" not in samples[0]:
            return self.original(samples)
        if len(samples) != 1:
            raise ValueError("Cached training requires one example per device")
        return samples[0]


def read_prefix(ref, *, pin=False):
    path, shape, checksum = ref
    if len(shape) != 6 or tuple(shape[1:3]) != (2, 1) or min(shape) < 1:
        raise ValueError("Invalid KV shape")
    nbytes = 2 * math.prod(shape)
    with open(path, "rb", buffering=0) as f:
        if os.fstat(f.fileno()).st_size != nbytes:
            raise ValueError(f"Invalid file size for {path}")
        data = torch.empty(shape, dtype=torch.bfloat16, pin_memory=pin)
        raw = memoryview(data.view(torch.uint8).numpy()).cast("B")
        offset = 0
        while offset < nbytes:
            amount = f.readinto(raw[offset:])
            if not amount:
                raise EOFError(path)
            offset += amount
    if zlib.crc32(raw) != checksum:
        raise ValueError(f"KV checksum mismatch for {path}")
    return data


class PrefixLoader:
    """Overlap bounded, ordered disk reads and H2D copies with the expert."""

    def __init__(self, device, depth=3):
        self.device = device
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self.pool = ThreadPoolExecutor(max_workers=depth)
        self.depth = depth

    def _load(self, ref):
        if self.stream is None:
            return read_prefix(ref), None
        with torch.cuda.device(self.device):
            host = read_prefix(ref, pin=True)
            with torch.cuda.stream(self.stream):
                data = host.to(self.device, non_blocking=True)
                event = self.stream.record_event()
        return data, event

    def start(self, batches):
        self.refs = iter(batch["cache_ref"] for batch in batches)
        self.queue = deque()
        for _ in range(min(self.depth, len(batches))):
            self._submit()

    def _submit(self):
        ref = next(self.refs, None)
        if ref is not None:
            self.queue.append((ref, self.pool.submit(self._load, ref)))

    def take(self, ref):
        expected, future = self.queue.popleft()
        if ref != expected:
            raise RuntimeError("KV prefetch order does not match the training batch")
        self._submit()
        data, event = future.result()
        if event is None:
            return data
        current = torch.cuda.current_stream(self.device)
        current.wait_event(event)
        data.record_stream(current)
        return data

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
