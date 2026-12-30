# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Precompute one lossless frozen VLM prefix per deterministic Stage 2 training clip."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hydra
import torch
import torch.distributed as dist
from accelerate.utils import send_to_device
from hydra.utils import instantiate
from torch.utils.data import DataLoader, Subset
from transformers import set_seed

from alpamayo2_sft.expert_kv import check_config, fingerprint, sample_complete, write_sample


def prepare_model(model, device):
    """Match DeepSpeed's native BF16 cast, including nonpersistent RoPE buffers."""
    return model.bfloat16().to(device).eval()


@torch.no_grad()
def encode(model, batch):
    """Use the same fused tokens, VLM entrypoint and crop as online expert SFT."""
    traj = batch["traj_data"]
    device_type = batch["tokenized_data"]["input_ids"].device.type
    # ZeRO-2 uses native BF16 on CUDA. The standalone CPU check uses BF16 autocast.
    with torch.autocast(device_type, dtype=torch.bfloat16, enabled=device_type == "cpu"):
        out, mask = model.frozen_vlm_prefix(batch["tokenized_data"], traj)
    layers = out.past_key_values.layers
    packed = torch.stack([t for layer in layers for t in (layer.keys, layer.values)])
    packed = packed.unflatten(0, (len(layers), 2)).cpu()
    values = {
        "rope_deltas": out.rope_deltas,
        "attention_mask": mask,
        "labels_mask": batch["labels_mask"],
        **traj,
    }
    return packed, {key: val.contiguous().cpu() for key, val in values.items()}


@hydra.main(version_base=None, config_path="configs", config_name="sft_stage2_h20_kv")
def main(cfg):
    start = time.monotonic()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    set_seed(cfg.seed)
    model = prepare_model(instantiate(cfg.model, _convert_="partial"), device)
    check_config(cfg, model)
    train = instantiate(cfg.data.train_dataset, model_config=model.config, _convert_="partial")
    collate = instantiate(cfg.data.collator, model_config=model.config, _convert_="partial")
    root = Path(cfg.expert_cache_dir)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = fingerprint(cfg, train)
    dist.init_process_group("gloo")
    tag = root / "fingerprint"
    if rank == 0 and not tag.exists():
        if any(root.iterdir()):
            raise ValueError("Use a new cache directory")
        tag.write_text(key)
    dist.barrier()
    if tag.read_text() != key:
        raise ValueError("Cache fingerprint mismatch. Use a new directory.")
    indices = [i for i in range(rank, len(train), world) if not sample_complete(root, i)]
    loader = DataLoader(
        Subset(train, indices),
        batch_size=1,
        collate_fn=collate,
        num_workers=cfg.trainer.dataloader_num_workers,
        pin_memory=True,
    )
    dist.barrier()
    ready = time.monotonic()
    written = 0
    pending = None
    with ThreadPoolExecutor(max_workers=1) as writer:
        for n, (idx, batch) in enumerate(zip(indices, loader, strict=True)):
            packed, meta = encode(model, send_to_device(batch, device))
            if pending is not None:
                written += pending.result()
            pending = writer.submit(write_sample, root, idx, packed, meta)
            if rank == 0 and n % 8 == 0:
                print(
                    json.dumps(
                        {
                            "done": n + 1,
                            "goal": len(indices),
                            "shape": list(packed.shape),
                            "seconds": time.monotonic() - ready,
                            "written": written,
                        }
                    ),
                    flush=True,
                )
        if pending is not None:
            written += pending.result()
    dist.barrier()
    finish = time.monotonic()
    if rank == 0:
        result = {
            "samples": len(train),
            "fingerprint": key,
            "setup_s": ready - start,
            "compute_and_write_s": finish - ready,
            "total_s": finish - start,
        }
        tmp = root / "manifest.tmp"
        tmp.write_text(json.dumps(result))
        tmp.replace(root / "manifest.json")
        print(json.dumps(result), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
