# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare a real online and cached Stage 2 training example on CPU."""

import argparse
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from alpamayo2_sft.evaluate_hf import compute_min_ade
from alpamayo2_sft.expert_kv import (
    CacheCollator,
    CachedExpertDataset,
    check_config,
    fingerprint,
    write_sample,
)
from alpamayo2_sft.precompute_expert_kv import encode
from alpamayo2_sft.trainer import Alpamayo2SuperTrainer, TrainingArguments
from hydra import compose, initialize_config_module
from hydra.utils import instantiate
from transformers import set_seed


def step(trainer, item, seed):
    model = trainer.model
    model.train()
    model.zero_grad(set_to_none=True)
    batches, count = trainer.get_batch_samples(iter([item]), 1, torch.device("cpu"))
    set_seed(seed)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, outputs = trainer.compute_loss(
            model,
            trainer._prepare_inputs(batches[0]),
            return_outputs=True,
            num_items_in_batch=count,
        )
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in model.vlm.parameters())
    return loss.item(), outputs.logits.detach().clone()


def update(expert):
    params = list(expert.parameters())
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
    assert torch.isfinite(norm)
    # A nonzero learning rate makes this a meaningful one-update parity check.
    optimizer = torch.optim.AdamW(
        params, lr=4e-4, betas=(0.9, 0.95), weight_decay=0.1, foreach=False
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


@torch.inference_mode()
def generate(model, batch, cfg):
    model.eval()
    set_seed(cfg.seed)
    data = {"tokenized_data": batch["tokenized_data"], **batch["traj_data"]}
    predictions = []
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for i in range(3):
            xyz, _, _ = model.sample_trajectories_from_data(
                data=data,
                num_traj_samples=2,
                num_traj_sets=1,
                top_p=cfg.evaluate.top_p,
                temperature=cfg.evaluate.temperature,
                max_generation_length=cfg.evaluate.max_generation_length,
            )
            predictions.append(xyz)
            print(f"Generated candidate pair {i + 1}", flush=True)
    pred = torch.cat(predictions, dim=2)
    return pred, compute_min_ade(pred, data["ego_future_xyz"][:, -1]).item()


def check(args, root):
    with initialize_config_module(version_base=None, config_module="alpamayo2_sft.configs"):
        cfg = compose(
            config_name="sft_stage2_h20_kv",
            overrides=[
                f"model.pretrained_model_name_or_path={args.release}",
                f"model.stage1_vlm_checkpoint_path={args.stage1}",
                f"data.train_dataset.local_dir={args.data}",
                "data.train_dataset.chunk_ids=0-9",
                f"data.val_dataset.local_dir={args.data}",
                f"expert_cache_dir={root}",
            ],
        )
    set_seed(cfg.seed)
    print("Loading release and Stage 1 VLM", flush=True)
    model = instantiate(cfg.model, _convert_="partial").eval()
    check_config(cfg, model)

    def create(config):
        return instantiate(config, model_config=model.config, _convert_="partial")

    train = create(cfg.data.train_dataset)
    train.clip_ids = train.clip_ids[:1]
    collate = create(cfg.data.collator)
    online = collate([train[0]])
    print("Computing frozen prefix", flush=True)
    packed, meta = encode(model, online)
    nbytes = write_sample(root, 0, packed, meta)
    (root / "manifest.json").write_text(
        json.dumps({"samples": 1, "fingerprint": fingerprint(cfg, train)})
    )
    cached = CachedExpertDataset(cfg, train)
    cached_collator = CacheCollator(collate)
    batch = cached_collator([cached[0]])
    report = {"bytes": nbytes, "shape": list(packed.shape)}
    del packed
    runner = Alpamayo2SuperTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(root / "trainer"),
            use_cpu=True,
            report_to="none",
            remove_unused_columns=False,
            dataloader_pin_memory=False,
        ),
    )
    print("Running online backward", flush=True)
    a, logits_a = step(runner, online, cfg.seed)
    print("Online loss", a, flush=True)
    online_expert = copy.deepcopy(model.expert)
    for p, saved in zip(model.expert.parameters(), online_expert.parameters(), strict=True):
        saved.grad = None if p.grad is None else p.grad.detach().clone()
    try:
        b, logits_b = step(runner, batch, cfg.seed)
    finally:
        runner.close_prefix_loader()
    print("Cached loss", b, flush=True)
    assert a == b and torch.equal(logits_a, logits_b)
    grads = 0
    for lhs, rhs in zip(online_expert.parameters(), model.expert.parameters(), strict=True):
        assert (lhs.grad is None) == (rhs.grad is None)
        if lhs.grad is not None:
            assert torch.equal(lhs.grad, rhs.grad)
            grads += 1
    assert grads > 0
    update(online_expert)
    update(model.expert)
    assert all(
        torch.equal(x, y)
        for x, y in zip(online_expert.parameters(), model.expert.parameters(), strict=True)
    )
    report.update(
        online_loss=a,
        cached_loss=b,
        identical_gradients=grads,
        identical_predictions=True,
        identical_weights=True,
    )
    print(json.dumps(report), flush=True)
    if args.minade:
        val = create(cfg.data.val_dataset)
        sample = cached_collator([val[0]])
        assert "cache_ref" not in sample
        cached_expert = model.expert
        model.expert = online_expert
        a_xyz, a_ade = generate(model, sample, cfg)
        print("Online minADE@6", a_ade, flush=True)
        model.expert = cached_expert
        b_xyz, b_ade = generate(model, sample, cfg)
        assert torch.equal(a_xyz, b_xyz) and a_ade == b_ade
        report.update(online_minade6=a_ade, cached_minade6=b_ade, identical_trajectories=True)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "stage1", "data"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--minade", action="store_true")
    with TemporaryDirectory() as tmp:
        check(parser.parse_args(), Path(tmp))
