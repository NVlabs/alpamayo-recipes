# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Storage, mask, mutation and gradient tests for cached Stage 2 training."""

import json
from types import SimpleNamespace

import pytest
import torch
from alpamayo2_sft.expert_kv import (
    CacheCollator,
    CachedExpertDataset,
    check_config,
    fingerprint,
    read_prefix,
    sample_complete,
    write_sample,
)
from alpamayo2_sft.models import TrainableAlpamayo2Super
from alpamayo2_sft.precompute_expert_kv import prepare_model
from hydra import compose, initialize_config_module
from safetensors.torch import load_file


def test_writer_matches_deepspeed_bf16_buffers():
    # Pretrained weights can already be BF16 while RoPE buffers are still FP32.
    model = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
    inv_freq = torch.tensor([1.0, 0.1234567], dtype=torch.float32)
    model.register_buffer("inv_freq", inv_freq.clone(), persistent=False)
    model.register_buffer("positions", torch.arange(2), persistent=False)
    prepared = prepare_model(model, torch.device("cpu"))
    assert not prepared.training
    assert prepared.inv_freq.dtype == torch.bfloat16
    assert torch.equal(prepared.inv_freq, inv_freq.bfloat16())
    assert prepared.positions.dtype == torch.long


def test_cache_round_trip_and_corruption(tmp_path):
    packed = torch.arange(48, dtype=torch.bfloat16).reshape(2, 2, 1, 2, 3, 2)
    metadata = {
        "attention_mask": torch.tensor([[0, 1, 1]]),
        "labels_mask": torch.tensor([[False, False, True, True]]),
        "rope_deltas": torch.tensor([[-1]]),
        "ego_future_xyz": torch.randn(1, 1, 4, 3),
    }
    nbytes = write_sample(tmp_path, 0, packed, metadata)
    assert sample_complete(tmp_path, 0) and not sample_complete(tmp_path, 1)
    path = tmp_path / "0.bf16"
    assert nbytes == path.stat().st_size + (tmp_path / "0.safetensors").stat().st_size
    assert path.stat().st_size == packed.numel() * 2
    with initialize_config_module(version_base=None, config_module="alpamayo2_sft.configs"):
        cfg = compose(
            config_name="sft_stage2_h20_kv",
            overrides=[
                f"expert_cache_dir={tmp_path}",
                f"data.train_dataset.local_dir={tmp_path}",
                f"model.pretrained_model_name_or_path={tmp_path}",
            ],
        )
    (tmp_path / "clip_index.parquet").touch()

    class Source:
        clip_ids = ("a",)

        def __len__(self):
            return 1

    source = Source()
    release = tmp_path / "release"
    release.mkdir()
    (release / "model.safetensors").touch()
    cfg.model.pretrained_model_name_or_path = str(release)
    with pytest.raises(ValueError, match="Incomplete KV cache"):
        CachedExpertDataset(cfg, source)
    key = fingerprint(cfg, source)
    (tmp_path / "manifest.json").write_text(json.dumps({"samples": 1, "fingerprint": key}))
    data = CachedExpertDataset(cfg, source)
    assert data.kv_fingerprint == key
    sample = data[0]
    torch.testing.assert_close(sample["tokenized_data"]["rope_deltas"], metadata["rope_deltas"])
    torch.testing.assert_close(sample["traj_data"]["ego_future_xyz"], metadata["ego_future_xyz"])
    torch.testing.assert_close(read_prefix(sample["cache_ref"]), packed, rtol=0, atol=0)
    collate = CacheCollator(lambda samples: "online")
    assert collate([sample]) is sample
    assert collate([{"tokenized_data": {}}]) == "online"
    with pytest.raises(ValueError, match="one example"):
        collate([sample, sample])
    source.clip_ids = ["b"]
    with pytest.raises(ValueError, match="fingerprint"):
        CachedExpertDataset(cfg, source)
    source.clip_ids = ("a",)
    cfg.num_frames = 1
    with pytest.raises(ValueError, match="fingerprint"):
        CachedExpertDataset(cfg, source)
    with path.open("r+b") as f:
        f.write(b"X")
    with pytest.raises(ValueError, match="checksum"):
        read_prefix(sample["cache_ref"])
    path.write_bytes(b"short")
    assert not sample_complete(tmp_path, 0)
    with pytest.raises(ValueError, match="file size"):
        read_prefix(sample["cache_ref"])


def test_cache_config_guard():
    with initialize_config_module(version_base=None, config_module="alpamayo2_sft.configs"):
        cfg = compose(config_name="sft_stage2_h20_kv")
        ref = compose(config_name="sft_stage2_h20")
    assert cfg.model == ref.model and cfg.data == ref.data
    assert cfg.trainer.gradient_accumulation_steps == ref.trainer.gradient_accumulation_steps
    model = SimpleNamespace(
        vlm=torch.nn.Linear(1, 1),
        training_stage="expert",
        config=SimpleNamespace(cotrain_expert_vlm=False),
    )
    with pytest.raises(ValueError, match="trainable"):
        check_config(cfg, model)
    model.vlm.requires_grad_(False)
    check_config(cfg, model)
    cfg.trainer.per_device_train_batch_size = 2
    with pytest.raises(ValueError, match="one training clip"):
        check_config(cfg, model)


@pytest.fixture
def frozen_model():
    return SimpleNamespace(
        vlm=torch.nn.Linear(1, 1).requires_grad_(False),
        training_stage="expert",
        config=SimpleNamespace(cotrain_expert_vlm=False),
    )


@pytest.mark.parametrize(
    "override",
    [
        "trainer.deepspeed=null",
        "trainer.bf16=false",
        "model.dtype=float32",
        "trainer.deepspeed=configs/deepspeed/zero3.json",
    ],
)
def test_cache_rejects_incompatible_precision_before_accessing_weights(override, frozen_model):
    with initialize_config_module(version_base=None, config_module="alpamayo2_sft.configs"):
        cfg = compose(config_name="sft_stage2_h20_kv", overrides=[override])
    with pytest.raises(ValueError, match="DeepSpeed BF16"):
        check_config(cfg, frozen_model)
    with pytest.raises(ValueError, match="DeepSpeed BF16"):
        fingerprint(cfg, None)


def test_cache_checks_deepspeed_contents_not_just_config_name(tmp_path, frozen_model):
    path = tmp_path / "zero2_h20.json"
    with initialize_config_module(version_base=None, config_module="alpamayo2_sft.configs"):
        cfg = compose(config_name="sft_stage2_h20_kv", overrides=[f"trainer.deepspeed={path}"])
    ds = {"zero_optimization": {"stage": 2}, "bf16": {"enabled": True}}
    path.write_text(json.dumps(ds))
    check_config(cfg, frozen_model)
    for mode in ("fp16", "amp", "torch_autocast"):
        path.write_text(json.dumps({**ds, mode: {"enabled": True}}))
        with pytest.raises(ValueError, match="DeepSpeed BF16"):
            check_config(cfg, frozen_model)
    ds["bf16"]["enabled"] = False
    path.write_text(json.dumps(ds))
    with pytest.raises(ValueError, match="DeepSpeed BF16"):
        check_config(cfg, frozen_model)


def test_cached_forward_creates_fresh_cache_and_preserves_gradients(monkeypatch):
    model = object.__new__(TrainableAlpamayo2Super)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(enable_expert=True, cotrain_expert_vlm=False, loss_weights={})
    model.vlm = torch.nn.Linear(1, 1)
    model.expert = torch.nn.Linear(2, 1)
    model.set_training_stage("expert")
    packed = torch.arange(48, dtype=torch.bfloat16).reshape(2, 2, 1, 2, 3, 2)
    reference = packed.clone()
    mask = torch.tensor([[0, 1, 1]])
    rope = torch.tensor([[-2]])

    def expert(traj_data, vlm_outputs, cache_attention_mask):
        torch.testing.assert_close(cache_attention_mask, mask)
        torch.testing.assert_close(vlm_outputs.rope_deltas, rope)
        cache = vlm_outputs.past_key_values
        assert cache.get_seq_length() == 3
        for i, layer in enumerate(cache.layers):
            torch.testing.assert_close(layer.keys, reference[i, 0])
            torch.testing.assert_close(layer.values, reference[i, 1])
        features = cache.layers[0].keys.float()
        cache.crop(1)
        pred = model.expert(features)
        return SimpleNamespace(loss=pred.sum(), logits=pred)

    monkeypatch.setattr(model, "_run_expert_training", expert)
    monkeypatch.setattr(
        model, "_expert_prefix", lambda *args, **kwargs: pytest.fail("recomputed VLM")
    )
    tokens = {"cached_kv": packed, "attention_mask": mask, "rope_deltas": rope}
    for _ in range(2):
        model.zero_grad()
        result = model(tokenized_data=tokens, traj_data={}, expert_skip_vlm_lm_head=True)
        result.loss.backward()
        torch.testing.assert_close(
            model.expert.weight.grad, packed[0, 0].float().reshape(-1, 2).sum(0, keepdim=True)
        )
        torch.testing.assert_close(packed, reference)
    model.config.cotrain_expert_vlm = True
    with pytest.raises(ValueError, match="frozen"):
        model(tokenized_data=tokens, traj_data={}, expert_skip_vlm_lm_head=True)


def test_real_trainer_grad_accumulation_uses_cached_prefix(tmp_path):
    """Exercise HF input preparation, ordered prefetch across updates and online evaluation."""
    from alpamayo2_sft.trainer import Alpamayo2SuperTrainer, TrainingArguments

    dataset = []
    seen = []
    for i in range(5):
        packed = torch.full((2, 2, 1, 2, 3, 2), i, dtype=torch.bfloat16)
        write_sample(tmp_path, i, packed, {})
        crc = int(load_file(str(tmp_path / f"{i}.safetensors"))["crc32"])
        dataset.append(
            {
                "labels_mask": torch.ones(1, 3, dtype=torch.bool),
                "tokenized_data": {},
                "traj_data": {"key": torch.tensor([i])},
                "cache_ref": (str(tmp_path / f"{i}.bf16"), tuple(packed.shape), crc),
            }
        )

    class TrainingProbe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, tokenized_data, traj_data, labels_mask=None):
            index = int(traj_data["key"][0])
            if self.training:
                assert torch.all(tokenized_data["cached_kv"] == index)
                assert tokenized_data["cached_kv"].dtype == torch.bfloat16
                seen.append(index)
            else:
                assert "cached_kv" not in tokenized_data
            return {"loss": (self.weight * (index + 1)).square()}

    validation = {
        "tokenized_data": {"input_ids": torch.ones(1, 1, dtype=torch.long)},
        "traj_data": {"key": torch.tensor([5])},
        "labels_mask": torch.ones(1, 1),
    }
    trainer = Alpamayo2SuperTrainer(
        model=TrainingProbe(),
        args=TrainingArguments(
            output_dir=str(tmp_path / "out"),
            use_cpu=True,
            report_to="none",
            per_device_train_batch_size=1,
            gradient_accumulation_steps=3,
            remove_unused_columns=False,
            dataloader_pin_memory=False,
            save_strategy="no",
            max_steps=2,
            disable_tqdm=True,
            prediction_loss_only=True,
        ),
        train_dataset=dataset,
        eval_dataset=[validation],
        data_collator=CacheCollator(lambda samples: samples[0]),
    )
    try:
        trainer.train()
        assert sorted(seen) == list(range(5))
        assert trainer.state.global_step == 2
        assert "eval_loss" in trainer.evaluate()
    finally:
        trainer.close_prefix_loader()
    assert trainer._prefix_loader is None


def test_kv_resume_checks_checkpoint_before_loading_frozen_weights(tmp_path):
    """Use real Trainer saves and restores, with a distinct frozen weight for each VLM."""
    from alpamayo2_sft.trainer import Alpamayo2SuperTrainer, TrainingArguments

    class Samples(list):
        pass

    class Probe(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.vlm = torch.nn.Parameter(torch.tensor(value), requires_grad=False)
            self.expert = torch.nn.Parameter(torch.tensor(1.0))
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return {"loss": (self.expert * x).square().mean()}

    def make_trainer(value, key, steps, **options):
        samples = Samples([{"x": torch.ones(1)}] * 2)
        if key is not None:
            samples.kv_fingerprint = key
        return Alpamayo2SuperTrainer(
            model=Probe(value),
            args=TrainingArguments(
                output_dir=str(tmp_path),
                use_cpu=True,
                report_to="none",
                per_device_train_batch_size=1,
                save_steps=1,
                max_steps=steps,
                disable_tqdm=True,
                **options,
            ),
            train_dataset=samples,
        )

    make_trainer(1.0, "cache-a", 1).train()
    ckpt = tmp_path / "checkpoint-1"
    marker = ckpt / "expert_kv_fingerprint"
    assert marker.read_text() == "cache-a"
    other = make_trainer(2.0, "cache-b", 2)
    for resume in (str(ckpt), True):
        with pytest.raises(ValueError, match="KV fingerprint"):
            other.train(resume_from_checkpoint=resume)
        assert other.model.vlm.item() == 2.0
    with pytest.raises(ValueError, match="KV fingerprint"):
        other.train(model_path=str(ckpt))

    matching = make_trainer(1.0, "cache-a", 2)
    matching.train(resume_from_checkpoint=True)
    assert matching.state.global_step == 2 and matching.model.calls == 1
    assert (tmp_path / "checkpoint-2" / marker.name).read_text() == "cache-a"

    # An online checkpoint overwriting the same step cannot inherit the KV marker.
    make_trainer(2.0, None, 1).train()
    assert not marker.exists()
    with pytest.raises(ValueError, match="KV fingerprint"):
        matching.train(resume_from_checkpoint=str(ckpt))
    make_trainer(2.0, None, 2).train(resume_from_checkpoint=str(ckpt))
    make_trainer(1.0, "cache-a", 1, save_only_model=True).train()
    assert not marker.exists()
