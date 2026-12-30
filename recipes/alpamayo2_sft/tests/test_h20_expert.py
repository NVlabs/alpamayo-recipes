# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior of the optional H20 expert training configuration."""

import json
from pathlib import Path
from types import SimpleNamespace

import alpamayo2_sft.models.trainable_alpamayo2_super as trainable
import pytest
import torch
from alpamayo2_sft import processor
from alpamayo2_sft.models import TrainableAlpamayo2Super
from hydra import compose, initialize_config_module
from transformers.modeling_outputs import BaseModelOutputWithPast


def test_expert_h20_preserves_optimizer_batch_and_schedule():
    with initialize_config_module(version_base=None, config_module="alpamayo2_sft.configs"):
        default = compose(config_name="sft_stage2")
        fast = compose(config_name="sft_stage2_h20")
    assert fast.model == default.model
    assert fast.model.training_stage == "expert"
    assert fast.data.collator.expert_skip_vlm_lm_head
    assert not fast.data.collator.pad_to_fixed_length
    assert default.data.collator.pad_to_fixed_length
    assert "expert_skip_vlm_lm_head" not in default.data.collator
    for option in (
        "gradient_accumulation_steps",
        "per_device_train_batch_size",
        "learning_rate",
        "max_steps",
        "warmup_steps",
    ):
        assert fast.trainer[option] == default.trainer[option]
    for config, stage in ((default, 3), (fast, 2)):
        path = Path(processor.__file__).parent / config.trainer.deepspeed
        assert json.loads(path.read_text())["zero_optimization"]["stage"] == stage


@pytest.mark.parametrize(("enabled", "generation"), [(False, False), (True, False), (True, True)])
def test_collator_bypass_only_for_supervised_batches(monkeypatch, enabled, generation):
    def pad(inputs, **kwargs):
        return {key: torch.stack([sample[key] for sample in inputs]) for key in inputs[0]}

    tokenizer = SimpleNamespace(pad=pad)
    monkeypatch.setattr(
        processor,
        "Alpamayo2SuperProcessor",
        lambda config: SimpleNamespace(processor=SimpleNamespace(tokenizer=tokenizer)),
    )
    monkeypatch.setattr(processor, "get_assistant_mask", lambda tokenizer, tokens: tokens.eq(7))
    options = {"expert_skip_vlm_lm_head": True} if enabled else {}
    collator = processor.Alpamayo2SuperCollator(None, max_length=4, **options)
    sample = {
        "input_ids": torch.tensor([[1, 7]]),
        "attention_mask": torch.ones((1, 2)),
        "_generation_mode": generation,
        "_label_components": [],
    }
    batch = collator([{"tokenized_data": sample}])
    if enabled and not generation:
        assert batch["expert_skip_vlm_lm_head"] is True
    else:
        assert "expert_skip_vlm_lm_head" not in batch
    assert batch["labels_mask"].sum().item() == int(not generation)


def test_frozen_vlm_bypass_preserves_cache_loss_and_expert_gradient(monkeypatch):
    class Backbone(torch.nn.Module):
        def forward(self, input_ids, use_cache):
            assert use_cache and not torch.is_grad_enabled()
            hidden = input_ids.float().unsqueeze(-1)
            layer = SimpleNamespace(keys=hidden, values=hidden)

            def crop(length):
                layer.keys = layer.keys[:, :length]
                layer.values = layer.values[:, :length]

            return BaseModelOutputWithPast(
                last_hidden_state=hidden,
                past_key_values=SimpleNamespace(layers=[layer], crop=crop),
            )

    class VLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Backbone()
            self.head_calls = 0

        def forward(self, **kwargs):
            self.head_calls += 1
            return self.model(**kwargs)

    model = object.__new__(TrainableAlpamayo2Super)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        enable_expert=True, cotrain_expert_vlm=False, traj_ids={"future_start": 7}, loss_weights={}
    )
    model.vlm = VLM()
    model.expert = torch.nn.Linear(1, 1, bias=False)
    model.set_training_stage("expert")
    model.history_traj_tokenizer = model.future_traj_tokenizer = None
    monkeypatch.setattr(trainable, "fuse_traj_tokens", lambda *args: args[2])

    def expert(traj_data, vlm_outputs, cache_attention_mask):
        keys = vlm_outputs.past_key_values.layers[0].keys
        torch.testing.assert_close(keys, torch.tensor([[[1.0], [7.0]]]))
        logits = model.expert(keys)
        return SimpleNamespace(loss=logits.sum(), logits=logits)

    monkeypatch.setattr(model, "_run_expert_training", expert)
    batch = {"tokenized_data": {"input_ids": torch.tensor([[1, 7, 9]])}, "traj_data": {}}
    reference = model(**batch)
    reference.loss.backward()
    grad = model.expert.weight.grad.clone()
    model.zero_grad()
    optimized = model(**batch, expert_skip_vlm_lm_head=True)
    optimized.loss.backward()
    assert model.vlm.head_calls == 1
    torch.testing.assert_close(optimized.loss, reference.loss)
    torch.testing.assert_close(model.expert.weight.grad, grad)
    model.config.cotrain_expert_vlm = True
    with pytest.raises(ValueError, match="frozen VLM"):
        model(**batch, expert_skip_vlm_lm_head=True)
    model.set_training_stage("vlm")
    with pytest.raises(ValueError, match="expert training"):
        model(**batch, expert_skip_vlm_lm_head=True)
