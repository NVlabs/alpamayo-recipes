# SPDX-License-Identifier: Apache-2.0
"""Check that selective training work preserves the reference objective."""

from types import SimpleNamespace

import alpamayo2_sft.models.trainable_alpamayo2_super as module
import pytest
import torch
from alpamayo2_sft.models import TrainableAlpamayo2Super


class TinyVLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(16, 8)
        self.head = torch.nn.Linear(8, 16)

    def forward(self, input_ids, use_cache, logits_to_keep=0):
        self.kept = logits_to_keep
        hidden = self.embedding(input_ids).cumsum(dim=1)
        return SimpleNamespace(logits=self.head(hidden[:, -logits_to_keep:]))


@pytest.mark.parametrize("offset", [0, 2])
def test_trimmed_logits_preserve_both_losses_and_gradients(monkeypatch, offset):
    model = object.__new__(TrainableAlpamayo2Super)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        traj_ids={"future_id0": 8, "future_start": 6, "future_end": 7},
        future_vocab_size=2,
        logit_cap=2.0,
        loss_weights={"future_traj": 0.7, "others": 0.2},
    )
    model.training_stage = "vlm"
    model.history_traj_tokenizer = model.future_traj_tokenizer = None
    model.vlm = TinyVLM()
    monkeypatch.setattr(module, "fuse_traj_tokens", lambda *args: args[2])
    ids = torch.tensor([[0, 1, 2, 6, 8, 7, 3], [0, 1, 2, 3, 6, 9, 7]])
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[0, offset + 1 :] = True
    mask[1, 4:] = True
    reference = model({"input_ids": ids}, {}, labels_mask=mask)
    gradients = torch.autograd.grad(reference.loss, tuple(model.parameters()))

    model.trim_prefix_logits = True
    result = model({"input_ids": ids}, {}, labels_mask=mask)
    assert result.logits is None
    assert model.vlm.kept == ids.size(1) - offset
    torch.testing.assert_close(result.future_traj_ce, reference.future_traj_ce)
    torch.testing.assert_close(result.others_ce, reference.others_ce)
    torch.testing.assert_close(
        torch.autograd.grad(result.loss, tuple(model.parameters())), gradients
    )


def test_checkpointing_retains_only_the_selected_text_suffix():
    model = object.__new__(TrainableAlpamayo2Super)
    torch.nn.Module.__init__(model)
    layers = [SimpleNamespace(gradient_checkpointing=False) for _ in range(4)]
    visual = SimpleNamespace(gradient_checkpointing=False)

    def enable(options):
        assert options == {"use_reentrant": False}
        for layer in layers + [visual]:
            layer.gradient_checkpointing = True

    model.vlm = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)),
        gradient_checkpointing_enable=enable,
    )
    for keep in (2, 0):
        model.keep_last_text_layers = keep
        model.gradient_checkpointing_enable({"use_reentrant": False})
        assert visual.gradient_checkpointing
        assert [layer.gradient_checkpointing for layer in layers] == [True] * (4 - keep) + [
            False
        ] * keep
