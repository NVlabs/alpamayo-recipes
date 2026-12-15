# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cosmos3-Edge routing boundary probes with real tensor/cache mechanics and a tiny sampler."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch
from alpamayo2_edge.models.alpamayo2_edge import Cot
from torch import nn

from alpamayo2edge_moe import evaluation as e


class Cache:
    def __init__(self):
        self.batch = 1
        self.expansions = []

    def batch_repeat_interleave(self, count):
        self.batch *= count
        self.expansions.append(count)


class TinyEdge(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            vlm_config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=4)),
            traj_ids=dict(future_start=100, future_end=102, future_pad=101, future_id0=110),
            future_vocab_size=10,
        )
        self.vlm = nn.Module()
        self.vlm.model = nn.Module()
        self.vlm.model.language_model = nn.Module()
        self.vlm.model.language_model.norm = nn.Identity()
        self.vlm.model.get_image_features = lambda pixels, grid, **kw: SimpleNamespace(
            pooler_output=(pixels,)
        )
        self.generation_options = []
        self.eval()

    def _generate_with_shared_prefill(self, tokens, generation_config, n_samples_total, **kwargs):
        self.generation_options.append(generation_config)
        norm = self.vlm.model.language_model.norm
        # Include a large padded-prefix value to detect accidental padding pooling.
        norm(torch.tensor([[[999.0, 999.0, 999.0, 999.0], [2.0, 2.0, 2.0, 2.0]]]))
        norm(torch.full((1, 1, 4), 4.0))  # final prompt token
        norm(torch.full((1, 1, 4), 6.0))  # generated reasoning token
        norm(torch.full((1, 1, 4), 1000.0))  # post-boundary token: must not enter feature
        self.cache = Cache()
        if n_samples_total != 1:
            self.cache.batch_repeat_interleave(n_samples_total)
        return SimpleNamespace(
            past_key_values=self.cache,
            sequences=torch.ones(n_samples_total, 7, dtype=torch.long),
            rope_deltas=torch.zeros(n_samples_total, 1),
        )

    def _sample_actions(self, *args):
        return torch.randn((6, 64, 3), generator=args[-1]["generator"])


class Controller:
    domains = ("d0", "d1", "d2")
    base_slot = 3

    def __init__(self):
        self.routes = {}
        self.selections = []
        self.features = {}

    def select(self, tier, indices, weights):
        self.routes[tier] = (tuple(indices), torch.as_tensor(weights))
        self.selections.append((tier, tuple(indices)))

    def route(self, tier, features, top_k):
        self.features[tier] = features.clone()
        self.select(tier, list(range(top_k)), [1.0 / top_k] * top_k)


def batch():
    return dict(
        tokenized_data=dict(
            input_ids=torch.tensor([[0, 2, 3]]),
            attention_mask=torch.tensor([[0, 1, 1]]),
            pixel_values=torch.full((2, 4), 3.0),
            image_grid_thw=torch.ones(1, 3, dtype=torch.long),
            mm_token_type_ids=torch.zeros(1, 3, dtype=torch.long),
        ),
        labels_mask=torch.zeros(1, 3, dtype=torch.bool),
        cot="REFERENCE ANSWER",
        traj_data=dict(
            ego_history_xyz=torch.zeros(1, 1, 20, 3),
            ego_history_rot=torch.eye(3).expand(1, 1, 20, 3, 3),
            ego_future_xyz=torch.full((1, 1, 64, 3), 999.0),
            ego_future_rot=torch.eye(3).expand(1, 1, 64, 3, 3),
        ),
    )


def sampler(model, *, data, other_cot_end=4, **kwargs):
    assert set(data) == {"tokenized_data", "ego_history_xyz", "ego_history_rot"}
    assert data["ego_history_xyz"].shape == (1, 1, 20, 3)
    out = model._generate_with_shared_prefill(
        data["tokenized_data"], SimpleNamespace(do_sample=True), n_samples_total=6
    )
    assert out.sequences.shape[0] == out.past_key_values.batch == 6
    # The first CoT sees three tokens: two visible prompt tokens and one generated token.
    offsets = torch.tensor([4] + [other_cot_end] * 5)
    cot = Cot(
        sequences=out.sequences,
        prompt_length=3,
        cache=out.past_key_values,
        length=int(offsets.max()),
        offsets=offsets,
        rope_deltas=out.rope_deltas,
        prefix_mask=data["tokenized_data"]["attention_mask"].expand(6, -1),
        samples_per_cot=1,
    )
    xyz = model._sample_actions(cot, kwargs["diffusion_kwargs"])
    return (
        xyz.reshape(1, 1, 6, 64, 3),
        torch.eye(3).expand(1, 1, 6, 64, 3, 3),
        None,
        {"cot": ["GENERATED"]},
    )


@pytest.fixture(autouse=True)
def descriptor(monkeypatch):
    monkeypatch.setattr(
        e,
        "describe_config",
        lambda config, domains=(): dict(
            history_steps=20, context_norm="vlm.model.language_model.norm"
        ),
    )


@pytest.mark.parametrize("other_cot_end", [4, 6])
def test_native20_dynamic_slots_generated_context_and_cache_expansion(other_cot_end):
    """Longer CoTs in other rows must not move the first CoT's context boundary."""
    model, controller = TinyEdge(), Controller()
    result = e.predict_native(
        model,
        batch(),
        "same-source",
        controller,
        native_sampler=partial(sampler, other_cot_end=other_cot_end),
    )
    assert controller.selections[0] == ("stage1", (3,))
    assert result["features"]["stage1"].shape == result["features"]["stage2"].shape == (1, 102)
    assert torch.equal(result["features"]["stage1"][0, :4], torch.full((4,), 3.0))
    assert torch.equal(result["features"]["stage2"][0, :4], torch.full((4,), 4.0))
    assert model.cache.expansions == [6]
    assert not model.generation_options[0].do_sample
    assert result["trace"]["domains"] == list(controller.domains)
    assert result["trace"]["protocol"]["history_steps"] == 20
    assert not model.vlm.model.language_model.norm._forward_hooks
    assert (
        "_sample_actions" not in model.__dict__
        and "_generate_with_shared_prefill" not in model.__dict__
    )


def test_future_and_supplied_coc_changes_do_not_change_native_predictions():
    a = batch()
    b = batch()
    b["cot"] = "DIFFERENT REFERENCE"
    b["traj_data"]["ego_future_xyz"].fill_(-1234)
    left = e.predict_native(TinyEdge(), a, "stable-id", native_sampler=sampler)
    right = e.predict_native(TinyEdge(), b, "stable-id", native_sampler=sampler)
    assert torch.equal(left["pred_xyz"], right["pred_xyz"])
    assert torch.equal(left["features"]["stage2"], right["features"]["stage2"])


@pytest.mark.parametrize(
    "corruption", ["future_token", "answer_mask", "labels", "cached_input", "history16", "oversize"]
)
def test_answer_or_protocol_corruption_fails_before_sampler(corruption):
    b = batch()
    if corruption == "future_token":
        b["tokenized_data"]["input_ids"][0, 1] = 100
    if corruption == "answer_mask":
        b["labels_mask"][0, 1] = True
    if corruption == "labels":
        b["tokenized_data"]["labels"] = torch.zeros(1, 3)
    if corruption == "cached_input":
        b["tokenized_data"]["past_key_values"] = object()
    if corruption == "history16":
        b["traj_data"]["ego_history_xyz"] = torch.zeros(1, 1, 16, 3)
    if corruption == "oversize":
        b["tokenized_data"]["input_ids"] = torch.ones(1, 32769, dtype=torch.long)
        b["tokenized_data"]["attention_mask"] = torch.ones(1, 32769, dtype=torch.long)
    with pytest.raises(ValueError):
        e.predict_native(
            TinyEdge(), b, "source", native_sampler=lambda *a, **kw: pytest.fail("Must not infer")
        )


def test_hooks_restore_after_native_error():
    model = TinyEdge()

    def fail(*args, **kwargs):
        raise RuntimeError("native failure")

    with pytest.raises(RuntimeError, match="native failure"):
        e.predict_native(model, batch(), "source", native_sampler=fail)
    assert not model.vlm.model.language_model.norm._forward_hooks
    assert (
        "_sample_actions" not in model.__dict__
        and "_generate_with_shared_prefill" not in model.__dict__
    )


def test_forced_routes_preserve_arbitrary_domain_registry():
    controller = Controller()
    result = e.predict_native(
        TinyEdge(),
        batch(),
        "source",
        controller,
        forced_routes={"stage1": ([2], [1.0]), "stage2": ([1], [1.0])},
        native_sampler=sampler,
    )
    assert result["trace"]["routes"]["stage1"]["indices"] == [2]
    assert result["trace"]["routes"]["stage2"]["indices"] == [1]
    assert controller.features == {}
