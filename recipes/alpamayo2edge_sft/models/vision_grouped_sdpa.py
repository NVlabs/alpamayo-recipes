# SPDX-License-Identifier: Apache-2.0

"""Group equal-length frames for Cosmos3 Edge vision SDPA during training."""

import itertools
from contextvars import ContextVar
from dataclasses import dataclass
from types import MethodType

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.cosmos3_edge import modeling_cosmos3_edge as cosmos


@dataclass(frozen=True)
class _Plan:
    # start/end refer to token offsets in the bucketed order.
    buckets: tuple[tuple[int, int, int, int], ...]
    gather: torch.Tensor | None
    restore: torch.Tensor | None


@dataclass
class _EncoderCall:
    boundaries: torch.Tensor | None = None
    plan: _Plan | None = None


_ENCODER_CALL = ContextVar("edge_vision_encoder_call", default=None)


def _make_plan(cu_seqlens, token_count, device):
    # One host read of the exact upstream frame boundaries per encoder call.
    boundaries = cu_seqlens.tolist()
    if len(boundaries) < 3 or boundaries[0] != 0 or boundaries[-1] != token_count:
        return None

    groups = {}
    for start, end in itertools.pairwise(boundaries):
        length = end - start
        if length <= 0:
            return None
        groups.setdefault(length, []).append(start)
    if len(groups) == len(boundaries) - 1:
        return None

    buckets = []
    order = []
    for length, starts in groups.items():
        first = len(order)
        for start in starts:
            order.extend(range(start, start + length))
        buckets.append((first, len(order), len(starts), length))

    gather = restore = None
    if not all(new == old for new, old in enumerate(order)):
        inverse = [0] * token_count
        for new, old in enumerate(order):
            inverse[old] = new
        gather, restore = torch.tensor((order, inverse), dtype=torch.long, device=device).unbind()
    return _Plan(tuple(buckets), gather, restore)


def _current_plan(cu_seqlens, hidden_states):
    scope = _ENCODER_CALL.get()
    if scope is None:
        return _make_plan(cu_seqlens, hidden_states.shape[0], hidden_states.device)
    if scope.boundaries is not cu_seqlens:
        scope.boundaries = cu_seqlens
        scope.plan = _make_plan(cu_seqlens, hidden_states.shape[0], hidden_states.device)
    return scope.plan


def _grouped_sdpa(module, hidden_states, plan, **kwargs):
    token_count = hidden_states.shape[0]
    projected = [
        linear(hidden_states).reshape(token_count, module.num_heads, module.head_dim)
        for linear in (module.q_proj, module.k_proj, module.v_proj)
    ]
    if plan.gather is not None:
        projected = [states.index_select(0, plan.gather) for states in projected]

    outputs = []
    for start, end, count, length in plan.buckets:
        query, key, value = [
            states[start:end]
            .reshape(count, length, module.num_heads, module.head_dim)
            .transpose(1, 2)
            for states in projected
        ]
        out, _ = sdpa_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask=None,
            scaling=module.scale,
            dropout=0.0,
            is_causal=False,
            **kwargs,
        )
        outputs.append(out.reshape(end - start, module.embed_dim))

    hidden_states = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
    if plan.restore is not None:
        hidden_states = hidden_states.index_select(0, plan.restore)
    return module.out_proj(hidden_states.contiguous())


def _encoder_forward(self, inputs_embeds, grid_thw, **kwargs):
    # Share one grouping plan across the encoder layers of this call only.
    token = _ENCODER_CALL.set(_EncoderCall())
    try:
        return cosmos.Cosmos3EdgeEncoder.forward(self, inputs_embeds, grid_thw, **kwargs)
    finally:
        _ENCODER_CALL.reset(token)


def _attention_forward(self, hidden_states, cu_seqlens, max_seqlen=None, **kwargs):
    if (
        self.training
        and self.dropout == 0.0
        and self.num_key_value_groups == 1
        and self.config._attn_implementation == "sdpa"
        and kwargs.get("position_bias") is None
        and not torch.jit.is_tracing()
        and not torch.compiler.is_compiling()
        and cosmos.ALL_ATTENTION_FUNCTIONS.get_interface("sdpa", cosmos.eager_attention_forward)
        is sdpa_attention_forward
        and (plan := _current_plan(cu_seqlens, hidden_states)) is not None
    ):
        return _grouped_sdpa(self, hidden_states, plan, **kwargs)
    return cosmos.Cosmos3EdgeVisionAttention.forward(
        self, hidden_states, cu_seqlens, max_seqlen, **kwargs
    )


def enable_grouped_sdpa(encoder):
    """Bind only this encoder's methods. Keep submodule names and state dicts intact."""
    if type(encoder) is not cosmos.Cosmos3EdgeEncoder:
        return False
    if getattr(encoder.forward, "__func__", None) is _encoder_forward:
        return True
    attention = [layer.self_attn for layer in encoder.layers]
    if (
        not attention
        or "forward" in vars(encoder)
        or encoder.config._attn_implementation != "sdpa"
        or any(
            type(layer) is not cosmos.Cosmos3EdgeVisionAttention or "forward" in vars(layer)
            for layer in attention
        )
    ):
        return False
    for layer in attention:
        layer.forward = MethodType(_attention_forward, layer)
    encoder.forward = MethodType(_encoder_forward, encoder)
    return True
