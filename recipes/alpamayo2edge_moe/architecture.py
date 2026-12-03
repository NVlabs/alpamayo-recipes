# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shape-derived MoE components for the native Cosmos3-Edge model."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

ARCHITECTURE_VERSION = "moe_cosmos3_edge_native20_v1"
HISTORY_STEPS = 20
HISTORY_TOKENS = 57
KINEMATIC_FEATURE_DIM = 98


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def validate_domains(domains, *, allow_empty=False):
    """The ordered source pool is an artifact property, never a global constant."""
    import re

    if isinstance(domains, (str, bytes)):
        raise ValueError("Domains must be an ordered sequence")
    result = tuple(domains)
    if any(not isinstance(x, str) for x in result):
        raise ValueError("Domain names must be strings")
    if (not result and not allow_empty) or len(set(result)) != len(result):
        raise ValueError("Domains must be nonempty and unique")
    if any(
        not isinstance(x, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", x) or x == "base"
        for x in result
    ):
        raise ValueError("Invalid or reserved source-domain name")
    return result


# Presentation/runtime fields do not change the checkpoint's mathematical model.
# All remaining fields in the nested inference configurations are retained.
_CONFIG_METADATA = {
    "_name_or_path",
    "architectures",
    "transformers_version",
    "dtype",
    "torch_dtype",
    "id2label",
    "label2id",
    "return_dict",
    "output_attentions",
    "output_hidden_states",
    "_attn_implementation",
    "_attn_implementation_internal",
}


def _semantic(value):
    if isinstance(value, Mapping):
        return {str(k): _semantic(v) for k, v in value.items() if k not in _CONFIG_METADATA}
    if isinstance(value, (tuple, list)):
        return [_semantic(x) for x in value]
    return value


def validate_config_targets(value):
    """Reject legacy Python targets rather than silently normalizing their identity."""
    if isinstance(value, Mapping):
        target = value.get("_target_")
        if isinstance(target, str) and target.startswith(("alpamayo.", "reasoning_vla.")):
            raise ValueError(
                "Legacy model configuration target; use released alpamayo2_edge targets"
            )
        for item in value.values():
            validate_config_targets(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            validate_config_targets(item)


def configuration_contract(config):
    """Bind inference semantics; source snapshots separately bind complete raw configs."""
    raw = config.to_dict() if hasattr(config, "to_dict") else dict(config)
    validate_config_targets(raw)
    expert = dict(raw["expert_config"])
    # Wrapper metadata does not change the native expert implementation.
    expert.pop("model_type", None)
    contract = {
        k: _semantic(raw[k])
        for k in ("vlm_config", "hist_traj_tokenizer_cfg", "future_traj_tokenizer_cfg", "traj_ids")
        if k in raw
    }
    contract["expert_config"] = _semantic(expert)
    defaults = dict(
        vlm_class="",
        tokens_per_history_traj=57,
        tokens_per_future_traj=128,
        history_vocab_size=1000,
        future_vocab_size=3000,
        token_layout="camera_ts",
        frame_label="relative_time",
        include_camera_ids=True,
        encode_as_video=False,
        enable_expert=True,
        min_pixels=163840,
        max_pixels=196608,
    )
    contract.update({k: raw.get(k, v) for k, v in defaults.items()})
    return contract


def describe_config(config, domains=()):
    raw = config.to_dict() if hasattr(config, "to_dict") else dict(config)
    domains = validate_domains(domains, allow_empty=True)
    text = raw["vlm_config"]["text_config"]
    vision = raw["vlm_config"]["vision_config"]
    expert = raw["expert_config"]["llm_config"]
    if (
        raw.get("vlm_class") != "Cosmos3EdgeForConditionalGeneration"
        or text.get("model_type") != "cosmos3_edge_text"
        or expert.get("model_type") != "cosmos3_edge_text"
        or vision.get("model_type") != "cosmos3_edge_vision"
        or text.get("hidden_act") != "relu2"
        or expert.get("hidden_act") != "relu2"
    ):
        raise ValueError(
            "This version requires the native Cosmos3-Edge backbone and ReLU-squared text/expert MLPs"
        )
    for key in ("num_hidden_layers", "num_key_value_heads", "head_dim"):
        if text[key] != expert[key]:
            raise ValueError(f"Cosmos3-Edge VLM/expert KV geometry disagrees: {key}")
    for cfg in (text, vision, expert):
        for key in ("hidden_size", "num_hidden_layers"):
            if type(cfg[key]) is not int or cfg[key] <= 0:
                raise ValueError("Invalid native Cosmos3-Edge model dimensions")
    hist = raw["hist_traj_tokenizer_cfg"]
    if (
        raw.get("tokens_per_history_traj") != HISTORY_TOKENS
        or hist.get("pad_origin_at_beginning") is not False
        or hist.get("predict_yaw", False)
        or raw.get("history_num_steps", HISTORY_STEPS) not in (None, HISTORY_STEPS)
    ):
        raise ValueError("Cosmos3-Edge composition preserves native 20-pose/57-token history")
    action = raw["expert_config"]["action_space_cfg"]
    if (
        action["n_waypoints"] != 64
        or action["dt"] != 0.1
        or raw.get("tokens_per_future_traj") != 128
    ):
        raise ValueError(
            "Cosmos3-Edge composition requires native 64-waypoint/0.1-second future geometry"
        )
    if not raw.get("enable_expert", True) or not raw["expert_config"].get(
        "expert_non_causal_attention", True
    ):
        raise ValueError("Cosmos3-Edge requires its native noncausal diffusion expert")
    if raw.get("token_layout", "camera_ts") != "camera_ts" or raw.get("encode_as_video", False):
        raise ValueError(
            "Cosmos3-Edge composition requires native individual camera/timestamp images"
        )
    return dict(
        version=ARCHITECTURE_VERSION,
        model_family="cosmos3_edge",
        vlm_class=raw["vlm_class"],
        text_width=text["hidden_size"],
        text_layers=text["num_hidden_layers"],
        vision_width=vision["hidden_size"],
        vision_layers=vision["num_hidden_layers"],
        expert_width=expert["hidden_size"],
        expert_layers=expert["num_hidden_layers"],
        kv_heads=text["num_key_value_heads"],
        head_dim=text["head_dim"],
        history_steps=HISTORY_STEPS,
        history_tokens=HISTORY_TOKENS,
        future_steps=64,
        trajectory_dt_s=0.1,
        kinematic_feature_dim=KINEMATIC_FEATURE_DIM,
        expert_backbone="expert.expert",
        action_in="expert.action_in_proj",
        action_out="expert.action_out_proj",
        context_norm="vlm.model.language_model.norm",
        source_experts=list(domains),
        slots=[*domains, "base"],
        base_slot=len(domains),
        configuration_contract=configuration_contract(raw),
    )


def module_inventory(model):
    """Inventory real Cosmos3-Edge linear modules, including fc1/fc2, patch input and projector."""
    describe_config(model.config)
    routed = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if name.startswith("vlm.") and name != "vlm.lm_head":
                routed[name] = "stage1"
            elif name.startswith("expert.expert."):
                routed[name] = "stage2"
    for prefix in (
        "vlm.model.language_model.layers.",
        "vlm.model.visual.",
        "expert.expert.layers.",
    ):
        if not any(name.startswith(prefix) for name in routed):
            raise ValueError(f"Missing expected Cosmos3-Edge module family: {prefix}")
    description = describe_config(model.config)
    required = [
        "vlm.model.visual.embeddings.patch_embedding",
        "vlm.model.projector.linear_fc1",
        "vlm.model.projector.linear_fc2",
    ]
    for prefix, count in (
        ("vlm.model.language_model", description["text_layers"]),
        ("expert.expert", description["expert_layers"]),
    ):
        required.extend(
            f"{prefix}.layers.{i}.mlp.{fc}" for i in range(count) for fc in ("fc1", "fc2")
        )
    if any(name not in routed for name in required):
        raise ValueError("Incomplete Cosmos3-Edge fc1/fc2, vision patch, or projector coverage")
    for name in (
        "expert.action_in_proj",
        "expert.action_out_proj",
        "vlm.model.language_model.norm",
    ):
        model.get_submodule(name)
    return routed


def joint_factorize(deltas, rank, *, seed=0):
    """Shared left/right bases and distinct small cores for domain deltas."""
    if not deltas or type(rank) is not int or rank < 1:
        raise ValueError("Joint factorization requires domain deltas and a positive integer rank")
    shape = deltas[0].shape
    if (
        len(shape) != 2
        or min(shape) < 1
        or any(d.shape != shape or not torch.isfinite(d).all() for d in deltas)
    ):
        raise ValueError("Domain deltas require matching finite matrices")
    left_rank, right_rank = min(rank, shape[0]), min(rank, shape[1])
    values = [delta.float() for delta in deltas]
    if all(torch.count_nonzero(value).item() == 0 for value in values):
        left = torch.eye(shape[0], left_rank, device=values[0].device)
        right = torch.eye(shape[1], right_rank, device=values[0].device)
        return (
            left,
            right,
            torch.zeros(len(values), left_rank, right_rank, device=values[0].device),
            [1.0] * len(values),
        )
    # Separate subspace ranks matter for rectangular matrices: several full-rank
    # deltas can jointly span the complete larger axis, not merely min(shape).
    devices = [values[0].device.index] if values[0].is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if left_rank == shape[0]:
            left = torch.eye(shape[0], device=values[0].device)
        else:
            matrix = torch.cat(values, dim=1)
            q = min(left_rank + 16, *matrix.shape)
            left = torch.svd_lowrank(matrix, q=q, niter=2)[0][:, :left_rank]
        if right_rank == shape[1]:
            right = torch.eye(shape[1], device=values[0].device)
        else:
            matrix = torch.cat(values, dim=0)
            q = min(right_rank + 16, *matrix.shape)
            right = torch.svd_lowrank(matrix, q=q, niter=2)[2][:, :right_rank]
    cores = torch.stack([left.T @ delta @ right for delta in values])
    coverage = [
        float(core.square().sum() / delta.square().sum()) if delta.square().sum() else 1.0
        for core, delta in zip(cores, values)
    ]
    return left, right, cores, coverage


def normalized_selection(indices, weights, num_slots):
    weights = torch.as_tensor(weights)
    if weights.ndim != 1 or len(indices) != weights.numel() or not 1 <= len(indices) <= 2:
        raise ValueError("A clip route must select one or two expert slots")
    if len(set(indices)) != len(indices) or any(
        type(i) is not int or not 0 <= i < num_slots for i in indices
    ):
        raise ValueError("Invalid or duplicated expert slots")
    if not torch.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Routing weights must be finite, nonnegative and have positive mass")
    return tuple(indices), weights / weights.sum()


class FactorizedLinear(nn.Module):
    """One shared dense weight plus U C(route) V^T; never dense expert copies."""

    def __init__(self, base, left, right, cores, routes, tier, *, num_experts):
        super().__init__()
        if (
            not isinstance(base, nn.Linear)
            or left.shape[0] != base.out_features
            or right.shape[0] != base.in_features
        ):
            raise ValueError("Factorized basis is incompatible with the destination Linear")
        if num_experts < 1 or cores.shape != (num_experts, left.shape[1], right.shape[1]):
            raise ValueError("Each source expert needs its own compatible core")
        if not all(torch.isfinite(t).all() for t in (left, right, cores)):
            raise ValueError("Nonfinite factorized bank")
        self.base = base.requires_grad_(False)
        self.register_buffer("left", left.detach().float())
        self.register_buffer("right", right.detach().float())
        self.cores = nn.Parameter(cores.detach().float(), requires_grad=False)
        self.routes, self.tier, self.num_experts = routes, tier, num_experts

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, value):
        result = self.base(value)
        indices, weights = self.routes[self.tier]
        core = sum(
            (self.cores[i] * weights[j].to(self.cores))
            for j, i in enumerate(indices)
            if i < self.num_experts
        )
        if isinstance(core, int):
            return result
        with torch.autocast(value.device.type, enabled=False):
            update = F.linear(F.linear(F.linear(value.float(), self.right.T), core), self.left)
        return result + update.to(result.dtype)


class _FourierBufferGroup:
    """Broadcast native timestep-constant restoration across small action copies."""

    def __init__(self, encoders):
        self.encoders = tuple(encoders)
        if not self.encoders or len({encoder.out_dim for encoder in self.encoders}) != 1:
            raise ValueError("Action copies have incompatible timestep Fourier geometry")

    @property
    def freqs(self):
        return self.encoders[0].freqs

    @freqs.setter
    def freqs(self, value):
        for encoder in self.encoders:
            encoder.freqs = value

    def __getattr__(self, name):
        return getattr(self.encoders[0], name)


class ActionMixture(nn.Module):
    """Small native action projections retain per-domain nonlinear functions."""

    def __init__(self, modules, routes):
        super().__init__()
        if len(modules) < 2:
            raise ValueError("Action projections require source copies and the native base")
        self.copies = nn.ModuleList(modules)
        self.routes = routes
        if all(hasattr(module, "timestep_fourier_encoder") for module in modules):
            self._timestep_buffers = _FourierBufferGroup(
                module.timestep_fourier_encoder for module in modules
            )
        self.requires_grad_(False)

    @property
    def sinus(self):
        # Native joint SFT and dtype/device restoration access these constants
        # before forward. Each original action module still encodes its own inputs.
        return tuple(encoder for module in self.copies for encoder in module.sinus)

    @property
    def timestep_fourier_encoder(self):
        return self._timestep_buffers

    def forward(self, *args, **kwargs):
        indices, weights = self.routes["stage2"]
        return sum(
            self.copies[i](*args, **kwargs) * weights[j].to(args[0].device)
            for j, i in enumerate(indices)
        )


class ClipRouter(nn.Module):
    def __init__(self, feature_dim, num_slots, hidden_dim=256):
        super().__init__()
        if feature_dim < 1 or num_slots < 2:
            raise ValueError("Router needs positive feature width and source/base slots")
        self.num_slots = num_slots
        self.register_buffer("mean", torch.zeros(feature_dim))
        self.register_buffer("scale", torch.ones(feature_dim))
        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, num_slots)
        )

    def forward(self, features):
        if features.shape[-1] != self.mean.numel() or not torch.isfinite(features).all():
            raise ValueError("Invalid routing features")
        return self.network((features.float() - self.mean) / self.scale)

    def select(self, features, top_k=2):
        if features.shape != (1, self.mean.numel()) or top_k not in (1, 2):
            raise ValueError("Clip routing requires one sample and top_k1 or2")
        weights, indices = self(features).softmax(-1)[0].topk(top_k)
        return normalized_selection(indices.tolist(), weights, self.num_slots)


def history_features(history):
    if history.ndim == 4:
        if history.shape[1] != 1:
            raise ValueError("Expected one ego history group")
        history = history[:, 0]
    if history.shape != (1, HISTORY_STEPS, 3) or not torch.isfinite(history).all():
        raise ValueError("Native Cosmos3-Edge routing requires one finite 20-pose history")
    history = history.float()
    delta = history[:, 1:] - history[:, :-1]
    speed = delta.norm(dim=-1)
    acceleration = speed[:, 1:] - speed[:, :-1]
    statistics = torch.cat(
        (
            speed.mean(1, True),
            speed.max(1, True).values,
            speed.sum(1, True),
            (history[:, -1] - history[:, 0]).norm(dim=-1, keepdim=True),
        ),
        1,
    )
    return torch.cat((delta.flatten(1), speed, acceleration, statistics), 1)
