# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Cosmos3-Edge reasoning, cache and diffusion with observation-only MoE routing."""

from __future__ import annotations

import copy
import hashlib
import json
import types
from contextlib import contextmanager, nullcontext

import torch

from .architecture import describe_config, history_features
from .data import DATA_PROTOCOL, MAX_TOKENS


def inference_protocol(mode="matched_greedy"):
    if mode not in {"matched_greedy", "native_independent_cot"}:
        raise ValueError("Unknown Cosmos3-Edge inference protocol")
    return dict(
        version="moe_edge_inference_v1",
        mode=mode,
        model_backbone="Cosmos3EdgeForConditionalGeneration",
        source_observations=DATA_PROTOCOL,
        history_steps=20,
        history_tokens=57,
        future_steps=64,
        trajectory_dt_s=0.1,
        max_prompt_tokens=MAX_TOKENS,
        reference_reasoning="excluded_from_inference",
        navigation="disabled",
        reasoning="one_greedy_generated_context"
        if mode == "matched_greedy"
        else "six_native_stochastic_contexts",
        diffusion="native_cosmos3_edge_flow_matching_10_Euler_steps",
        candidates=6,
        seed_policy="sha256(sample_id)_first32bits_be; independent_diffusion_generator=seed+7",
        scoring="minade_5s_best6_xy_v1",
        camera_policy="all_qualified_actual_source_views_no_fixed_camera_count",
    )


def sample_seed(sample_id):
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError("Evaluation requires a stable sample identity")
    return int.from_bytes(hashlib.sha256(sample_id.encode()).digest()[:4], "big")


def history_only_batch(batch):
    trajectories = batch.get("traj_data", batch)
    if not isinstance(trajectories, dict):
        raise ValueError("Expected a homogeneous native Cosmos3-Edge trajectory batch")
    observed = {key: trajectories[key] for key in ("ego_history_xyz", "ego_history_rot")}
    xyz, rot = observed["ego_history_xyz"], observed["ego_history_rot"]
    if xyz.shape != (1, 1, 20, 3) or rot.shape != (1, 1, 20, 3, 3):
        raise ValueError("Native Cosmos3-Edge generation needs one 20-pose history group")
    if not torch.isfinite(xyz).all() or not torch.isfinite(rot).all():
        raise ValueError("Nonfinite native Cosmos3-Edge history")
    tokens = batch.get("tokenized_data")
    allowed = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids"}
    if not isinstance(tokens, dict) or set(tokens) - allowed:
        raise ValueError("Generation tokens must contain only fresh native observation inputs")
    if "labels_mask" in batch and bool(batch["labels_mask"].any()):
        raise ValueError("Supervised answer tokens cannot enter native generation")
    observed["tokenized_data"] = dict(tokens)
    return observed


@torch.no_grad()
def stage1_features(model, batch, controller=None):
    observed = history_only_batch(batch)
    kin = history_features(observed["ego_history_xyz"])
    if controller is not None:
        controller.select("stage1", [controller.base_slot], [1.0])
    tokens = observed["tokenized_data"]
    if tokens["input_ids"].shape[0] != 1 or not {"pixel_values", "image_grid_thw"} <= set(tokens):
        raise ValueError("Cosmos3-Edge routing requires one observed camera/history prompt")
    with torch.autocast(
        tokens["input_ids"].device.type, dtype=torch.bfloat16, enabled=tokens["input_ids"].is_cuda
    ):
        output = model.vlm.model.get_image_features(
            tokens["pixel_values"], tokens["image_grid_thw"], return_dict=True
        )
    embeddings = output.pooler_output
    if isinstance(embeddings, (tuple, list)):
        embeddings = torch.cat(embeddings, dim=0)
    visual = embeddings.float().reshape(-1, embeddings.shape[-1]).mean(0, keepdim=True)
    width = model.config.vlm_config.text_config.hidden_size
    if visual.shape[-1] != width or kin.shape != (1, 98):
        raise ValueError("Native Cosmos3-Edge image/history feature geometry differs")
    return torch.cat((visual, kin.to(visual.device)), dim=-1)


@contextmanager
def _temporary_method(instance, name, function):
    absent = object()
    original = instance.__dict__.get(name, absent)
    setattr(instance, name, types.MethodType(function, instance))
    try:
        yield
    finally:
        if original is absent:
            delattr(instance, name)
        else:
            setattr(instance, name, original)


@contextmanager
def shared_greedy_context(model):
    prefill = model._generate_with_shared_prefill

    def one_context(instance, tokenized_data, generation_config, n_samples_total, **kwargs):
        if tokenized_data["input_ids"].shape[0] != 1 or n_samples_total != 6:
            raise ValueError(
                "Matched Cosmos3-Edge inference requires one prompt and six diffusion candidates"
            )
        generation_config = copy.deepcopy(generation_config)
        generation_config.do_sample = False
        generation_config.num_beams = 1
        generation_config.top_p, generation_config.top_k, generation_config.temperature = (
            1.0,
            0,
            1.0,
        )
        generation_config.eos_token_id = []
        output = prefill(
            tokenized_data, generation_config=generation_config, n_samples_total=1, **kwargs
        )
        if (
            output.sequences.shape[0] != 1
            or output.rope_deltas.shape[0] != 1
            or output.past_key_values is None
        ):
            raise ValueError("Native Cosmos3-Edge greedy cache geometry differs")
        output.past_key_values.batch_repeat_interleave(n_samples_total)
        output.sequences = output.sequences.repeat_interleave(n_samples_total, dim=0)
        output.rope_deltas = output.rope_deltas.repeat_interleave(n_samples_total, dim=0)
        instance.vlm.model.rope_deltas = output.rope_deltas
        return output

    with _temporary_method(model, "_generate_with_shared_prefill", one_context):
        yield


class _ContextPool:
    """Pool forwarded prompt and generated tokens, bounded by the native anchor."""

    def __init__(self, prompt_mask):
        self.prompt_mask, self.chunks, self.calls = prompt_mask, [], 0

    def __call__(self, module, inputs, output):
        del module, inputs
        if output.ndim != 3 or output.shape[0] not in (1, 6):
            raise ValueError("Unexpected Cosmos3-Edge final-norm context geometry")
        hidden = output[0].detach().float()
        if self.calls == 0:
            if hidden.shape[0] != self.prompt_mask.shape[1] - 1:
                raise ValueError("Native prefill must exclude exactly the final prompt token")
            hidden = hidden[self.prompt_mask[0, :-1].bool()]
        self.calls += 1
        self.chunks.append(hidden)

    def features(self, kin, visible_tokens=None):
        if not self.chunks:
            raise ValueError("No generated Cosmos3-Edge context captured for stage2 routing")
        hidden = torch.cat(self.chunks)
        if visible_tokens is not None:
            if not 0 < visible_tokens <= len(hidden):
                raise ValueError("Native expert context and captured tokens disagree")
            hidden = hidden[:visible_tokens]
        return torch.cat((hidden.mean(0, keepdim=True), kin.to(hidden.device)), dim=-1)


@torch.inference_mode()
def predict_native(
    model,
    batch,
    sample_id,
    controller=None,
    *,
    mode="matched_greedy",
    forced_routes=None,
    top_k=2,
    native_sampler=None,
):
    protocol = inference_protocol(mode)
    if model.training:
        raise ValueError("Call model.eval() before native Cosmos3-Edge generation")
    domains = controller.domains if controller is not None else ()
    architecture = describe_config(model.config, domains)
    if architecture["history_steps"] != 20:
        raise ValueError("Native Cosmos3-Edge evaluation requires 20 history poses")
    observed = history_only_batch(batch)
    ids = observed["tokenized_data"]["input_ids"]
    mask = observed["tokenized_data"].get("attention_mask")
    if (
        ids.ndim != 2
        or ids.shape[0] != 1
        or ids.shape[1] > MAX_TOKENS
        or mask is None
        or mask.shape != ids.shape
    ):
        raise ValueError("Expected one fresh Cosmos3-Edge prompt within the 32768-token budget")
    traj_ids = model.config.traj_ids
    forbidden = (ids == traj_ids["future_start"]) | (ids == traj_ids["future_pad"])
    forbidden |= (ids >= traj_ids["future_id0"]) & (
        ids < traj_ids["future_id0"] + model.config.future_vocab_size
    )
    if forbidden.any():
        raise ValueError("Reference trajectory tokens cannot enter generated reasoning")
    seed = sample_seed(sample_id)
    torch.manual_seed(seed)
    if ids.is_cuda:
        torch.cuda.manual_seed_all(seed)
    kin = history_features(observed["ego_history_xyz"])
    forced_routes = forced_routes or {}
    if set(forced_routes) - {"stage1", "stage2"} or (forced_routes and controller is None):
        raise ValueError("Forced routes require a Cosmos3-Edge controller and known stages")
    features = {}
    if controller is not None:
        features["stage1"] = stage1_features(model, observed, controller)
        if "stage1" in forced_routes:
            controller.select("stage1", *forced_routes["stage1"])
        else:
            controller.route("stage1", features["stage1"], top_k)
    pool = _ContextPool(mask)
    hook = model.get_submodule(architecture["context_norm"]).register_forward_hook(pool)
    sample_actions = model._sample_actions
    action_calls = 0

    def routed_actions(_model, *args, **kwargs):
        nonlocal action_calls
        action_calls += 1
        if action_calls != 1:
            raise ValueError("One clip must invoke native Cosmos3-Edge diffusion exactly one time")
        attention = kwargs.get("attention_mask", args[3] if len(args) > 3 else None)
        prefix = kwargs.get("prefix_length", args[1] if len(args) > 1 else None)
        visible_tokens = None
        if attention is not None:
            if attention.ndim == 4:
                visible_tokens = int(attention[0, 0, 0, :prefix].eq(0).sum())
            elif attention.ndim == 2:
                visible_tokens = int(attention[0, :prefix].ne(0).sum())
            else:
                raise ValueError("Unexpected native Cosmos3-Edge expert attention mask")
        features["stage2"] = pool.features(kin, visible_tokens)
        if controller is not None:
            if "stage2" in forced_routes:
                controller.select("stage2", *forced_routes["stage2"])
            else:
                controller.route("stage2", features["stage2"], top_k)
        return sample_actions(*args, **kwargs)

    if native_sampler is None:
        from alpamayo2_edge.models.alpamayo2_edge import Alpamayo2Edge

        native_sampler = Alpamayo2Edge.sample_trajectories_from_data
    generator = torch.Generator(device=ids.device).manual_seed(seed + 7)
    try:
        with (
            torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=ids.is_cuda),
            _temporary_method(model, "_sample_actions", routed_actions),
            shared_greedy_context(model) if mode == "matched_greedy" else nullcontext(),
        ):
            xyz, rotations, _, extra = native_sampler(
                model,
                data=observed,
                num_traj_samples=6,
                num_traj_sets=1,
                top_p=0.98,
                top_k=None,
                temperature=0.6,
                max_generation_length=256,
                diffusion_kwargs={"generator": generator, "inference_step": 10},
                return_extra=True,
            )
    finally:
        hook.remove()
    if xyz.shape != (1, 1, 6, 64, 3) or rotations.shape != (1, 1, 6, 64, 3, 3):
        raise ValueError("Native Cosmos3-Edge returned incomplete candidate/pose geometry")
    if not torch.isfinite(xyz).all() or not torch.isfinite(rotations).all() or action_calls != 1:
        raise ValueError(
            "Native Cosmos3-Edge prediction failed; no samples may be silently filtered"
        )
    trace = dict(sample_id=sample_id, seed=seed, diffusion_seed=seed + 7, protocol=protocol)
    if controller is not None:
        trace["domains"] = list(controller.domains)
        trace["routes"] = {
            tier: {"indices": list(indices), "weights": weights.detach().float().cpu().tolist()}
            for tier, (indices, weights) in controller.routes.items()
        }
    return dict(
        pred_xyz=xyz,
        pred_rot=rotations,
        extra=extra,
        trace=trace,
        features={key: value.detach().float().cpu() for key, value in features.items()},
    )


def to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(to_device(item, device) for item in value)
    return value


@torch.inference_mode()
def evaluate_dataset(
    model, dataset, collate_fn, *, controller=None, mode="matched_greedy", top_k=2, device="cuda"
):
    """Score the entire explicit population using shared best-of-six XY minADE."""
    from .metrics import MINADE_PROTOCOL, minade_5s

    identities = list(dataset.sample_ids)
    if not identities or len(identities) != len(set(identities)) or len(identities) != len(dataset):
        raise ValueError("Evaluation requires a nonempty unique exact cohort")
    if not dataset.generation:
        raise ValueError("Evaluation dataset must build fresh generation prompts")
    values, routes = [], []
    for index, sample_id in enumerate(identities):
        sample = dataset[index]
        if sample["sample_id"] != sample_id:
            raise ValueError("Cosmos3-Edge dataset substituted an evaluation identity")
        batch = to_device(collate_fn([sample]), device)
        result = predict_native(model, batch, sample_id, controller, mode=mode, top_k=top_k)
        target = batch.get("traj_data", batch)["ego_future_xyz"]
        if target.shape == (1, 1, 64, 3):
            target = target[:, -1]
        value = minade_5s(result["pred_xyz"], target)
        if value.numel() != 1 or not torch.isfinite(value).all():
            raise ValueError("Expected one finite score per Cosmos3-Edge sample")
        values.append(float(value))
        routes.append(result["trace"].get("routes", {}))
    return dict(
        metric_protocol=MINADE_PROTOCOL,
        inference_protocol=inference_protocol(mode),
        manifest=dataset.manifest,
        split=dataset.split,
        sample_ids=identities,
        cohort_sha256=hashlib.sha256(
            json.dumps(identities, separators=(",", ":")).encode()
        ).hexdigest(),
        expected=len(identities),
        scored=len(values),
        generation_failures=0,
        **{"metric/min_ade/by_t=5.0": sum(values) / len(values)},
        per_sample_minade=values,
        routes=routes,
    )
