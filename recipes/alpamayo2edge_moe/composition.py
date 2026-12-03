# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build, route and calibrate an actual shared-backbone Edge MoE model.

Checkpoint reads and SVD/model work require a CUDA allocation. No pretrained dense expert
models are retained: only shared weights, factorized cores and small action maps.
"""

from __future__ import annotations

import copy
import json
import random
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .architecture import (
    ARCHITECTURE_VERSION,
    ActionMixture,
    ClipRouter,
    FactorizedLinear,
    describe_config,
    digest,
    joint_factorize,
    module_inventory,
    normalized_selection,
    validate_domains,
)

CALIBRATION_SCHEDULE_VERSION = "edge_dynamic_domain_round_robin_v1"


class CheckpointReader:
    """Bounded tensor access; filesystem identities detect concurrent mutation."""

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        config_path = self.directory / "config.json"
        config_identity = self.file_identity(config_path)
        self.config = json.loads(config_path.read_text())
        index = self.directory / "model.safetensors.index.json"
        index_identity = self.file_identity(index) if index.is_file() else None
        if index_identity is not None:
            self.mapping = json.loads(index.read_text())["weight_map"]
        else:
            from safetensors import safe_open

            with safe_open(
                self.directory / "model.safetensors", framework="pt", device="cpu"
            ) as stream:
                self.mapping = {key: "model.safetensors" for key in stream.keys()}
        if not self.mapping:
            raise ValueError("Checkpoint has no tensor index")
        for relative in set(self.mapping.values()):
            path = self.directory / relative
            if (
                Path(relative).is_absolute()
                or ".." in Path(relative).parts
                or self.directory not in path.resolve().parents
            ):
                raise ValueError("Checkpoint shard escapes its directory")
        self.identity = self.snapshot()
        if self.identity["files"]["config.json"] != config_identity or (
            index_identity is not None and self.identity["files"].get(index.name) != index_identity
        ):
            raise ValueError("Source checkpoint changed during configuration read")

    @staticmethod
    def file_identity(path):
        stat = path.stat()
        return {
            key: getattr(stat, key) for key in ("st_size", "st_mtime_ns", "st_ctime_ns", "st_ino")
        }

    def snapshot(self):
        paths = sorted({"config.json", *self.mapping.values()})
        if (self.directory / "model.safetensors.index.json").exists():
            paths.append("model.safetensors.index.json")
        return dict(
            directory=str(self.directory),
            config_digest=digest(json.loads((self.directory / "config.json").read_text())),
            files={name: self.file_identity(self.directory / name) for name in paths},
        )

    def get(self, key):
        from safetensors import safe_open

        if key not in self.mapping:
            raise ValueError(f"Checkpoint is missing tensor: {key}")
        with safe_open(self.directory / self.mapping[key], framework="pt", device="cpu") as stream:
            return stream.get_tensor(key)

    def verify(self):
        if self.snapshot() != self.identity:
            raise ValueError("Source checkpoint changed during composition")


def tensor_digest(value):
    """Bind numerical tensor contents across BF16 checkpoint / FP32 model loading."""
    import hashlib

    value = value.detach().cpu().contiguous()
    if value.is_floating_point():
        value = value.float()
    header = json.dumps(
        {"shape": list(value.shape), "dtype": str(value.dtype)}, sort_keys=True
    ).encode()
    h = hashlib.sha256(header)
    h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def build_banks(model, base_reader, expert_readers, *, rank=256, provenance, device="cpu"):
    """Factor compatible native Cosmos3-Edge checkpoints; bind every source/config/tensor."""
    domains = validate_domains(tuple(expert_readers))
    slots = (*domains, "base")
    if (
        not isinstance(provenance, dict)
        or not isinstance(provenance.get("freeze_fingerprint"), str)
        or not provenance["freeze_fingerprint"]
    ):
        raise ValueError("Composition must identify its frozen training/evaluation population")
    architecture = describe_config(model.config, domains)
    routed = module_inventory(model)
    state = model.state_dict()
    readers = {"base": base_reader, **expert_readers}
    for name, reader in readers.items():
        if describe_config(reader.config, domains) != architecture:
            raise ValueError(
                f"{name} checkpoint inference configuration differs from native Cosmos3-Edge architecture"
            )
        if set(reader.mapping) != set(state):
            raise ValueError(
                f"{name} checkpoint tensor coverage differs from native Cosmos3-Edge architecture"
            )
    factors, shared, actions, base_hashes = {}, {}, {}, {}
    action_prefixes = ("expert.action_in_proj.", "expert.action_out_proj.")
    for key, target in state.items():
        base = base_reader.get(key)
        if base.shape != target.shape or tensor_digest(base) != tensor_digest(target):
            raise ValueError(f"Model is not the declared numerical base checkpoint: {key}")
        base_hashes[key] = tensor_digest(base)
        values = [expert_readers[name].get(key) for name in domains]
        if any(
            value.shape != base.shape or not torch.isfinite(value).all()
            for value in [base, *values]
        ):
            raise ValueError(f"Nonfinite or incompatible source weights: {key}")
        module = key.removesuffix(".weight") if key.endswith(".weight") else None
        if key.startswith(action_prefixes):
            actions[key] = torch.stack([*values, base]).cpu()
        elif module in routed:
            differences = [
                value.to(device=device, dtype=torch.float32)
                - base.to(device=device, dtype=torch.float32)
                for value in values
            ]
            left, right, cores, coverage = joint_factorize(differences, rank)
            factors[module] = dict(
                tier=routed[module],
                left=left.cpu(),
                right=right.cpu(),
                cores=cores.cpu(),
                coverage=coverage,
            )
        elif key.startswith(("vlm.", "expert.")):
            if base.is_floating_point():
                shared[key] = (
                    torch.stack([value.float() for value in values]).mean(0).to(target.dtype).cpu()
                )
            elif all(torch.equal(base, value) for value in values):
                shared[key] = base.clone().cpu()
            else:
                raise ValueError(
                    f"Changed nonfloating shared tensor has no averaging policy: {key}"
                )
        elif not all(torch.equal(base, value) for value in values):
            raise ValueError(f"Changed source tensor has no explicit composition policy: {key}")
    for reader in readers.values():
        reader.verify()
    artifact = dict(
        version=ARCHITECTURE_VERSION,
        architecture=architecture,
        parameter_shapes={key: list(value.shape) for key, value in state.items()},
        base_tensor_sha256=base_hashes,
        source_experts=list(domains),
        slots=list(slots),
        provenance=copy.deepcopy(provenance),
        checkpoint_sources={
            name: copy.deepcopy(reader.identity) for name, reader in readers.items()
        },
        source_config_sha256={name: digest(reader.config) for name, reader in readers.items()},
        factors=factors,
        shared=shared,
        actions=actions,
        policy={
            "nonrouted": "shared_source_mean",
            "routed": "base_plus_shared_U_domain_C_shared_Vt",
            "action_projections": "small_native_function_mixture",
            "base_slot": "zero_delta_shared_assembly",
            "base_slot_is_untouched_native_base": False,
            "dense_expert_training": "native_cosmos3_edge_joint_objective_bound_by_provenance",
            "conditioning": "must_match_versioned_training_and_calibration_protocol",
        },
    )

    artifact["bank_sha256"] = bank_digest(artifact)
    return artifact


def bank_digest(artifact):
    """Bind the exact assembly tensors, including immutable left/right bases."""

    def describe(value):
        if isinstance(value, torch.Tensor):
            return tensor_digest(value)
        if isinstance(value, dict):
            return {key: describe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [describe(item) for item in value]
        return value

    return digest({key: describe(artifact[key]) for key in ("factors", "shared", "actions")})


class EdgeController(nn.Module):
    def __init__(self, model, routes, factors, actions, artifact):
        super().__init__()
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "factors", factors)
        object.__setattr__(self, "actions", actions)
        self.routes = routes
        self.metadata = {
            key: copy.deepcopy(artifact[key])
            for key in (
                "version",
                "architecture",
                "source_experts",
                "slots",
                "provenance",
                "policy",
                "source_config_sha256",
                "checkpoint_sources",
                "base_tensor_sha256",
                "bank_sha256",
            )
        }
        self.domains = validate_domains(artifact["source_experts"])
        self.slots = (*self.domains, "base")
        self.base_slot = len(self.domains)
        self.feature_dim = (
            artifact["architecture"]["text_width"]
            + artifact["architecture"]["kinematic_feature_dim"]
        )
        self.stage1_router = ClipRouter(self.feature_dim, len(self.slots))
        self.stage2_router = ClipRouter(self.feature_dim, len(self.slots))
        self.routers_fitted = {"stage1": False, "stage2": False}

    def select(self, tier, indices, weights):
        if tier not in self.routes:
            raise ValueError("Unknown Edge routing tier")
        self.routes[tier] = normalized_selection(indices, weights, len(self.slots))

    def route(self, tier, features, top_k=2):
        if not self.routers_fitted.get(tier):
            raise ValueError(f"{tier} router has not been fitted and validated")
        router = getattr(self, tier + "_router")
        selection = router.select(features.to(router.mean.device), top_k)
        self.routes[tier] = selection
        return selection

    def calibration_parameters(self, *, include_actions=True):
        parameters = []
        for module in self.factors.values():
            module.cores.requires_grad_(True)
            parameters.append(module.cores)
        if include_actions:
            for mixture in self.actions.values():
                for module in mixture.copies[:-1]:
                    module.requires_grad_(True)
                    parameters.extend(module.parameters())
        return parameters

    @contextmanager
    def native_joint_precision(self):
        """Retain the native joint-SFT RMSNorm gradient rule inside action copies."""
        from alpamayo2edge_sft.models.action_precision import joint_sft_action_precision

        with ExitStack() as stack:
            for module in self.actions["expert.action_in_proj"].copies:
                stack.enter_context(joint_sft_action_precision(module))
            yield

    def calibration_state(self):
        return dict(
            cores={
                name: module.cores.detach().cpu().clone() for name, module in self.factors.items()
            },
            actions={
                name: copy.deepcopy(module.state_dict()) for name, module in self.actions.items()
            },
            routers=copy.deepcopy(self.state_dict()),
            routers_fitted=dict(self.routers_fitted),
            metadata=self.metadata,
        )

    def restore_calibration(self, state):
        if (
            state["metadata"] != self.metadata
            or set(state["cores"]) != set(self.factors)
            or set(state["actions"]) != set(self.actions)
        ):
            raise ValueError("Calibration belongs to a different Edge assembly")
        if set(state["routers_fitted"]) != {"stage1", "stage2"} or any(
            type(value) is not bool for value in state["routers_fitted"].values()
        ):
            raise ValueError("Invalid router fitting status")
        for mapping in [state["routers"], *state["actions"].values()]:
            if any(not torch.isfinite(value).all() for value in mapping.values()):
                raise ValueError("Nonfinite calibration artifact")
        with torch.no_grad():
            for name, value in state["cores"].items():
                if value.shape != self.factors[name].cores.shape or not torch.isfinite(value).all():
                    raise ValueError("Invalid calibrated core")
                self.factors[name].cores.copy_(value)
            for name, value in state["actions"].items():
                self.actions[name].load_state_dict(value, strict=True)
        self.load_state_dict(state["routers"], strict=True)
        self.routers_fitted = dict(state["routers_fitted"])


def install_banks(model, artifact):
    """Validate full coverage and base identity before replacing Cosmos3-Edge modules."""
    if artifact.get("bank_sha256") != bank_digest(artifact):
        raise ValueError("Factor-bank tensor fingerprint mismatch")
    domains = validate_domains(artifact.get("source_experts", ()))
    slots = (*domains, "base")
    if artifact.get("version") != ARCHITECTURE_VERSION or artifact.get("slots") != list(slots):
        raise ValueError("Incompatible Cosmos3-Edge composition version/source pool")
    if describe_config(model.config, domains) != artifact["architecture"]:
        raise ValueError("Cosmos3-Edge checkpoint configuration differs from composition")
    if (
        artifact.get("policy", {}).get("nonrouted") != "shared_source_mean"
        or artifact["policy"].get("base_slot") != "zero_delta_shared_assembly"
        or artifact["policy"].get("base_slot_is_untouched_native_base") is not False
    ):
        raise ValueError("Unrecognized nonrouted/base-slot policy")
    if set(artifact.get("checkpoint_sources", {})) != {"base", *domains} or set(
        artifact.get("source_config_sha256", {})
    ) != {"base", *domains}:
        raise ValueError("Incomplete source configuration binding")
    for name in ("base", *domains):
        fingerprint = artifact["source_config_sha256"][name]
        if (
            not isinstance(fingerprint, str)
            or len(fingerprint) != 64
            or artifact["checkpoint_sources"][name].get("config_digest") != fingerprint
        ):
            raise ValueError("Source configuration fingerprint differs from source identity")
    state, routed = model.state_dict(), module_inventory(model)
    if {key: list(value.shape) for key, value in state.items()} != artifact[
        "parameter_shapes"
    ] or set(routed) != set(artifact["factors"]):
        raise ValueError("Cosmos3-Edge model or factor coverage differs from composition")
    if set(artifact.get("base_tensor_sha256", {})) != set(state):
        raise ValueError("Incomplete numerical base identity")
    for key, value in state.items():
        if tensor_digest(value) != artifact["base_tensor_sha256"][key]:
            raise ValueError(f"Installation model differs from the declared numerical base: {key}")
    action_keys = {
        key
        for key in state
        if key.startswith(("expert.action_in_proj.", "expert.action_out_proj."))
    }
    factor_keys = {name + ".weight" for name in routed}
    shared_keys = (
        {key for key in state if key.startswith(("vlm.", "expert."))} - action_keys - factor_keys
    )
    if set(artifact["actions"]) != action_keys or set(artifact["shared"]) != shared_keys:
        raise ValueError("Composition omits native shared/action tensors")
    for key, value in artifact["shared"].items():
        if value.shape != state[key].shape or not torch.isfinite(value).all():
            raise ValueError(f"Invalid shared tensor: {key}")
    for key, value in artifact["actions"].items():
        if tuple(value.shape) != (len(slots), *state[key].shape) or not torch.isfinite(value).all():
            raise ValueError(f"Invalid action tensor: {key}")
    for name, tier in routed.items():
        item, base = artifact["factors"][name], model.get_submodule(name)
        left, right, cores = item["left"], item["right"], item["cores"]
        if (
            item["tier"] != tier
            or left.ndim != 2
            or right.ndim != 2
            or left.shape[0] != base.out_features
            or right.shape[0] != base.in_features
            or min(left.shape[1], right.shape[1]) < 1
            or cores.shape != (len(domains), left.shape[1], right.shape[1])
            or not all(torch.isfinite(x).all() for x in (left, right, cores))
        ):
            raise ValueError(f"Invalid factor coverage/geometry: {name}")
    routes = {
        tier: normalized_selection([len(domains)], torch.ones(1), len(slots))
        for tier in ("stage1", "stage2")
    }
    wrappers, actions = {}, {}
    for name, tier in routed.items():
        item, base = artifact["factors"][name], model.get_submodule(name)
        wrappers[name] = FactorizedLinear(
            base,
            item["left"].to(base.weight.device),
            item["right"].to(base.weight.device),
            item["cores"].to(base.weight.device),
            routes,
            tier,
            num_experts=len(domains),
        )
    for name in ("expert.action_in_proj", "expert.action_out_proj"):
        copies = [copy.deepcopy(model.get_submodule(name)) for _ in slots]
        for i, module in enumerate(copies):
            mapping = {
                key[len(name) + 1 :]: value[i]
                for key, value in artifact["actions"].items()
                if key.startswith(name + ".")
            }
            module.load_state_dict(mapping, strict=True)
        actions[name] = ActionMixture(copies, routes)
    model.requires_grad_(False)
    with torch.no_grad():
        for key, value in artifact["shared"].items():
            state[key].copy_(value)
    for name, module in {**wrappers, **actions}.items():
        parent, attribute = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), attribute, module)
    return EdgeController(model, routes, wrappers, actions, artifact)


def fit_router(
    controller,
    tier,
    features,
    oracle_losses,
    fit_indices,
    validation_indices,
    groups,
    *,
    steps=300,
    learning_rate=1e-3,
    temperature=1.0,
):
    """Fit normalization/router only on fitting proxies; select on held-out groups."""
    fit, val = list(fit_indices), list(validation_indices)
    if not fit or not val or set(fit) & set(val) or len(set(fit + val)) != len(fit + val):
        raise ValueError("Router fit/validation indices must be nonempty, unique and disjoint")
    if len(groups) != len(features) or {groups[i] for i in fit} & {groups[i] for i in val}:
        raise ValueError("Router fitting and validation must use distinct source groups")
    if (
        oracle_losses.shape != (len(features), len(controller.slots))
        or not torch.isfinite(oracle_losses).all()
        or temperature <= 0
        or steps < 1
    ):
        raise ValueError("Expected finite source/base oracle scores")
    router = getattr(controller, tier + "_router").to(features.device)
    with torch.no_grad():
        router.mean.copy_(features[fit].float().mean(0))
        router.scale.copy_(features[fit].float().std(0, unbiased=False).clamp_min(1e-6))
    targets = (-oracle_losses.float() / temperature).softmax(-1)
    optimizer = torch.optim.AdamW(router.parameters(), lr=learning_rate)
    best, selected = float("inf"), None
    for _ in range(steps):
        router.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.kl_div(router(features[fit]).log_softmax(-1), targets[fit], reduction="batchmean")
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite router fitting loss")
        loss.backward()
        optimizer.step()
        router.eval()
        with torch.no_grad():
            validation = float(
                F.kl_div(router(features[val]).log_softmax(-1), targets[val], reduction="batchmean")
            )
        if validation < best:
            best, selected = validation, copy.deepcopy(router.state_dict())
    if selected is None:
        raise ValueError("Router fit has no finite held-out selection")
    router.load_state_dict(selected)
    router.eval()
    controller.routers_fitted[tier] = True
    return dict(
        held_out_kl=best,
        fitting_count=len(fit),
        validation_count=len(val),
        fitting_groups=sorted(set(groups[i] for i in fit)),
        validation_groups=sorted(set(groups[i] for i in val)),
    )


def calibration_schedule(fit_batches, *, steps, seed=0, domains=None):
    """Balance source domains, shuffling each source only after its pool is exhausted.

    Canonical frozen identities make the schedule independent of manifest order.
    Independent per-domain generators are unaffected by per-sample model RNG seeding.
    """
    fit_batches = list(fit_batches)
    domains = validate_domains(
        domains if domains is not None else sorted({row["dom"] for row in fit_batches})
    )
    if type(steps) is not int or steps < len(domains) or type(seed) is not int:
        raise ValueError("Calibration needs an integer seed and at least one all-source round")
    pools = {domain: [] for domain in domains}
    identities = set()
    for row in fit_batches:
        domain, sample_id = row.get("dom"), row.get("frozen_sample_id")
        if domain not in pools:
            raise ValueError(f"Unknown calibration source domain: {domain!r}")
        if not isinstance(sample_id, str) or not sample_id or sample_id in identities:
            raise ValueError("Calibration requires unique nonempty frozen sample identities")
        identities.add(sample_id)
        pools[domain].append(row)
    if any(not pool for pool in pools.values()):
        raise ValueError("Calibration fitting requires all declared source domains")
    for pool in pools.values():
        pool.sort(key=lambda row: row["frozen_sample_id"])
    generators = {domain: random.Random(f"{seed}:{domain}") for domain in domains}
    queues, positions = {domain: [] for domain in domains}, dict.fromkeys(domains, 0)
    schedule = []
    for step in range(steps):
        domain = domains[step % len(domains)]
        if positions[domain] == len(queues[domain]):
            queues[domain] = pools[domain].copy()
            generators[domain].shuffle(queues[domain])
            positions[domain] = 0
        schedule.append(queues[domain][positions[domain]])
        positions[domain] += 1
    return schedule


def calibrate_cores(
    controller,
    fit_batches,
    validation_batches,
    loss_fn,
    *,
    steps=100,
    learning_rate=1e-5,
    include_actions=True,
    schedule_seed=0,
):
    """Optimize only small cores/action maps using a caller's native SFT loss.

    Batches expose dom, frozen_sample_id, group_id and split=train.
    loss_fn(controller,batch) sets explicit observed-input routes and returns a
    differentiable native loss. Validation still runs after every update; only
    completed all-source rounds are eligible for checkpoint selection.
    Generated-reasoning or trajectory-only conditioning must be recorded by the
    caller; this helper never substitutes targets for routing features.
    """
    domains = controller.domains
    fit, val = list(fit_batches), list(validation_batches)
    if not fit or not val or any(row.get("split") != "train" for row in [*fit, *val]):
        raise ValueError("Core calibration requires nonempty training-only fit/held-out proxies")
    if {row["group_id"] for row in fit} & {row["group_id"] for row in val}:
        raise ValueError("Core calibration source groups overlap")
    schedule = calibration_schedule(fit, steps=steps, seed=schedule_seed, domains=domains)
    if {row.get("dom") for row in val} != set(domains):
        raise ValueError("Calibration validation requires exactly the declared source domains")
    identities = [row.get("frozen_sample_id") for row in [*fit, *val]]
    if any(not isinstance(value, str) or not value for value in identities) or len(
        set(identities)
    ) != len(identities):
        raise ValueError(
            "Calibration fit/validation frozen sample identities must be unique and disjoint"
        )
    parameters = controller.calibration_parameters(include_actions=include_actions)
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate)
    best, selected = float("inf"), None
    update_counts = dict.fromkeys(domains, 0)
    selected_step, selected_counts = None, None
    try:
        for step, row in enumerate(schedule, start=1):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(controller, row)
            if loss.ndim != 0 or not torch.isfinite(loss):
                raise ValueError("Native core-calibration loss must be a finite scalar")
            loss.backward()
            gradients = [p.grad for p in parameters if p.grad is not None]
            if not gradients or not all(torch.isfinite(value).all() for value in gradients):
                raise ValueError("Core calibration produced no finite parameter gradients")
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            update_counts[row["dom"]] += 1
            with torch.no_grad():
                losses = torch.stack([loss_fn(controller, row).float() for row in val])
                score = float(losses.mean())
            if step % len(domains) == 0 and torch.isfinite(losses).all() and score < best:
                best, selected = score, controller.calibration_state()
                selected_step, selected_counts = step, update_counts.copy()
            if step == len(domains) or step % 25 == 0 or step == steps:
                print(
                    json.dumps(
                        dict(
                            event="calibration_progress",
                            step=step,
                            steps=steps,
                            domain_update_counts=update_counts,
                            held_out_loss=score,
                            selected_step=selected_step,
                        ),
                        sort_keys=True,
                    ),
                    flush=True,
                )
        if selected is None:
            raise ValueError("Core calibration has no finite held-out selection")
        controller.restore_calibration(selected)
    finally:
        for parameter in parameters:
            parameter.requires_grad_(False)
    return dict(
        held_out_loss=best,
        steps=steps,
        fitting_count=len(fit),
        validation_count=len(val),
        schedule_version=CALIBRATION_SCHEDULE_VERSION,
        schedule_seed=schedule_seed,
        domain_update_counts=update_counts,
        selected_step=selected_step,
        selected_domain_update_counts=selected_counts,
        selection_policy="best_held_out_loss_after_complete_all_source_round",
        optimizer_scope="source_small_cores_and_optional_source_action_maps; base_slot_frozen",
    )
