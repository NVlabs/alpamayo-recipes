# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build per-domain configs for the requested canonical native Cosmos3-Edge SFT trainer."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

from .training import (
    checkpoint_identity,
    file_sha256,
    native_runtime_paths,
    verify_expert_checkpoint,
)

NATIVE_MODEL = (
    "alpamayo2edge_sft.models.trainable_alpamayo2_edge.TrainableAlpamayo2Edge.from_pretrained"
)
DATA_FACTORY = "alpamayo2edge_moe.data.build_dataset"


def ordered_domains(domains):
    from .architecture import validate_domains

    if not isinstance(domains, (list, tuple)):
        raise ValueError("Provide a nonempty ordered domain list with safe names")
    return list(validate_domains(domains))


def _bind(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError("Missing frozen training input: " + str(path))
    return {"path": str(path), "sha256": file_sha256(path)}


def _runtime_roots(recipe, inference):
    package = Path(__file__).resolve().parent
    return {"native_recipe": recipe, "native_inference": inference, "edge_moe": package}


def _transformer_module_path(module):
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError, AttributeError):
        return None
    return Path(spec.origin).resolve() if spec is not None and spec.origin else None


def _runtime_bindings(recipe, inference, *, diagnostic_only):
    """Freeze complete Python trees, including the reader/packing dependencies.

    Resolve the installed Cosmos3-Edge Transformers modules without loading model weights.
    Missing Transformers code is permissible only in a diagnostic config and is
    explicit in its coverage metadata; production requires both modules.
    """
    paths, roots = set(), _runtime_roots(recipe, inference)
    for name, root in roots.items():
        root = Path(root).resolve()
        if not root.is_dir():
            raise ValueError("Missing native runtime package: " + name)
        members = {
            path.resolve()
            for path in root.rglob("*.py")
            if not {"tests", "__pycache__"} & set(path.relative_to(root).parts)
            and not path.name.startswith("test_")
            and path.name != "conftest.py"
        }
        if not members:
            raise ValueError("Empty native runtime package: " + name)
        paths.update(members)
    modules = (
        "transformers.models.cosmos3_edge.modeling_cosmos3_edge",
        "transformers.models.cosmos3_edge.configuration_cosmos3_edge",
    )
    missing, resolved = [], {}
    for module in modules:
        path = _transformer_module_path(module)
        if path is None or not path.is_file():
            missing.append(module)
        else:
            paths.add(path)
            resolved[module] = str(path)
    if missing and not diagnostic_only:
        raise ValueError(
            "Production Cosmos3-Edge runtime modules are unavailable: " + ", ".join(missing)
        )
    policy = {
        "version": "edge_python_runtime_sources_v2",
        "package_roots": {name: str(Path(root).resolve()) for name, root in roots.items()},
        "transformers_modules": resolved,
        "missing_transformers_modules": missing,
        "complete": not missing,
        "excluded": ["tests/", "__pycache__/", "test_*.py", "conftest.py"],
    }
    return [_bind(path) for path in sorted(paths)], policy


def make_training_config(
    domain,
    dataset,
    base_checkpoint,
    output_dir,
    *,
    domains=None,
    reasoning=True,
    parent_checkpoint=None,
    diagnostic_only=False,
    recipe_root=None,
    inference_root=None,
    trainer_overrides=None,
    loss_weights=None,
    lm_token_loss_weights=None,
):
    """Resolve one domain's complete joint-SFT config and immutable input lineage.

    This creates no dataset index or job. Native `train_hf` consumes the result;
    call write_training_provenance only after native training completes.
    """
    order = ordered_domains(domains if domains is not None else [domain])
    if domain not in order:
        raise ValueError("Domain is absent from the ordered expert list")
    if type(reasoning) is not bool or type(diagnostic_only) is not bool:
        raise ValueError("reasoning/diagnostic_only must be explicit booleans")
    if dataset.get("navigation") or dataset.get("nav_enabled"):
        raise ValueError("Navigation is disabled for this trajectory-only recipe")
    if reasoning and not dataset.get("train_labels"):
        raise ValueError("Reasoning SFT requires exactly aligned reviewed CoC labels")
    if dataset.get("eval_split", "val") != "val":
        raise ValueError("Native training validation must use val; test remains held out")
    recipe, inference = native_runtime_paths(recipe_root, inference_root)
    base = checkpoint_identity(base_checkpoint)
    parent_path = Path(parent_checkpoint or base_checkpoint).resolve()
    parent = (
        base
        if parent_path == Path(base_checkpoint).resolve()
        else verify_expert_checkpoint(
            parent_path, domain, base_checkpoint, diagnostic_only=diagnostic_only
        )["identity"]
    )
    output = Path(output_dir).resolve()
    if output == parent_path or output == Path(base_checkpoint).resolve():
        raise ValueError("Training output must be separate from source checkpoints")
    inputs = [_bind(dataset[name]) for name in ("train_manifest", "eval_manifest")]
    if reasoning:
        inputs.append(_bind(dataset["train_labels"]))
    if inputs[0]["path"] == inputs[1]["path"]:
        raise ValueError("Use separate train and validation manifests")
    from .prepared_dataset import validate_training_manifests

    validate_training_manifests(dataset["train_manifest"], dataset["eval_manifest"])
    inputs[0]["role"], inputs[1]["role"] = "train", "validation"
    native_sources, native_source_policy = _runtime_bindings(
        recipe, inference, diagnostic_only=diagnostic_only
    )
    trainer = {
        "seed": 42,
        "data_seed": 42,
        "independent_dp_rng": True,
        "output_dir": str(output),
        "resume_from_checkpoint": None,
        "max_steps": -1,
        "num_train_epochs": 3,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "learning_rate": 3.5e-6,
        "lr_multiplier": {"vlm.model.visual": 0.1, "vlm.model.projector": 0.1, "expert": 4.0},
        "weight_decay": 0.1,
        "adam_beta1": 0.9,
        "adam_beta2": 0.95,
        "adam_epsilon": 1e-8,
        "max_grad_norm": 1.0,
        "gradient_norm_algorithm": "auto",
        "warmup_steps": 0.04,
        "lr_scheduler_type": "cosine_with_min_lr",
        "lr_scheduler_kwargs": {"min_lr_rate": 0.01},
        "optim": "adamw_torch_fused",
        "bf16": True,
        "gradient_checkpointing": False,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "deepspeed": str(recipe / "configs/deepspeed/zero3_optimizer_offload.json"),
        "dataloader_num_workers": 32,
        "dataloader_pin_memory": True,
        "dataloader_persistent_workers": True,
        "dataloader_prefetch_factor": 2,
        "remove_unused_columns": False,
        "logging_steps": 5,
        "save_strategy": "epoch",
        "eval_strategy": "epoch",
        "eval_on_start": True,
        "save_total_limit": 3,
        "report_to": "none",
        "run_name": "edge-" + domain,
    }
    trainer.update(copy.deepcopy(trainer_overrides or {}))
    if (
        trainer["output_dir"] != str(output)
        or trainer.get("gradient_checkpointing")
        or trainer.get("remove_unused_columns")
    ):
        raise ValueError("Unsafe native trainer override")
    if trainer.get("resume_from_checkpoint"):
        raise ValueError(
            "Optimizer resume requires a separate verified same-run resume protocol; use full-checkpoint continuation"
        )
    if trainer["dataloader_num_workers"] == 0:
        trainer["dataloader_persistent_workers"] = False
        trainer.pop("dataloader_prefetch_factor", None)

    def ds(split, manifest, labels, reasoning_value):
        return {
            "_target_": DATA_FACTORY,
            "_recursive_": False,
            "manifest": str(Path(manifest).resolve()),
            "other_manifest": str(
                Path(
                    dataset["eval_manifest"] if split == "train" else dataset["train_manifest"]
                ).resolve()
            ),
            "index_path": str(output / "dataset_indexes" / f"{split}.sqlite"),
            "split": split,
            "labels": str(Path(labels).resolve()) if labels else None,
            "reasoning": reasoning_value,
            "generation_mode": False,
        }

    return {
        "seed": 42,
        "paths": {"output_dir": str(output)},
        "data": {
            "train_dataset": ds(
                "train",
                dataset["train_manifest"],
                dataset.get("train_labels") if reasoning else None,
                reasoning,
            ),
            "val_dataset": ds("val", dataset["eval_manifest"], None, False),
            "collator": {
                "_target_": "alpamayo2edge_sft.processor.Alpamayo2EdgeCollator",
                "max_length": 32768,
                "pad_to_fixed_length": False,
            },
        },
        "callbacks": {},
        "evaluate": {
            "mode": "loss",
            "eval_ckpt": None,
            "max_eval_steps": -1,
            "autocast_dtype": "bfloat16",
            "num_traj_samples": 6,
            "num_samples_per_forward": 2,
            "num_traj_sets": 1,
            "top_p": 0.98,
            "temperature": 0.6,
            "max_generation_length": 256,
        },
        "trainer": trainer,
        "model": {
            "_target_": NATIVE_MODEL,
            "pretrained_model_name_or_path": str(parent_path),
            "dtype": "float32",
            "attn_implementation": "sdpa",
            "training_stage": "joint",
            "qk_gradient_layout": False,
            "loss_weights": copy.deepcopy(loss_weights or {"future_traj": 1.0, "others": 1.0}),
            "lm_token_loss_weights": copy.deepcopy(
                lm_token_loss_weights or {"future_traj": 1.0, "text": 0.2}
            ),
            "require_complete_weights": True,
        },
        "edge_provenance": {
            "domain": domain,
            "ordered_domains": order,
            "diagnostic_only": diagnostic_only,
            "reasoning": reasoning,
            "navigation": False,
            "base_checkpoint": str(Path(base_checkpoint).resolve()),
            "base_identity_sha256": base["identity_sha256"],
            "parent_checkpoint": str(parent_path),
            "parent_identity_sha256": parent["identity_sha256"],
            "input_bindings": inputs,
            "native_sources": native_sources,
            "native_source_policy": native_source_policy,
            "training_entry_point": "alpamayo2edge_sft.train_hf",
        },
    }


def write_training_config(path, *args, **kwargs):
    import yaml

    config = make_training_config(*args, **kwargs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    return config


def native_train_command(config_path, *, nproc_per_node=8, recipe_root=None, inference_root=None):
    if type(nproc_per_node) is not int or nproc_per_node < 1:
        raise ValueError("Positive GPU process count required")
    recipe, inference = native_runtime_paths(recipe_root, inference_root)
    config = Path(config_path).resolve()
    package_parent = Path(__file__).resolve().parent.parent
    search = [inference.parent, recipe.parent, recipe.parents[1] / "src", package_parent]
    return {
        "argv": [
            "torchrun",
            f"--nproc_per_node={nproc_per_node}",
            "-m",
            "alpamayo2edge_sft.train_hf",
            "--config-path",
            str(config.parent),
            "--config-name",
            config.stem,
        ],
        "pythonpath": [str(path) for path in search],
    }
