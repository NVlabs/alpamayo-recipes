# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical Cosmos3-Edge SFT loading and content-bound expert checkpoint provenance.

Structural file validation is separate from strict native model loading. A smoke
checkpoint may support a diagnostic composition test; it is never a trained
domain expert. No loader silently accepts a different inference implementation.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import shutil
import struct
import sys
from pathlib import Path

SCHEMA = "edge_sft_provenance_v1"
_REQUIRED_ASSETS = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "chat_template.jinja",
)
_DTYPES = {
    "F64": (8, "torch.float64"),
    "F32": (4, "torch.float32"),
    "F16": (2, "torch.float16"),
    "BF16": (2, "torch.bfloat16"),
    "I64": (8, "torch.int64"),
    "I32": (4, "torch.int32"),
    "I16": (2, "torch.int16"),
    "I8": (1, "torch.int8"),
    "U8": (1, "torch.uint8"),
    "BOOL": (1, "torch.bool"),
}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def _read_json(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=_unique_object)


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _fingerprint_config(value):
    if isinstance(value, dict):
        ignored = {
            "_name_or_path",
            "architectures",
            "dtype",
            "torch_dtype",
            "transformers_version",
            "_attn_implementation",
            "_attn_implementation_internal",
        }
        result = {k: _fingerprint_config(v) for k, v in value.items() if k not in ignored}
        if result.get("model_type") == "alpamayo1_expert":
            result["model_type"] = "alpamayo2_edge_expert"
        return result
    if isinstance(value, list):
        return [_fingerprint_config(v) for v in value]
    return value


def edge_backbone_config(checkpoint):
    """Validate released checkpoint exports without importing a GPU runtime."""
    from .architecture import validate_config_targets

    c = _read_json(Path(checkpoint) / "config.json")
    validate_config_targets(c)
    if (
        c.get("vlm_class") != "Cosmos3EdgeForConditionalGeneration"
        or c.get("vlm_config", {}).get("model_type") != "cosmos3_edge"
    ):
        raise ValueError("Expected Cosmos3-Edge backbone, not a Qwen Edge checkpoint")
    if (
        not c.get("enable_expert")
        or c.get("tokens_per_history_traj") != 57
        or c.get("tokens_per_future_traj") != 128
    ):
        raise ValueError(
            "Cosmos3-Edge requires enabled trajectory head and native 57/128 token geometry"
        )
    history = c.get("hist_traj_tokenizer_cfg") or {"pad_origin_at_beginning": False}
    steps = 57 // (4 if history.get("predict_yaw", False) else 3) + (
        not history.get("pad_origin_at_beginning", True)
    )
    if steps != 20 or c.get("history_num_steps", 20) not in (None, 20):
        raise ValueError("Cosmos3-Edge requires native 20 history poses")
    expert = c.get("expert_config", {})
    action = expert.get("action_space_cfg", {})
    if action.get("n_waypoints") != 64 or not math.isclose(
        action.get("dt", 0), 0.1, rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError("Cosmos3-Edge requires 64 future poses at 0.1 seconds")
    text, trajectory = (
        c["vlm_config"].get("text_config", {}),
        expert.get("llm_config", {}),
    )
    if (
        text.get("model_type") != "cosmos3_edge_text"
        or trajectory.get("model_type") != "cosmos3_edge_text"
    ):
        raise ValueError("Both text and trajectory transformers must use Cosmos3-Edge")
    for field in ("num_hidden_layers", "num_key_value_heads", "head_dim"):
        if (
            not isinstance(text.get(field), int)
            or text[field] <= 0
            or text[field] != trajectory.get(field)
        ):
            raise ValueError("Incompatible VLM/trajectory KV geometry: " + field)
    if c.get("qk_gradient_layout", False):
        raise ValueError("Cosmos3-Edge requires qk_gradient_layout=false")
    fields = (
        "vlm_class",
        "vlm_config",
        "expert_config",
        "hist_traj_tokenizer_cfg",
        "future_traj_tokenizer_cfg",
        "history_vocab_size",
        "future_vocab_size",
        "tokens_per_history_traj",
        "tokens_per_future_traj",
        "traj_ids",
        "enable_expert",
    )
    return _fingerprint_config({k: c.get(k) for k in fields})


def _tensor_headers(path):
    with path.open("rb") as stream:
        encoded_length = stream.read(8)
        if len(encoded_length) != 8:
            raise ValueError("Truncated safetensors header: " + str(path))
        length = struct.unpack("<Q", encoded_length)[0]
        if not 2 <= length <= 64 << 20:
            raise ValueError("Invalid safetensors header length")
        header = json.loads(stream.read(length), object_pairs_hook=_unique_object)
    data_size = path.stat().st_size - 8 - length
    intervals = []
    tensors = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
        if (
            dtype not in _DTYPES
            or not isinstance(shape, list)
            or any(type(v) is not int or v < 0 for v in shape)
        ):
            raise ValueError("Unsupported tensor dtype/shape")
        if len(offsets) != 2 or any(type(v) is not int for v in offsets):
            raise ValueError("Invalid tensor byte offsets")
        begin, end = offsets
        if (
            begin < 0
            or end < begin
            or end > data_size
            or end - begin != math.prod(shape) * _DTYPES[dtype][0]
        ):
            raise ValueError("Truncated or malformed tensor payload")
        tensors[name] = {
            "dtype": dtype,
            "shape": shape,
            "file": path.name,
            "offset": 8 + length + begin,
            "bytes": end - begin,
        }
        intervals.append((begin, end))
    cursor = 0
    for begin, end in sorted(intervals):
        if begin != cursor:
            raise ValueError("Overlapping or unbound safetensors payload")
        cursor = end
    if not tensors or cursor != data_size:
        raise ValueError("Missing or trailing unbound safetensors payload")
    return tensors


def verify_complete_weight_files(checkpoint):
    """Validate index/header/payload completeness; strict model-key load is separate."""
    path = Path(checkpoint).resolve()
    index = path / "model.safetensors.index.json"
    single = path / "model.safetensors"
    if index.is_file() == single.is_file():
        raise ValueError("Expected exactly one single or indexed safetensors format")
    if index.is_file():
        weight_map = _read_json(index).get("weight_map", {})
        if not weight_map or any(
            not isinstance(v, str) or Path(v).name != v or not v.endswith(".safetensors")
            for v in weight_map.values()
        ):
            raise ValueError("Invalid or nonlocal weight index")
        files = sorted(set(weight_map.values()))
    else:
        weight_map = None
        files = [single.name]
    tensors = {}
    for name in files:
        part = _tensor_headers(path / name)
        if set(part) & set(tensors):
            raise ValueError("Duplicate tensors across shards")
        tensors.update(part)
    if weight_map is not None and (
        set(weight_map) != set(tensors)
        or any(tensors[k]["file"] != v for k, v in weight_map.items())
    ):
        raise ValueError("Weight index does not match actual tensors")
    if not all(any(k.startswith(prefix) for k in tensors) for prefix in ("vlm.", "expert.")):
        raise ValueError("A full Cosmos3-Edge checkpoint needs both VLM and trajectory tensors")
    return {
        "weight_files": files,
        "index_file": index.name if index.is_file() else None,
        "tensors": tensors,
        "structural_weights_complete": True,
        "strict_model_load_tested": False,
    }


def checkpoint_identity(checkpoint):
    path = Path(checkpoint).resolve()

    def snapshot():
        return {
            p.name: (
                p.stat().st_ino,
                p.stat().st_size,
                p.stat().st_mtime_ns,
                p.stat().st_ctime_ns,
            )
            for p in path.iterdir()
            if p.name in _REQUIRED_ASSETS
            or p.name == "model.safetensors.index.json"
            or p.suffix == ".safetensors"
        }

    before = snapshot()
    backbone = edge_backbone_config(path)
    weights = verify_complete_weight_files(path)
    files = (
        list(_REQUIRED_ASSETS)
        + weights["weight_files"]
        + ([weights["index_file"]] if weights["index_file"] else [])
    )
    for name in files:
        if not (path / name).is_file():
            raise ValueError("Incomplete checkpoint assets: " + name)
    hashes = {name: file_sha256(path / name) for name in sorted(files)}
    if snapshot() != before:
        raise ValueError("Checkpoint changed during identity verification")
    schema = {k: {"shape": v["shape"]} for k, v in weights["tensors"].items()}
    return {
        "schema": "edge_checkpoint_identity_v1",
        "path": str(path),
        "files_sha256": hashes,
        "identity_sha256": _digest(hashes),
        "backbone_sha256": _digest(backbone),
        "tensor_shapes_sha256": _digest(schema),
        "tensor_count": len(schema),
        "structural_weights_complete": True,
        "strict_model_load_tested": False,
    }


def _state_sha256(checkpoint):
    """Reproduce the engineering smoke's state_dict digest directly from weights."""
    path = Path(checkpoint)
    weights = verify_complete_weight_files(path)
    h = hashlib.sha256()
    for name, t in sorted(weights["tensors"].items()):
        h.update(name.encode())
        h.update(_DTYPES[t["dtype"]][1].encode())
        h.update(str(tuple(t["shape"])).encode())
        with (path / t["file"]).open("rb") as stream:
            stream.seek(t["offset"])
            remaining = t["bytes"]
            while remaining:
                block = stream.read(min(8 << 20, remaining))
                if not block:
                    raise ValueError("Truncated checkpoint state")
                h.update(block)
                remaining -= len(block)
    return h.hexdigest()


def native_runtime_paths(recipe_root=None, inference_root=None):
    import importlib.util

    def package_root(name):
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.submodule_search_locations:
            raise ValueError(
                "Install the sibling SFT recipe and released inference package: " + name
            )
        return Path(next(iter(spec.submodule_search_locations))).resolve()

    recipe = Path(recipe_root).resolve() if recipe_root else package_root("alpamayo2edge_sft")
    inference = Path(inference_root).resolve() if inference_root else package_root("alpamayo2_edge")
    if not (recipe / "train_hf.py").is_file() or not (inference / "config.py").is_file():
        raise ValueError(
            "Installed native SFT recipe and Alpamayo2 Edge inference packages are required"
        )
    return recipe, inference


def load_edge_model(checkpoint, *, recipe_root=None, inference_root=None, **kwargs):
    edge_backbone_config(checkpoint)
    verify_complete_weight_files(checkpoint)
    for name, expected in [
        ("require_complete_weights", True),
        ("qk_gradient_layout", False),
        ("ignore_mismatched_sizes", False),
    ]:
        if name in kwargs and kwargs[name] != expected:
            raise ValueError("Unsafe Cosmos3-Edge load override: " + name)
    if kwargs.get("stage1_vlm_checkpoint_path") is not None:
        raise ValueError("Continue joint SFT from a complete checkpoint, never a VLM-only overlay")
    if any(
        kwargs.get(key) is not None for key in ("config", "state_dict", "variant")
    ) or kwargs.get("subfolder"):
        raise ValueError("Selected checkpoint/config cannot be replaced by load-time overrides")
    if kwargs.get("use_safetensors", True) is not True:
        raise ValueError("Cosmos3-Edge requires the validated safetensors weight files")
    recipe, inference = native_runtime_paths(recipe_root, inference_root)
    for search in (recipe.parent, recipe.parents[1] / "src", inference.parent):
        if str(search) not in sys.path:
            sys.path.insert(0, str(search))
    native = importlib.import_module("alpamayo2edge_sft.models.trainable_alpamayo2_edge")
    config_module = importlib.import_module("alpamayo2_edge.config")
    if (
        Path(native.__file__).resolve() != recipe / "models/trainable_alpamayo2_edge.py"
        or Path(config_module.__file__).resolve() != inference / "config.py"
    ):
        raise ValueError(
            "An incompatible cached/native import is active; use a clean canonical runtime"
        )
    kwargs.setdefault("dtype", "float32")
    kwargs.setdefault("attn_implementation", "sdpa")
    kwargs.setdefault("training_stage", "joint")
    kwargs.setdefault("loss_weights", {"future_traj": 1.0, "others": 1.0})
    kwargs.setdefault("lm_token_loss_weights", {"future_traj": 1.0, "text": 0.2})
    kwargs.update(
        require_complete_weights=True,
        qk_gradient_layout=False,
        local_files_only=True,
        use_safetensors=True,
    )
    model = native.TrainableAlpamayo2Edge.from_pretrained(str(Path(checkpoint).resolve()), **kwargs)
    if (
        model.config.vlm_class != "Cosmos3EdgeForConditionalGeneration"
        or model.config.history_num_steps != 20
    ):
        raise ValueError("Native loader returned incompatible Cosmos3-Edge configuration")
    return model


def _same_backbone(identity, base):
    if (
        identity["backbone_sha256"] != base["backbone_sha256"]
        or identity["tensor_shapes_sha256"] != base["tensor_shapes_sha256"]
    ):
        raise ValueError(
            "Expert does not share the exact Cosmos3-Edge backbone/action geometry and tensor shapes"
        )
    for asset in ("tokenizer.json", "processor_config.json", "chat_template.jinja"):
        if identity["files_sha256"][asset] != base["files_sha256"][asset]:
            raise ValueError(
                "Expert tokenizer/processor/template differs from the selected base: " + asset
            )


def _complete_state(state):
    step, maximum = state.get("global_step"), state.get("max_steps")
    if type(step) is not int or type(maximum) is not int or maximum <= 0 or step < maximum:
        raise ValueError("Native training budget is not complete")
    return {"global_step": step, "max_steps": maximum, "epoch": state.get("epoch")}


def _evidence_path(checkpoint, item):
    name = Path(item["relative_path"])
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("Nonlocal training evidence path")
    return checkpoint / name


def _validate_production_evidence(
    config, state, metrics, domain, base_identity_sha256, parent_identity_sha256
):
    """Cross-bind declarations to the configuration actually saved by train_hf."""
    model, provenance = config.get("model", {}), config.get("edge_provenance", {})
    if (
        model.get("_target_")
        != "alpamayo2edge_sft.models.trainable_alpamayo2_edge.TrainableAlpamayo2Edge.from_pretrained"
        or model.get("training_stage") != "joint"
        or model.get("require_complete_weights") is not True
        or model.get("qk_gradient_layout") is not False
    ):
        raise ValueError("Training evidence is not complete native joint Cosmos3-Edge SFT")
    if (
        provenance.get("domain") != domain
        or provenance.get("base_identity_sha256") != base_identity_sha256
        or provenance.get("parent_identity_sha256") != parent_identity_sha256
        or provenance.get("diagnostic_only") is not False
        or provenance.get("navigation") is not False
    ):
        raise ValueError(
            "Production receipt disagrees with its bound training config domain/base/parent"
        )
    if not provenance.get("input_bindings") or not provenance.get("native_sources"):
        raise ValueError("Frozen training input/runtime bindings are missing")
    completed = _complete_state(state)
    if (
        not math.isfinite(metrics.get("train_loss", float("nan")))
        or metrics.get("train_runtime", 0) <= 0
    ):
        raise ValueError("Successful finite native training metrics are missing")
    trainer = config.get("trainer", {})
    if trainer.get("max_steps", -1) > 0:
        if completed["max_steps"] != trainer["max_steps"]:
            raise ValueError("Completed step budget differs from the frozen training config")
    elif not isinstance(completed["epoch"], (int, float)) or completed[
        "epoch"
    ] + 1e-6 < trainer.get("num_train_epochs", float("inf")):
        raise ValueError("Configured epoch budget is not complete")
    return completed


def verify_expert_checkpoint(path, domain, base_checkpoint, diagnostic_only=False):
    if not isinstance(domain, str) or not domain.strip():
        raise ValueError("Explicit domain name required")
    path = Path(path).resolve()
    identity = checkpoint_identity(path)
    base = checkpoint_identity(base_checkpoint)
    _same_backbone(identity, base)
    receipt_path = path / "edge_sft_provenance.json"
    if receipt_path.is_file():
        receipt = _read_json(receipt_path)
        if receipt.get("schema") == "edge_sft_validation_selection_v1":
            from .selection_provenance import verify_selected_expert

            return verify_selected_expert(path, domain, base_checkpoint, identity, base)
        if receipt.get("schema") != SCHEMA or receipt.get("domain") != domain:
            raise ValueError("Wrong domain or unsupported expert provenance")
        if (
            receipt.get("checkpoint_identity_sha256") != identity["identity_sha256"]
            or receipt.get("base_identity_sha256") != base["identity_sha256"]
        ):
            raise ValueError("Checkpoint or source-base provenance does not match")
        if (
            receipt.get("role") != "trained_domain_expert"
            or not receipt.get("training_completed")
            or receipt.get("diagnostic_only")
        ):
            raise ValueError("Receipt does not establish a completed production domain fit")
        for item in receipt["evidence"].values():
            if file_sha256(_evidence_path(path, item)) != item["sha256"]:
                raise ValueError("Training provenance evidence changed")
        state = _read_json(_evidence_path(path, receipt["evidence"]["trainer_state"]))
        import yaml

        config = yaml.safe_load(
            _evidence_path(path, receipt["evidence"]["training_config"]).read_text()
        )
        metrics = _read_json(_evidence_path(path, receipt["evidence"]["training_metrics"]))
        _validate_production_evidence(
            config,
            state,
            metrics,
            domain,
            base["identity_sha256"],
            receipt["parent_identity_sha256"],
        )
        provenance = config["edge_provenance"]
        if (
            receipt.get("input_bindings") != provenance["input_bindings"]
            or receipt.get("native_sources") != provenance["native_sources"]
        ):
            raise ValueError(
                "Production receipt input/runtime bindings differ from training evidence"
            )
        if (
            Path(config["model"]["pretrained_model_name_or_path"]).resolve()
            != Path(receipt["parent_checkpoint"]).resolve()
        ):
            raise ValueError("Production receipt parent path differs from training evidence")
        checkpoint_state = _read_json(path / "trainer_state.json")
        if checkpoint_state.get("global_step") != state.get("global_step"):
            raise ValueError("Selected checkpoint is not the completed native training step")
        return {
            "identity": identity,
            "base_identity": base,
            "provenance": receipt,
            "provenance_sha256": file_sha256(receipt_path),
            "domain": domain,
            "domain_verified": True,
            "trained_expert": True,
            "diagnostic_only": bool(diagnostic_only),
        }
    if not diagnostic_only:
        raise ValueError("Production expert is missing completed edge_sft_provenance.json")
    smoke_path, plan_path = path.parent / "result.json", path.parent / "plan.json"
    smoke, plan = _read_json(smoke_path), _read_json(plan_path)
    if (
        smoke.get("status") != "passed"
        or smoke.get("full_expert_training_complete") is not False
        or smoke.get("checkpoint_role") != "engineering_smoke_only_not_a_trained_expert"
    ):
        raise ValueError(
            "Diagnostic checkpoint lacks an explicitly identified successful engineering smoke"
        )
    if smoke.get("step", {}).get("saved_model_state_sha256") != _state_sha256(path):
        raise ValueError("Diagnostic weights differ from the tested smoke state")
    if not plan.get("source_files_sha256") or any(
        base["files_sha256"].get(name) != sha for name, sha in plan["source_files_sha256"].items()
    ):
        raise ValueError("Diagnostic smoke used a different base checkpoint")
    return {
        "identity": identity,
        "base_identity": base,
        "domain": domain,
        "domain_verified": False,
        "trained_expert": False,
        "diagnostic_only": True,
        "provenance": {
            "smoke_receipt": str(smoke_path),
            "smoke_sha256": file_sha256(smoke_path),
            "plan_sha256": file_sha256(plan_path),
            "role": "engineering_smoke_only_not_a_trained_expert",
        },
    }


def write_training_provenance(
    checkpoint,
    domain,
    base_checkpoint,
    training_output,
    training_config,
    parent_checkpoint=None,
):
    """Call only after native train_hf completes; bind its selected final checkpoint."""
    path, output = Path(checkpoint).resolve(), Path(training_output).resolve()
    config_path = Path(training_config).resolve()
    import yaml

    config = yaml.safe_load(config_path.read_text())
    native_config_path = output / "config.yaml"
    if not native_config_path.is_file() or _digest(
        yaml.safe_load(native_config_path.read_text())
    ) != _digest(config):
        raise ValueError(
            "Supplied training config differs from the actual native Trainer output/config.yaml"
        )
    if (
        config["model"].get("_target_")
        != "alpamayo2edge_sft.models.trainable_alpamayo2_edge.TrainableAlpamayo2Edge.from_pretrained"
        or config["model"].get("training_stage") != "joint"
        or not config["model"].get("require_complete_weights")
        or config["model"].get("qk_gradient_layout") is not False
    ):
        raise ValueError("Expected complete native joint Cosmos3-Edge training configuration")
    if (
        config.get("edge_provenance", {}).get("domain") != domain
        or config.get("edge_provenance", {}).get("diagnostic_only") is not False
    ):
        raise ValueError("Production domain declaration is missing or diagnostic")
    state_path, metrics_path = (
        output / "trainer_state.json",
        output / "train_results.json",
    )
    state, metrics = _read_json(state_path), _read_json(metrics_path)
    completed = _complete_state(state)
    if (
        not math.isfinite(metrics.get("train_loss", float("nan")))
        or metrics.get("train_runtime", 0) <= 0
    ):
        raise ValueError("Successful finite native training metrics are missing")
    if _read_json(path / "trainer_state.json").get("global_step") != completed["global_step"]:
        raise ValueError("Selected checkpoint does not match completed training")
    identity, base = checkpoint_identity(path), checkpoint_identity(base_checkpoint)
    _same_backbone(identity, base)
    provenance = config["edge_provenance"]
    if (
        provenance.get("base_identity_sha256") != base["identity_sha256"]
        or not provenance.get("input_bindings")
        or not provenance.get("native_sources")
    ):
        raise ValueError("Training config lacks frozen source-base/input/runtime provenance")
    for item in provenance["input_bindings"] + provenance["native_sources"]:
        if file_sha256(item["path"]) != item["sha256"]:
            raise ValueError("Training input/runtime changed from the frozen config")
    parent = Path(parent_checkpoint or base_checkpoint).resolve()
    if Path(config["model"]["pretrained_model_name_or_path"]).resolve() != parent:
        raise ValueError("Continuation source differs from the resolved training config")
    parent_identity = checkpoint_identity(parent)
    _same_backbone(parent_identity, base)
    if parent != Path(base_checkpoint).resolve():
        verify_expert_checkpoint(parent, domain, base_checkpoint)
    if parent_identity["identity_sha256"] != provenance.get("parent_identity_sha256"):
        raise ValueError("Continuation checkpoint changed since configuration freeze")
    _validate_production_evidence(
        config,
        state,
        metrics,
        domain,
        base["identity_sha256"],
        parent_identity["identity_sha256"],
    )
    evidence_dir = path / "edge_training_evidence"
    evidence_dir.mkdir(exist_ok=False)
    evidence = {}
    for key, value, filename in [
        ("trainer_state", state_path, "trainer_state.json"),
        ("training_metrics", metrics_path, "train_results.json"),
        ("training_config", native_config_path, "training_config.yaml"),
    ]:
        destination = evidence_dir / filename
        shutil.copyfile(value, destination)
        evidence[key] = {
            "relative_path": str(destination.relative_to(path)),
            "sha256": file_sha256(destination),
        }
    receipt = {
        "schema": SCHEMA,
        "domain": domain,
        "role": "trained_domain_expert",
        "training_completed": True,
        "diagnostic_only": False,
        "checkpoint_identity_sha256": identity["identity_sha256"],
        "base_identity_sha256": base["identity_sha256"],
        "parent_identity_sha256": parent_identity["identity_sha256"],
        "base_checkpoint": str(Path(base_checkpoint).resolve()),
        "parent_checkpoint": str(parent),
        "backbone_sha256": identity["backbone_sha256"],
        "completed_budget": completed,
        "evidence": evidence,
        "input_bindings": provenance["input_bindings"],
        "native_sources": provenance["native_sources"],
        "performance_validated": False,
    }
    with (path / "edge_sft_provenance.json").open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return receipt
