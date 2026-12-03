# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Content-bound provenance for a native SFT checkpoint selected by validation."""

import json
import math
import shutil
from pathlib import Path

from .training import (
    _evidence_path,
    _read_json,
    _same_backbone,
    checkpoint_identity,
    file_sha256,
)

SCHEMA = "edge_sft_validation_selection_v1"


def validate_selection(
    config,
    final,
    metrics,
    selected,
    selection,
    stop,
    done,
    ready,
    identity,
    base,
    domain,
):
    model, provenance = config.get("model", {}), config.get("edge_provenance", {})
    if (
        model.get("_target_")
        != "alpamayo2edge_sft.models.trainable_alpamayo2_edge.TrainableAlpamayo2Edge.from_pretrained"
        or model.get("training_stage") != "joint"
        or model.get("require_complete_weights") is not True
        or model.get("qk_gradient_layout") is not False
    ):
        raise ValueError("Selection requires complete native joint Cosmos3-Edge SFT")
    if (
        provenance.get("domain") != domain
        or provenance.get("diagnostic_only") is not False
        or provenance.get("base_identity_sha256") != base["identity_sha256"]
        or provenance.get("parent_identity_sha256") != base["identity_sha256"]
    ):
        raise ValueError("Selected expert domain/base differs from the frozen fit")
    if (
        not math.isfinite(metrics.get("train_loss", float("nan")))
        or metrics.get("train_runtime", 0) <= 0
        or done.get("stopped_by_validation") is not True
        or done.get("step") != final.get("global_step")
        or done.get("epoch") != final.get("epoch")
    ):
        raise ValueError("Native trainer completion/early stopping evidence is missing")
    step, final_step, limit = (
        selected.get("global_step"),
        final.get("global_step"),
        final.get("max_steps"),
    )
    if (
        any(type(value) is not int for value in (step, final_step, limit))
        or not 0 < step <= final_step <= limit
    ):
        raise ValueError("Invalid selected/final/planned optimizer steps")
    if selected.get("max_steps") != limit or not 0 < selected.get("epoch", 0) <= final.get(
        "epoch", 0
    ):
        raise ValueError("Selected checkpoint does not belong to the completed native fit")
    if (
        selection.get("training_status") != "finished"
        or selection.get("convergence_established") is not True
        or selection.get("reason") != "validation_plateau"
        or stop.get("reason") != "validation_plateau"
    ):
        raise ValueError("Validation plateau and finished selection are required")
    history = selection.get("history", [])
    if not history or history[-1]["step"] != final_step:
        raise ValueError("Validation must include the final saved checkpoint")
    steps = [row["step"] for row in history]
    if steps != sorted(set(steps)) or any(
        row.get("complete") is not True or row.get("failures") for row in history
    ):
        raise ValueError("Validation history is incomplete or duplicated")
    counts = {row["count"] for row in history}
    manifests = {row["val_sha256"] for row in history}
    if len(counts) != 1 or min(counts) <= 0 or len(manifests) != 1:
        raise ValueError("Checkpoints were evaluated on different cohorts")
    eval_path = config["data"]["val_dataset"]["manifest"]
    inputs = provenance.get("input_bindings", [])
    # Prefer exact paths, then an explicit role. For older mount aliases require
    # a unique matching filename AND content hash; basename alone is ambiguous.
    candidates = [item for item in inputs if item["path"] == eval_path]
    if not candidates:
        candidates = [item for item in inputs if item.get("role") == "validation"]
    if not candidates:
        candidates = [
            item
            for item in inputs
            if Path(item["path"]).name == Path(eval_path).name and item["sha256"] in manifests
        ]
    bindings = [item["sha256"] for item in candidates]
    if len(bindings) != 1 or bindings[0] not in manifests:
        raise ValueError("Selection cohort differs from the frozen validation manifest")
    for row in history:
        if (
            not isinstance(row["minade_m"], (int, float))
            or not math.isfinite(row["minade_m"])
            or row["minade_m"] < 0
        ):
            raise ValueError("Invalid validation minADE")
    best = min(history, key=lambda row: row["minade_m"])
    if selection.get("best") != best or best["step"] != step:
        raise ValueError("Selected weights are not the measured validation minimum")
    incumbent, misses = None, 0
    absolute, relative = (
        selection.get("absolute_tolerance_m"),
        selection.get("relative_tolerance"),
    )
    patience, minimum = selection.get("patience"), selection.get("min_epochs")
    if (
        not isinstance(absolute, (int, float))
        or absolute < 0
        or not isinstance(relative, (int, float))
        or relative < 0
        or type(patience) is not int
        or patience < 1
        or not isinstance(minimum, (int, float))
        or minimum < 1
    ):
        raise ValueError("Explicit numerical stopping criteria are required")
    for row in history:
        if incumbent is None or incumbent - row["minade_m"] > max(absolute, relative * incumbent):
            incumbent, misses = row["minade_m"], 0
        else:
            misses += 1
    if misses < patience or history[-1]["epoch"] < minimum:
        raise ValueError("Validation does not satisfy the declared plateau rule")
    if ready.get("step") != step or ready.get("epoch") != selected["epoch"]:
        raise ValueError("Saved-checkpoint handoff does not match the selection")
    weights = {Path(item["path"]).name: item["sha256"] for item in ready.get("weights", [])}
    expected = {
        name: digest
        for name, digest in identity["files_sha256"].items()
        if name.endswith(".safetensors")
    }
    if not expected or weights != expected:
        raise ValueError("Selected weights differ from the evaluated immutable export")
    return dict(
        selected_step=step,
        training_final_step=final_step,
        planned_max_steps=limit,
        selected_epoch=selected["epoch"],
        training_final_epoch=final["epoch"],
        metric="minADE@6 XY 0.1-5.0s",
        minade_m=best["minade_m"],
        validation_count=next(iter(counts)),
        validation_manifest_sha256=next(iter(manifests)),
        stopping="validation_plateau",
        validation_is_development_set=True,
        release_admitted=False,
    )


def _validate_evidence(path, receipt, identity, base, domain):
    import yaml

    values = {}
    for key, item in receipt["evidence"].items():
        source = _evidence_path(path, item)
        if file_sha256(source) != item["sha256"]:
            raise ValueError("Validation-selection evidence changed")
        values[key] = yaml.safe_load(source.read_text()) if key == "config" else _read_json(source)
    result = validate_selection(
        values["config"],
        values["final_state"],
        values["metrics"],
        _read_json(path / "trainer_state.json"),
        values["selection"],
        values["stop"],
        values["done"],
        values["ready"],
        identity,
        base,
        domain,
    )
    if result != receipt["selection_summary"]:
        raise ValueError("Selection summary differs from its evidence")
    return result


def verify_selected_expert(path, domain, base_checkpoint, identity=None, base=None):
    path = Path(path).resolve()
    identity, base = (
        identity or checkpoint_identity(path),
        base or checkpoint_identity(base_checkpoint),
    )
    _same_backbone(identity, base)
    receipt_path = path / "edge_sft_provenance.json"
    receipt = _read_json(receipt_path)
    if (
        receipt.get("schema") != SCHEMA
        or receipt.get("domain") != domain
        or receipt.get("role") != "validation_selected_domain_expert"
        or receipt.get("checkpoint_identity_sha256") != identity["identity_sha256"]
        or receipt.get("base_identity_sha256") != base["identity_sha256"]
    ):
        raise ValueError("Wrong or modified selected expert checkpoint")
    _validate_evidence(path, receipt, identity, base, domain)
    return dict(
        identity=identity,
        base_identity=base,
        provenance=receipt,
        provenance_sha256=file_sha256(receipt_path),
        domain=domain,
        domain_verified=True,
        trained_expert=True,
        diagnostic_only=False,
    )


def write_selected_provenance(checkpoint, domain, base_checkpoint, run_root):
    """Bind the original planned budget, actual stopping, and selected checkpoint."""
    import yaml

    path, root = Path(checkpoint).resolve(), Path(run_root).resolve()
    identity, base = checkpoint_identity(path), checkpoint_identity(base_checkpoint)
    _same_backbone(identity, base)
    selection = _read_json(root / "selection.json")
    step = _read_json(path / "trainer_state.json")["global_step"]
    config = yaml.safe_load((root / "sft/config.yaml").read_text())
    if config != yaml.safe_load((root / "sft.yaml").read_text()):
        raise ValueError("Frozen and actual native training configurations differ")
    for item in (
        config["edge_provenance"]["input_bindings"] + config["edge_provenance"]["native_sources"]
    ):
        if file_sha256(item["path"]) != item["sha256"]:
            raise ValueError("Frozen SFT input or source changed")
    sources = dict(
        config=root / "sft/config.yaml",
        final_state=root / "sft/trainer_state.json",
        metrics=root / "sft/train_results.json",
        selection=root / "selection.json",
        stop=root / "STOP.json",
        done=root / "TRAIN_DONE.json",
        ready=root / "ready" / f"{step:08d}.json",
    )
    summary = validate_selection(
        config,
        _read_json(sources["final_state"]),
        _read_json(sources["metrics"]),
        _read_json(path / "trainer_state.json"),
        selection,
        _read_json(sources["stop"]),
        _read_json(sources["done"]),
        _read_json(sources["ready"]),
        identity,
        base,
        domain,
    )
    evidence_dir = path / "edge_selection_evidence"
    evidence_dir.mkdir(exist_ok=False)
    evidence = {}
    for key, source in sources.items():
        target = evidence_dir / (key + (".yaml" if key == "config" else ".json"))
        shutil.copyfile(source, target)
        evidence[key] = dict(
            relative_path=str(target.relative_to(path)), sha256=file_sha256(target)
        )
    receipt = dict(
        schema=SCHEMA,
        role="validation_selected_domain_expert",
        domain=domain,
        checkpoint_identity_sha256=identity["identity_sha256"],
        base_identity_sha256=base["identity_sha256"],
        evidence=evidence,
        selection_summary=summary,
        original_budget_preserved=True,
        diagnostic_only=False,
        release_admitted=False,
        training_completed_by="validation_plateau",
    )
    with (path / "edge_sft_provenance.json").open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return verify_selected_expert(path, domain, base_checkpoint, identity, base)
