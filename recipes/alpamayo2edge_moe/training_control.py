# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Research checkpoint handoff and held-out minADE stopping; no release admission."""

import hashlib
import json
import os
from pathlib import Path

from transformers import TrainerCallback


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def decision(history, *, min_epochs=5, patience=4):
    """Require a significant improvement over the incumbent, then four misses."""
    best = None
    misses = 0
    for item in history:
        if not item["complete"]:
            return dict(stop=True, converged=False, reason="incomplete_validation", best=best)
        value = item["minade_m"]
        if best is None or best["minade_m"] - value > max(0.005, 0.005 * best["minade_m"]):
            best = item
            misses = 0
        else:
            misses += 1
    stop = bool(history and history[-1]["epoch"] >= min_epochs and misses >= patience)
    # Always select the numerical minimum, even if an improvement is below tolerance.
    selected = min(history, key=lambda item: item["minade_m"]) if history else None
    return dict(
        stop=stop,
        converged=stop,
        reason="validation_plateau" if stop else "still_monitoring",
        significant_incumbent=best,
        best=selected,
        epochs_without_significant_improvement=misses,
        min_epochs=min_epochs,
        patience=patience,
        absolute_tolerance_m=0.005,
        relative_tolerance=0.005,
        release_admitted=False,
    )


def newer_exports(root, step):
    root = Path(root)
    newer = any(int(path.stem) > step for path in (root / "ready").glob("*.json"))
    newer |= any(
        int(path.name.removeprefix("checkpoint-")) > step
        for path in (root / "sft").glob("checkpoint-*")
        if path.name.removeprefix("checkpoint-").isdigit()
    )
    return newer


def stop_request_active(root):
    path = Path(root) / "STOP.json"
    try:
        request = json.loads(path.read_text())
    except FileNotFoundError:
        # The monitor can withdraw a stale request while training checks it.
        return False
    step = request.get("evaluated_step")
    return step is None or not newer_exports(root, step)


def sync_stop_request(root, status, evaluated_step):
    """Do not stop on a plateau superseded by a queued or in-flight export."""
    root = Path(root)
    newer = newer_exports(root, evaluated_step)
    stop = root / "STOP.json"
    if status["stop"] and not newer:
        atomic(stop, dict(status, evaluated_step=evaluated_step))
    else:
        stop.unlink(missing_ok=True)


class CheckpointHandoff(TrainerCallback):
    def __init__(self, run_root):
        self.root = Path(run_root)
        self.stopped_by_validation = False

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            files = sorted(checkpoint.glob("*.safetensors"))
            if not files or not (checkpoint / "trainer_state.json").is_file():
                raise ValueError("Native checkpoint export is incomplete")
            atomic(
                self.root / "ready" / f"{state.global_step:08d}.json",
                dict(
                    checkpoint=str(checkpoint),
                    step=state.global_step,
                    epoch=state.epoch,
                    config_sha256=sha(self.root / "sft.yaml"),
                    weights=[dict(path=str(p), sha256=sha(p)) for p in files],
                    role="research_validation_checkpoint",
                    release_admitted=False,
                ),
            )
        return control

    def on_epoch_end(self, args, state, control, **kwargs):
        import torch

        # Read on rank zero and broadcast: a concurrent writer must never make ranks
        # take different branches around their next optimizer collective.
        stop = torch.tensor(
            int(stop_request_active(self.root)) if state.is_world_process_zero else 0,
            device=args.device,
            dtype=torch.int32,
        )
        if torch.distributed.is_initialized():
            torch.distributed.broadcast(stop, src=0)
        if bool(stop.item()):
            self.stopped_by_validation |= not control.should_training_stop
            control.should_training_stop = True
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            atomic(
                self.root / "TRAIN_DONE.json",
                dict(
                    step=state.global_step,
                    epoch=state.epoch,
                    stopped_by_validation=self.stopped_by_validation,
                    release_admitted=False,
                ),
            )
        return control


def configure_monitor(config_path, run_root):
    """Attach the native checkpoint handoff before freezing/launching a fit."""
    import yaml

    config_path, root = Path(config_path).resolve(), Path(run_root).resolve()
    config = yaml.safe_load(config_path.read_text())
    if (
        config_path != root / "sft.yaml"
        or Path(config["trainer"]["output_dir"]).resolve() != root / "sft"
    ):
        raise ValueError("Use RUN_ROOT/sft.yaml and RUN_ROOT/sft for monitored training")
    if (root / "sft/trainer_state.json").exists():
        raise ValueError("Do not change the configuration of an existing training run")
    config["callbacks"]["checkpoint_handoff"] = dict(
        _target_="alpamayo2edge_moe.training_control.CheckpointHandoff", run_root=str(root)
    )
    config["trainer"].update(
        save_strategy="epoch",
        eval_strategy="epoch",
        eval_on_start=True,
        save_total_limit=None,
        load_best_model_at_end=False,
    )
    config["seed"] = config["trainer"]["seed"]
    package = Path(__file__).parent
    for name in ("training_control.py", "checkpoint_monitor.py", "selection_provenance.py"):
        path = package / name
        config["edge_provenance"]["native_sources"].append(dict(path=str(path), sha256=sha(path)))
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
