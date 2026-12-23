# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch the public SFT trainers from a source checkout, in their separate environments."""

import argparse
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

from .inputs import VARIANTS

RECIPE = Path(__file__).resolve().parents[1]
PACKAGES = {"a2e": "alpamayo2edge_sft", "a2s": "alpamayo2_sft"}


def training_command(args, stage, previous=None):
    package = PACKAGES[args.rig]
    python = RECIPE.parent / package / ".venv/bin/python"
    command = [
        str(python),
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={args.gpus}",
        "-m",
        f"{package}.train_hf",
        "--config-path",
        str(RECIPE / "a2_nuscenes/configs"),
        "--config-name",
        f"nuscenes_{stage}",
        f"hydra.searchpath=[pkg://{package}.configs]",
        f"nuscenes.index={args.index.absolute()}",
        f"nuscenes.root={args.root.absolute()}",
        f"nuscenes.variant={args.variant}",
        f"nuscenes.every={args.every}",
        f"model.pretrained_model_name_or_path={args.base.absolute()}",
        f"paths.output_dir={args.out.absolute() / stage}",
    ]
    if stage != "joint":
        # Drop the min-LR argument inherited from cosine_with_min_lr.
        command.append("~trainer.lr_scheduler_kwargs")
    if stage == "expert":
        command.append(f"model.stage1_vlm_checkpoint_path={previous}")
    if args.steps:
        command.extend(
            [
                f"trainer.max_steps={args.steps}",
                "trainer.gradient_accumulation_steps=1",
                "trainer.warmup_steps=0",
                "trainer.logging_steps=1",
                "trainer.eval_strategy=no",
                "trainer.save_strategy=steps",
                f"trainer.save_steps={args.steps}",
                "+trainer.save_only_model=true",
                f"nuscenes.train.limit={args.steps * args.gpus}",
                "nuscenes.holdout.limit=2",
            ]
        )
        if stage == "joint":
            command.append("trainer.eval_on_start=false")
        else:
            command.append("trainer.warmup_ratio=0.0")
    return command


def training_environment(rig):
    """Act like an activated trainer environment, so DeepSpeed finds its ninja for CPU Adam."""
    env = os.environ.copy()
    tools = RECIPE.parent / PACKAGES[rig] / ".venv/bin"
    env["PATH"] = os.pathsep.join(filter(None, [str(tools), env.get("PATH")]))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(RECIPE), env.get("PYTHONPATH")]))
    return env


def final_checkpoint(folder: Path, steps: int) -> Path:
    candidates = [p for p in folder.glob("checkpoint-*") if p.name[11:].isdigit()]
    if not candidates:
        raise FileNotFoundError(f"No checkpoint in {folder}")
    checkpoint = max(candidates, key=lambda p: int(p.name[11:]))
    if steps and checkpoint.name != f"checkpoint-{steps}":
        raise ValueError(f"Expected step {steps}, found {checkpoint}")
    index = checkpoint / "model.safetensors.index.json"
    weights = {"model.safetensors"}
    if index.is_file():
        weights = set(json.loads(index.read_text())["weight_map"].values())
    if not weights or not all((checkpoint / name).is_file() for name in weights):
        raise FileNotFoundError(f"Missing gathered weights in {checkpoint}")
    return checkpoint


def complete_processor(base, checkpoint):
    """Some trainers save just weights and config. Carry over the matching release processor."""
    for pattern in (
        "tokenizer*",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.*",
        "merges.txt",
        "*processor_config.json",
        "chat_template*",
    ):
        for source in base.glob(pattern):
            target = checkpoint / source.name
            if source.is_file() and not target.exists():
                shutil.copyfile(source, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rig", choices=PACKAGES, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    for name in ("root", "index", "base", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--every", type=int, choices=(1, 4, 8), default=8)
    parser.add_argument("--steps", type=int, default=2, help="per stage, 0 for the epoch schedule")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.steps < 0 or args.gpus < 1:
        parser.error("steps must be nonnegative and gpus positive")
    stages = ["joint"] if args.rig == "a2e" else ["vlm", "expert"]
    if not args.dry_run:
        if not (args.base / "config.json").is_file():
            parser.error("--base must be a complete local release snapshot")
        args.out.mkdir(parents=True, exist_ok=False)
    checkpoint = None
    for stage in stages:
        command = training_command(args, stage, checkpoint)
        print(shlex.join(command), flush=True)
        if args.dry_run:
            checkpoint = args.out.absolute() / stage / f"checkpoint-{args.steps or 'LAST'}"
            continue
        subprocess.run(command, check=True, cwd=RECIPE, env=training_environment(args.rig))
        checkpoint = final_checkpoint(args.out.absolute() / stage, args.steps)
    if not args.dry_run:
        complete_processor(args.base, checkpoint)
        receipt = {
            "checkpoint": str(checkpoint),
            "rig": args.rig,
            "base": str(args.base.absolute()),
            "gpus": args.gpus,
            "variant": args.variant,
            "every": args.every,
            "steps_per_stage": args.steps or None,
        }
        (args.out / "trained.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(checkpoint)


if __name__ == "__main__":
    main()
