# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fine-tune Alpamayo 2 Edge for Robotics on the episodes of a prepared folder.

Run ``python -m alpamayo2edge_robotics_sft.train [--config-name NAME] key=value ...``; with
DeepSpeed, start it through ``python -m torch.distributed.run``.
"""

import json
import logging
import os
from pathlib import Path

import hydra
import torch
from alpamayo2_edge_robotics.checkpoint import resolve_checkpoint
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from transformers import set_seed
from transformers.trainer_utils import get_last_checkpoint

from alpamayo2edge_robotics_sft.trainer import RoboticsTrainer, TrainingArguments, optimizer_groups

logger = logging.getLogger(__name__)


def accumulation_steps(global_batch_size: int, per_device_batch_size: int, world_size: int) -> int:
    """Return the micro-batches each process accumulates for one optimizer update.

    Raises:
        ValueError: ``global_batch_size`` is not a whole number of micro-batches of
            ``per_device_batch_size`` samples on each of ``world_size`` processes.
    """
    steps, remainder = divmod(global_batch_size, per_device_batch_size * world_size)
    if steps < 1 or remainder:
        raise ValueError(
            f"A global batch of {global_batch_size} cannot be split into micro-batches of "
            f"{per_device_batch_size} samples on {world_size} processes"
        )
    return steps


def training_arguments(config: DictConfig, world_size: int | None = None) -> TrainingArguments:
    """Build the training arguments from ``config.trainer``.

    Gradient accumulation is derived from ``config.global_batch_size``, the batch per
    device and the number of processes. A relative ``deepspeed`` path is taken from this
    package.

    Args:
        config: The recipe configuration.
        world_size: Number of training processes; ``$WORLD_SIZE`` (1 if unset) when None.

    Raises:
        ValueError: ``trainer.gradient_accumulation_steps`` is set, the global batch cannot
            be split, or BF16 computation is requested without DeepSpeed.
    """
    values = OmegaConf.to_container(config.trainer, resolve=True)
    if "gradient_accumulation_steps" in values:
        raise ValueError(
            "trainer.gradient_accumulation_steps is derived from global_batch_size; remove it"
        )
    if world_size is None:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
    values["gradient_accumulation_steps"] = accumulation_steps(
        config.global_batch_size, values["per_device_train_batch_size"], world_size
    )
    deepspeed = values.get("deepspeed")
    if deepspeed and not Path(deepspeed).is_absolute():
        values["deepspeed"] = str(Path(__file__).parent / deepspeed)
    if values.get("bf16") and not deepspeed:
        raise ValueError(
            "trainer.bf16=true needs DeepSpeed, which keeps the FP32 master weights. For FP32 "
            "training without it set trainer.bf16=false and model.attn_implementation=sdpa"
        )
    return TrainingArguments(**values)


def check_resume(args: TrainingArguments) -> None:
    """Refuse to resume from a folder that is not a checkpoint, or from one at ``max_steps``.

    A checkpoint of a run holds ``config.json`` and ``trainer_state.json``. The Trainer
    tests for the end of a run only after an update: from a checkpoint that has
    ``max_steps`` updates or more it makes one more update, unless the checkpoint is at or
    past the end of the run's last epoch.

    Raises:
        FileNotFoundError: The folder to resume from is not a checkpoint of a run.
        ValueError: The checkpoint to resume from has ``max_steps`` updates or more.
    """
    checkpoint = args.resume_from_checkpoint
    if checkpoint is True and os.path.isdir(args.output_dir):
        # The Trainer takes the last checkpoint of the output folder.
        checkpoint = get_last_checkpoint(args.output_dir)
    if not checkpoint or checkpoint is True:
        return
    state_file = Path(checkpoint) / "trainer_state.json"
    if not state_file.is_file() or not (Path(checkpoint) / "config.json").is_file():
        raise FileNotFoundError(
            f"{checkpoint} holds no config.json with trainer_state.json: give one of the "
            "checkpoint-<step> folders of a training run"
        )
    updates = json.loads(state_file.read_text(encoding="utf-8"))["global_step"]
    if 0 < args.max_steps <= updates:
        raise ValueError(
            f"{checkpoint} is at update {updates} and max_steps is {args.max_steps}: no update "
            f"is left to run. Export this checkpoint, or resume with max_steps above {updates}"
        )


def run(config: DictConfig) -> Path:
    """Train and save the final weights.

    Below ``paths.output_dir`` this writes the resolved ``config.yaml``, the Trainer
    checkpoints, ``train_results.json``, ``trainer_state.json`` and ``final/``.

    Returns:
        ``<paths.output_dir>/final``, which holds ``config.json`` and ``model.safetensors``.

    Raises:
        FileNotFoundError: The checkpoint to start from is not found or not complete, or
            the folder to resume from is not a checkpoint of a run.
        ValueError: The embodiment is not in the checkpoint, the processes that run do not
            make up the global batch, or the checkpoint to resume from has ``max_steps``
            updates or more.
    """
    set_seed(config.seed)
    # A resume that cannot run is refused before the model is loaded.
    args = training_arguments(config)
    check_resume(args)
    checkpoint = resolve_checkpoint(config.model.pretrained_model_name_or_path)
    model = instantiate(
        config.model,
        pretrained_model_name_or_path=str(checkpoint),
        local_files_only=True,
        _convert_="partial",
    )
    model.config.embodiment_id(config.embodiment)  # Fails here for an unknown name.
    dataset = instantiate(config.data.train_dataset, _convert_="partial")
    collator = instantiate(
        config.data.collator, checkpoint=str(checkpoint), _partial_=True, _convert_="partial"
    )(config=model.config)
    trainer = RoboticsTrainer(model=model, args=args, train_dataset=dataset, data_collator=collator)
    global_batch = args.train_batch_size * args.gradient_accumulation_steps * args.world_size
    if global_batch != config.global_batch_size:
        raise ValueError(
            f"{args.world_size} processes with {args.train_batch_size} samples and "
            f"{args.gradient_accumulation_steps} accumulation steps each give a global batch of "
            f"{global_batch}, not {config.global_batch_size}; start one process per GPU"
        )
    output_dir = Path(config.paths.output_dir)
    if trainer.is_world_process_zero():
        output_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(config, output_dir / "config.yaml", resolve=True)
    groups = optimizer_groups(model, args.learning_rate, args.lr_multiplier or {}, 0.0)
    logger.info(
        "Fine-tuning %s: %s samples; %s processes x %s samples x %s accumulation steps = "
        "global batch %s; %s updates on a schedule of %s; attention %s; DeepSpeed %s; "
        "%s frozen tensors; trainable tensors by learning rate %s",
        config.embodiment,
        len(dataset),
        args.world_size,
        args.train_batch_size,
        args.gradient_accumulation_steps,
        global_batch,
        config.max_steps,
        args.lr_schedule_steps or args.max_steps,
        model.attention_kernel,
        "on" if args.deepspeed else "off",
        sum(not parameter.requires_grad for parameter in model.parameters()),
        ", ".join(f"{group['lr']:g}: {len(group['params'])}" for group in groups),
    )
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        metrics = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint).metrics
        if torch.cuda.is_available():
            # Peaks of this process's GPU; the main process writes its own.
            allocated = torch.cuda.max_memory_allocated()
            reserved = torch.cuda.max_memory_reserved()
            metrics["train_peak_cuda_memory_allocated_gib"] = allocated / 2**30
            metrics["train_peak_cuda_memory_reserved_gib"] = reserved / 2**30
        trainer.save_metrics("train", metrics)
        trainer.save_state()
        trainer.save_model(str(output_dir / "final"))
    except Exception:
        # Another rank may wait in a collective operation when this one fails. Log the
        # error before the cleanup below can hide it behind a timeout.
        logger.exception("Fine-tuning failed on rank %s", args.process_index)
        raise
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    return output_dir / "final"


@hydra.main(version_base=None, config_path="configs", config_name="sft_indoor")
def main(config: DictConfig) -> None:
    """Hydra entry point."""
    run(config)


if __name__ == "__main__":
    main()
