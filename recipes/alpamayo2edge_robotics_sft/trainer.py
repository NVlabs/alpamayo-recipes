# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hugging Face Trainer extensions for Alpamayo 2 Edge for Robotics fine-tuning.

They add learning rates per module, weight decay on every trainable tensor, a warmup and
cosine schedule whose length is independent of the number of updates run, FP32 model inputs,
a stream of flow noise per rank and epochs of whole global batches.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import torch
from transformers import Trainer, TrainerCallback
from transformers import TrainingArguments as HuggingFaceTrainingArguments

from alpamayo2edge_robotics_sft.sampling import EpochSampler


def warmup_cosine_factor(
    step: int, warmup_steps: int, schedule_steps: int, min_factor: float
) -> float:
    """Return the learning-rate factor of the update that follows ``step`` updates.

    The factor rises linearly from 0 at step 0 to 1 at step ``warmup_steps - 1``, then follows
    half a cosine that reaches ``min_factor`` at step ``schedule_steps`` and stays there. A run
    may stop anywhere on this curve. With a warmup of more than one step the first update of a
    run is made at factor 0.
    """
    if step < warmup_steps:
        return 1.0 if warmup_steps == 1 else step / (warmup_steps - 1)
    progress = min(1.0, (step - warmup_steps) / max(1, schedule_steps - warmup_steps))
    return min_factor + (1.0 - min_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def optimizer_groups(
    model: torch.nn.Module,
    learning_rate: float,
    lr_multiplier: Mapping[str, float],
    weight_decay: float,
) -> list[dict]:
    """Group the trainable parameters of a model by learning rate.

    Args:
        model: Model whose parameters with ``requires_grad`` are grouped.
        learning_rate: Rate of a parameter that no prefix matches.
        lr_multiplier: Factor on ``learning_rate`` by parameter-name prefix; the longest
            prefix a name starts with applies.
        weight_decay: Decay of every group, whatever the kind of tensor.

    Returns:
        One optimizer group per rate, the group at ``learning_rate`` first, so that the
        rate the Trainer logs is the unscaled one.
    """
    by_rate: dict[float, list[torch.nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        prefix = max((key for key in lr_multiplier if name.startswith(key)), key=len, default=None)
        rate = learning_rate * (1.0 if prefix is None else lr_multiplier[prefix])
        by_rate.setdefault(rate, []).append(parameter)
    ordered = sorted(by_rate.items(), key=lambda item: item[0] != learning_rate)
    return [
        {"params": parameters, "lr": rate, "weight_decay": weight_decay}
        for rate, parameters in ordered
    ]


@dataclass
class TrainingArguments(HuggingFaceTrainingArguments):
    """Training arguments with per-module learning rates and a schedule length of its own."""

    lr_multiplier: dict[str, float] | None = field(
        default=None,
        metadata={"help": "Learning-rate factor by parameter-name prefix; the longest wins."},
    )
    lr_schedule_steps: int | None = field(
        default=None,
        metadata={"help": "Updates the warmup and cosine span; max_steps when not set."},
    )
    min_lr_factor: float = field(
        default=0.01,
        metadata={"help": "Learning-rate factor at the end of the cosine."},
    )
    independent_dp_rng: bool = field(
        default=True,
        metadata={"help": "Seed the flow times and noise of each rank with seed + rank."},
    )


class RankSeedCallback(TrainerCallback):
    """Give every rank its own flow times and noise at the start of a new run."""

    def on_train_begin(self, args, state, control, **kwargs):
        # A resumed run restores the generators of each rank from its checkpoint instead.
        if args.independent_dp_rng and state.global_step == 0:
            torch.manual_seed((args.seed + args.process_index) % (2**63 - 1))
        return control


class RoboticsTrainer(Trainer):
    """Trainer with the optimizer groups, schedule, sampling and input handling of this recipe."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.add_callback(RankSeedCallback)

    def _prepare_input(self, data: Any) -> Any:
        """Move a batch to the device and keep its floating tensors FP32.

        The expert validates FP32 conditioning and the loss is computed in FP32, whereas
        the Trainer would cast floating inputs to the parameter dtype under DeepSpeed. The
        model casts what its BF16 layers consume.
        """
        if isinstance(data, Mapping):
            return type(data)({key: self._prepare_input(value) for key, value in data.items()})
        if isinstance(data, (tuple, list)):
            return type(data)(self._prepare_input(value) for value in data)
        if isinstance(data, torch.Tensor):
            if torch.is_floating_point(data):
                return data.to(device=self.args.device, dtype=torch.float32)
            return data.to(device=self.args.device)
        return data

    def _get_train_sampler(
        self, train_dataset: torch.utils.data.Dataset | None = None
    ) -> EpochSampler:
        """Draw every epoch in one order that all ranks share, in whole global batches.

        Every rank computes the order of the epoch and takes its micro-batches of it in
        turn, so that an update holds one global batch.
        """
        dataset = self.train_dataset if train_dataset is None else train_dataset
        args = self.args
        return EpochSampler(
            len(dataset),
            self._train_batch_size * args.gradient_accumulation_steps * args.world_size,
            args.seed if args.data_seed is None else args.data_seed,
            updates_done=lambda: self.state.global_step,
        )

    def get_decay_parameter_names(self, model: torch.nn.Module) -> list[str]:
        """Apply weight decay to every trainable parameter, biases and norms included."""
        return [name for name, parameter in model.named_parameters() if parameter.requires_grad]

    def create_optimizer(self, model: torch.nn.Module | None = None) -> torch.optim.Optimizer:
        """Create the optimizer over the learning-rate groups, once.

        Raises:
            ValueError: A trainable parameter is not FP32 and DeepSpeed, which keeps FP32
                master weights of its own, is not in use.
        """
        if self.optimizer is not None:
            return self.optimizer
        model = self.model if model is None else model
        if not self.args.deepspeed:
            low_precision = [
                name
                for name, parameter in model.named_parameters()
                if parameter.requires_grad and parameter.dtype != torch.float32
            ]
            if low_precision:
                raise ValueError(
                    "Without DeepSpeed the optimizer updates the model's own parameters, which "
                    "must be FP32: load the checkpoint with model.dtype=float32. Not FP32: "
                    f"{low_precision[0]}"
                )
        optimizer_class, options = self.get_optimizer_cls_and_kwargs(self.args, model)
        groups = optimizer_groups(
            model, self.args.learning_rate, self.args.lr_multiplier or {}, self.args.weight_decay
        )
        self.optimizer = optimizer_class(groups, **options)
        return self.optimizer

    def create_scheduler(
        self, num_training_steps: int, optimizer: torch.optim.Optimizer | None = None
    ) -> torch.optim.lr_scheduler.LRScheduler:
        """Create the warmup and cosine schedule over ``lr_schedule_steps`` updates."""
        if self.lr_scheduler is None:
            schedule_steps = self.args.lr_schedule_steps or num_training_steps
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer if optimizer is None else optimizer,
                partial(
                    warmup_cosine_factor,
                    warmup_steps=self.args.get_warmup_steps(schedule_steps),
                    schedule_steps=schedule_steps,
                    min_factor=self.args.min_lr_factor,
                ),
            )
            self._created_lr_scheduler = True
        return self.lr_scheduler
