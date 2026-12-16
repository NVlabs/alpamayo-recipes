# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hugging Face trainer extensions for Alpamayo 2 Super."""

from dataclasses import dataclass, field

import torch
from transformers import Trainer
from transformers import TrainingArguments as HuggingFaceTrainingArguments


@dataclass
class TrainingArguments(HuggingFaceTrainingArguments):
    """Add per-module learning-rate multipliers."""

    lr_multiplier: dict[str, float] | None = field(
        default=None,
        metadata={"help": "Longest-prefix learning-rate multipliers for named parameters."},
    )


class Alpamayo2SuperTrainer(Trainer):
    """Trainer extension that applies per-module learning-rate multipliers."""

    def get_batch_samples(self, *args, **kwargs):
        batches, count = super().get_batch_samples(*args, **kwargs)
        if batches and "cache_ref" in batches[0]:
            from alpamayo2_sft.expert_kv import PrefixLoader

            if getattr(self, "_prefix_loader", None) is None:
                self._prefix_loader = PrefixLoader(self.args.device)
            self._prefix_loader.start(batches)
        return batches, count

    def compute_loss(self, model, inputs, *args, **kwargs):
        if "cache_ref" in inputs:
            # Attach after Trainer input conversion to keep K/V in BF16 and trajectories in FP32.
            inputs = dict(inputs)
            packed = self._prefix_loader.take(inputs.pop("cache_ref"))
            inputs["tokenized_data"] = {**inputs["tokenized_data"], "cached_kv": packed}
        return super().compute_loss(model, inputs, *args, **kwargs)

    def close_prefix_loader(self):
        if getattr(self, "_prefix_loader", None) is not None:
            self._prefix_loader.close()
            self._prefix_loader = None

    def create_optimizer(self) -> torch.optim.Optimizer:
        """Create the configured optimizer once."""
        if self.optimizer is not None or self.args.lr_multiplier is None:
            return super().create_optimizer()

        decay_names = self.get_decay_parameter_names(self.model)
        grouped_parameters: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            multiplier = self._learning_rate_multiplier(name)
            weight_decay = self.args.weight_decay if name in decay_names else 0.0
            key = (self.args.learning_rate * multiplier, weight_decay)
            grouped_parameters.setdefault(key, []).append(parameter)

        optimizer_groups = [
            {"params": parameters, "lr": learning_rate, "weight_decay": weight_decay}
            for (learning_rate, weight_decay), parameters in grouped_parameters.items()
        ]
        optimizer_class, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(
            self.args,
            self.model,
        )
        self.optimizer = optimizer_class(optimizer_groups, **optimizer_kwargs)
        return self.optimizer

    def _learning_rate_multiplier(self, parameter_name: str) -> float:
        """Return the longest matching parameter-prefix multiplier."""
        matches = [
            (prefix, multiplier)
            for prefix, multiplier in self.args.lr_multiplier.items()
            if parameter_name.startswith(prefix)
        ]
        if not matches:
            return 1.0
        return max(matches, key=lambda item: len(item[0]))[1]
