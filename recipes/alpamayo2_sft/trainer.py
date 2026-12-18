# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hugging Face trainer extensions for Alpamayo 2 Super."""

from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import Trainer
from transformers import TrainingArguments as HuggingFaceTrainingArguments
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR, get_last_checkpoint

_KV_FINGERPRINT = "expert_kv_fingerprint"


@dataclass
class TrainingArguments(HuggingFaceTrainingArguments):
    """Add per-module learning-rate multipliers."""

    lr_multiplier: dict[str, float] | None = field(
        default=None,
        metadata={"help": "Longest-prefix learning-rate multipliers for named parameters."},
    )


class Alpamayo2SuperTrainer(Trainer):
    """Trainer extension that applies per-module learning-rate multipliers."""

    def train(self, resume_from_checkpoint=None, *args, **kwargs):
        """Check KV provenance before Trainer or DeepSpeed restores frozen VLM weights."""
        key = getattr(self.train_dataset, "kv_fingerprint", None)
        if key is not None:
            # Resolve the same checkpoint Trainer will load, including its legacy alias.
            resume_from_checkpoint = kwargs.pop("model_path", resume_from_checkpoint)
            if resume_from_checkpoint is True:
                resume_from_checkpoint = get_last_checkpoint(self.args.output_dir)
                if resume_from_checkpoint is None:
                    raise ValueError(f"No checkpoint found in {self.args.output_dir}")
            if resume_from_checkpoint is not None and resume_from_checkpoint is not False:
                marker = Path(resume_from_checkpoint) / _KV_FINGERPRINT
                if not marker.is_file() or marker.read_text().strip() != key:
                    raise ValueError(
                        "Missing or mismatched KV fingerprint in checkpoint. "
                        "Resume from a checkpoint saved with this cache or start a fresh run."
                    )
        return super().train(resume_from_checkpoint, *args, **kwargs)

    def _save_checkpoint(self, model, trial):
        """Publish the cache identity only after a complete resumable checkpoint."""
        if self.args.should_save:
            directory = Path(self._get_output_dir(trial=trial))
            folder = directory / f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
            marker = folder / _KV_FINGERPRINT
            # Reusing an output directory must not leave stale proof after an online
            # save, a weights-only export or an interrupted overwrite.
            marker.unlink(missing_ok=True)
        super()._save_checkpoint(model, trial)
        key = getattr(self.train_dataset, "kv_fingerprint", None)
        if self.args.should_save and key is not None and not self.args.save_only_model:
            tmp = marker.with_suffix(".tmp")
            tmp.write_text(key)
            tmp.replace(marker)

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
