# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trajectory-only native diffusion with a structural expert boundary, no CoT.

The sole forced token is the checkpoint's future-start task delimiter. No action
code, reference text, waypoint or future pose influences this operation. Native
cache creation, masks, diffusion, seeds and decoding remain unchanged.
"""

import copy
import types
from contextlib import contextmanager


class ForceFirstBoundary:
    def __init__(self, prompt_length, token_id):
        self.prompt_length, self.token_id = prompt_length, token_id

    def __call__(self, input_ids, scores):
        if input_ids.shape[-1] != self.prompt_length:
            return scores
        import torch

        result = torch.full_like(scores, -float("inf"))
        result[:, self.token_id] = 0
        return result


@contextmanager
def structural_boundary(model):
    absent = object()
    old_attribute = model.__dict__.get("_generate_with_shared_prefill", absent)
    original = model._generate_with_shared_prefill

    def generate(instance, tokenized_data, generation_config, n_samples_total, **kwargs):
        from transformers import LogitsProcessorList

        generation_config = copy.deepcopy(generation_config)
        # One decode emits the task marker; the next caches it before the
        # native StopAfterEOS criterion stops. No language answer is sampled.
        generation_config.max_new_tokens = 2
        generation_config.do_sample = False
        kwargs["logits_processor"] = LogitsProcessorList(
            [
                *kwargs.get("logits_processor", []),
                ForceFirstBoundary(
                    tokenized_data["input_ids"].shape[-1], instance.config.traj_ids["future_start"]
                ),
            ]
        )
        return original(
            tokenized_data,
            generation_config=generation_config,
            n_samples_total=n_samples_total,
            **kwargs,
        )

    model._generate_with_shared_prefill = types.MethodType(generate, model)
    try:
        yield
    finally:
        if old_attribute is absent:
            del model._generate_with_shared_prefill
        else:
            model._generate_with_shared_prefill = old_attribute


def predict_trajectory_only(model, batch, sample_id, controller=None, **kwargs):
    from alpamayo2edge_moe.evaluation import predict_native

    with structural_boundary(model):
        result = predict_native(model, batch, sample_id, controller, **kwargs)
    result["trace"]["protocol"].update(
        mode="trajectory_only_structural_boundary_v1",
        reasoning="disabled",
        forced_token="checkpoint_future_start_delimiter_only",
        reference_future_values_used=False,
    )
    return result
