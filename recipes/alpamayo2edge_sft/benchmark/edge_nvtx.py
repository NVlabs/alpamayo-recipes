# SPDX-License-Identifier: Apache-2.0
"""NVTX ranges on the live training model and PAI worker transitions."""

from functools import wraps

from torch.cuda import nvtx


def _wrap(original, phase, range_factory):
    @wraps(original)
    def marked(*args, **kwargs):
        with range_factory(phase):
            return original(*args, **kwargs)

    return marked


def attach_model_ranges(model, range_factory):
    """Mark forward-stage calls while preserving the model and its ZeRO hooks."""
    vlm = model.vlm.model
    visual = vlm.visual
    expert = model.expert
    targets = {
        "joint": (model, "_forward_joint"),
        "vlm_inputs": (model, "_prepare_vlm_inputs"),
        "trajectory_tokens": (model, "_joint_trajectory_targets"),
        "mrope": (model, "_joint_rope_index"),
        "vlm": (vlm, "forward"),
        "vision_features": (vlm, "get_image_features"),
        "vision": (visual, "forward"),
        "vision_embeddings": (visual.embeddings, "forward"),
        "vision_encoder": (visual.encoder, "forward"),
        "vision_projector": (vlm.projector, "forward"),
        "vlm_text": (vlm.language_model, "forward"),
        "vlm_loss": (model, "_vlm_loss"),
        "vlm_head": (model.vlm.lm_head, "forward"),
        "expert_train": (model, "_run_expert_training"),
        "expert_action_fit": (model, "_expert_training_action"),
        "expert_flow_targets": (model, "_flow_matching_targets"),
        "expert_input_projection": (expert.action_in_proj, "forward"),
        "expert_transformer": (expert.expert, "forward"),
        "expert_output_projection": (expert.action_out_proj, "forward"),
    }
    methods = [
        (target, name, getattr(target, name), f"model/{phase}")
        for phase, (target, name) in targets.items()
    ]
    for target, name, original, phase in methods:
        setattr(target, name, _wrap(original, phase, range_factory))


def attach_prefetch_ranges():
    """Worker launch and retirement can run on a background thread."""
    from alpamayo2edge_sft.epoch_prefetch import EpochPrefetchLoader

    for name, label in (
        ("_start_epoch", "start_next_pool"),
        ("_handoff", "handoff"),
        ("_take_pending", "await_handoff"),
        ("_drain_tail", "drain_cpu_tail"),
    ):
        original = getattr(EpochPrefetchLoader, name)
        setattr(EpochPrefetchLoader, name, _wrap(original, "prefetch/" + label, phase_range))
    finish = EpochPrefetchLoader._finish_epoch
    EpochPrefetchLoader._finish_epoch = staticmethod(
        _wrap(finish, "prefetch/retire_workers", phase_range)
    )


def phase_range(name):
    return nvtx.range(f"edge/{name}")
