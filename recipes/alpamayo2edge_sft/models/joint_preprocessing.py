# SPDX-License-Identifier: Apache-2.0
"""Optional optimizations for the joint Edge training forward."""

import torch

from alpamayo2edge_sft.models.geometry import CPUCholesky


class RopeLayoutCache:
    """One entry per model, retaining only the layout, never the prompt or pixels.

    Cosmos3Edge uses input_ids for shape, dtype and device. Spatial positions
    depend on the exact modality spans, valid tokens and image grids. Text and
    trajectory token values may change independently of those spans.
    """

    def __init__(self):
        self._key = None
        self._layout = None
        self._positions = None

    @torch.no_grad()
    def __call__(self, vlm, **inputs):
        ids = inputs["input_ids"]
        layout = tuple(
            inputs.get(name)
            for name in (
                "mm_token_type_ids",
                "attention_mask",
                "image_grid_thw",
            )
        )
        if inputs.get("video_grid_thw") is not None or any(t is None for t in layout):
            return vlm.get_rope_index(**inputs)
        key = (
            vlm.config.vision_config.spatial_merge_size,
            *((t.shape, t.dtype, t.device) for t in (ids, *layout)),
        )
        if key == self._key:
            # Check on the device, then take only one host decision per batch.
            types, mask, grid = layout
            old_types, old_mask, old_grid = self._layout
            match = types.eq(old_types).all() & mask.eq(old_mask).all() & grid.eq(old_grid).all()
            if bool(match):
                return tuple(t.clone() for t in self._positions)
        result = vlm.get_rope_index(**inputs)
        self._layout = tuple(t.clone() for t in layout)
        self._positions = tuple(t.clone() for t in result)
        self._key = key
        return result


class _PairedCPUCholesky(CPUCholesky):
    """Keep the intermediate factor on CPU until the paired cholesky_solve.

    Restricted to the released course action space, whose only use of each
    factor is the immediately following solve. The RHS stays on its original
    device until CPUCholesky dispatches the solve and returns the result.
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.linalg.cholesky and len(args) == 1 and not kwargs:
            return func(args[0].cpu())
        return super().__torch_function__(func, types, args, kwargs)


def can_share_trajectory_fit(model):
    """Check the two action spaces before reusing an unquantized target."""
    from alpamayo2_edge.action_space import (
        DiscreteTrajectoryTokenizer,
        UnicycleAccelCurvatureCourseActionSpace,
    )

    future = getattr(model, "future_traj_tokenizer", None)
    if type(future) is not DiscreteTrajectoryTokenizer:
        return False
    a = future.action_space
    b = model.expert.action_space
    if type(a) is not UnicycleAccelCurvatureCourseActionSpace or type(b) is not type(a):
        return False
    if (
        model.config.future_traj_tokenizer_cfg["action_space_cfg"]
        != model.config.expert_config.action_space_cfg
    ):
        return False
    return all(
        torch.equal(getattr(a, key).detach().cpu(), getattr(b, key).detach().cpu())
        for key in ("accel_mean", "accel_std", "curvature_mean", "curvature_std")
    )


@torch.no_grad()
def dense_trajectory_targets(model, ids, trajectories):
    """Fit one fresh FP32 action tensor for both objectives in this forward.

    Return None for non-dense inputs so the native path owns validation and
    partial trajectory blocks. Never retain a sample or an action across calls.
    """
    if not isinstance(trajectories, dict) or ids.ndim != 2:
        return None
    batch = ids.shape[0]
    hx, hr, fx, fr = (
        trajectories[k]
        for k in (
            "ego_history_xyz",
            "ego_history_rot",
            "ego_future_xyz",
            "ego_future_rot",
        )
    )
    if (
        hx.ndim != 4
        or hx.shape[:2] != (batch, 1)
        or hx.shape[-1] != 3
        or hx.shape[-2] < 2
        or fx.ndim != 4
        or fx.shape[:2] != (batch, 1)
        or fx.shape[-1] != 3
        or hr.shape != (*hx.shape, 3)
        or fr.shape != (*fx.shape, 3)
    ):
        return None
    config = model.config
    hist_mask = ids.eq(config.traj_ids["history_pad"])
    future_mask = ids.eq(config.traj_ids["future_pad"])
    # One validation for the entire microbatch, no data-dependent row gather.
    complete = hist_mask.sum(1).eq(config.tokens_per_history_traj) & future_mask.sum(1).eq(
        config.tokens_per_future_traj
    )
    if not bool(complete.all()):
        return None

    hx, hr, fx, fr = (v.flatten(0, 1).float() for v in (hx, hr, fx, fr))
    tokenizer = model.future_traj_tokenizer
    with torch.autocast(hx.device.type, enabled=False):
        history = model.history_traj_tokenizer.encode(
            hist_xyz=hx[:, :1],
            hist_rot=hr[:, :1],
            fut_xyz=hx,
            fut_rot=hr,
        ).reshape(batch, -1)
        with _PairedCPUCholesky():
            action = model.expert.action_space.traj_to_action(hx, hr, fx, fr)
        # Match DiscreteTrajectoryTokenizer.encode, preserving operation order.
        low = action.new_tensor(tokenizer.dims_min)
        high = action.new_tensor(tokenizer.dims_max)
        normalized = (action - low) / (high - low)
        future = (normalized * (tokenizer.num_bins - 1)).round().long()
        future = future.clamp(0, tokenizer.num_bins - 1).reshape(batch, -1)
    if (
        history.shape[1] != config.tokens_per_history_traj
        or future.shape[1] != config.tokens_per_future_traj
    ):
        return None
    result = ids.masked_scatter(hist_mask, (history + config.traj_ids["history_id0"]).to(ids))
    result = result.masked_scatter(future_mask, (future + config.traj_ids["future_id0"]).to(ids))
    return result, action
