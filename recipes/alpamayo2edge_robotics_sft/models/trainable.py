# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The released Alpamayo 2 Edge for Robotics model with a training objective.

The objective is the flow-matching loss of the waypoint expert: the model sees waypoints
mixed with Gaussian noise and predicts the velocity that carries the noise to the waypoints.
"""

import os
from dataclasses import dataclass
from typing import Any, Self

import torch
from alpamayo2_edge_robotics.config import ACTION_DIM
from alpamayo2_edge_robotics.models.alpamayo2_edge_robotics import Alpamayo2EdgeRobotics
from alpamayo2_edge_robotics.models.expert import ActionInputs
from transformers.utils import ModelOutput

PROMPT_KEYS = ("input_ids", "attention_mask", "mm_token_type_ids", "pixel_values", "image_grid_thw")
"""Batch keys that hold the processor output of the prompt."""
CONDITIONING_KEYS = (
    "embodiment_id",
    "action_interval_s",
    "pose_history",
    "pose_history_mask",
    "pose_history_time_s",
    "pose_history_time_mask",
)
"""Batch keys that hold what the expert conditions on besides the prompt."""
LABEL_KEY = "waypoints"
"""Batch key of the (B, H, 3) FP32 waypoints in metres and radians."""
FLOW_TIME_MAX = 0.999
"""Largest flow time drawn for training; flow time 0 is noise and 1 is data."""


@dataclass
class WaypointLossOutput(ModelOutput):
    """The training loss of one batch."""

    loss: torch.FloatTensor | None = None


def unreached_parameter_names(model: Alpamayo2EdgeRobotics) -> list[str]:
    """Return the sorted names of the parameters the waypoint loss cannot change.

    The expert reads the keys and values of every backbone layer, so the last backbone
    layer's queries, attention output and feed-forward block, the final norm and the text
    head never enter the loss. For an embodiment whose waypoints carry no clock, the expert's
    projections of the waypoint interval and of the pose history, and the weight of its
    empty-state projection, receive an all-zero gradient.

    Raises:
        ValueError: The model has no parameter under one of these module names.
    """
    text = "vlm.model.language_model"
    last = f"{text}.layers.{len(model.vlm.model.language_model.layers) - 1}"
    prefixes = (
        f"{last}.self_attn.q_proj.",
        f"{last}.self_attn.o_proj.",
        f"{last}.post_attention_layernorm.",
        f"{last}.mlp.",
        f"{text}.norm.",
        "vlm.lm_head.",
        "expert.action_in_proj.dt_proj.",
        "expert.action_in_proj.history_proj.",
        "expert.action_in_proj.state_proj.weight",
    )
    parameters = [name for name, _ in model.named_parameters()]
    names = []
    for prefix in prefixes:
        matches = [name for name in parameters if name.startswith(prefix)]
        if not matches:
            raise ValueError(f"The model has no parameter named {prefix}*")
        names.extend(matches)
    return sorted(names)


class TrainableAlpamayo2EdgeRobotics(Alpamayo2EdgeRobotics):
    """Alpamayo 2 Edge for Robotics with the waypoint flow-matching loss as its forward pass.

    The loss runs the two steps of the released sampler, ``_encode_observation`` and
    ``_velocity``, once each, with gradients.
    """

    # The loss is a mean over the batch: the Trainer divides it by the accumulation steps.
    accepts_loss_kwargs = False

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str | os.PathLike, *args: Any, **kwargs: Any
    ) -> Self:
        """Load every tensor of a checkpoint and prepare the model for training.

        Raises:
            ValueError: ``output_loading_info`` was requested; the model alone is returned.
            RuntimeError: A tensor is missing, unexpected or of another shape.
        """
        if kwargs.pop("output_loading_info", False):
            raise ValueError("from_pretrained returns the model only and checks the load itself")
        model, info = super().from_pretrained(
            pretrained_model_name_or_path, *args, output_loading_info=True, **kwargs
        )
        problems = {
            name: info[name]
            for name in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            if info.get(name)
        }
        if problems:
            raise RuntimeError(f"Checkpoint did not load completely: {problems}")
        # Loading sets every parameter trainable, so the freeze follows it.
        model.freeze_unreached_parameters()
        return model

    def freeze_unreached_parameters(self) -> list[str]:
        """Exclude the parameters the loss cannot change from training; return their names.

        Left trainable, they would get no gradient, and weight decay would shrink those the
        optimizer still updates.
        """
        names = unreached_parameter_names(self)
        parameters = dict(self.named_parameters())
        for name in names:
            parameters[name].requires_grad_(False)
        return names

    def restore_rotary_buffers(self) -> None:
        """Rebuild the rotary frequencies of both decoders in FP32 from their configuration.

        The buffers are not stored in a checkpoint. A cast of the model to BF16 rounds them,
        and a cast back cannot recover them, whereas a model loaded in BF16 keeps them FP32.
        """
        for module in self.modules():
            if not isinstance(getattr(module, "inv_freq", None), torch.Tensor):
                continue
            with torch.device("cpu"):
                fresh = type(module)(module.config)
            for name, value in fresh.named_buffers(recurse=False):
                if value.is_floating_point():
                    setattr(module, name, value.to(getattr(module, name).device, torch.float32))

    def _apply(self, fn, recurse: bool = True) -> Self:
        """Apply a dtype or device change and keep the rotary frequencies exact."""
        super()._apply(fn, recurse=recurse)
        self.restore_rotary_buffers()
        return self

    def save_pretrained(self, save_directory, *args: Any, **kwargs: Any) -> None:
        """Save the weights under the module names, as a released checkpoint has them."""
        kwargs.setdefault("save_original_format", False)
        super().save_pretrained(save_directory, *args, **kwargs)

    @staticmethod
    def draw_flow(target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw a flow time and Gaussian noise for each row of (B, H, 3) normalized waypoints.

        Returns:
            (B, 1, 1) flow times ``0.999 - 0.999 * s`` with ``s ~ Beta(1.5, 1.0)``, which
            favour the noisy end of the flow, and noise of the shape of ``target``.
        """
        beta = torch.distributions.Beta(
            torch.tensor(1.5, dtype=torch.float32), torch.tensor(1.0, dtype=torch.float32)
        )
        flow_time = FLOW_TIME_MAX - FLOW_TIME_MAX * beta.sample((target.shape[0],))
        return flow_time.to(target.device).reshape(-1, 1, 1), torch.randn_like(target)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        embodiment_id: torch.Tensor,
        action_interval_s: torch.Tensor,
        pose_history: torch.Tensor,
        pose_history_mask: torch.Tensor,
        pose_history_time_s: torch.Tensor,
        pose_history_time_mask: torch.Tensor,
        waypoints: torch.Tensor,
        flow_time: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> WaypointLossOutput:
        """Return the flow-matching loss of a batch of B observations.

        Args:
            input_ids, attention_mask, mm_token_type_ids, pixel_values, image_grid_thw:
                Processor output of the B prompts (``PROMPT_KEYS``).
            embodiment_id, action_interval_s, pose_history, pose_history_mask,
            pose_history_time_s, pose_history_time_mask: The fields of ``ActionInputs``
                (``CONDITIONING_KEYS``), with their FP32, int64 and bool dtypes.
            waypoints: (B, H, 3) labels in metres and radians, not normalized.
            flow_time: (B, 1, 1) positions between noise (0) and data (1); drawn when None.
            noise: (B, H, 3) Gaussian noise; given exactly when ``flow_time`` is.

        Returns:
            The mean over rows of the mean squared error, in FP32, between the predicted
            velocity and ``target - noise`` at ``flow_time * target + (1 - flow_time) *
            noise``, where ``target`` is the waypoints normalized for their embodiment.

        Raises:
            ValueError: An input has the wrong shape or dtype, or only one of ``flow_time``
                and ``noise`` is given.
        """
        action_inputs = ActionInputs(
            embodiment_id=embodiment_id,
            action_interval_s=action_interval_s,
            pose_history=pose_history,
            pose_history_mask=pose_history_mask,
            pose_history_time_s=pose_history_time_s,
            pose_history_time_mask=pose_history_time_mask,
        )
        action_inputs.validate(self.config)
        expected = (embodiment_id.shape[0], self.config.action_horizon, ACTION_DIM)
        if tuple(waypoints.shape) != expected:
            raise ValueError(f"waypoints must have shape {expected}; got {tuple(waypoints.shape)}")
        if (flow_time is None) != (noise is None):
            raise ValueError("flow_time and noise must be given together or not at all")
        mean = torch.tensor(self.config.action_mean, dtype=torch.float32, device=waypoints.device)
        std = torch.tensor(self.config.action_std, dtype=torch.float32, device=waypoints.device)
        mean, std = mean[embodiment_id][:, None, :], std[embodiment_id][:, None, :]
        target = (waypoints.float() - mean) / std
        if flow_time is None:
            flow_time, noise = self.draw_flow(target)
        flow_time, noise = flow_time.float(), noise.float()
        noisy = flow_time * target + (1.0 - flow_time) * noise
        prefix, next_position = self._encode_observation(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "mm_token_type_ids": mm_token_type_ids,
                "pixel_values": pixel_values,
                "image_grid_thw": image_grid_thw,
            }
        )
        velocity = self._velocity(noisy, flow_time, action_inputs, prefix, next_position)
        loss = ((velocity.float() - (target - noise)) ** 2).mean(dim=(1, 2)).mean()
        return WaypointLossOutput(loss=loss)
