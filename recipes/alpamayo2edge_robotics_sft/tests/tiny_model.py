# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A tiny random model of the released class, a hand-made batch and stand-in data for tests."""

import shutil
from pathlib import Path

import torch
from alpamayo2_edge_robotics.config import Alpamayo2EdgeRoboticsConfig
from alpamayo2_edge_robotics.models.alpamayo2_edge_robotics import Alpamayo2EdgeRobotics
from conftest import PROMPT_FILES
from transformers import AutoConfig

IMAGE_TOKEN = 19
VISION_START_TOKEN = 20
VISION_END_TOKEN = 21
PATCH_SIZE = 16
HORIZON = 8
POSE_HISTORY_HORIZON = 8


def tiny_config(embodiment: str = "indoor") -> Alpamayo2EdgeRoboticsConfig:
    """Return an FP32 configuration with two layers and the token ids of the released prompt.

    Its first embodiment is ``embodiment``, whose waypoints carry no clock; the second one,
    ``offroad``, has waypoints every 0.5 s.
    """
    text = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 16,
        "vocab_size": 131072,
        "bos_token_id": 1,
        "eos_token_id": 11,
        "pad_token_id": 0,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000,
            "mrope_section": [4, 2, 2],
        },
    }
    vision = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "patch_size": PATCH_SIZE,
        "spatial_merge_size": 2,
        "num_patches": 256,
    }
    vlm = AutoConfig.for_model(
        "cosmos3_edge",
        text_config=text,
        vision_config=vision,
        projector_hidden_size=64,
        image_token_id=IMAGE_TOKEN,
        video_token_id=18,
        vision_start_token_id=VISION_START_TOKEN,
        vision_end_token_id=VISION_END_TOKEN,
        tie_word_embeddings=False,
    ).to_dict()
    return Alpamayo2EdgeRoboticsConfig(
        vlm_config=vlm,
        expert_config={**vlm["text_config"], "hidden_size": 32, "intermediate_size": 64},
        embodiment_names=[embodiment, "offroad"],
        action_interval_s=[0.0, 0.5],
        action_mean=[[1.0, 0.0, 0.0], [2.0, 0.5, 0.0]],
        action_std=[[0.5, 0.25, 0.5], [4.0, 1.0, 0.25]],
        action_horizon=HORIZON,
        pose_history_horizon=POSE_HISTORY_HORIZON,
        num_inference_steps=3,
        dtype="float32",
    )


def tiny_batch(rows: int = 2, seed: int = 1) -> dict[str, torch.Tensor]:
    """Return a training batch made by hand, without a processor.

    Each row is a left-padded prompt with one image of 4 x 4 patches, which the backbone
    merges into 2 x 2 image tokens. Rows alternate between two prompt lengths.
    """
    generator = torch.Generator().manual_seed(seed)
    image = [VISION_START_TOKEN] + [IMAGE_TOKEN] * 4 + [VISION_END_TOKEN]
    prompts = [[0, 0, *image, 40, 7, 210, 211, 11], [0, *image, 41, 42, 7, 212, 213, 11]]
    input_ids = torch.tensor([prompts[row % 2] for row in range(rows)])
    return {
        "input_ids": input_ids,
        "attention_mask": input_ids.ne(0).long(),
        "mm_token_type_ids": input_ids.eq(IMAGE_TOKEN).long(),
        "pixel_values": torch.randn(rows * 16, 3 * PATCH_SIZE**2, generator=generator),
        "image_grid_thw": torch.tensor([[1, 4, 4]] * rows),
        "embodiment_id": torch.zeros(rows, dtype=torch.long),
        "action_interval_s": torch.zeros(rows),
        "pose_history": torch.zeros(rows, POSE_HISTORY_HORIZON, 3),
        "pose_history_mask": torch.zeros(rows, POSE_HISTORY_HORIZON, 3, dtype=torch.bool),
        "pose_history_time_s": torch.zeros(rows, POSE_HISTORY_HORIZON),
        "pose_history_time_mask": torch.zeros(rows, POSE_HISTORY_HORIZON, dtype=torch.bool),
        "waypoints": torch.randn(rows, HORIZON, 3, generator=generator) * 0.3,
    }


def save_tiny_base(
    folder: Path, prompt_files: Path | None = None, embodiment: str = "indoor"
) -> Path:
    """Save a random model of the released class in several weight shards.

    Args:
        folder: Where to write ``config.json``, the shards and their index.
        prompt_files: Folder whose tokenizer and processor files are copied next to the
            weights, which completes the layout of a released checkpoint.
        embodiment: Name of the first embodiment.

    Returns:
        ``folder``.
    """
    torch.manual_seed(0)
    model = Alpamayo2EdgeRobotics(tiny_config(embodiment))
    model.save_pretrained(folder, max_shard_size="20MB", save_original_format=False)
    if prompt_files is not None:
        for name in PROMPT_FILES:
            shutil.copyfile(Path(prompt_files) / name, Path(folder) / name)
    return Path(folder)


class TinyRows(torch.utils.data.Dataset):
    """Stand-in dataset whose samples are their own indices."""

    def __init__(self, rows: int = 16) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return self.rows

    def __getitem__(self, index: int) -> int:
        return index


class TinyCollator:
    """Stand-in collator that answers a list of indices with a hand-made batch."""

    def __init__(
        self, checkpoint: str | Path, config: Alpamayo2EdgeRoboticsConfig, embodiment: str
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.embodiment_id = config.embodiment_id(embodiment)

    def __call__(self, samples: list[int]) -> dict[str, torch.Tensor]:
        batch = tiny_batch(len(samples), seed=sum(samples))
        batch["embodiment_id"].fill_(self.embodiment_id)
        return batch
