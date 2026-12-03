# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare, train, export and predict on the CPU, with a tiny random model and made-up data."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from alpamayo2_edge_robotics.checkpoint import load_model, resolve_checkpoint, validate_checkpoint
from alpamayo2_edge_robotics.policy import WaypointPolicy
from alpamayo2edge_robotics_sft.dataset import PreparedEpisodes, WaypointCollator
from alpamayo2edge_robotics_sft.export import export
from alpamayo2edge_robotics_sft.models.trainable import unreached_parameter_names
from alpamayo2edge_robotics_sft.prepare import prepare
from alpamayo2edge_robotics_sft.train import run
from hydra import compose, initialize_config_module
from synthetic_data import write_dataset
from tiny_model import save_tiny_base

UPDATES = 3


def plain_path(base: Path, prepared: Path, out: Path, embodiment: str) -> list[str]:
    """Overrides for FP32 training on the CPU without DeepSpeed."""
    return [
        f"model.pretrained_model_name_or_path={base}",
        "model.attn_implementation=sdpa",
        f"embodiment={embodiment}",
        f"data.prepared_dir={prepared}",
        f"paths.output_dir={out}",
        f"max_steps={UPDATES}",
        "global_batch_size=4",
        "trainer.per_device_train_batch_size=2",
        "trainer.deepspeed=null",
        "trainer.bf16=false",
        "trainer.optim=adamw_torch",
        "+trainer.use_cpu=true",
        "trainer.dataloader_num_workers=0",
        "trainer.dataloader_pin_memory=false",
        "trainer.save_strategy=no",
        "trainer.logging_steps=1",
        "trainer.warmup_steps=1",
    ]


@pytest.mark.parametrize("embodiment", ["indoor", "made-up-legs"])
def test_prepare_train_export_predict(prompt_files: Path, tmp_path: Path, embodiment: str) -> None:
    base = save_tiny_base(tmp_path / "base", prompt_files, embodiment)
    dataset, prepared, out = tmp_path / "dataset", tmp_path / "prepared", tmp_path / "run"
    goals = [episode.goal for episode in write_dataset(dataset)]

    summary = prepare(dataset, prepared)
    lines = (prepared / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["goal"] for line in lines] == goals
    assert summary["episodes"] == len(goals)

    with initialize_config_module(
        config_module="alpamayo2edge_robotics_sft.configs", version_base=None
    ):
        config = compose("sft_indoor", overrides=plain_path(base, prepared, out, embodiment))
    final = run(config)

    assert final == out / "final"
    assert (out / "config.yaml").is_file() and (out / "train_results.json").is_file()
    state = json.loads((out / "trainer_state.json").read_text())
    losses = [entry["loss"] for entry in state["log_history"] if "loss" in entry]
    assert state["global_step"] == UPDATES == len(losses)
    assert np.isfinite(losses).all()

    # The output of the training run is not a checkpoint of the released layout.
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        validate_checkpoint(final)
    exported = export(final, base, tmp_path / "export")
    assert resolve_checkpoint(exported) == exported.resolve()

    # The last row of the last episode: a prompt with the full history of frames.
    sample = PreparedEpisodes(prepared)[summary["rows"] - 1]
    assert sample["goal"] == goals[-1] and len(sample["frames"]) == 8
    policy = WaypointPolicy(exported, device="cpu")
    # The collator makes of the sample the prompt the policy packs for it.
    packed = policy.pack(sample["goal"], sample["frames"], sample["frame_indices"], embodiment)
    batch = WaypointCollator(base, policy.config, embodiment)([sample])
    for name, value in packed["inputs"].items():
        assert torch.equal(batch[name], value), name
    waypoints = policy.predict(
        sample["goal"], sample["frames"], sample["frame_indices"], embodiment=embodiment, seed=1
    )
    assert waypoints.shape == (8, 3) and waypoints.dtype == np.float32
    assert np.isfinite(waypoints).all()

    start = load_model(base, device="cpu", dtype=torch.float32).state_dict()
    trained = load_model(final, device="cpu", dtype=torch.float32).state_dict()
    loaded = policy.model.state_dict()
    frozen = set(unreached_parameter_names(policy.model))
    assert len(frozen) == 16 and frozen <= set(trained)
    assert set(loaded) == set(trained) == set(start)
    # The export holds the trained weights in BF16, and training moved all but the frozen ones.
    for name, value in trained.items():
        assert torch.equal(loaded[name], value.to(torch.bfloat16).float()), name
        assert torch.equal(value, start[name]) == (name in frozen), name
