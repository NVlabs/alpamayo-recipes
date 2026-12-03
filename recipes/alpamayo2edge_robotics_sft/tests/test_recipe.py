# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the trainable class loads and freezes, samples of the data, the names of episodes
without ids, and a refused resume.
"""

import io
import json
import os
import shutil
import signal
import socket
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from a2e_robotics_rendering.labels import history_frame_indices
from alpamayo2_edge_robotics.models.alpamayo2_edge_robotics import Alpamayo2EdgeRobotics
from alpamayo2edge_robotics_sft import dataset as dataset_module
from alpamayo2edge_robotics_sft import train
from alpamayo2edge_robotics_sft.dataset import PreparedEpisodes
from alpamayo2edge_robotics_sft.models.trainable import (
    FLOW_TIME_MAX,
    TrainableAlpamayo2EdgeRobotics,
    unreached_parameter_names,
)
from alpamayo2edge_robotics_sft.prepare import prepare
from conftest import PROMPT_FILES
from omegaconf import OmegaConf
from PIL import Image
from synthetic_data import write_dataset
from tiny_model import save_tiny_base, tiny_batch

ROWS = (12, 7, 14)
FILES = ("manifest.json", "episodes.jsonl", "waypoints.npy", "frame_spans.npy")


def fixed_flow(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(3)
    flow_time = FLOW_TIME_MAX * torch.rand(rows, 1, 1, generator=generator)
    return flow_time, torch.randn(rows, 8, 3, generator=generator)


@pytest.mark.parametrize("embodiment", ["indoor", "made-up-legs"])
def test_from_pretrained_loads_everything_and_freezes(tmp_path: Path, embodiment: str) -> None:
    folder = save_tiny_base(tmp_path / "base", embodiment=embodiment)
    released = Alpamayo2EdgeRobotics.from_pretrained(
        folder, dtype=torch.float32, local_files_only=True
    )

    model = TrainableAlpamayo2EdgeRobotics.from_pretrained(
        folder, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    )

    assert isinstance(model, TrainableAlpamayo2EdgeRobotics)
    assert model.config.embodiment_names == [embodiment, "offroad"]
    frozen = unreached_parameter_names(model)
    assert len(frozen) == 16
    start = {name: value.detach().clone() for name, value in model.named_parameters()}
    assert start.keys() == dict(released.named_parameters()).keys()
    for name, value in released.named_parameters():
        assert torch.equal(start[name], value), name
        assert start[name].dtype == torch.float32
    assert [name for name, value in model.named_parameters() if not value.requires_grad] == [
        name for name in start if name in frozen
    ]

    # Without weight decay an update changes exactly the tensors the loss reaches.
    trainable = [value for value in model.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=0.0)
    flow_time, noise = fixed_flow(2)
    model(**tiny_batch(2), flow_time=flow_time, noise=noise).loss.backward()
    optimizer.step()
    unchanged = [
        name for name, value in model.named_parameters() if torch.equal(value, start[name])
    ]
    assert sorted(unchanged) == frozen


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """A made-up dataset, its camera stored as images, and its prepared folder."""
    folder = tmp_path_factory.mktemp("data")
    episodes = write_dataset(folder / "dataset", ROWS)
    prepare(folder / "dataset", folder / "prepared")
    return episodes, folder / "prepared"


def test_sample_has_the_history_frames_and_the_label_of_its_row(prepared) -> None:
    episodes, folder = prepared
    data = PreparedEpisodes(folder)
    # Every row is a sample, and the last row of an episode five more times.
    assert len(data) == sum(ROWS) + 5 * len(ROWS)
    # Rows of the last episode: its first row, a row with a full history, and its last row.
    episode, first_row = episodes[2], ROWS[0] + ROWS[1]
    for row in (0, 10, 13):
        sample = data[first_row + row]
        assert set(sample) == {"goal", "frames", "frame_indices", "waypoints"}
        assert sample["goal"] == episode.goal != episodes[0].goal
        assert sample["frame_indices"] == history_frame_indices(row)
        assert len(sample["frames"]) == len(sample["frame_indices"]) == min(row + 1, 8)
        for frame, index in zip(sample["frames"], sample["frame_indices"]):
            stored = Image.open(io.BytesIO(episode.images[index])).convert("RGB")
            assert frame.dtype == np.uint8 and frame.shape == (90, 160, 3)
            assert np.array_equal(frame, np.asarray(stored))
        # The label is the action of the row, which the dataset holds.
        assert sample["waypoints"].dtype == np.float32 and sample["waypoints"].shape == (8, 3)
        assert np.array_equal(sample["waypoints"], episode.waypoints[row])
        # A sample is a copy: changing it does not change the folder.
        sample["waypoints"] += 1.0
    # The copies of a last row are that row, and the last sample is the last row of all.
    for index in (len(data) - 1, -1, sum(ROWS) + 5 * 2):
        assert data[index]["frame_indices"] == history_frame_indices(13)
        assert not data[index]["waypoints"].any()
    assert data[first_row + 10]["waypoints"].any()
    with pytest.raises(IndexError):
        data[len(data)]
    # An episode id names a frames file: one that leads out of the frames folder is refused.
    data.episodes[0]["episode_id"] = "../outside"
    with pytest.raises(ValueError, match="one file name"):
        data[0]


@pytest.mark.parametrize("linked", ["a frames file", "the frames folder", "a file inside", *FILES])
def test_files_are_read_from_the_prepared_folder_only(prepared, tmp_path, linked) -> None:
    folder = tmp_path / "prepared"
    shutil.copytree(prepared[1], folder)
    # The prepared folder itself may be given through a link.
    (tmp_path / "link").symlink_to(folder, target_is_directory=True)
    data = PreparedEpisodes(tmp_path / "link")
    assert data[0]["frames"][-1].shape == (90, 160, 3)
    frames, outside = folder / "frames", tmp_path / "outside"
    name = f"{data.episodes[0]['episode_id']}.jpegs"
    if linked == "the frames folder":
        # The folder frames is a link to a folder outside the prepared folder.
        frames.rename(outside)
        frames.symlink_to(outside, target_is_directory=True)
    elif linked in FILES:
        # A file of the folder is a link to a file outside it.
        (folder / linked).rename(outside)
        (folder / linked).symlink_to(outside)
    else:
        # A frames file with a valid name is a link: to a file outside the prepared folder,
        # or to another file of the frames folder.
        outside.mkdir()
        kept = (frames / "kept.jpegs") if linked == "a file inside" else (outside / name)
        (frames / name).rename(kept)
        (frames / name).symlink_to(kept)
    # Loading the folder refuses the link. A link in the place of frames is refused as well
    # by a sample of the folder that was loaded before the link was there: the frames file is
    # opened for every sample.
    with pytest.raises(ValueError, match=f"{linked} is a link" if linked in FILES else "is a link"):
        PreparedEpisodes(folder)
    if linked not in FILES:
        with pytest.raises(ValueError, match="is a link"):
            data[0]


@pytest.mark.parametrize("kind", ["a named pipe", "a folder", "a socket"])
def test_file_that_is_not_a_regular_file_is_refused(
    prepared, tmp_path, monkeypatch, kind
) -> None:
    folder = tmp_path / "prepared"
    shutil.copytree(prepared[1], folder)
    data = PreparedEpisodes(folder)

    def replace(path: Path) -> None:
        path.unlink()
        if kind == "a named pipe":
            os.mkfifo(path)
        elif kind == "a folder":
            path.mkdir()
        else:
            monkeypatch.chdir(path.parent)  # The path of a socket is short.
            with socket.socket(socket.AF_UNIX) as server:
                server.bind(path.name)

    def late(number, frame):
        raise TimeoutError("the read waits for a writer of the pipe")

    replace(folder / "frames" / f"{data.episodes[0]['episode_id']}.jpegs")
    descriptors = len(os.listdir("/proc/self/fd"))
    handler = signal.signal(signal.SIGALRM, late)
    signal.alarm(30)
    try:
        with pytest.raises(ValueError, match="is not a regular file"):
            data[0]
        assert len(os.listdir("/proc/self/fd")) == descriptors
        for name in ("episodes.jsonl", "waypoints.npy", "frame_spans.npy"):
            kept = (folder / name).read_bytes()
            replace(folder / name)
            with pytest.raises(ValueError, match=f"{name} is not a regular file"):
                PreparedEpisodes(folder)
            shutil.rmtree(folder / name) if kind == "a folder" else (folder / name).unlink()
            (folder / name).write_bytes(kept)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)


def test_frames_file_is_opened_in_the_frames_folder_that_was_opened(
    prepared, tmp_path, monkeypatch
) -> None:
    folder = tmp_path / "prepared"
    shutil.copytree(prepared[1], folder)
    data = PreparedEpisodes(folder)
    inside = data[0]["frames"][-1]
    frames, outside = folder / "frames", tmp_path / "outside"
    name = f"{data.episodes[0]['episode_id']}.jpegs"
    shutil.copytree(frames, outside)
    (outside / name).write_bytes(bytes((outside / name).stat().st_size))  # No picture.
    real, swapped = os.open, []

    def swap_before_the_file_is_opened(path, flags, *arguments, **options):
        # Another process puts a link to an outside folder in place of frames.
        if Path(os.fsdecode(path)).name == name and not swapped:
            swapped.append(path)
            frames.rename(folder / "frames.kept")
            frames.symlink_to(outside, target_is_directory=True)
        return real(path, flags, *arguments, **options)

    monkeypatch.setattr(dataset_module.os, "open", swap_before_the_file_is_opened)
    frame = data[0]["frames"][-1]
    assert swapped and np.array_equal(frame, inside)


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser lists every folder")
@pytest.mark.parametrize("linked", [False, True])
def test_frames_folder_that_cannot_be_listed_is_checked_by_name(
    prepared, tmp_path, request, linked
) -> None:
    folder = tmp_path / "prepared"
    shutil.copytree(prepared[1], folder)
    request.addfinalizer(lambda: (folder / "frames").chmod(0o700))
    if linked:
        name = f"{PreparedEpisodes(folder).episodes[0]['episode_id']}.jpegs"
        (folder / "frames" / name).rename(tmp_path / name)
        (folder / "frames" / name).symlink_to(tmp_path / name)
    (folder / "frames").chmod(0o311)
    if linked:
        with pytest.raises(ValueError, match="is a link"):
            PreparedEpisodes(folder)
    else:
        # A sample needs to search the frames folder, not to list it.
        data = PreparedEpisodes(folder)
        assert len(data) == sum(ROWS) + 5 * len(ROWS)
        assert all(len(data[index]["frames"]) for index in range(len(data)))


def test_frames_file_that_is_missing_is_named_with_its_folder(prepared, tmp_path) -> None:
    folder = tmp_path / "prepared"
    shutil.copytree(prepared[1], folder)
    data = PreparedEpisodes(folder)
    path = folder / "frames" / f"{data.episodes[0]['episode_id']}.jpegs"
    path.unlink()
    with pytest.raises(FileNotFoundError) as raised:
        data[0]
    assert raised.value.filename == str(path) and str(path) in str(raised.value)


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser lists every folder")
def test_prepare_refuses_an_out_that_cannot_be_listed(prepared, tmp_path, request) -> None:
    out = tmp_path / "prepared"
    out.mkdir()
    out.chmod(0o300)
    request.addfinalizer(lambda: out.chmod(0o700))
    with pytest.raises(PermissionError, match="cannot be listed"):
        prepare(prepared[1].parent / "dataset", out)
    assert [path.name for path in tmp_path.iterdir()] == ["prepared"]


def test_named_pipe_in_place_of_the_frames_folder_is_not_waited_for(prepared, tmp_path) -> None:
    folder = tmp_path / "prepared"
    shutil.copytree(prepared[1], folder)
    data = PreparedEpisodes(folder)
    shutil.rmtree(folder / "frames")
    os.mkfifo(folder / "frames")

    def late(number, frame):
        raise TimeoutError("the read waits for a writer of the pipe")

    handler = signal.signal(signal.SIGALRM, late)
    signal.alarm(30)
    try:
        with pytest.raises(NotADirectoryError):
            data[0]
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)


def test_frames_of_a_video_are_those_of_their_rows(tmp_path: Path) -> None:
    episodes = write_dataset(tmp_path / "dataset", ROWS, video=True)
    out = tmp_path / "prepared"
    summary = prepare(tmp_path / "dataset", out, workers=1)
    assert summary == {"episodes": 3, "rows": sum(ROWS), "episodes_without_stop": 0}
    data = PreparedEpisodes(out, last_row_extra_copies=0)
    pictures = [frame.astype(np.float32) for episode in episodes for frame in episode.frames]
    for row, picture in enumerate(pictures):
        frame = data[row]["frames"][-1].astype(np.float32)
        # The codec keeps a made-up picture to a few levels; the next row has another colour.
        assert np.abs(frame - picture).mean() < 4.0
        assert np.abs(frame - pictures[row - 1]).mean() > 8.0

    def files(folder: Path) -> dict[str, bytes]:
        paths = (path for path in folder.rglob("*") if path.is_file())
        return {str(path.relative_to(folder)): path.read_bytes() for path in paths}

    # Two processes, one per video file, write the same bytes.
    prepare(tmp_path / "dataset", tmp_path / "again", workers=2)
    assert files(tmp_path / "again") == files(out)
    # A trial on the first two episodes: their part of every file is that of the whole.
    part, rows = tmp_path / "part", ROWS[0] + ROWS[1]
    summary = prepare(tmp_path / "dataset", part, episodes=2)
    assert summary == {"episodes": 2, "rows": rows, "episodes_without_stop": 0}
    whole, first = files(out), files(part)
    assert sorted(first) == sorted(name for name in whole if "made-up-2" not in name)
    lines = whole["episodes.jsonl"].splitlines(keepends=True)
    assert first["episodes.jsonl"] == b"".join(lines[:2])
    for name in ("frames/made-up-0.jpegs", "frames/made-up-1.jpegs"):
        assert first[name] == whole[name]
    for name in ("waypoints.npy", "frame_spans.npy"):
        assert np.array_equal(np.load(part / name), np.load(out / name)[:rows])


def test_source_episodes_without_ids_names_the_episodes_by_their_index(tmp_path: Path) -> None:
    write_dataset(tmp_path / "dataset", ROWS)
    # Without its first episode the dataset holds the indices 1 and 2: no index is a position.
    for file, first in (("data", ROWS[0]), ("meta/episodes", 1)):
        path = tmp_path / "dataset" / file / "chunk-000" / "file-000.parquet"
        pq.write_table(pq.read_table(path).slice(first), path)
    source = tmp_path / "dataset" / "meta" / "source_episodes.parquet"
    # The file as the rendering library asks for it: the scene of every episode, and no id.
    scenes = pq.read_table(source).drop_columns(["episode_id"]).slice(1)
    scenes = scenes.append_column("scene", pa.array(["made-up.glb"] * scenes.num_rows))
    pq.write_table(scenes, source)
    prepare(tmp_path / "dataset", tmp_path / "prepared")
    # The dataset without the file is prepared to the same episodes.
    source.unlink()
    prepare(tmp_path / "dataset", tmp_path / "without")
    index = (tmp_path / "prepared" / "episodes.jsonl").read_text(encoding="utf-8")
    assert index == (tmp_path / "without" / "episodes.jsonl").read_text(encoding="utf-8")
    ids = [json.loads(line)["episode_id"] for line in index.splitlines()]
    assert ids == ["episode_000001", "episode_000002"]
    assert sorted(path.stem for path in (tmp_path / "prepared" / "frames").iterdir()) == ids
    # No column of a file without ids is read: the scenes alone give the same episodes.
    pq.write_table(scenes.select(["scene"]), source)
    prepare(tmp_path / "dataset", tmp_path / "scenes")
    assert (tmp_path / "scenes" / "episodes.jsonl").read_text(encoding="utf-8") == index
    # A file with ids is refused when it does not say which episode an id is of.
    pq.write_table(pa.table({"episode_id": pa.array(ids)}), source)
    with pytest.raises(ValueError, match="episode_index"):
        prepare(tmp_path / "dataset", tmp_path / "refused")


def plain_config(base: Path, output_dir: Path, embodiment: str = "indoor", **trainer):
    """The recipe's keys with the FP32 values for a CPU and stand-in data."""
    return OmegaConf.create(
        {
            "seed": 44,
            "embodiment": embodiment,
            "max_steps": 2,
            "global_batch_size": 4,
            "paths": {"output_dir": str(output_dir)},
            "model": {
                "_target_": "alpamayo2edge_robotics_sft.models.trainable."
                "TrainableAlpamayo2EdgeRobotics.from_pretrained",
                "pretrained_model_name_or_path": str(base),
                "dtype": "float32",
                "attn_implementation": "sdpa",
            },
            "data": {
                "train_dataset": {"_target_": "tiny_model.TinyRows", "rows": 16},
                "collator": {
                    "_target_": "tiny_model.TinyCollator",
                    "checkpoint": "${model.pretrained_model_name_or_path}",
                    "embodiment": "${embodiment}",
                },
            },
            "trainer": {
                "seed": "${seed}",
                "data_seed": "${seed}",
                "independent_dp_rng": True,
                "output_dir": "${paths.output_dir}",
                "max_steps": "${max_steps}",
                "per_device_train_batch_size": 2,
                "learning_rate": 1.0e-5,
                "lr_multiplier": {
                    "vlm.model.visual": 0.1,
                    "vlm.model.projector": 0.1,
                    "expert": 4.0,
                },
                "warmup_steps": 1,
                "lr_schedule_steps": 12000,
                "min_lr_factor": 0.01,
                "weight_decay": 0.1,
                "adam_beta1": 0.9,
                "adam_beta2": 0.95,
                "adam_epsilon": 1.0e-8,
                "max_grad_norm": 1.0,
                "optim": "adamw_torch",
                "bf16": False,
                "deepspeed": None,
                "use_cpu": True,
                "dataloader_num_workers": 0,
                "dataloader_drop_last": True,
                "remove_unused_columns": False,
                "logging_steps": 1,
                "save_strategy": "no",
                "eval_strategy": "no",
                "report_to": "none",
                "resume_from_checkpoint": None,
                **trainer,
            },
        }
    )


def test_run_refuses_to_resume_from_a_checkpoint_at_or_past_max_steps(tmp_path: Path) -> None:
    base = save_tiny_base(tmp_path / "base")
    for name in PROMPT_FILES:
        (base / name).touch()
    out = tmp_path / "out"
    # Two updates of an epoch of four: the run stops inside the epoch.
    train.run(plain_config(base, out, save_strategy="steps", save_steps=2))

    def resumed(base_folder: Path, max_steps: int):
        config = plain_config(
            base_folder, tmp_path / "resumed", resume_from_checkpoint=str(out / "checkpoint-2")
        )
        config.max_steps = max_steps
        return config

    # Refused before the base checkpoint is opened: the one named here does not exist.
    for max_steps in (2, 1):
        message = f"checkpoint-2 is at update 2 and max_steps is {max_steps}: .* above 2$"
        with pytest.raises(ValueError, match=message):
            train.run(resumed(tmp_path / "no-base", max_steps))
    assert not (tmp_path / "resumed").exists()

    # The same for the last checkpoint of the output folder, which is left as it is.
    with pytest.raises(ValueError, match="checkpoint-2 is at update 2 and max_steps is 2"):
        train.run(plain_config(base, out, resume_from_checkpoint=True))
    assert [path.name for path in out.glob("checkpoint-*")] == ["checkpoint-2"]
    assert json.loads((out / "trainer_state.json").read_text())["global_step"] == 2

    # With a larger max_steps the run goes on from the checkpoint.
    train.run(resumed(base, 3))
    state = json.loads((tmp_path / "resumed" / "trainer_state.json").read_text())
    assert state["global_step"] == 3
