# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The training samples of a prepared folder, and the batch the model is trained on.

A sample is one row of an episode: the instruction, the frames a prompt shows at that row
and the waypoint label of the row. Every row is a sample, and the last row of every episode
is a sample several more times. The order in which an epoch draws the samples is that of
:mod:`alpamayo2edge_robotics_sft.sampling`. The collator builds the prompt with the released
package, as the policy does when it predicts.
"""

import contextlib
import errno
import io
import json
import os
import stat
from collections.abc import Sequence
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import torch
from a2e_robotics_rendering.labels import WAYPOINTS, history_frame_indices
from alpamayo2_edge_robotics.config import Alpamayo2EdgeRoboticsConfig
from alpamayo2_edge_robotics.processor import Alpamayo2EdgeRoboticsProcessor
from alpamayo2_edge_robotics.prompt import build_conversation
from PIL import Image

from alpamayo2edge_robotics_sft.prepare import MANIFEST_FILE, PREPARED_FORMAT, frames_file


_LINK = "The files of a prepared folder are read from the folder itself: {} is {}"


def open_frames(folder: str | Path, episode_id: str) -> BinaryIO:
    """Open the frames file of an episode of a prepared folder for reading.

    The file is read from the prepared folder itself: a symbolic link in place of the folder
    ``frames`` or of the file is not followed.

    Raises:
        ValueError: The id is not a file name, see
            :func:`alpamayo2edge_robotics_sft.prepare.frames_file`; or the folder ``frames``
            or the file is a symbolic link, or the file is not a regular file.
    """
    path = frames_file(folder, episode_id)
    flags = os.O_RDONLY | os.O_NOFOLLOW
    try:
        # O_PATH: the folder is searched, not listed, so search permission is enough.
        search = getattr(os, "O_PATH", os.O_RDONLY) | os.O_NOFOLLOW | os.O_DIRECTORY
        frames = os.open(path.parent, search)
    except OSError as error:
        if path.parent.is_symlink():  # O_NOFOLLOW does not open a link.
            raise ValueError(_LINK.format(path.parent, "a link")) from error
        raise
    try:
        # The file is opened in the folder that was opened, whatever its name leads to by
        # then. O_NONBLOCK: a named pipe is refused below, not waited for.
        descriptor = os.open(path.name, flags | os.O_NONBLOCK, dir_fd=frames)
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.EMLINK):  # What O_NOFOLLOW gives for a link.
            raise ValueError(_LINK.format(path, "a link")) from error
        if error.errno == errno.ENXIO:  # A socket.
            raise ValueError(_LINK.format(path, "not a regular file")) from error
        error.filename = os.fspath(path)  # The error names the path, not the name in the folder.
        raise
    finally:
        os.close(frames)
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise ValueError(_LINK.format(path, "not a regular file"))
    return os.fdopen(descriptor, "rb")


def sample_rows(rows_per_episode: Sequence[int], last_row_extra_copies: int) -> np.ndarray:
    """List the samples of episodes with the given numbers of rows.

    Args:
        rows_per_episode: The number of rows of each episode, at least 1.
        last_row_extra_copies: How many more times the last row of an episode is a sample.

    Returns:
        int64 of shape (S, 2), a sample per line as ``[episode, row]``: first every row of
        every episode in order, then the extra copies of the last row of each episode.

    Raises:
        ValueError: An episode without rows, or a negative number of copies.
    """
    rows = np.asarray(rows_per_episode, dtype=np.int64).reshape(-1)
    if (rows < 1).any() or last_row_extra_copies < 0:
        raise ValueError("Every episode has at least one row, and copies are not negative")
    episodes = np.arange(len(rows), dtype=np.int64)
    row_of_folder = np.arange(rows.sum(), dtype=np.int64)
    first_row = np.repeat(np.cumsum(rows) - rows, rows)
    every_row = np.stack([np.repeat(episodes, rows), row_of_folder - first_row], axis=1)
    last_rows = np.repeat(np.stack([episodes, rows - 1], axis=1), last_row_extra_copies, axis=0)
    return np.concatenate([every_row, last_rows])


class PreparedEpisodes(torch.utils.data.Dataset):
    """The samples of a folder written by :func:`alpamayo2edge_robotics_sft.prepare.prepare`.

    Sample ``i`` is row ``i`` of the folder for ``i`` below the number of rows; the copies of
    the last rows follow. The frames file of an episode is opened for one sample and closed
    again, so the dataset can be read by several worker processes.

    Args:
        folder: The prepared folder.
        last_row_extra_copies: How many more times the last row of an episode is a sample.

    Attributes:
        episodes: The lines of ``episodes.jsonl``. Their ``episode_id``, ``goal`` and
            ``rows`` are read, and no other key.
        rows: The number of rows of all episodes.
        samples: int64 of shape (S, 2), the ``[episode, row]`` of every sample.
        waypoints: float32 of shape (rows, 8, 3), the label of every row, memory-mapped.
        frame_spans: int64 of shape (rows, 2), where the encoded image of every row starts
            and ends in the frames file of its episode, memory-mapped.

    Raises:
        ValueError: The folder has no ``manifest.json``, has another format, or its files do
            not agree on the numbers of episodes and rows; or an episode id is not a file
            name, see :func:`alpamayo2edge_robotics_sft.prepare.frames_file`; or a file of
            the folder, its folder ``frames`` or the frames file of an episode is a symbolic
            link, or a file of the folder is not a regular file. The folder itself may be
            given through a symbolic link. The files are checked when the folder is loaded,
            and the frames file of a sample again when it is read, see :func:`open_frames`.
    """

    def __init__(self, folder: str | Path, last_row_extra_copies: int = 5) -> None:
        self.folder = Path(folder)
        if not (self.folder / MANIFEST_FILE).is_file():
            raise ValueError(f"{self.folder} has no {MANIFEST_FILE}: it is not a prepared folder")
        # What is read comes from the folder itself: a link in place of a file, of the frames
        # folder or, below, of a frames file is refused, and so is a pipe in place of a file.
        for name in (MANIFEST_FILE, "episodes.jsonl", "waypoints.npy", "frame_spans.npy", "frames"):
            path = self.folder / name
            if path.is_symlink():
                raise ValueError(_LINK.format(path, "a link"))
            if name != "frames" and path.exists() and not path.is_file():
                raise ValueError(_LINK.format(path, "not a regular file"))
        manifest = json.loads((self.folder / MANIFEST_FILE).read_text(encoding="utf-8"))
        if manifest.get("format") != PREPARED_FORMAT:
            raise ValueError(f"{self.folder} has format {manifest.get('format')!r}")
        with open(self.folder / "episodes.jsonl", encoding="utf-8") as file:
            self.episodes: list[dict[str, Any]] = [
                json.loads(line) for line in file if line.strip()
            ]
        # Refuse an episode id that cannot name its frames file, and a frames file that is a
        # link. The frames folder is listed once; a name that the listing does not show as a
        # file, and every name of a folder that cannot be listed, is looked at by itself.
        files: set[bytes] = set()
        with contextlib.suppress(OSError), os.scandir(self.folder / "frames") as entries:
            files = {os.fsencode(entry.name) for entry in entries if not entry.is_symlink()}
        for entry in self.episodes:
            path = frames_file(self.folder, entry["episode_id"])
            if os.fsencode(path.name) not in files and path.is_symlink():
                raise ValueError(_LINK.format(path, "a link"))
        rows_per_episode = [entry["rows"] for entry in self.episodes]
        self.rows = int(sum(rows_per_episode))
        self.waypoints = np.load(self.folder / "waypoints.npy", mmap_mode="r")
        self.frame_spans = np.load(self.folder / "frame_spans.npy", mmap_mode="r")
        if (
            (manifest.get("episodes"), manifest.get("rows")) != (len(self.episodes), self.rows)
            or manifest.get("waypoints_per_row") != WAYPOINTS
            or self.waypoints.shape != (self.rows, WAYPOINTS, 3)
            or self.frame_spans.shape != (self.rows, 2)
        ):
            raise ValueError(f"The files of {self.folder} do not agree on its episodes and rows")
        self._first_row = np.cumsum(rows_per_episode) - rows_per_episode
        self.samples = sample_rows(rows_per_episode, last_row_extra_copies)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Read one sample.

        Returns:
            ``goal``, the instruction of the episode; ``frames``, the frames the prompt shows
            at the row, oldest first, each uint8 RGB of shape (H, W, 3); ``frame_indices``,
            the row of each frame in its episode; ``waypoints``, float32 of shape (8, 3) in
            metres and radians.
        """
        episode, row = (int(value) for value in self.samples[index])
        entry = self.episodes[episode]
        first_row = int(self._first_row[episode])
        frame_indices = history_frame_indices(row)
        frames = []
        with open_frames(self.folder, entry["episode_id"]) as file:
            for frame_index in frame_indices:
                start, end = (int(value) for value in self.frame_spans[first_row + frame_index])
                file.seek(start)
                image = Image.open(io.BytesIO(file.read(end - start)))
                frames.append(np.array(image.convert("RGB")))
        return {
            "goal": entry["goal"],
            "frames": frames,
            "frame_indices": frame_indices,
            "waypoints": np.array(self.waypoints[first_row + row], dtype=np.float32),
        }


class WaypointCollator:
    """Makes the batch of the trainable model from samples of :class:`PreparedEpisodes`.

    The waypoints of the embodiment must have no clock: the inputs an embodiment with a clock
    conditions on, the interval between waypoints and the pose history, are zero and masked.

    Args:
        checkpoint: The released checkpoint, for its tokenizer and processor files.
        config: The configuration of the model that is trained.
        embodiment: The name of the embodiment the samples are of, one of
            ``config.embodiment_names``.

    Raises:
        ValueError: The checkpoint has no such embodiment, its waypoints have a clock, or the
            checkpoint does not predict 8 waypoints.
    """

    def __init__(
        self, checkpoint: str | Path, config: Alpamayo2EdgeRoboticsConfig, embodiment: str
    ) -> None:
        self.processor = Alpamayo2EdgeRoboticsProcessor(checkpoint)
        self.embodiment_id = config.embodiment_id(embodiment)
        if config.action_interval_s[self.embodiment_id] != 0:
            raise ValueError(
                f"The waypoints of {embodiment!r} have a clock; only an embodiment whose "
                "waypoints are spaced along the path is covered"
            )
        if config.action_horizon != WAYPOINTS:
            raise ValueError(f"A label has {WAYPOINTS} waypoints, not {config.action_horizon}")
        self.pose_history_horizon = config.pose_history_horizon
        self.model_max_length = config.model_max_length

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """Build the prompts of the samples and stack their labels.

        Returns:
            The processor's ``input_ids``, ``attention_mask``, ``mm_token_type_ids`` (int64
            (B, L), padded on the left), ``pixel_values`` (float32 (patches, values)) and
            ``image_grid_thw`` (int64 (images, 3)); ``embodiment_id`` (int64 (B,));
            ``action_interval_s`` (float32 (B,), zeros); ``pose_history`` and
            ``pose_history_mask`` (float32 zeros and bool False of shape (B, K, 3), with K
            the pose history horizon of the checkpoint); ``pose_history_time_s`` and
            ``pose_history_time_mask`` (float32 zeros and bool False of shape (B, K)); and
            ``waypoints`` (float32 (B, 8, 3), metres and radians, not normalized).

        Raises:
            ValueError: A prompt is longer than the checkpoint's ``model_max_length``.
        """
        batch = self.processor(
            [
                build_conversation(sample["goal"], sample["frames"], sample["frame_indices"])
                for sample in samples
            ]
        )
        # The batch is padded on the left to its longest prompt.
        longest = batch["input_ids"].shape[1]
        if longest > self.model_max_length:
            raise ValueError(
                f"A prompt has {longest} tokens; the checkpoint takes {self.model_max_length}"
            )
        rows, poses = len(samples), self.pose_history_horizon
        waypoints = np.stack([sample["waypoints"] for sample in samples])
        batch.update(
            embodiment_id=torch.full((rows,), self.embodiment_id, dtype=torch.int64),
            action_interval_s=torch.zeros(rows, dtype=torch.float32),
            pose_history=torch.zeros(rows, poses, 3, dtype=torch.float32),
            pose_history_mask=torch.zeros(rows, poses, 3, dtype=torch.bool),
            pose_history_time_s=torch.zeros(rows, poses, dtype=torch.float32),
            pose_history_time_mask=torch.zeros(rows, poses, dtype=torch.bool),
            waypoints=torch.as_tensor(waypoints, dtype=torch.float32),
        )
        return batch
