# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A made-up LeRobot dataset for the tests.

Nothing here comes from a dataset: the poses are a short arc, the frames are made-up
pictures, and the ids and the instructions are invented. The folder is written by hand with
pyarrow in the layout of the LeRobot format v3.0, with the files and columns the prepare
step reads.
"""

import dataclasses
import io
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from a2e_robotics_rendering.conventions import planar_to_world
from a2e_robotics_rendering.labels import WAYPOINTS, waypoints_from_poses
from PIL import Image

CAMERA = "observation.images.front"
FPS = 2
GOAL = "Walk past made-up sofa {number} and stop."
"""The instruction of episode ``number``: every episode has its own."""
FRAME_WIDTH, FRAME_HEIGHT = 160, 90
STEP_M = 0.25
TURN_PER_STEP_RAD = 0.05
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"


@dataclasses.dataclass
class Episode:
    """A made-up episode, as :func:`write_dataset` stores it.

    Attributes:
        episode_id: The id ``meta/source_episodes.parquet`` gives the episode.
        goal: The instruction.
        waypoints: float32 of shape (rows, 8, 3), the label of every row: its ``action``.
        frames: The picture of every row, uint8 RGB of shape (90, 160, 3).
        images: The picture of every row as a JPEG image: what a camera of dtype ``image``
            stores.
    """

    episode_id: str
    goal: str
    waypoints: np.ndarray
    frames: list[np.ndarray]
    images: list[bytes]


def _picture(generator: np.random.Generator) -> np.ndarray:
    """A smooth picture, which a video codec keeps: a colour of its own under a ramp."""
    colour = generator.integers(40, 216, size=3)
    ramp = np.linspace(-30.0, 30.0, FRAME_WIDTH)[None, :, None]
    picture = np.broadcast_to(colour + ramp, (FRAME_HEIGHT, FRAME_WIDTH, 3))
    return np.ascontiguousarray(picture.round().astype(np.uint8))


def _jpeg(picture: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(picture).save(buffer, format="JPEG")
    return buffer.getvalue()


def _episode(number: int, rows: int) -> Episode:
    """Walk steps of 0.25 m along a gentle left turn and stop at the last row."""
    generator = np.random.default_rng(number)
    yaw = TURN_PER_STEP_RAD * np.arange(rows)
    x = STEP_M * np.concatenate([[0.0], np.cumsum(np.cos(yaw[:-1]))])
    y = STEP_M * np.concatenate([[0.0], np.cumsum(np.sin(yaw[:-1]))])
    position, rotation = planar_to_world(x, y, yaw, 0.0)
    stop = np.arange(rows) == rows - 1
    labels = [waypoints_from_poses(position, rotation, stop, row) for row in range(rows)]
    frames = [_picture(generator) for _ in range(rows)]
    return Episode(
        episode_id=f"made-up-{number}",
        goal=GOAL.format(number=number),
        waypoints=np.asarray(labels, dtype=np.float32),
        frames=frames,
        images=[_jpeg(frame) for frame in frames],
    )


def _write_video(path: Path, frames: Sequence[np.ndarray]) -> None:
    """Encode pictures as H.264, one frame per picture at ``FPS``."""
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=FPS, options={"crf": "10"})
        stream.width, stream.height, stream.pix_fmt = FRAME_WIDTH, FRAME_HEIGHT, "yuv420p"
        for frame in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        container.mux(stream.encode())


def write_dataset(
    folder: Path, rows_per_episode: Sequence[int] = (12, 7, 14), video: bool = False
) -> list[Episode]:
    """Write episodes ``made-up-0``, ``made-up-1``, ... as a LeRobot dataset and return them.

    The pictures are the same in every call. The label of a row is what
    ``a2e_robotics_rendering.labels.waypoints_from_poses`` makes of the poses.

    Args:
        folder: Where the dataset goes; it does not exist yet.
        rows_per_episode: The number of rows of each episode.
        video: Store the camera as video, the first two episodes in one file and the others
            in a second one, and not as an image in every row. Needs PyAV.
    """
    episodes = [_episode(number, rows) for number, rows in enumerate(rows_per_episode)]
    numbers = range(len(episodes))
    lengths = [len(episode.frames) for episode in episodes]
    features = {
        CAMERA: {
            "dtype": "video" if video else "image",
            "shape": [FRAME_HEIGHT, FRAME_WIDTH, 3],
            "names": ["height", "width", "channels"],
        },
        "action": {
            "dtype": "float32",
            "shape": [WAYPOINTS * 3],
            "names": [
                f"waypoint_{waypoint}_{value}"
                for waypoint in range(1, WAYPOINTS + 1)
                for value in ("forward_m", "left_m", "yaw_rad")
            ],
        },
        "stop": {"dtype": "bool", "shape": [1], "names": ["stop"]},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        **{
            name: {"dtype": "int64", "shape": [1], "names": None}
            for name in ("frame_index", "episode_index", "index", "task_index")
        },
    }
    info = {
        "codebase_version": "v3.0",
        "robot_type": "made-up",
        "fps": FPS,
        "total_episodes": len(episodes),
        "total_frames": sum(lengths),
        "total_tasks": len(episodes),
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": VIDEO_PATH if video else None,
        "features": features,
    }
    (folder / "meta").mkdir(parents=True)
    (folder / "meta" / "info.json").write_text(json.dumps(info, indent=4), encoding="utf-8")

    rows = [(number, row) for number in numbers for row in range(lengths[number])]
    columns = {
        "action": pa.array(
            [episodes[number].waypoints[row].reshape(-1) for number, row in rows],
            type=pa.list_(pa.float32(), WAYPOINTS * 3),
        ),
        "stop": pa.array([row == lengths[number] - 1 for number, row in rows]),
        "timestamp": pa.array([row / FPS for _, row in rows], type=pa.float32()),
        "frame_index": pa.array([row for _, row in rows], type=pa.int64()),
        "episode_index": pa.array([number for number, _ in rows], type=pa.int64()),
        "index": pa.array(range(len(rows)), type=pa.int64()),
        "task_index": pa.array([number for number, _ in rows], type=pa.int64()),
    }
    if not video:
        images = [
            {"bytes": episodes[number].images[row], "path": f"frame-{row:06d}.jpg"}
            for number, row in rows
        ]
        kind = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
        columns = {CAMERA: pa.array(images, type=kind), **columns}
    (folder / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.table(columns), folder / "data" / "chunk-000" / "file-000.parquet")

    listed = {
        "episode_index": pa.array(numbers, type=pa.int64()),
        "tasks": pa.array([[episode.goal] for episode in episodes]),
        "length": pa.array(lengths, type=pa.int64()),
    }
    if video:
        # The episodes of a file follow one another, the first one at 0 s.
        files = [min(number // 2, 1) for number in numbers]
        starts = [
            sum(lengths[other] for other in range(number) if files[other] == files[number])
            for number in numbers
        ]
        for file in sorted(set(files)):
            path = VIDEO_PATH.format(video_key=CAMERA, chunk_index=0, file_index=file)
            held = [episode for episode, of in zip(episodes, files, strict=True) if of == file]
            _write_video(folder / path, [frame for episode in held for frame in episode.frames])
        ends = [start + length for start, length in zip(starts, lengths, strict=True)]
        listed |= {
            f"videos/{CAMERA}/chunk_index": pa.array([0] * len(episodes), type=pa.int64()),
            f"videos/{CAMERA}/file_index": pa.array(files, type=pa.int64()),
            f"videos/{CAMERA}/from_timestamp": pa.array([start / FPS for start in starts]),
            f"videos/{CAMERA}/to_timestamp": pa.array([end / FPS for end in ends]),
        }
    (folder / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    pq.write_table(
        pa.table(listed), folder / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    )
    tasks = {
        "task_index": pa.array(numbers, type=pa.int64()),
        "task": pa.array([episode.goal for episode in episodes]),
    }
    pq.write_table(pa.table(tasks), folder / "meta" / "tasks.parquet")
    names = {
        "episode_index": pa.array(numbers, type=pa.int64()),
        "episode_id": pa.array([episode.episode_id for episode in episodes]),
    }
    pq.write_table(pa.table(names), folder / "meta" / "source_episodes.parquet")
    return episodes
