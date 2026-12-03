# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Turn a LeRobot dataset into the folder the training reads.

Every row of an episode becomes a training sample: the instruction of the episode, the
frames a prompt shows at the row and the waypoint label of the row. The dataset is a folder
in the LeRobot format v3.x: ``meta/info.json``, the rows in the parquet files below ``data``,
the episodes in the parquet files below ``meta/episodes``, the task texts in
``meta/tasks.parquet`` and, for a camera stored as video, the files that ``video_path`` of
``meta/info.json`` names. What is read of it:

- The episodes in the order of ``episode_index``, the rows of an episode in the order of
  ``frame_index``.
- The label of a row is its ``action``: 24 values, eight waypoints
  ``[forward_m, left_m, yaw_rad]`` in the frame of the row. It is stored as it is.
- The instruction of an episode is the text of the task its rows have. When
  ``meta/episodes`` has the column ``tasks``, that text must be the one task the episode
  has there.
- The episode id is the ``episode_id`` of ``meta/source_episodes.parquet`` when the dataset
  has that file with that column, and ``episode_`` with the ``episode_index`` in six digits
  otherwise.
- The image of a row is, for a camera of dtype ``image``, the encoded image the row holds.
  For a camera of dtype ``video`` it is the frame of the video file of the episode at the
  time ``from_timestamp + frame_index / fps``, converted to RGB as
  :mod:`alpamayo2edge_robotics_sft.video` describes and stored as a JPEG image without
  chroma subsampling. Every frame of a video file must be the frame of one row: a file
  whose frames do not lie where ``meta/episodes`` says the episodes are is refused.

A dataset that contradicts itself is refused, not read one way.

The prepared folder holds

- ``episodes.jsonl``: a line ``{"episode_id", "goal", "rows"}`` per episode, with ``goal``
  the instruction. The rows of the folder are the rows of the episodes in this order.
- ``waypoints.npy``: float32 (rows, 8, 3), the label of every row.
- ``frame_spans.npy``: int64 (rows, 2), where the image of a row starts and ends in the
  frames file of its episode, in bytes.
- ``frames/<episode_id>.jpegs``: the encoded images of the rows of an episode, one after
  the other. The episode id is the name of the file: see :func:`frames_file`.
- ``manifest.json``: the format number and the counts. It is written last, and a folder
  without it is not read.

Command line::

    python -m alpamayo2edge_robotics_sft.prepare --dataset DIR --out DIR
        [--camera KEY] [--episodes N] [--jpeg-quality N] [--workers N]
"""

import argparse
import concurrent.futures
import contextlib
import dataclasses
import errno
import io
import json
import math
import multiprocessing
import multiprocessing.connection
import os
import secrets
import shutil
import signal
import stat
import sys
import threading
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from a2e_robotics_rendering.labels import WAYPOINTS
from PIL import Image

from alpamayo2edge_robotics_sft import video

PREPARED_FORMAT = 1
"""The number ``manifest.json`` holds as ``format``."""
MANIFEST_FILE = "manifest.json"
_MOUNT_POINT = "{} is a mount point and cannot be replaced: name a folder below it"
_MAX_DEFAULT_WORKERS = 8
_TIME_TOLERANCE_S = 1e-4  # LeRobot's own tolerance between the time of a row and of its frame.
# Where meta/episodes says the frames of an episode are: its columns videos/<camera>/<name>.
_CLIP = {
    "chunk_index": pa.int64(),
    "file_index": pa.int64(),
    "from_timestamp": pa.float64(),
    "to_timestamp": pa.float64(),
}
# What the names of the three values of a waypoint end in, when the dataset names them.
_WAYPOINT_VALUES = ("forward_m", "left_m", "yaw_rad")
_WORKER_ENDED = (
    "A process that decodes video ended before its file was done: give fewer --workers when "
    'the system ended it for its memory, and call prepare below if __name__ == "__main__": '
    "when the caller is a script"
)
# Set in a process that decodes video for another: the call has ended when it is set.
_stop: Any = None


class _Stopped(Exception):
    """Ends the work of a process whose call has ended with the error of another process."""


def frames_file(folder: str | Path, episode_id: str) -> Path:
    """Return the file of a prepared folder that holds the frames of an episode.

    The episode id names the file, so it must be one file name.

    Raises:
        ValueError: The id is not text, is empty, ``.`` or ``..``, or holds ``/``, ``\\`` or
            a NUL character: the file would not lie in the frames folder.
    """
    frames = Path(folder) / "frames"
    if (
        isinstance(episode_id, str)
        and episode_id not in ("", ".", "..")
        and not any(character in episode_id for character in "/\\\0")
    ):
        path = frames / f"{episode_id}.jpegs"
        if path.parent == frames:
            return path
    raise ValueError(
        f"The episode id {episode_id!r} cannot name a frames file: an id is text that is one "
        "file name, not empty, not '.' or '..', and without '/', '\\' and the NUL character"
    )


def _reason(error: Exception) -> str:
    """Return the kind of an error and the first line of its message."""
    return f"{type(error).__name__}: {(str(error).splitlines() or [''])[0]}"


def _values(table: pa.Table, name: str) -> np.ndarray:
    """Return a column as an array of shape (rows, values of a row).

    Raises:
        ValueError: The rows do not hold the same number of values, or a row holds a null
            in place of its list of values.
    """
    column = table[name].combine_chunks()
    uneven, width = table.num_rows == 0, 1
    if not uneven and isinstance(column, (pa.ListArray, pa.LargeListArray, pa.FixedSizeListArray)):
        # The length of a null is NaN, which equals no length.
        lengths = pc.list_value_length(column).to_numpy(zero_copy_only=False)
        uneven = bool((lengths != lengths[0]).any())
        width = 0 if uneven else int(lengths[0])
        column = column.flatten()
    if uneven:
        raise ValueError(f"The rows of the column {name} do not hold the same number of values")
    return column.to_numpy(zero_copy_only=False).reshape(table.num_rows, width)


def _numbers(table: pa.Table, name: str) -> np.ndarray:
    """Return a column of numbers as an array of shape (rows, values of a row).

    Raises:
        ValueError: As :func:`_values`, or the column holds something else than numbers.
    """
    values = _values(table, name)
    if values.dtype.kind not in "fiu":
        raise ValueError(f"The column {name} of the data files must hold numbers")
    return values


def _actions(table: pa.Table) -> np.ndarray:
    """Return the action of every row as an array of shape (rows, values of a row).

    A row whose action is null holds NaN, so it is refused with its episode like a value
    that is not finite.

    Raises:
        ValueError: As :func:`_numbers`.
    """
    given = table["action"].is_valid().to_numpy()
    if given.all() or not given.any():
        return _numbers(table, "action")
    held = _numbers(table.filter(pa.array(given)), "action")
    actions = np.full((len(given), held.shape[1]), np.nan)
    actions[given] = held
    return actions


def _whole(table: pa.Table, name: str) -> np.ndarray:
    """Return a column of the data files that holds one whole number in every row.

    Raises:
        ValueError: A row holds no value, several, or one that is not a whole number.
    """
    values = _values(table, name)
    if values.shape[1] != 1 or not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"The column {name} of the data files must hold a whole number per row")
    return values[:, 0]


def _parquet_files(folder: Path) -> list[Path]:
    """Return every parquet file below a folder, in the order of the names.

    Raises:
        ValueError: There is none.
    """
    files = sorted(folder.rglob("*.parquet"))
    if not files:
        raise ValueError(f"{folder} holds no parquet file")
    return files


def _tables(
    files: Sequence[Path], columns: Sequence[str], optional: Sequence[str] = ()
) -> list[pa.Table]:
    """Read columns of parquet files, as the types the first file holds them in.

    Args:
        files: The files.
        columns: The columns every file must have.
        optional: Columns that are read too, after the others, when every file has them.

    Returns:
        The table of each file, with the columns in the order given.

    Raises:
        ValueError: A file is not read as a parquet file, has not the columns, has an
            optional column that another file has not, or holds values that are not of the
            type the first file has for the column.
    """
    names: list[list[str]] = []
    for file in files:
        try:
            names.append(pq.read_schema(file).names)
        except (pa.ArrowException, OSError) as error:
            raise ValueError(f"{file} is not read as a parquet file: {_reason(error)}") from error
    columns = list(columns)
    for file, file_names in zip(files, names, strict=True):
        missing = [name for name in columns if name not in file_names]
        if missing:
            raise ValueError(f"{file} has not the columns {missing}")
    for name in optional:
        has = [name in file_names for file_names in names]
        if all(has):
            columns.append(name)
        elif any(has):
            raise ValueError(
                f"{files[has.index(False)]} has not the column {name}, which "
                f"{files[has.index(True)]} has: give every file the same columns"
            )
    tables: list[pa.Table] = []
    for file in files:
        try:
            table = pq.read_table(file, columns=columns).select(columns)
            tables.append(table.cast(tables[0].schema) if tables else table)
        except (pa.ArrowException, OSError) as error:
            like = f", of the types {files[0]} holds them in" if tables else ""
            raise ValueError(
                f"{file} is not read as a parquet file with the columns {columns}{like}: "
                f"{_reason(error)}"
            ) from error
    return tables


def _some(values: Sequence[Any]) -> str:
    """Return up to twenty values as a message lists them."""
    return f"{list(values[:20])}{' and more' if len(values) > 20 else ''}"


def _twice(values: Sequence[Any]) -> str:
    """Return the values that occur more than once as a message lists them, or no text."""
    seen: set[Any] = set()
    twice: dict[Any, None] = {}
    for value in values:
        if value in seen:
            twice[value] = None
        seen.add(value)
    return _some(list(twice)) if twice else ""


def _info(dataset: Path) -> dict[str, Any]:
    """Read ``meta/info.json`` and check its format, features and frames per second.

    Raises:
        ValueError: There is no such file, it is not a JSON object, the dataset is of
            another format than v3.x, or ``features`` or ``fps`` are not what a dataset has.
    """
    path = dataset / "meta" / "info.json"
    if not path.is_file():
        raise ValueError(f"{dataset} has no meta/info.json: name the folder of a LeRobot dataset")
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        version, features, fps = (info.get(key) for key in ("codebase_version", "features", "fps"))
    except (ValueError, AttributeError, OSError) as error:
        raise ValueError(f"{path} is not read as a JSON object: {error}") from error
    if not isinstance(version, str) or not version.startswith("v3."):
        raise ValueError(f"{dataset} has the LeRobot format {version!r}; only v3.x is read")
    if not isinstance(features, dict) or not all(
        isinstance(feature, dict) for feature in features.values()
    ):
        raise ValueError(f"{path}: features must give every feature its dtype and shape")
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not 0 < fps < math.inf:
        raise ValueError(f"{path}: fps must be a positive number, not {fps!r}")
    return info


def _check_action(features: dict[str, Any]) -> None:
    """Check that the action feature is a label: eight waypoints of three values each.

    Raises:
        ValueError: The feature has not the shape ``[24]``, or names its values in another
            layout than ``forward_m``, ``left_m``, ``yaw_rad`` waypoint after waypoint.
    """
    action = features.get("action", {})
    layout = f"{WAYPOINTS} waypoints [{', '.join(_WAYPOINT_VALUES)}]"
    if action.get("shape") != [WAYPOINTS * 3]:
        raise ValueError(
            f"The action feature has the shape {action.get('shape')}; a label is "
            f"[{WAYPOINTS * 3}]: {layout}"
        )
    names = action.get("names")
    if names is None:
        return
    ends = _WAYPOINT_VALUES * WAYPOINTS
    if not isinstance(names, list) or len(names) != len(ends):
        other = f"has the names {names!r}"
    else:
        other = next(
            (
                f"names its value {number} {name!r}"
                for number, (name, end) in enumerate(zip(names, ends, strict=True))
                if not isinstance(name, str) or not name.endswith(end)
            ),
            None,
        )
    if other is not None:
        raise ValueError(
            f"The action feature {other}; a label is {layout}: give it {len(ends)} names that "
            f"end in {', '.join(_WAYPOINT_VALUES)} waypoint after waypoint, or null"
        )


def _camera(features: dict[str, Any], camera: str | None) -> tuple[str, bool]:
    """Choose the camera feature.

    Returns:
        The key of the feature, and whether it is stored as video.

    Raises:
        ValueError: The dataset has no camera, has several and none is named, or has not
            the one that is named.
    """
    cameras = {
        key: feature.get("dtype") == "video"
        for key, feature in features.items()
        if feature.get("dtype") in ("video", "image")
    }
    if not cameras:
        raise ValueError(
            "The dataset has no feature of dtype video or image: store the frame of every row "
            "as one"
        )
    if camera is None and len(cameras) == 1:
        camera = next(iter(cameras))
    if camera is None:
        raise ValueError(
            f"The dataset has {len(cameras)} features of dtype video or image, "
            f"{sorted(cameras)}: name the camera with --camera"
        )
    if camera not in cameras:
        raise ValueError(f"{camera!r} is not a camera of the dataset, which has {sorted(cameras)}")
    return camera, cameras[camera]


def _tasks(dataset: Path) -> dict[int, Any]:
    """Read the text of every task of ``meta/tasks.parquet`` by its ``task_index``.

    LeRobot writes the file from a pandas table whose index is the text, so the text is the
    column ``task``, or ``__index_level_0__`` when the index has no name. It numbers the tasks
    0, 1, 2, ... in the order of the rows and reads the text of a task by its row: a file
    whose ``task_index`` does not count its rows has a task twice, or another text for a
    task by the column than by the row.

    Raises:
        ValueError: The file has no such columns, or ``task_index`` does not count its rows.
    """
    path = dataset / "meta" / "tasks.parquet"
    (table,) = _tables([path], ["task_index"], optional=("task", "__index_level_0__"))
    if table.num_columns == 1:
        raise ValueError(f"{path} has not the column task or __index_level_0__ with the text")
    for row, number in enumerate(table["task_index"].to_pylist()):
        if number != row:
            raise ValueError(
                f"{path}: task_index must count the rows from 0, as LeRobot writes the tasks "
                f"and reads their text, and row {row} holds {number}"
            )
    return dict(enumerate(table.column(1).to_pylist()))


def _episode_ids(dataset: Path, indices: Sequence[int]) -> list[Any]:
    """Name the episodes: by the ids of ``meta/source_episodes.parquet``, or by their index.

    The file names the episodes when it has the column ``episode_id``. Without the file, or
    without that column in it, an episode is named by its index.

    Raises:
        ValueError: The file is not read as a parquet file, or it has the column and has no
            ``episode_index``, lists an episode twice, does not name every episode, or gives
            two episodes one id.
    """
    source = dataset / "meta" / "source_episodes.parquet"
    named = source.is_file() and _tables([source], [], optional=["episode_id"])[0].num_columns
    if not named:
        return [f"episode_{index:06d}" for index in indices]
    (table,) = _tables([source], ["episode_index", "episode_id"])
    listed = table["episode_index"].to_pylist()
    if _twice(listed):
        raise ValueError(f"{source} lists an episode twice: the episode_index {_twice(listed)}")
    ids = dict(zip(listed, table["episode_id"].to_pylist(), strict=True))
    if not set(indices) <= set(ids):
        raise ValueError(f"{source} does not name every episode of the dataset")
    names = [ids[index] for index in indices]
    if len(set(names)) != len(names):
        raise ValueError(f"{source} gives two episodes the same episode_id")
    return names


def _episodes(dataset: Path, camera: str | None) -> dict[int, dict[str, Any]]:
    """Read what ``meta/episodes`` holds of every episode, by its ``episode_index``.

    Args:
        dataset: The folder of the dataset.
        camera: The camera when it is stored as video, whose files and times are read.

    Returns:
        For each episode its ``length``, ``tasks`` when the files have that column, and for
        a camera the values of ``_CLIP``.

    Raises:
        ValueError: A file has not the columns, a row has no finite number in one of them
            (``tasks`` aside), or an episode is listed twice.
    """
    kinds = {"episode_index": pa.int64(), "length": pa.int64()}
    if camera is not None:
        kinds |= {f"videos/{camera}/{name}": kind for name, kind in _CLIP.items()}
    files = _parquet_files(dataset / "meta" / "episodes")
    entries: list[dict[str, Any]] = []
    for file, table in zip(files, _tables(files, list(kinds), optional=["tasks"]), strict=True):
        for number, (name, kind) in enumerate(kinds.items()):
            try:
                column = table[name].cast(kind)
                valid = not column.null_count and bool(np.isfinite(column.to_numpy()).all())
            except pa.ArrowException:
                valid = False
            if not valid:
                what = "whole" if kind == pa.int64() else "finite"
                raise ValueError(f"{file}: every row must hold a {what} number in {name}")
            table = table.set_column(number, name.rsplit("/", 1)[-1], column)
        entries += table.to_pylist()
    indices = [entry["episode_index"] for entry in entries]
    if _twice(indices):
        raise ValueError(
            f"The files below {dataset / 'meta' / 'episodes'} list an episode twice: the "
            f"episode_index {_twice(indices)}"
        )
    return dict(zip(indices, entries, strict=True))


def _video_file(dataset: Path, template: Any, camera: str, chunk: int, file: int) -> Path:
    """Return the video file of a camera, as ``video_path`` of ``meta/info.json`` names it.

    Raises:
        ValueError: ``video_path`` is not a text that names a file by these values.
    """
    try:
        return dataset / template.format(video_key=camera, chunk_index=chunk, file_index=file)
    except (AttributeError, LookupError, ValueError) as error:
        raise ValueError(
            f"video_path of {dataset / 'meta' / 'info.json'} is {template!r}: it must name the "
            "video file of a camera by video_key, chunk_index and file_index"
        ) from error


def _jpeg(frame: np.ndarray, quality: int) -> bytes:
    """Encode an RGB frame as JPEG without chroma subsampling."""
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="JPEG", quality=quality, subsampling=0)
    return buffer.getvalue()


def _write_frames(path: Path, images: Iterable[bytes]) -> np.ndarray:
    """Write the images of an episode into its frames file.

    Returns:
        int64 of shape (rows, 2): where each image starts and ends in the file, in bytes.
    """
    with open(path, "xb") as file:
        sizes = np.array([file.write(image) for image in images], dtype=np.int64)
    ends = np.cumsum(sizes)
    return np.stack([ends - sizes, ends], axis=1)


@dataclasses.dataclass(frozen=True)
class _Clip:
    """The frames of an episode in a video file.

    Attributes:
        episode_id: The id of the episode, which a message names.
        rows: The number of rows of the episode, each a frame.
        start: The time of the frame of its first row in the file, in seconds.
        frames: The frames file to write, or ``None`` for an episode that is not prepared.
    """

    episode_id: str
    rows: int
    start: float
    frames: Path | None


@dataclasses.dataclass(frozen=True)
class _VideoJob:
    """A video file to decode once.

    Attributes:
        path: The video file.
        clips: Episodes of the file from its first frame on, in the order of their frames.
        whole: Whether these are all episodes of the file: it then has no other frame.
        fps: The frames per second of the dataset.
        quality: The JPEG quality.
    """

    path: Path
    clips: tuple[_Clip, ...]
    whole: bool
    fps: float
    quality: int


def _clip_images(
    decoded: Iterator[tuple[float, Any]], job: _VideoJob, clip: _Clip
) -> Iterator[bytes]:
    """Yield the JPEG image of every row of an episode from the frames of its video file.

    Row ``k`` is the next frame of the file, whose time must be ``clip.start + k / fps``.
    For an episode that is not prepared the frames are only counted: it yields ``b""``.

    Raises:
        ValueError: The next frame of the file is at another time, or the file has ended.
    """
    for row in range(clip.rows):
        if _stop is not None and _stop.is_set():
            raise _Stopped
        time, frame = next(decoded, (None, None))
        due = clip.start + row / job.fps
        if time is None or abs(time - due) > _TIME_TOLERANCE_S:
            found = "has ended" if time is None else f"has its next frame at {time:.6f} s"
            raise ValueError(
                f"Episode {clip.episode_id}, row {row}: its frame is at {due:.6f} s of "
                f"{job.path}, and the video {found}"
            )
        yield b"" if clip.frames is None else _jpeg(video.rgb(frame, job.path), job.quality)


def _video_spans(job: _VideoJob) -> list[np.ndarray | None]:
    """Write the frames files of the episodes of one video file, which is decoded once.

    Returns:
        For each clip what :func:`_write_frames` returns, or ``None`` when the episode is
        not prepared.

    Raises:
        ValueError: The file is not decoded, the frames of the file are not the rows of its
            episodes, one episode after the other, or a frame is not converted to RGB.
    """
    decoded = video.frames(job.path)
    spans: list[np.ndarray | None] = []
    for clip in job.clips:
        images = _clip_images(decoded, job, clip)
        if clip.frames is None:
            for _ in images:
                pass
            spans.append(None)
        else:
            spans.append(_write_frames(clip.frames, images))
    if job.whole:
        left = next(decoded, None)
        if left is not None:
            raise ValueError(f"{job.path} has a frame at {left[0]:.6f} s that is of no episode")
    decoded.close()
    return spans


def _end_with(caller: Any) -> None:
    """End this process, with nothing done on the way out, when its caller has ended."""
    multiprocessing.connection.wait([caller.sentinel])
    os._exit(1)


def _start_worker(stop: Any) -> None:
    """Set up a process that decodes video.

    The caller alone handles an interrupt. A caller that is killed cannot end the process,
    so a thread of the process watches for the end of the caller.
    """
    global _stop
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _stop = stop
    caller = multiprocessing.parent_process()
    threading.Thread(target=_end_with, args=(caller,), daemon=True).start()


def _decode(jobs: Sequence[_VideoJob], workers: int) -> list[list[np.ndarray | None]]:
    """Decode every video file, at most ``workers`` at a time, each in a process of its own.

    One job, or one worker, runs in this process. The first error ends the call: the jobs
    that have not begun are dropped, and those that run stop at their next frame.

    Returns:
        What :func:`_video_spans` returns for each job.

    Raises:
        ChildProcessError: A process ended without the result of its file.
    """
    workers = min(workers, len(jobs))
    if workers <= 1:
        return [_video_spans(job) for job in jobs]
    # A new interpreter per process: nothing of the threads of this one is carried over.
    context = multiprocessing.get_context("spawn")
    stop = context.Event()
    futures: list[concurrent.futures.Future] = []
    with concurrent.futures.ProcessPoolExecutor(
        workers, mp_context=context, initializer=_start_worker, initargs=(stop,)
    ) as pool:
        try:
            for job in jobs:
                futures.append(pool.submit(_video_spans, job))
            for future in concurrent.futures.as_completed(futures):
                future.result()
        except BaseException as error:
            stop.set()
            for future in futures:
                future.cancel()
            if isinstance(error, concurrent.futures.BrokenExecutor):
                raise ChildProcessError(_WORKER_ENDED) from error
            raise
    return [future.result() for future in futures]


class _RowImages:
    """The encoded images of a camera of dtype ``image``, read from the data files.

    One data file is in memory at a time.

    Args:
        files: The data files.
        camera: The image column: binary, or a struct with the field ``bytes``.
    """

    def __init__(self, files: Sequence[Path], camera: str) -> None:
        self._files = files
        self._camera = camera
        self._loaded = -1
        self._column: pa.ChunkedArray | None = None

    def of(self, where: np.ndarray) -> Iterator[bytes]:
        """Yield the image of rows, as the files hold it.

        Args:
            where: int64 of shape (rows, 2), the file of each row and its row in that file.

        Raises:
            ValueError: A file has not the column, or a row holds no image that is read.
        """
        for file, row in where.tolist():
            if file != self._loaded:
                self._column = _tables([self._files[file]], [self._camera])[0][self._camera]
                self._loaded = file
            value = self._column[row].as_py()
            image = value.get("bytes") if isinstance(value, dict) else value
            try:
                Image.open(io.BytesIO(image)).close()  # Reads the header, not the pixels.
            except (TypeError, OSError) as error:
                raise ValueError(
                    f"Row {row} of {self._files[file]} holds no encoded image in "
                    f"{self._camera}: store the bytes of an image file there"
                ) from error
            yield image


def _write(
    dataset: Path,
    own: Path,
    camera: str | None,
    episodes: int | None,
    jpeg_quality: int,
    workers: int,
) -> dict[str, int]:
    """Write the prepared files into ``own``, an empty folder; see :func:`prepare`."""
    info = _info(dataset)
    features, fps = info["features"], info["fps"]
    _check_action(features)
    camera, is_video = _camera(features, camera)

    # The rows of every data file, put in the order of the episodes and of their frames.
    files = _parquet_files(dataset / "data")
    columns = ["episode_index", "frame_index", "task_index", "action"]
    tables = _tables(files, columns, optional=("stop", "timestamp"))
    table = pa.concat_tables(tables)
    if table.num_rows == 0:
        raise ValueError(f"The files below {dataset / 'data'} hold no row")
    present = set(table.column_names)
    where = np.concatenate(
        [
            np.stack([np.full(part.num_rows, number), np.arange(part.num_rows)], axis=1)
            for number, part in enumerate(tables)
        ]
    )
    episode_of_row, frame_of_row, task_of_row = (
        _whole(table, name) for name in ("episode_index", "frame_index", "task_index")
    )
    order = np.lexsort((frame_of_row, episode_of_row))
    indices, first_rows, lengths = np.unique(
        episode_of_row[order], return_index=True, return_counts=True
    )
    actions = _actions(table)
    if actions.shape[1] != WAYPOINTS * 3:
        raise ValueError(f"The rows hold {actions.shape[1]} action values, not {WAYPOINTS * 3}")
    with np.errstate(over="ignore"):  # A value too large for float32 is refused below.
        waypoints = actions[order].astype(np.float32).reshape(-1, WAYPOINTS, 3)
    frame_of_row, task_of_row = frame_of_row[order], task_of_row[order]
    stop = _values(table, "stop")[order].astype(bool).any(axis=1) if "stop" in present else None
    time_of_row = _numbers(table, "timestamp")[order, 0] if "timestamp" in present else None

    meta = _episodes(dataset, camera if is_video else None)
    if set(meta) != set(indices.tolist()):
        apart = sorted(set(meta) ^ set(indices.tolist()))
        raise ValueError(
            "The data files and meta/episodes do not hold the same episodes: only one of "
            f"them has the episode_index {_some(apart)}"
        )

    tasks = _tasks(dataset)
    names = _episode_ids(dataset, indices.tolist())
    index: list[dict[str, Any]] = []
    rows_of: list[slice] = []
    clips: list[tuple[Path, _Clip]] = []
    for name, episode, first, length in zip(
        names, indices.tolist(), first_rows.tolist(), lengths.tolist(), strict=True
    ):
        frames = frames_file(own, name)  # Refuses an id that cannot name a frames file.
        rows = slice(first, first + length)
        on_time = time_of_row is None or (
            np.abs(time_of_row[rows] - np.arange(length) / fps) <= _TIME_TOLERANCE_S
        )
        if (frame_of_row[rows] != np.arange(length)).any() or not np.all(on_time):
            raise ValueError(
                f"Episode {name}: frame_index must count its {length} rows from 0, and "
                f"timestamp must be frame_index / {fps}"
            )
        if meta[episode]["length"] != length:
            raise ValueError(
                f"Episode {name} has {length} rows, and meta/episodes says "
                f"{meta[episode]['length']}"
            )
        finite = np.isfinite(waypoints[rows]).all(axis=(1, 2))
        if not finite.all():
            raise ValueError(
                f"Episode {name}, row {int(np.argmin(finite))}: its action holds a value that "
                "is not a finite number"
            )
        task = np.unique(task_of_row[rows]).tolist()
        goal = tasks.get(task[0]) if len(task) == 1 else None
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError(
                f"Episode {name} has the tasks {task}: an episode has one task, and the "
                "text of the task in meta/tasks.parquet is not empty"
            )
        if meta[episode].get("tasks", [goal]) != [goal]:
            raise ValueError(
                f"Episode {name}: its rows have the task {task[0]}, {goal!r}, and "
                f"meta/episodes lists as its tasks {meta[episode]['tasks']!r}"
            )
        index.append({"episode_id": name, "goal": goal, "rows": length})
        rows_of.append(rows)
        if is_video:
            chunk, file, start, end = (meta[episode][key] for key in _CLIP)
            path = _video_file(dataset, info.get("video_path"), camera, chunk, file)
            if round((end - start) * fps) != length:
                raise ValueError(
                    f"Episode {name} has {length} rows, and meta/episodes gives it "
                    f"{(end - start) * fps:g} frames of {path}: from {start} s to {end} s"
                )
            clips.append((path, _Clip(name, length, start, frames)))

    # The first episodes alone are prepared when a number of them is given.
    count = len(index) if episodes is None else min(episodes, len(index))
    index, rows_of = index[:count], rows_of[:count]
    total = rows_of[-1].stop
    (own / "frames").mkdir()
    if is_video:
        spans = _video_frames(clips, count, fps, jpeg_quality, workers)
    else:
        images = _RowImages(files, camera)
        spans = [
            _write_frames(frames_file(own, entry["episode_id"]), images.of(where[order[rows]]))
            for entry, rows in zip(index, rows_of, strict=True)
        ]
    np.save(own / "waypoints.npy", waypoints[:total])
    np.save(own / "frame_spans.npy", np.concatenate(spans))
    with open(own / "episodes.jsonl", "x", encoding="utf-8") as file:
        file.writelines(json.dumps(entry, ensure_ascii=False) + "\n" for entry in index)
    counts = {"episodes": count, "rows": total}
    manifest = {"format": PREPARED_FORMAT, **counts, "waypoints_per_row": WAYPOINTS}
    with open(own / MANIFEST_FILE, "x", encoding="utf-8") as file:
        file.write(json.dumps(manifest) + "\n")
    without_stop = sum(stop is None or not stop[rows].any() for rows in rows_of)
    return {**counts, "episodes_without_stop": int(without_stop)}


def _video_frames(
    clips: Sequence[tuple[Path, _Clip]], count: int, fps: float, quality: int, workers: int
) -> list[np.ndarray]:
    """Write the frames files of the first episodes of a dataset from their video files.

    A video file that holds none of them is not opened. One that holds some is decoded from
    its first frame to the last frame of theirs, and is checked to have no further frame
    when that is the last frame of its episodes.

    Args:
        clips: For each episode of the dataset its video file and its frames in it.
        count: The number of episodes to prepare.
        fps: The frames per second of the dataset.
        quality: The JPEG quality.
        workers: The number of video files that are decoded at a time.

    Returns:
        For each of the ``count`` episodes what :func:`_write_frames` returns.

    Raises:
        ValueError: A video file does not exist or is not decoded, or its frames are not
            the rows of its episodes, one episode after the other.
    """
    in_file: dict[Path, list[int]] = {}
    for episode, (path, _) in enumerate(clips):
        in_file.setdefault(path, []).append(episode)
    jobs: list[_VideoJob] = []
    read_of: list[list[int]] = []
    for path, held in in_file.items():
        held.sort(key=lambda episode: clips[episode][1].start)
        wanted = [number for number, episode in enumerate(held) if episode < count]
        if not wanted:
            continue
        if not path.is_file():
            name = clips[held[wanted[0]]][1].episode_id
            raise ValueError(f"{path}, the video file of episode {name}, does not exist")
        read = held[: wanted[-1] + 1]  # The file is not decoded beyond these episodes.
        found = tuple(
            clips[episode][1]
            if episode < count
            else dataclasses.replace(clips[episode][1], frames=None)
            for episode in read
        )
        jobs.append(_VideoJob(path, found, len(read) == len(held), fps, quality))
        read_of.append(read)
    spans: list[np.ndarray | None] = [None] * count
    for read, written in zip(read_of, _decode(jobs, workers), strict=True):
        for episode, span in zip(read, written, strict=True):
            if episode < count:
                spans[episode] = span
    return spans


def _available_cpus() -> int:
    """Return the number of CPUs this process may run on."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def prepare(
    dataset: str | Path,
    out: str | Path,
    camera: str | None = None,
    episodes: int | None = None,
    jpeg_quality: int = 95,
    workers: int | None = None,
) -> dict[str, int]:
    """Write the prepared folder of a LeRobot dataset.

    The files are written into a new folder beside ``out``, named like ``out`` with
    ``.prepare-`` and a random number after it, which is renamed to ``out`` when it is
    complete. So ``out`` holds the whole prepared folder or nothing of the call, and of
    several calls that name the same ``out`` at most one succeeds: the others raise
    ``FileExistsError`` and leave ``out`` as it is.

    Args:
        dataset: The folder of the dataset, in the LeRobot format v3.x. See the module for
            what is read of it.
        out: The prepared folder. It must not exist yet, or be empty: an empty folder is
            replaced by the prepared one, which takes over its permission bits and nothing
            else of it. The folder that holds ``out`` must be writable.
        camera: The key of the camera feature. A dataset with one feature of dtype ``video``
            or ``image`` needs none.
        episodes: Prepare this many episodes, the first in the order of ``episode_index``,
            for a trial on a part of the dataset. Their files are the same, byte for byte,
            as when all are prepared. The rows and ``meta`` of every episode are still
            checked; of the video files only the frames up to the last of these episodes
            are decoded.
        jpeg_quality: The JPEG quality, 1 to 100, at which the frames of a camera stored as
            video are stored. The images of a camera of dtype ``image`` are copied.
        workers: The number of video files that are decoded at a time, each in a process of
            its own that takes one CPU. The default is the number of CPUs the process may
            run on, and at most 8. The prepared folder does not depend on it. The processes
            are started with the spawn method, which imports the main module of the caller:
            a script calls ``prepare`` below ``if __name__ == "__main__":``. Without that
            guard every process runs the script again, and the call ends with an error.

    Returns:
        ``episodes`` and ``rows``, the counts of the prepared folder, and
        ``episodes_without_stop``, the number of episodes in which no row is flagged
        ``stop``: every episode when the dataset has no column ``stop``.

    Raises:
        FileExistsError: ``out`` exists and is not an empty folder, when the call begins
            or when the prepared folder is complete. A link that leads to nothing counts.
        PermissionError: The folder that holds ``out`` is not writable, or ``out`` exists
            and cannot be listed.
        ImportError: The camera is stored as video and PyAV is not installed.
        ChildProcessError: A process that decodes video ended before its file was done: the
            system ended it, or the caller is a script without the guard named at ``workers``.
        ValueError: ``out`` is a mount point or the working folder of the process, which
            cannot be replaced; ``episodes``, ``jpeg_quality`` or ``workers`` is not a
            number that can be used; the dataset is of another format than v3.x;
            ``meta/info.json`` or a parquet file is not read, or lacks a key, a column or a
            value that is used; the action is not 24 finite numbers in the layout of a
            label; the camera is not determined; an episode has several tasks, an empty
            task text, another task in ``meta/episodes`` than in its rows, or an id that is
            not a file name; an episode is listed twice in ``meta/episodes``, or in a
            ``meta/source_episodes.parquet`` with the column ``episode_id``; ``task_index``
            of ``meta/tasks.parquet`` does not count its rows; the rows, ``meta/episodes``
            and the frames of a video file do not agree on the rows of the episodes; or a
            video is not decoded or is of a pixel format or colour matrix that is not
            converted.

    After an error ``out`` holds nothing of this call, and the new folder is removed. A
    process that is killed leaves the new folder behind, and the processes that decode for it
    end with it.
    """
    if not 1 <= jpeg_quality <= 100:
        raise ValueError(f"A JPEG quality is 1 to 100, not {jpeg_quality}")
    if episodes is not None and episodes < 1:
        raise ValueError(f"The number of episodes to prepare is at least 1, not {episodes}")
    if workers is None:
        workers = min(_MAX_DEFAULT_WORKERS, _available_cpus())
    if workers < 1:
        raise ValueError(f"The number of workers is at least 1, not {workers}")
    out = Path(out)
    if os.path.lexists(out):
        try:
            taken = not out.is_dir() or any(out.iterdir())
        except PermissionError as error:
            raise PermissionError(
                f"{out} cannot be listed, so it is not known to be empty: make it readable or "
                "name another folder"
            ) from error
        if taken:
            raise FileExistsError(f"{out} exists and is not an empty folder")
    # A link to an empty folder names that folder.
    target = out.resolve()
    if os.path.ismount(target):
        raise ValueError(_MOUNT_POINT.format(out))
    if out.exists() and out.samefile(os.curdir):
        raise ValueError(
            f"{out} is the working folder and cannot be replaced: change to another folder first"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    own: Path | None = None
    try:
        while own is None:
            own = target.with_name(f"{target.name}.prepare-{secrets.token_hex(8)}")
            try:
                own.mkdir()
            except FileExistsError:
                own = None  # The name is taken: that folder is not of this call.
            except PermissionError as error:
                raise PermissionError(
                    f"{target.parent} must be writable: the prepared folder is written beside "
                    f"{out} and renamed"
                ) from error
        # An empty folder that is given passes its permission bits on. Until the last write
        # the owner may write.
        bits: int | None = None
        with contextlib.suppress(FileNotFoundError):
            mode = target.stat().st_mode
            if stat.S_ISDIR(mode):
                bits = stat.S_IMODE(mode)
                own.chmod(bits | stat.S_IRWXU)
        summary = _write(Path(dataset), own, camera, episodes, jpeg_quality, workers)
        if bits is not None:
            own.chmod(bits)
        try:
            # One atomic step, which fails when the target is not an empty folder.
            os.rename(own, target)
        except OSError as error:
            # A mount point that the check above did not see.
            if error.errno in (errno.EBUSY, errno.EXDEV):
                raise ValueError(_MOUNT_POINT.format(out)) from error
            if error.errno not in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOTDIR):
                raise
            raise FileExistsError(f"{out} exists and is not an empty folder") from error
        return summary
    except BaseException:
        if own is not None:
            with contextlib.suppress(OSError):
                own.chmod(stat.S_IRWXU)  # The bits of a read-only target may be on it.
            shutil.rmtree(own, ignore_errors=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``prepare`` from the command line and print its summary as one JSON line.

    Returns:
        0, or 1 after printing what is wrong with the input.
    """
    parser = argparse.ArgumentParser(
        prog="python -m alpamayo2edge_robotics_sft.prepare",
        description="Turn a LeRobot dataset into the folder the training reads.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        metavar="DIR",
        help="The folder of the LeRobot dataset, format v3.x.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        metavar="DIR",
        help="The prepared folder; it must not exist yet or be empty.",
    )
    parser.add_argument(
        "--camera",
        metavar="KEY",
        help="The camera feature, for a dataset with several of dtype video or image.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        metavar="N",
        help="Prepare the first N episodes, for a trial on a part of the dataset.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        metavar="N",
        help="JPEG quality of the frames decoded from video, 1 to 100 (default: %(default)s).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        metavar="N",
        help="Video files decoded at a time, one CPU each (default: the CPUs available, at "
        f"most {_MAX_DEFAULT_WORKERS}).",
    )
    arguments = parser.parse_args(argv)
    try:
        summary = prepare(
            arguments.dataset,
            arguments.out,
            arguments.camera,
            arguments.episodes,
            arguments.jpeg_quality,
            arguments.workers,
        )
    except (ValueError, OSError, ImportError) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
