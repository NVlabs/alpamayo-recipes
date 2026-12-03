# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decode the frames of a video file and convert them to RGB.

PyAV (the package ``av``) decodes. The conversion to RGB is computed here in whole numbers
from the planes of a decoded frame, so a frame gives the same RGB values with every version
of PyAV. The arithmetic is that of FFmpeg's own conversion when it is asked for accurate
rounding and full chroma interpolation with a bilinear filter:

- The matrix and the range are those the frame is tagged with: BT.601 or BT.709, limited
  or full range. A frame without tags is read as BT.601 in limited range, which is what the
  LeRobot writer encodes. The pixel formats are the 8-bit ``yuv420p`` and ``yuv444p``, and
  ``yuvj420p`` and ``yuvj444p``, the names FFmpeg gives them in full range.
- The chroma of a 4:2:0 frame is interpolated bilinearly, each chroma sample lying in the
  middle of the four luma samples it stands for. A tag that places the chroma elsewhere is
  not read: PyAV does not give it in every version.
- The factors of the matrix are whole multiples of ``2 ** -13``, and a value is rounded to
  the nearest of 0 to 255.

PyAV is imported when a file is opened, so the training, which reads no video, runs without it.
"""

import functools
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

# Whether the chroma planes of a pixel format have half the width and height of the luma.
_CHROMA_HALVED = {"yuv420p": True, "yuvj420p": True, "yuv444p": False, "yuvj444p": False}
# The factors of Cr in red, Cb in blue, Cb in green and Cr in green for the limited range,
# in units of 2 ** -16, by the matrix a frame is tagged with as FFmpeg numbers them: 1 is
# BT.709, 2 no tag, 5 BT.470BG and 6 SMPTE 170M, the two names of BT.601.
_BT601 = (104597, 132201, 25675, 53279)
_CHROMA_FACTORS = {1: (117489, 138438, 13975, 34925), 2: _BT601, 5: _BT601, 6: _BT601}
_FULL_RANGE = 2  # FFmpeg's number of the full range; no tag and the limited range are 0 and 1.
_FRACTION_BITS = 17  # A term of a channel is in units of 2 ** -17 of a level.


def frames(path: Path) -> Iterator[tuple[float, Any]]:
    """Decode a video file from its first frame to its last, in the order of presentation.

    One thread decodes, so the processes of a caller that decodes several files at a time
    take one CPU each.

    Yields:
        The presentation time of a frame in seconds, and the frame as PyAV decodes it: give
        it to :func:`rgb`.

    Raises:
        ImportError: PyAV is not installed.
        ValueError: The file is not decoded as a video, or a frame has no presentation time.
    """
    try:
        import av
    except ImportError as error:
        raise ImportError(
            "A camera stored as video is decoded with PyAV: install the package 'av', 15 or later"
        ) from error
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError(f"{path} holds no video stream")
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            for frame in container.decode(stream):
                if frame.pts is None:
                    raise ValueError(f"A frame of {path} has no presentation time")
                yield float(frame.pts * stream.time_base), frame
    except av.error.FFmpegError as error:
        raise ValueError(f"{path} is not decoded as a video: {error}") from error


@functools.cache
def _factors(matrix: int, full_range: bool) -> tuple[int, int, int, int, int, int]:
    """Return the luma offset and the factors of a conversion, as FFmpeg rounds them.

    Returns:
        The value of black in the luma plane; the factor of the luma, in units of
        ``2 ** -_FRACTION_BITS``; and the factors of Cr in red, of Cb in green, of Cr in
        green and of Cb in blue, in units of ``2 ** -13``. The green factors are subtracted.
    """
    red_cr, blue_cb, green_cb, green_cr = _CHROMA_FACTORS[matrix]
    luma = 1 << 16
    if full_range:
        red_cr, blue_cb, green_cb, green_cr = (
            factor * 224 // 255 for factor in (red_cr, blue_cb, green_cb, green_cr)
        )
    else:
        luma = luma * 255 // 219

    def narrowed(factor: int) -> int:
        """Round a factor from units of ``2 ** -16`` to units of ``2 ** -13``."""
        return (factor * 8192 + 32768) >> 16

    return (
        0 if full_range else 16,
        narrowed(luma) << (_FRACTION_BITS - 13),
        narrowed(red_cr),
        -narrowed(-green_cb),  # FFmpeg rounds the negative factor.
        -narrowed(-green_cr),
        narrowed(blue_cb),
    )


def _doubled(plane: np.ndarray, axis: int) -> np.ndarray:
    """Double the length of one axis of an int32 plane by bilinear interpolation.

    Sample ``j`` of the plane lies in the middle between samples ``2j`` and ``2j + 1`` of the
    result, and the edge samples are repeated outwards.

    Returns:
        The interpolated plane times 4, int32.
    """
    plane = np.moveaxis(plane, axis, 0)
    out = np.empty((2 * len(plane), *plane.shape[1:]), dtype=np.int32)
    even, odd = out[0::2], out[1::2]
    np.multiply(plane, 3, out=even)
    odd[:] = even
    even[1:] += plane[:-1]
    even[0] += plane[0]
    odd[:-1] += plane[1:]
    odd[-1] += plane[-1]
    return np.moveaxis(out, 0, axis)


def _plane(frame: Any, number: int) -> np.ndarray:
    """Return a plane of a decoded frame as int32 of shape (rows, samples of a row)."""
    plane = frame.planes[number]
    lines = np.frombuffer(plane, dtype=np.uint8).reshape(-1, plane.line_size)
    return lines[: plane.height, : plane.width].astype(np.int32)


def rgb(frame: Any, path: Path) -> np.ndarray:
    """Convert a decoded frame to RGB; see the module for the rule.

    Args:
        frame: A frame that :func:`frames` yielded.
        path: The video file of the frame, which a message names.

    Returns:
        uint8 of shape (H, W, 3).

    Raises:
        ValueError: The frame is not 8-bit ``yuv420p`` or ``yuv444p``, in limited or full
            range, or is tagged with another matrix than BT.601 or BT.709.
    """
    name = frame.format.name
    if name not in _CHROMA_HALVED:
        raise ValueError(
            f"{path} has the pixel format {name}: encode the video as yuv420p or yuv444p, "
            "the 8-bit formats that are converted"
        )
    matrix = int(frame.colorspace)
    if matrix not in _CHROMA_FACTORS:
        raise ValueError(
            f"{path} is tagged with the colour matrix {matrix} of FFmpeg's numbering: encode "
            "the video with BT.601 or BT.709, the matrices that are converted"
        )
    full_range = name.startswith("yuvj") or int(frame.color_range) == _FULL_RANGE
    black, luma_factor, red_cr, green_cb, green_cr, blue_cb = _factors(matrix, full_range)
    luma, cb, cr = (_plane(frame, number) for number in range(3))
    height, width = luma.shape
    luma -= black
    luma *= luma_factor
    luma += 1 << (_FRACTION_BITS - 1)  # Half a level: the shift below then rounds.
    cb -= 128
    cr -= 128
    out = np.empty((height, width, 3), dtype=np.uint8)
    # The interpolation is linear, so the chroma terms are formed before it, on the small
    # planes; sixteen times the terms come out of it.
    for channel, term in enumerate((red_cr * cr, -green_cb * cb - green_cr * cr, blue_cb * cb)):
        if _CHROMA_HALVED[name]:
            term = _doubled(_doubled(term, 1), 0)[:height, :width]
        else:
            term *= 16
        term += luma
        term >>= _FRACTION_BITS
        out[..., channel] = np.clip(term, 0, 255, out=term)
    return out
