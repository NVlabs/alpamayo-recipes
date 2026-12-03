# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Physical/virtual camera identity with source-bound observed-ray receipts.

Raw captures and legitimate calibrated crops can coexist, but a crop never
increases the physical-camera count. Metadata checks must run before accepting a
sample; decoded-pixel checks bind the derived image to its measured source.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

BINDING_SCHEMA = "observed_camera_view_binding_v1"
_VIEW_ID = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")


def _digest(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _hex_digest(value, name):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError(f"invalid {name} SHA256")


def _file_identity(path: str) -> dict:
    p = Path(path).resolve()
    st = p.stat()
    return {"path": str(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def source_reference(frame: dict) -> dict:
    """Normalize one raw capture reference and verify its storage identity."""
    if (
        frame.get("view_id", "raw") != "raw"
        or "view_receipt" in frame
        or "view_receipt_path" in frame
    ):
        raise ValueError("a virtual view must bind directly to a raw physical capture")
    camera, timestamp, calibration = (
        frame.get("physical_camera_id"),
        frame.get("capture_timestamp_us"),
        frame.get("calibration_id"),
    )
    if (
        not isinstance(camera, str)
        or not camera
        or type(timestamp) is not int
        or not isinstance(calibration, str)
        or not calibration
    ):
        raise ValueError("raw source identity is incomplete")
    result = {
        "physical_camera_id": camera,
        "capture_timestamp_us": timestamp,
        "calibration_id": calibration,
    }
    if sum(key in frame for key in ("image_path", "archive_path", "video_path", "zip_path")) != 1:
        raise ValueError("physical source must have one unambiguous storage reference")
    if "image_path" in frame:
        result["storage"] = {"kind": "image", "identity": _file_identity(frame["image_path"])}
        expected = frame.get("image_identity")
    elif "archive_path" in frame and "archive_member" in frame:
        if not isinstance(frame["archive_member"], str) or not frame["archive_member"]:
            raise ValueError("invalid archive member")
        result["storage"] = {
            "kind": "archive_member",
            "identity": _file_identity(frame["archive_path"]),
            "member": frame["archive_member"],
        }
        expected = frame.get("archive_identity")
    elif "video_path" in frame and type(frame.get("frame_index")) is int:
        if frame["frame_index"] < 0:
            raise ValueError("negative video frame index")
        result["storage"] = {
            "kind": "video_frame",
            "identity": _file_identity(frame["video_path"]),
            "frame_index": frame["frame_index"],
        }
        expected = frame.get("video_identity")
    elif "zip_path" in frame and isinstance(frame.get("zip_member"), str) and frame["zip_member"]:
        result["storage"] = {
            "kind": "zip_member",
            "identity": _file_identity(frame["zip_path"]),
            "member": frame["zip_member"],
        }
        expected = frame.get("zip_identity")
    else:
        raise ValueError("source must reference an image, archive member or indexed video frame")
    if expected is not None:
        actual = result["storage"]["identity"]
        if (
            not isinstance(expected, dict)
            or expected.get("size") != actual["size"]
            or expected.get("mtime_ns") != actual["mtime_ns"]
            or ("path" in expected and str(Path(expected["path"]).resolve()) != actual["path"])
        ):
            raise ValueError("physical source changed since its reference was prepared")
    return result


def bind_receipt(receipt: dict, source_frame: dict) -> dict:
    """Bind a geometry renderer's receipt to one actual raw capture."""
    source = source_reference(source_frame)
    result = dict(
        receipt,
        binding_schema_version=BINDING_SCHEMA,
        source_reference=source,
        source_reference_sha256=_digest(source),
    )
    for key in ("physical_camera_id", "capture_timestamp_us", "calibration_id"):
        if result.get(key) != source[key]:
            raise ValueError("renderer receipt and physical source disagree")
    return result


def _receipt(frame: dict) -> dict:
    inline, path = frame.get("view_receipt"), frame.get("view_receipt_path")
    if (inline is None) == (path is None):
        raise ValueError("provide exactly one virtual-view receipt")
    if path is not None:
        raw = Path(path).read_bytes()
        expected = frame.get("view_receipt_sha256")
        _hex_digest(expected, "receipt")
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("virtual-view receipt file changed")
        result = json.loads(raw)
    else:
        result = inline
    if not isinstance(result, dict):
        raise ValueError("receipt must be an object")
    return result


def _transform(value, name):
    t = np.asarray(value, dtype=float)
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-6, rtol=0)
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6, rtol=0)
        or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError(f"invalid {name} rigid transform")
    return t


def frame_identity(frame: dict) -> tuple[str, str, int]:
    camera, timestamp = frame.get("physical_camera_id"), frame.get("capture_timestamp_us")
    view = frame.get("view_id", "raw")
    if not isinstance(camera, str) or not camera or type(timestamp) is not int:
        raise ValueError("invalid physical camera/capture identity")
    if not isinstance(view, str) or not _VIEW_ID.fullmatch(view):
        raise ValueError("invalid view_id")
    if view == "raw":
        if any(key in frame for key in ("view_receipt", "view_receipt_path", "source_frame")):
            raise ValueError("raw views cannot contain derived-view metadata")
        return camera, view, timestamp
    receipt = _receipt(frame)
    if receipt.get("binding_schema_version") != BINDING_SCHEMA:
        raise ValueError("virtual view is not bound to a measured source")
    for key, value in (
        ("view_id", view),
        ("physical_camera_id", camera),
        ("capture_timestamp_us", timestamp),
        ("calibration_id", frame.get("calibration_id")),
    ):
        if receipt.get(key) != value:
            raise ValueError(f"virtual-view receipt mismatch: {key}")
    source = source_reference(frame.get("source_frame", {}))
    if source != receipt.get("source_reference") or _digest(source) != receipt.get(
        "source_reference_sha256"
    ):
        raise ValueError("virtual view is bound to a different source capture")
    for key in ("physical_camera_id", "capture_timestamp_us", "calibration_id"):
        if source[key] != receipt[key]:
            raise ValueError("virtual view changed the source sensor/time identity")
    if (
        receipt.get("observed_ray_coverage") != 1.0
        or receipt.get("optical_centre_preserved") is not True
        or receipt.get("synthetic_content") is not False
        or receipt.get("independent_physical_observation") is not False
    ):
        raise ValueError("only complete measured-ray, same-centre crops are supported")
    if not receipt.get("calibration_reviewed_by"):
        raise ValueError("calibration review provenance required for a virtual view")
    for key in ("calibration_source_sha256", "source_rgb_sha256", "output_sha256_rgb"):
        _hex_digest(receipt.get(key), key)
    original = _transform(receipt.get("source_camera_to_ego"), "source camera")
    derived = _transform(receipt.get("camera_to_ego"), "virtual camera")
    if not np.allclose(original[:3, 3], derived[:3, 3], atol=1e-6, rtol=0):
        raise ValueError("virtual view moved the optical centre")
    return camera, view, timestamp


def rgb_sha256(image: np.ndarray) -> str:
    arr = np.asarray(image)
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("pixel validation requires RGB uint8 HWC")
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def validate_decoded_view(
    frame: dict, output_rgb: np.ndarray, source_rgb: np.ndarray | None = None
) -> tuple[str, str, int]:
    key = frame_identity(frame)
    if key[1] == "raw":
        return key
    receipt = _receipt(frame)
    if source_rgb is None:
        raise ValueError("virtual-view validation requires the decoded physical source")
    if rgb_sha256(source_rgb) != receipt["source_rgb_sha256"]:
        raise ValueError("physical source pixels disagree with the crop receipt")
    if rgb_sha256(output_rgb) != receipt["output_sha256_rgb"]:
        raise ValueError("derived pixels disagree with the crop receipt")
    if (
        list(output_rgb.shape[1::-1]) != receipt["image_size"]
        or list(source_rgb.shape[1::-1]) != receipt["source_image_size"]
    ):
        raise ValueError("decoded dimensions disagree with crop geometry")
    return key


def view_label(frame: dict) -> str:
    _, view, _ = frame_identity(frame)
    name = frame.get("display_name", frame["physical_camera_id"])
    return name if view == "raw" else f"{name}; virtual view {view} from the same physical camera"
