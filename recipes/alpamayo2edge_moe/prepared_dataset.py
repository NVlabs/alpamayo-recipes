# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Manifest-backed native Edge samples; persistent reads, no navigation, exact CoC joins."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections import OrderedDict
from pathlib import Path

from .media import FrameReader


def validate_sample(row, *, require_future=True, validate_poses=True):
    import numpy as np

    from .camera_identity import frame_identity

    for key in ("sample_id", "dataset", "source_recording_id", "split"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError("Missing sample identity field: " + key)
    if row["split"] not in {"train", "val", "test"}:
        raise ValueError("Explicit train/val/test split required")
    anchor = row.get("anchor_timestamp_us")
    if type(anchor) is not int:
        raise ValueError("Anchor must be integer microseconds")
    if any(row.get(k) not in (None, "", False) for k in ("nav", "nav_text", "navigation")):
        raise ValueError("Navigation is disabled")
    arrays = {}
    if validate_poses:
        for prefix, length in [("history", 20)] + ([("future", 64)] if require_future else []):
            xyz = np.asarray(row[f"ego_{prefix}_xyz"], dtype=np.float64)
            rot = np.asarray(row[f"ego_{prefix}_rot"], dtype=np.float64)
            if (
                xyz.shape != (length, 3)
                or rot.shape != (length, 3, 3)
                or not np.isfinite(xyz).all()
                or not np.isfinite(rot).all()
            ):
                raise ValueError("Pose shape/finite-value contract failed")
            if not np.allclose(rot @ rot.swapaxes(-1, -2), np.eye(3), atol=1e-4) or not np.allclose(
                np.linalg.det(rot), 1, atol=1e-4
            ):
                raise ValueError("Pose rotations must be proper rotation matrices")
            arrays[f"ego_{prefix}_xyz"] = xyz.astype(np.float32)
            arrays[f"ego_{prefix}_rot"] = rot.astype(np.float32)
        if not np.allclose(arrays["ego_history_xyz"][-1], 0, atol=1e-4) or not np.allclose(
            arrays["ego_history_rot"][-1], np.eye(3), atol=1e-4
        ):
            raise ValueError("History must end at anchor-body origin and identity")
    frames = row.get("frames", [])
    if not frames:
        raise ValueError("Observed frames required")
    seen = set()
    for frame in frames:
        camera, timestamp = frame.get("physical_camera_id"), frame.get("capture_timestamp_us")
        if (
            not isinstance(camera, str)
            or not camera
            or type(timestamp) is not int
            or timestamp > anchor
        ):
            raise ValueError("Invalid/future camera observation")
        if not frame.get("calibration_id") or not frame.get("display_name"):
            raise ValueError(
                "Every observed camera requires calibration identity and source display name"
            )
        identity = frame_identity(frame)
        if identity in seen:
            raise ValueError("Duplicate physical capture/view")
        seen.add(identity)
    return arrays


def _file_identity(path):
    stat = Path(path).stat()
    return [str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns]


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reviewed_cot(label):
    review = label.get("review", {})
    if label.get("review_status") != "accepted" or label.get("split") != "train":
        raise ValueError("CoC labels must be accepted and training-only")
    if (
        review.get("decision") != "accept"
        or not review.get("reviewer")
        or not review.get("reason")
        or not label.get("cot", "").strip()
    ):
        raise ValueError("CoC review provenance and text required")
    original = {key: value for key, value in label.items() if key != "review"}
    original["review_status"] = "pending"
    digest = hashlib.sha256(
        json.dumps(original, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    if review.get("label_sha256") != digest:
        raise ValueError("CoC review does not match label content")
    return label["cot"]


def _reviewed_label_identity(label):
    """Validate source identity before inserting a reviewed label into SQLite."""
    if not isinstance(label, dict):
        raise ValueError("CoC label must be an object with explicit source identity")
    for key in ("sample_id", "dataset", "source_recording_id"):
        if not isinstance(label.get(key), str) or not label[key].strip():
            raise ValueError("CoC label requires a nonempty string identity field: " + key)
    anchor = label.get("anchor_timestamp_us")
    if type(anchor) is not int:
        raise ValueError("CoC anchor must be integer microseconds")
    return label["sample_id"], anchor, label["dataset"], label["source_recording_id"]


def manifest_sources(manifest):
    """Resolve a JSONL population or its complete sharded index."""
    manifest = str(Path(manifest).resolve())
    if Path(manifest).suffix == ".jsonl":
        return [{"path": manifest, "identity": _file_identity(manifest)}]
    document = json.loads(Path(manifest).read_text())
    if document.get("complete") is not True or not isinstance(document.get("manifests"), dict):
        raise ValueError("A complete sharded manifest index is required")
    sources, seen = [], set()
    for split, items in document["manifests"].items():
        if split not in {"train", "val", "test"} or not isinstance(items, list):
            raise ValueError("Invalid sharded manifest split")
        total = 0
        for item in items:
            path = Path(item["path"])
            if not path.is_absolute():
                path = Path(manifest).parent / path
            path = str(path.resolve())
            if path in seen:
                raise ValueError("Duplicate manifest shard")
            seen.add(path)
            count, checksum = item.get("rows"), item.get("sha256")
            if (
                type(count) is not int
                or count < 0
                or not isinstance(checksum, str)
                or len(checksum) != 64
            ):
                raise ValueError("Shard row count and SHA256 required")
            total += count
            sources.append(
                {
                    "path": path,
                    "identity": _file_identity(path),
                    "split": split,
                    "rows": count,
                    "sha256": checksum,
                }
            )
        if document.get("counts", {}).get(split) != total:
            raise ValueError("Manifest split counts disagree with shards")
    return sources


def manifest_bindings(manifest):
    """Verify live shard bytes before any artifact-cache reuse."""
    bindings = {}
    for source in manifest_sources(manifest):
        path = Path(source["path"])
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if source.get("sha256", checksum) != checksum:
            raise ValueError("Prepared manifest shard checksum changed")
        bindings[str(path)] = checksum
    return bindings


def validate_training_manifests(train_manifest, eval_manifest):
    """Reject shared recordings or larger source groups before expert training."""
    populations = []
    for manifest, split in ((train_manifest, "train"), (eval_manifest, "val")):
        recordings, groups = set(), set()
        manifest_bindings(manifest)
        for source in manifest_sources(manifest):
            with Path(source["path"]).open() as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row["split"] != split:
                        continue
                    dataset, recording = row["dataset"], row["source_recording_id"]
                    group = row.get("split_group_id") or row.get("group_id") or recording
                    if not isinstance(group, str) or not group:
                        raise ValueError("Nonempty source group identity required")
                    recordings.add((dataset, recording))
                    groups.add((dataset, group))
        populations.append((recordings, groups))
    if populations[0][0] & populations[1][0]:
        raise ValueError("Recording crosses training/evaluation manifests")
    if populations[0][1] & populations[1][1]:
        raise ValueError("Source group crosses training/evaluation manifests")


class PreparedPublicDataset:
    """Native Edge samples from one JSONL or a complete sharded manifest index.

    One immutable SQLite index stores offsets, split audit and reviewed labels.
    Workers retain bounded media/file handles, never all rows or labels. Exporters
    perform full pose QC; indexing checks identities/splits/observations, and each
    consumed sample revalidates pose shapes, finiteness and rotations.
    """

    INDEX_VERSION = 4

    def __init__(
        self,
        manifest,
        index_path,
        split,
        model_config=None,
        preprocess=None,
        labels=None,
        reasoning=True,
        generation_mode=False,
        allow_partial_camera_pilot=False,
    ):
        self.manifest = str(Path(manifest).resolve())
        self.index_path = str(Path(index_path).resolve())
        if split not in {"train", "val", "test"}:
            raise ValueError("Explicit train/val/test split required")
        self.split, self.reasoning, self.generation = split, reasoning, generation_mode
        self.allow_partial = allow_partial_camera_pilot
        self.reader = FrameReader(Path(index_path).parent / "tar_cache")
        self.pid, self.db, self.files = None, None, OrderedDict()
        self.labels_path = str(Path(labels).resolve()) if labels else None
        self.label_identity = _file_identity(labels) if labels else None
        if reasoning and not generation_mode and not labels:
            raise ValueError("Supervised reasoning requires accepted labels")
        self.manifest_identity = _file_identity(self.manifest)
        self.sources = self._manifest_sources()
        self._build_index()
        if preprocess is not None:
            from hydra.utils import instantiate

            # HF5 model configs are live dataclasses, not Hydra configuration.
            self.preprocess = instantiate(preprocess, _partial_=True, _convert_="partial")(
                model_config=model_config
            )
        else:
            self.preprocess = None

    def _manifest_sources(self):
        return manifest_sources(self.manifest)

    def _build_index(self):
        identity = json.dumps(
            [
                self.INDEX_VERSION,
                self.manifest_identity,
                self.sources,
                self.split,
                self.reasoning,
                self.generation,
                self.label_identity,
                self.allow_partial,
            ],
            sort_keys=True,
        )
        index = Path(self.index_path)
        index.parent.mkdir(parents=True, exist_ok=True)
        import fcntl

        with open(str(index) + ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if index.exists():
                with sqlite3.connect(f"file:{index}?mode=ro", uri=True) as db:
                    try:
                        stored = db.execute("SELECT identity FROM meta").fetchone()[0]
                    except sqlite3.Error as exc:
                        raise ValueError("Existing index is not a completed population") from exc
                    if stored != identity:
                        raise ValueError(
                            "Index belongs to a different manifest/split/label population; use a new path"
                        )
                    self.length = db.execute("SELECT count(*) FROM samples").fetchone()[0]
                if not self.length:
                    raise ValueError("Selected manifest population is empty")
                return
            target = index.with_name(index.name + f".{os.getpid()}.partial")
            if target.exists():
                raise ValueError("Unfinished index exists; inspect it before retrying")
            db = sqlite3.connect(target)
            try:
                db.executescript("""
                    PRAGMA cache_size=-16384;
                    CREATE TABLE ids(id TEXT PRIMARY KEY);
                    CREATE TABLE groups(dataset TEXT,recording TEXT,split TEXT,PRIMARY KEY(dataset,recording));
                    CREATE TABLE source_groups(dataset TEXT,group_id TEXT,split TEXT,PRIMARY KEY(dataset,group_id));
                    CREATE TABLE samples(n INTEGER PRIMARY KEY,source INTEGER,offset INTEGER,cot TEXT);
                    CREATE TABLE labels(sample TEXT,anchor INTEGER,dataset TEXT,recording TEXT,cot TEXT,PRIMARY KEY(sample,anchor));
                """)
                if self.labels_path:
                    with open(self.labels_path) as labels:
                        for line in labels:
                            label = json.loads(line)
                            label_key = _reviewed_label_identity(label)
                            cot = _reviewed_cot(label)
                            try:
                                db.execute(
                                    "INSERT INTO labels VALUES (?,?,?,?,?)", (*label_key, cot)
                                )
                            except sqlite3.IntegrityError as exc:
                                raise ValueError("CoC labels must be unique") from exc
                    if _file_identity(self.labels_path) != self.label_identity:
                        raise ValueError("Labels changed during indexing")
                n = 0
                for source_id, item in enumerate(self.sources):
                    checksum, rows = hashlib.sha256(), 0
                    with open(item["path"], "rb") as source:
                        while True:
                            offset = source.tell()
                            line = source.readline()
                            if not line:
                                break
                            checksum.update(line)
                            if not line.strip():
                                continue
                            row = json.loads(line)
                            rows += 1
                            validate_sample(row, validate_poses=False)
                            if item.get("split", row["split"]) != row["split"]:
                                raise ValueError("Shard contains an unexpected split")
                            if row.get("partial_camera_pilot") and not self.allow_partial:
                                raise ValueError(
                                    "Partial-camera pilot is not an all-camera training population"
                                )
                            db.execute("INSERT INTO ids VALUES (?)", (row["sample_id"],))
                            key = row["dataset"], row["source_recording_id"]
                            previous = db.execute(
                                "SELECT split FROM groups WHERE dataset=? AND recording=?", key
                            ).fetchone()
                            if previous and previous[0] != row["split"]:
                                raise ValueError("Recording crosses train/evaluation splits")
                            db.execute(
                                "INSERT OR IGNORE INTO groups VALUES (?,?,?)", (*key, row["split"])
                            )
                            group = (
                                row.get("split_group_id")
                                or row.get("group_id")
                                or row["source_recording_id"]
                            )
                            group_key = row["dataset"], group
                            previous_group = db.execute(
                                "SELECT split FROM source_groups WHERE dataset=? AND group_id=?",
                                group_key,
                            ).fetchone()
                            if previous_group and previous_group[0] != row["split"]:
                                raise ValueError("Source group crosses train/evaluation splits")
                            db.execute(
                                "INSERT OR IGNORE INTO source_groups VALUES (?,?,?)",
                                (*group_key, row["split"]),
                            )
                            if row["split"] != self.split:
                                continue
                            cot = None
                            if self.reasoning and not self.generation:
                                found = db.execute(
                                    "SELECT dataset,recording,cot FROM labels WHERE sample=? AND anchor=?",
                                    (row["sample_id"], row["anchor_timestamp_us"]),
                                ).fetchone()
                                if not found:
                                    raise ValueError(
                                        "Reasoning manifest contains an anchor without an accepted CoC; create an explicitly separate trajectory-only population"
                                    )
                                if found[:2] != (row["dataset"], row["source_recording_id"]):
                                    raise ValueError(
                                        "CoC label dataset/source_recording_id disagrees with the native sample"
                                    )
                                cot = found[2]
                            db.execute(
                                "INSERT INTO samples VALUES (?,?,?,?)", (n, source_id, offset, cot)
                            )
                            n += 1
                    if _file_identity(item["path"]) != item["identity"]:
                        raise ValueError("Prepared manifest changed during indexing")
                    if "rows" in item and (
                        rows != item["rows"] or checksum.hexdigest() != item["sha256"]
                    ):
                        raise ValueError("Manifest shard checksum or row count mismatch")
                    db.commit()
                if _file_identity(self.manifest) != self.manifest_identity:
                    raise ValueError("Manifest index changed during indexing")
                if not n:
                    raise ValueError("Selected manifest population is empty")
                db.execute("CREATE TABLE meta(identity TEXT)")
                db.execute("INSERT INTO meta VALUES (?)", (identity,))
                db.commit()
                db.close()
                os.link(target, index)
                target.unlink()
                self.length = n
            except Exception:
                db.close()
                target.unlink(missing_ok=True)
                raise
            finally:
                db.close()

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        import numpy as np
        import torch

        if not 0 <= index < self.length:
            raise IndexError(index)
        if _file_identity(self.manifest) != self.manifest_identity:
            raise ValueError("Prepared manifest changed after indexing")
        if self.pid != os.getpid():
            if self.db:
                self.db.close()
            for handle in self.files.values():
                handle.close()
            self.files = OrderedDict()
            self.db = sqlite3.connect(f"file:{self.index_path}?mode=ro", uri=True)
            self.pid = os.getpid()
        source_id, offset, cot = self.db.execute(
            "SELECT source,offset,cot FROM samples WHERE n=?", (index,)
        ).fetchone()
        item = self.sources[source_id]
        if _file_identity(item["path"]) != item["identity"]:
            raise ValueError("Prepared manifest shard changed after indexing")
        if source_id not in self.files:
            if len(self.files) >= 8:
                _, old = self.files.popitem(last=False)
                old.close()
            self.files[source_id] = open(item["path"], "rb")
        self.files.move_to_end(source_id)
        source = self.files[source_id]
        source.seek(offset)
        row = json.loads(source.readline())
        arrays = validate_sample(row)
        sample = {key: torch.from_numpy(value).unsqueeze(0) for key, value in arrays.items()}
        sample.update(
            sample_id=row["sample_id"],
            clip_id=row["source_recording_id"],
            anchor_timestamp_us=row["anchor_timestamp_us"],
            requested_t0_us=row["anchor_timestamp_us"],
            t0_us=row["anchor_timestamp_us"],
        )
        from .camera_identity import validate_decoded_view

        sample["source_images"] = []
        for ref in row["frames"]:
            image = np.array(self.reader.read(ref), copy=True)
            source = (
                np.asarray(self.reader.read(ref["source_frame"]))
                if ref.get("view_id", "raw") != "raw"
                else None
            )
            validate_decoded_view(ref, image, source)
            sample["source_images"].append(
                {**ref, "image": torch.from_numpy(image).permute(2, 0, 1)}
            )
        if self.reasoning and not self.generation:
            sample["cot"] = cot
        if self.preprocess:
            sample["tokenized_data"] = self.preprocess(data=sample)
        return sample

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(
            db=None,
            files=OrderedDict(),
            pid=None,
            reader=FrameReader(Path(self.index_path).parent / "tar_cache"),
        )
        return state
