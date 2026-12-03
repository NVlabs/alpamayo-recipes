# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded source-image reads with recorded file identities and exact TAR offsets."""

import io
import os
import tarfile
import zipfile
from collections import OrderedDict
from pathlib import Path

from PIL import Image


class FrameReader:
    def __init__(self, cache=None, max_open=8):
        self.max_open = max_open
        self.pid = os.getpid()
        self.handles = OrderedDict()
        self.members = OrderedDict()

    def close(self):
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()
        self.members.clear()

    @staticmethod
    def check(path, expected):
        if not isinstance(expected, dict):
            raise ValueError("Recorded source file identity required")
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (expected.get("size"), expected.get("mtime_ns")):
            raise ValueError("Source image container changed after preparation")
        if expected.get("path") and Path(expected["path"]).resolve() != path.resolve():
            raise ValueError("Source container path differs from its identity")
        return stat

    def read(self, ref):
        if os.getpid() != self.pid:
            self.close()
            self.pid = os.getpid()
        if "image_path" in ref:
            path = Path(ref["image_path"])
            self.check(path, ref.get("image_identity"))
            with Image.open(path) as image:
                return image.convert("RGB").copy()
        if "zip_path" in ref:
            path = Path(ref["zip_path"])
            self.check(path, ref.get("zip_identity"))
            with zipfile.ZipFile(path) as archive:
                raw = archive.read(ref["zip_member"])
        elif "archive_path" in ref:
            path = Path(ref["archive_path"])
            stat = self.check(path, ref.get("archive_identity"))
            if "archive_offset" in ref:
                offset, size = ref["archive_offset"], ref["archive_size"]
                if (
                    type(offset) is not int
                    or type(size) is not int
                    or not 0 <= offset < offset + size <= stat.st_size
                ):
                    raise ValueError("Invalid source-image byte range")
                member_name = ref.get("archive_member")
                if not isinstance(member_name, str) or not member_name:
                    raise ValueError("Named TAR member required for an indexed byte range")
                member_key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
                if member_key not in self.members:
                    with tarfile.open(path, "r:") as archive:
                        self.members[member_key] = {
                            member.name: (member.offset_data, member.size, member.isfile())
                            for member in archive
                        }
                    if len(self.members) > self.max_open:
                        self.members.popitem(last=False)
                self.members.move_to_end(member_key)
                member = self.members[member_key].get(member_name)
                if member is None or not member[2]:
                    raise ValueError("Source image must name a regular TAR member")
                if member[:2] != (offset, size):
                    raise ValueError("Source-image byte range differs from named TAR member")
                key = str(path.resolve())
                if key not in self.handles:
                    if len(self.handles) >= self.max_open:
                        self.handles.popitem(last=False)[1].close()
                    self.handles[key] = path.open("rb")
                handle = self.handles[key]
                self.handles.move_to_end(key)
                handle.seek(offset)
                raw = handle.read(size)
                if len(raw) != size:
                    raise ValueError("Truncated source-image payload")
            else:
                # No extraction and no path traversal: read one regular member.
                with tarfile.open(path, "r:") as archive:
                    member = archive.getmember(ref["archive_member"])
                    if not member.isfile():
                        raise ValueError("Source image must be a regular TAR member")
                    raw = archive.extractfile(member).read()
        else:
            raise ValueError(
                "Supported prepared frames use image_path, zip_path or uncompressed archive_path; adapt videos before preparing the manifest"
            )
        with Image.open(io.BytesIO(raw)) as image:
            return image.convert("RGB").copy()
