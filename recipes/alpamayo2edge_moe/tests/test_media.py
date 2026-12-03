# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import tarfile

import pytest
from PIL import Image

from alpamayo2edge_moe.media import FrameReader


def test_tar_offset_reader_checks_source_identity_and_payload_bounds(tmp_path):
    output = io.BytesIO()
    Image.new("RGB", (4, 3), "red").save(output, format="PNG")
    raw = output.getvalue()
    archive = tmp_path / "frames.tar"
    with tarfile.open(archive, "w", format=tarfile.USTAR_FORMAT) as target:
        member = tarfile.TarInfo("frame.png")
        member.size = len(raw)
        target.addfile(member, io.BytesIO(raw))
    stat = archive.stat()
    ref = dict(
        archive_path=str(archive),
        archive_identity=dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns),
        archive_member="frame.png",
        archive_offset=512,
        archive_size=len(raw),
    )
    reader = FrameReader()
    assert reader.read(ref).getpixel((0, 0)) == (255, 0, 0)
    with pytest.raises(ValueError, match="byte range"):
        reader.read(dict(ref, archive_size=stat.st_size + 1))
    with pytest.raises(ValueError, match="changed"):
        reader.read(dict(ref, archive_identity=dict(size=1, mtime_ns=stat.st_mtime_ns)))
    reader.close()
