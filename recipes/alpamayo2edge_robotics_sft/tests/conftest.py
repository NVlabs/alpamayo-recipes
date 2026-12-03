# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixtures shared by the CPU tests of the recipe."""

import os
from pathlib import Path

import pytest

CHECKPOINT_VARIABLE = "ALPAMAYO2_EDGE_ROBOTICS_CHECKPOINT"
PROMPT_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "chat_template.jinja",
)


@pytest.fixture(scope="session")
def prompt_files() -> Path:
    """Return a folder with the tokenizer and processor files of a released checkpoint.

    A test that asks for it is skipped unless ``ALPAMAYO2_EDGE_ROBOTICS_CHECKPOINT`` names
    such a folder. No weight is read from it.
    """
    folder = os.environ.get(CHECKPOINT_VARIABLE)
    if not folder or not all((Path(folder) / name).is_file() for name in PROMPT_FILES):
        pytest.skip(f"Set {CHECKPOINT_VARIABLE} to the folder of a released checkpoint")
    return Path(folder)
