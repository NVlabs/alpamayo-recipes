# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Builds the engine when the package is built or installed.

`uv sync`, like any build of the package, runs `make` in this directory, which writes `build/libalpamayo2edge.so`
and `build/a2e_run`. The project metadata is in `pyproject.toml`.

Environment variables:

- `CUDA_HOME`: CUDA toolkit root. Defaults to `/usr/local/cuda`.
- `A2E_MAKE_ARGS`: additional `make` variables, for example `EXTRA_INCLUDE=-I/path/to/cublas/include`. `BUILD` is not
  one of them: the package takes the engine from `build/`.
- `A2E_SKIP_ENGINE=1`: build only the Python package.

If `nvcc` is not found under `CUDA_HOME`, only the Python package is built. A build without the engine removes the
engine files that an earlier `make` left in `build/` and any staged copies under setuptools' `build_lib`, so that the
package does not carry an engine built from other sources.
"""

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from setuptools import Command, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build import build
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
ENGINE = ("build/libalpamayo2edge.so", "build/a2e_run")         # what `make` writes and pyproject.toml packages


def without_engine(notice: str, build_lib: Path | None = None):
    """Print why the engine is not built, and remove engine files of an earlier build or staging directory."""
    for name in ENGINE:
        (ROOT / name).unlink(missing_ok=True)
        if build_lib is not None:
            (build_lib / "alpamayo2edge_cpp" / name).unlink(missing_ok=True)
    print(f"alpamayo2edge-cpp: {notice}", file=sys.stderr)


class BuildEngine(Command):
    """Runs `make` for the C++ engine and `a2e_run`."""

    description = "build the C++ engine and a2e_run with make"
    user_options = []

    def initialize_options(self):
        pass

    def finalize_options(self):
        pass

    def run(self):
        build_py = self.get_finalized_command("build_py")
        build_lib = Path(build_py.build_lib) if getattr(build_py, "build_lib", None) else None
        cuda = Path(os.environ.get("CUDA_HOME") or "/usr/local/cuda")
        if os.environ.get("A2E_SKIP_ENGINE") == "1":
            return without_engine("A2E_SKIP_ENGINE=1, the engine is not built", build_lib)
        if not (cuda / "bin" / "nvcc").exists() or not (ROOT / "Makefile").exists():
            return without_engine(f"nvcc was not found under {cuda}, the engine is not built. "
                                  "Set CUDA_HOME to the CUDA toolkit to build it.", build_lib)
        extra = shlex.split(os.environ.get("A2E_MAKE_ARGS", ""))
        if any(re.match(r"BUILD\s*[:?+!]?=", arg) for arg in extra):
            raise SystemExit("alpamayo2edge-cpp: A2E_MAKE_ARGS cannot set BUILD: the package takes the engine from build/")
        command = ["make", f"-j{os.cpu_count() or 4}", f"CUDA={cuda}", "BUILD=build", *extra]
        print("alpamayo2edge-cpp:", " ".join(command), file=sys.stderr)
        subprocess.check_call(command, cwd=ROOT)


class BuildPy(build_py):
    """Excludes `setup.py` from being installed as a module of `alpamayo2edge_cpp`."""

    def find_package_modules(self, package, package_dir):
        return [m for m in super().find_package_modules(package, package_dir)
                if not (package == "alpamayo2edge_cpp" and m[1] == "setup")]


class Build(build):
    """The standard build with the engine as its first step."""

    sub_commands = [("build_engine", None), *build.sub_commands]


class PlatformWheel(bdist_wheel):
    """Tags the wheel with its platform.

    The wheel holds the engine library and `a2e_run`, which are built for one machine type. They do not use the
    Python C API, so the wheel is tagged for any Python 3 on that platform.
    """

    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        platform = super().get_tag()[2]
        return "py3", "none", platform


setup(cmdclass={"build": Build, "build_engine": BuildEngine, "build_py": BuildPy, "bdist_wheel": PlatformWheel})
