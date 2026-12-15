# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for recipes/alpamayo2edge_cpp.

The tests verify that the kernel sources, their declarations, and the engine are consistent, that the Python bindings
match the C API, and that the lock file, the documents, and the third-party notices are complete. They do not compile
or launch kernels.
"""

from __future__ import annotations

import ast
import collections
import importlib.util
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tomllib
import types
import zipfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "alpamayo2edge_cpp"
RECIPE = ROOT / "recipes" / PACKAGE
KERNELS = RECIPE / "kernels"
MEGAKERNELS = sorted((KERNELS / "megakernel").glob("*.cu"))
MEGAKERNEL_HEADERS = sorted((KERNELS / "megakernel").rglob("*.cuh"))
SOURCES = sorted(KERNELS.rglob("*.cu"))
HEADER = (KERNELS / "kernels.h").read_text(encoding="utf-8")
DECLARED = set(re.findall(r"^int ((?:launch|prepare)_\w+)\(", HEADER, re.MULTILINE))


def _c_code(path: Path) -> str:
    """Return the text of a C or C++ file without comments."""
    text = path.read_text(encoding="utf-8")
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.DOTALL)


def test_every_kernel_source_is_declared() -> None:
    """Each kernel source is listed in kernels.h and defines the functions declared for it."""
    assert len(SOURCES) == 38 and len(MEGAKERNELS) == 5
    defined = set()
    for source in SOURCES:
        assert f"{source.name}\n" in HEADER, f"kernels.h does not describe {source.relative_to(RECIPE)}"
        code = _c_code(source)
        here = {name for name in DECLARED if re.search(rf"\bint {name}\(", code)}
        name = f"{source.parent.name}_{source.stem}"                # launch_<folder>_<file>
        expected = {f"launch_{name}", f"prepare_{name}"} if source in MEGAKERNELS else {f"launch_{name}"}
        assert here == expected, f"{source.relative_to(RECIPE)} defines {sorted(here)}, kernels.h expects {sorted(expected)}"
        defined |= here
    assert defined == DECLARED, f"declared without a source: {sorted(DECLARED - defined)}"


def test_engine_uses_every_kernel_and_only_declared_ones() -> None:
    """The engine launches every declared kernel and no undeclared one."""
    used = set()
    for source in sorted((RECIPE / "src").glob("*.cpp")):
        used |= set(re.findall(r"\b((?:launch|prepare)_\w+)\b", _c_code(source)))
    used |= set(re.findall(r"\b(launch_\w+)\b", (RECIPE / "serve" / "preprocess.py").read_text(encoding="utf-8")))
    assert used - DECLARED == set(), f"used but not declared in kernels.h: {sorted(used - DECLARED)}"
    assert DECLARED - used == set(), f"declared but never launched: {sorted(DECLARED - used)}"


def test_matrix_kernels_check_their_sizes() -> None:
    """A matrix kernel works in whole tiles, so its launch function rejects sizes that are not whole tiles."""
    checked = 0
    for source in SOURCES:
        launch = re.search(r'extern "C" int launch_\w+\([^)]*\bint M, int N, int K\b[^)]*\) \{\n((?:[^\n]*\n){4})', _c_code(source))
        if launch:
            checks = [line for line in launch[1].splitlines() if "return (int)cudaErrorInvalidValue;" in line]
            assert checks and all(re.search(rf"\b{size}\b", checks[0]) for size in "NK"), \
                f"{source.relative_to(RECIPE)} must check its sizes before it launches"
            checked += 1
    assert checked == 15


def test_library_runs_one_call_at_a_time() -> None:
    """The megakernels keep their launch state once per process, so every call that takes an engine holds the lock."""
    api = _c_code(RECIPE / "src" / "engine.cpp").partition('extern "C" {')[2]
    functions = re.findall(r"^\w[\w \*]*\b(a2e_\w+)\(([^)]*)\) \{\n(.*?)^\}", api, re.MULTILINE | re.DOTALL)
    locked = {name for name, arguments, body in functions if "a2e_engine" in arguments}
    assert len(locked) == 10
    for name, arguments, body in functions:
        if name in locked:
            assert "guarded(" in body or "lock_guard<std::mutex> one(calls)" in body, f"{name} must hold the lock of the library"


def test_megakernel_sources_include_only_the_toolkit_and_their_headers() -> None:
    """The megakernel sources and their headers include the CUDA toolkit's headers and the headers beside them."""
    assert len(MEGAKERNEL_HEADERS) == 13
    local = {f'"{header.relative_to(KERNELS / "megakernel").as_posix()}"' for header in MEGAKERNEL_HEADERS}
    for source in [*MEGAKERNELS, *MEGAKERNEL_HEADERS]:
        includes = set(re.findall(r"^#include\s+(\S+)", source.read_text(encoding="utf-8"), re.MULTILINE))
        assert all(name.startswith("<") or name in local for name in includes), f"{source.name}: {sorted(includes)}"
        if source in MEGAKERNELS:
            assert '"megakernel_runtime.cuh"' in includes, f"{source.name} does not include the runtime"
    assert not (RECIPE / "third_party").exists()


def test_megakernels_have_their_own_namespaces() -> None:
    """Each megakernel source defines its program (MKConfig, MKGlobals, the dispatch) in a namespace of its own,
    because the sources are linked into one library. The headers' shared code is in namespace megakernel."""
    seen = set()
    for source in MEGAKERNELS:
        code = _c_code(source)
        spaces = set(re.findall(r"^namespace (megakernel\w*) \{", code, re.MULTILINE))
        assert spaces == {f"megakernel_{source.stem}"}, f"{source.name}: its code must be in namespace megakernel_{source.stem}, found {sorted(spaces)}"
        assert "struct MKConfig" in code and "struct MKGlobals" in code
        seen |= spaces
    assert len(seen) == len(MEGAKERNELS)
    for header in MEGAKERNEL_HEADERS:
        code = _c_code(header)
        if header.name != "megakernel_primitives.cuh":
            assert set(re.findall(r"^namespace (megakernel\w*) \{", code, re.MULTILINE)) == {"megakernel"}, header.name
        assert "MKConfig" not in code and "MKGlobals" not in code, f"{header.name} must not define a program's types"


# ctypes names of the C types that the API uses.
CTYPES = {"c_char_p": "char*", "c_void_p": "void*", "c_int": "int", "c_int32": "int32_t", "c_int64": "int64_t", "c_uint16": "uint16_t",
          "c_uint64": "uint64_t", "c_float": "float", "c_double": "double"}


def test_python_bindings_match_the_c_api() -> None:
    """The structs in serve/engine.py have the same fields, with the same types, as the structs in include/alpamayo2edge.h."""
    header = _c_code(RECIPE / "include" / "alpamayo2edge.h")
    enums = {name: int(value) for name, value in re.findall(r"\b(A2E_\w+)\s*=\s*(\d+)", header)}

    def c_fields(struct: str) -> list[tuple[str, str]]:
        end = header.index(f"}} {struct};")
        body = header[header.rindex("typedef struct {", 0, end) + len("typedef struct {"):end]
        fields = []
        for declaration in body.split(";"):
            declaration = " ".join(declaration.replace("const ", " ").split())
            if not declaration:
                continue
            first, *more = [part.strip() for part in declaration.split(",")]
            found = re.fullmatch(r"(\w+)\s*(\*?)\s*(\w+)\s*(?:\[([^\]]+)\])?", first)
            assert found, f"{struct}: cannot read the declaration {declaration!r}"
            base, pointer, name, size = found.groups()
            kind = base + pointer + (f"[{eval(size, {'__builtins__': {}}, enums)}]" if size else "")
            fields.append((name, kind))
            fields += [(name, base) for name in more]                 # `double a, b, c`
        return fields

    module = ast.parse((RECIPE / "serve" / "engine.py").read_text(encoding="utf-8"))
    constants: dict[str, int] = {}
    for node in module.body:                                          # `FRAMES, MOST_TOKENS, ACTIONS = 22, 64, 6 * 64 * 2`
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple) and isinstance(node.value, ast.Tuple):
            for target, value in zip(node.targets[0].elts, node.value.elts):
                constants[target.id] = eval(compile(ast.Expression(value), "engine.py", "eval"), {"__builtins__": {}}, constants)

    def kind(node: ast.expr) -> str:
        if isinstance(node, ast.Attribute):                            # ctypes.c_int
            return CTYPES[node.attr]
        if isinstance(node, ast.Call):                                 # ctypes.POINTER(ctypes.c_float)
            assert node.func.attr == "POINTER"
            return kind(node.args[0]) + "*"
        assert isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)   # ctypes.c_int32 * MOST_TOKENS
        return f"{kind(node.left)}[{eval(compile(ast.Expression(node.right), 'engine.py', 'eval'), {'__builtins__': {}}, constants)}]"

    def py_fields(name: str) -> list[tuple[str, str]]:
        for node in module.body:
            if isinstance(node, ast.ClassDef) and node.name == name:
                value = next(s.value for s in node.body if isinstance(s, ast.Assign) and s.targets[0].id == "_fields_")
                return [(element.elts[0].value, kind(element.elts[1])) for element in value.elts]
        raise AssertionError(f"serve/engine.py has no class {name}")

    assert py_fields("_Options") == c_fields("a2e_options")
    assert py_fields("_Request") == c_fields("a2e_request")
    assert py_fields("_Result") == c_fields("a2e_result")
    assert py_fields("_States") == c_fields("a2e_states")
    for function in re.findall(r"\b(a2e_\w+)\(", header):
        assert function in (RECIPE / "src" / "engine.cpp").read_text(encoding="utf-8"), f"{function} is declared and not defined"


def test_calibration_tool_uses_the_engine_configuration() -> None:
    """tools/calibrate.py repeats constants of src/config.h: both must describe the same model."""
    config = _c_code(RECIPE / "src" / "config.h")
    tool: dict[str, object] = {}
    for node in ast.parse((RECIPE / "tools" / "calibrate.py").read_text(encoding="utf-8")).body:
        if not isinstance(node, ast.Assign):
            continue
        target = node.targets[0]
        pairs = zip(target.elts, node.value.elts) if isinstance(target, ast.Tuple) else [(target, node.value)]
        for name, value in pairs:
            try:
                tool[name.id] = ast.literal_eval(value)
            except ValueError:
                pass                                                   # not a literal, for example torch.float8_e4m3fn
    names = {"QUERY_HEADS": "kQueryHeads", "END_TOKEN": "kEndToken", "MOST_TEXT_TOKENS": "kMostTextTokens", "TRAJECTORIES": "kTrajectories",
             "WAYPOINTS": "kWaypoints", "NOISE_SEED": "kNoiseSeed", "FOURIER_FREQUENCIES": "kFourierFrequencies", "BLOCK": "kBlock",
             "MASK_TOKEN": "kMaskToken", "CANDIDATES": "kCandidates", "CACHE_ROWS": "kCacheRows"}
    for ours, theirs in names.items():
        found = re.search(rf"\b{theirs} = (\d+);", config)
        assert found and tool[ours] == int(found.group(1)), f"tools/calibrate.py {ours} and src/config.h {theirs} differ"
    frames = tuple(int(n) for n in re.findall(r"\{\d+, \d+, (\d+)\}", config))
    assert tool["FRAMES_OF"] == frames, "tools/calibrate.py FRAMES_OF and src/config.h kCameras differ"


def test_default_scale_files_match_the_calibration_tool() -> None:
    """tools/scales/ holds what tools/calibrate.py writes: every range of every layer, as finite positive values."""
    tool: dict[str, object] = {}
    for node in ast.parse((RECIPE / "tools" / "calibrate.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in {"ACTION_RANGES", "DRAFTER_RANGES"}:
            tool[node.targets[0].id] = ast.literal_eval(node.value)
    action = json.loads((RECIPE / "tools" / "scales" / "action-scales.json").read_text(encoding="utf-8"))["amax"]
    drafter = json.loads((RECIPE / "tools" / "scales" / "drafter-scales.json").read_text(encoding="utf-8"))["amax"]
    assert set(action) == set(tool["ACTION_RANGES"]) and set(drafter) == set(tool["DRAFTER_RANGES"]) | {"taps", "context"}
    assert {len(values) for values in action.values()} == {28}, "one value per layer of the action head"
    assert {len(drafter[name]) for name in tool["DRAFTER_RANGES"]} == {5}, "one value per layer of the drafter"
    values = [v for group in action.values() for v in group] + [v for name in tool["DRAFTER_RANGES"] for v in drafter[name]]
    assert all(math.isfinite(v) and v > 0 for v in values + [drafter["taps"], drafter["context"]])
    prepare = (RECIPE / "tools" / "prepare_checkpoint.py").read_text(encoding="utf-8")
    for name in ["action-scales.json", "drafter-scales.json"]:
        assert f'default_scales("{name}"' in prepare, f"tools/prepare_checkpoint.py must copy {name}"
    assert "tools/scales/" in (RECIPE / "docs" / "checkpoint.md").read_text(encoding="utf-8")


def test_server_modules_import_through_the_package() -> None:
    for module in (RECIPE / "serve").glob("*.py"):
        for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in {"serve", "engine", "client", "preprocess", "window"}:
                assert node.level > 0, f"serve/{module.name} imports {node.module} by a bare name"


def test_server_limits_what_a_client_can_send_and_read() -> None:
    server = (RECIPE / "serve" / "__main__.py").read_text(encoding="utf-8")
    assert "max_size=None" not in server, "the server must limit the size of a request"
    sends = [ast.unparse(node) for node in ast.walk(ast.parse(server)) if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("websocket.send")]
    assert sends and not any("traceback" in call for call in sends), "a traceback names files of the server and stays in its log"
    serve = (RECIPE / "docs" / "serve.md").read_text(encoding="utf-8")
    protocol = (RECIPE / "docs" / "protocol.md").read_text(encoding="utf-8")
    for option in ["--max-request-mb", "--max-waiting", "--max-connections"]:
        assert f'"{option}"' in server and f"`{option} <" in serve and f"`{option}`" in protocol, f"the server documents must describe {option}"
    assert 0 < server.index("requests.admit()") < server.index("requests.submit(packed)"), "a request is admitted before it is queued"
    assert "run_in_executor" not in server, "the receive loop queues each request for the GPU thread, so requests run in the order received"
    assert "len(counted) >= max_connections" in server and "connection.wait_closed()" in server and "respond(503" in server, \
        "a request arrives whole before it is admitted, so the connections are limited, from their opening handshake on"
    assert "max_queue=1" in server, "a connection holds at most one request beyond the one it is answering"
    client = (RECIPE / "serve" / "client.py").read_text(encoding="utf-8")
    reads = [ast.unparse(node) for node in ast.walk(ast.parse(client)) if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("ws.recv")]
    assert reads and all("timeout=self.timeout" in call for call in reads), "the client must not wait for the server without a limit"


def test_message_arrays_have_numeric_types() -> None:
    """The type of an array comes from the network. An object type would let a message crash the process that reads it."""
    client = ast.parse((RECIPE / "serve" / "client.py").read_text(encoding="utf-8"))
    functions = {node.name: node for node in ast.walk(client) if isinstance(node, ast.FunctionDef)}
    types = [ast.unparse(node) for node in ast.walk(functions["unpack"]) if isinstance(node, ast.Call) and ast.unparse(node.func) in {"np.dtype", "numeric"}]
    assert types and all(call.startswith("numeric(") for call in types), "unpack must take the type of an array or a scalar through numeric()"
    assert "dtype.kind not in 'biuf'" in ast.unparse(functions["numeric"]), "numeric() must accept only booleans, integers, and floating-point types"


def test_wheel_is_tagged_with_its_platform() -> None:
    """The wheel holds the engine library and a2e_run, which are built for one machine type."""
    setup = (RECIPE / "setup.py").read_text(encoding="utf-8")
    assert "root_is_pure = False" in setup and '"bdist_wheel": PlatformWheel' in setup


def test_lock_file_pins_what_the_documents_state() -> None:
    with (RECIPE / "uv.lock").open("rb") as handle:
        packages = {package["name"]: package for package in tomllib.load(handle)["package"]}
    serve = (RECIPE / "docs" / "serve.md").read_text(encoding="utf-8")
    assert packages["torch"]["version"].partition("+")[0] == "2.10.0" and "PyTorch 2.10.0" in serve
    assert packages["torchvision"]["version"].partition("+")[0] == "0.25.0" and "torchvision 0.25.0" in serve
    with (RECIPE / "pyproject.toml").open("rb") as handle:
        revision = tomllib.load(handle)["tool"]["uv"]["sources"]["alpamayo2-edge"]["rev"]
    assert len(revision) == 40 and packages["alpamayo2-edge"]["source"]["git"].rpartition("#")[2] == revision


def test_documents_describe_the_workflow() -> None:
    readme = (RECIPE / "README.md").read_text(encoding="utf-8")
    for snippet in ["make -j8", "build/a2e_run --checkpoint", "include/alpamayo2edge.h", "## Known Limitations", "docs/serve.md", "docs/protocol.md",
                    "docs/checkpoint.md"]:
        assert snippet in readme, f"README.md must document {snippet!r}"
    serve = (RECIPE / "docs" / "serve.md").read_text(encoding="utf-8")
    for snippet in [f"uv sync --project {PACKAGE} --frozen --active --inexact", f"python -m {PACKAGE}.serve", "client.infer("]:
        assert snippet in serve, f"docs/serve.md must document {snippet!r}"
    checkpoint = (RECIPE / "docs" / "checkpoint.md").read_text(encoding="utf-8")
    tool = (RECIPE / "tools" / "prepare_checkpoint.py").read_text(encoding="utf-8")
    for name in ["lm-fp8.safetensors", "vision-fp8.safetensors", "action-fp8.safetensors", "drafter-fp8.safetensors"]:
        assert name in checkpoint and name in tool, f"docs/checkpoint.md and tools/prepare_checkpoint.py disagree on {name}"
    for option in ["--model", "--quantized", "--drafter", "--out", "--vlm"]:
        assert f"`{option} <" in checkpoint and f'"{option}"' in tool, f"docs/checkpoint.md must document {option}"
    calibrate = (RECIPE / "tools" / "calibrate.py").read_text(encoding="utf-8")
    for name in ["action-scales.json", "drafter-scales.json"]:
        assert name in checkpoint and name in calibrate, f"docs/checkpoint.md and tools/calibrate.py disagree on {name}"
    for option in ["--checkpoint", "--model", "--samples", "--drafter", "--steps", "--library"]:
        assert f"`{option} <" in checkpoint and f'"{option}"' in calibrate, f"docs/checkpoint.md must document {option}"
    protocol = (RECIPE / "docs" / "protocol.md").read_text(encoding="utf-8")
    server = (RECIPE / "serve" / "__main__.py").read_text(encoding="utf-8") + (RECIPE / "serve" / "preprocess.py").read_text(encoding="utf-8")
    for key in ["images", "camera_ids", "timestamps_us", "navigation", "ego_history_xyz", "ego_history_rot", "session", "noise_seed", "trajectory_xyz",
                "trajectory_rot", "reasoning", "server_timing", "guess_kept"]:
        assert f"`{key}`" in protocol and f'"{key}"' in server, f"docs/protocol.md and the server disagree on {key!r}"


def test_third_party_notices_are_kept() -> None:
    """Every file with third-party code names the upstream files it comes from. The modified copies of MegaKittens
    source files keep MegaKittens' copyright and MIT license beside the recipe's license; the files with adapted code
    carry the recipe's license. NOTICE lists all of them and gives each project's license terms."""
    notice = (RECIPE / "NOTICE").read_text(encoding="utf-8")
    copied = {"megakernel_runtime.cuh": "MegaKittens", "itypes/noop.cuh": "MegaKittens"}
    adapted = {"megakernel_primitives.cuh": "ThunderKittens"}
    for path in [*(f"kernels/megakernel/{name}" for name in {**copied, **adapted}), "kernels/megakernel/*.cu"]:
        assert path in notice, f"NOTICE does not list {path}"
    for project in ["MegaKittens", "ThunderKittens"]:
        assert f"{project} license" in notice, f"NOTICE must give the license terms of {project}"
    assert notice.count("Permission is hereby granted, free of charge") == 2, "NOTICE must give both projects' MIT license terms"
    with (RECIPE / "pyproject.toml").open("rb") as handle:
        assert tomllib.load(handle)["project"]["license"] == "Apache-2.0 AND MIT", "the package holds MIT-licensed code"
    sources = {KERNELS / "megakernel" / name: (project, True) for name, project in copied.items()}
    sources |= {KERNELS / "megakernel" / name: (project, False) for name, project in adapted.items()}
    sources |= {source: ("MegaKittens", False) for source in MEGAKERNELS}
    for source, (project, copy) in sources.items():
        text = source.read_text(encoding="utf-8")
        spdx, head = text[:400], "\n".join(text.splitlines()[:150])
        assert "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION" in spdx, f"{source.name} must carry NVIDIA's copyright"
        if copy:
            assert "// SPDX-FileCopyrightText: Copyright (c) 2025 HazyResearch\n" in spdx, f"{source.name} must keep MegaKittens' copyright"
            assert "// SPDX-License-Identifier: Apache-2.0 AND MIT\n" in spdx, f"{source.name} must keep MegaKittens' MIT license"
            assert f"Modified from {project}" in head, f"{source.name} must name the files it is a modified copy of"
        else:
            assert "// SPDX-License-Identifier: Apache-2.0\n" in spdx, f"{source.name} must carry the recipe's license"
            assert "adapted from" in head.lower() and project in head, f"{source.name} must name what it was adapted from"
        assert "NOTICE" in head, f"{source.name} must point at NOTICE for the license terms"
        assert "Permission is hereby granted" not in text, f"{source.name}: the license terms belong in NOTICE"


def _copy_recipe_sources(dst: Path) -> None:
    """Copy clean recipe sources (excluding build/cache artifacts) to `dst`."""
    def ignore(directory: str, entries: list[str]) -> set[str]:
        rel = Path(directory).relative_to(RECIPE)
        skipped = {"__pycache__", ".pytest_cache", "alpamayo2edge_cpp.egg-info"}
        if rel == Path("."):
            skipped.add("build")
        return {name for name in entries if name in skipped or name.endswith(".pyc")}

    shutil.copytree(RECIPE, dst, ignore=ignore)


def test_sdist_builds_wheel_with_server(tmp_path: Path) -> None:
    """Building a wheel from an isolated sdist packages alpamayo2edge_cpp and its serve entrypoint."""
    uv_bin = shutil.which("uv")
    has_build = importlib.util.find_spec("build") is not None
    if not uv_bin and not has_build:
        pytest.skip("packaging smoke test requires uv or the build frontend")

    export_dir = tmp_path / "export" / "project"
    _copy_recipe_sources(export_dir)
    env = {**os.environ, "A2E_SKIP_ENGINE": "1"}
    env.pop("PYTHONPATH", None)

    def run_build(source: Path, kind: str, outdir: Path) -> None:
        if uv_bin:
            cmd = [uv_bin, "build", "--no-sources", f"--{kind}", "--out-dir", str(outdir), str(source)]
        else:
            cmd = [sys.executable, "-m", "build", f"--{kind}", "--outdir", str(outdir), str(source)]
        res = subprocess.run(cmd, cwd=tmp_path, env=env, text=True, capture_output=True, timeout=180)
        assert res.returncode == 0, res.stdout + res.stderr

    sdist_dir = tmp_path / "sdist"
    run_build(export_dir, "sdist", sdist_dir)
    (sdist,) = sdist_dir.glob("*.tar.gz")
    extracted = tmp_path / "extracted"
    extracted.mkdir()
    with tarfile.open(sdist) as archive:
        archive.extractall(extracted, filter="data")
    (standalone,) = extracted.iterdir()
    # Delete the original export so the wheel build cannot depend on paths outside the sdist root.
    shutil.rmtree(tmp_path / "export")

    wheel_dir = tmp_path / "wheel"
    run_build(standalone, "wheel", wheel_dir)
    (wheel,) = wheel_dir.glob("*.whl")
    with zipfile.ZipFile(wheel) as built:
        names = set(built.namelist())

    def has_packaged(relpath: str) -> bool:
        return relpath in names or any(n.endswith(f".data/purelib/{relpath}") for n in names)

    for rel in (
        f"{PACKAGE}/__init__.py",
        f"{PACKAGE}/serve/__init__.py",
        f"{PACKAGE}/serve/__main__.py",
        f"{PACKAGE}/serve/client.py",
        f"{PACKAGE}/serve/engine.py",
        f"{PACKAGE}/serve/preprocess.py",
        f"{PACKAGE}/serve/window.py",
    ):
        assert has_packaged(rel), f"wheel missing {rel}; entries: {sorted(names)}"
    assert not has_packaged(f"{PACKAGE}/setup.py"), "setup.py must not be packaged as a module"

    serve_doc = (standalone / "docs" / "serve.md").read_text(encoding="utf-8")
    entries = re.findall(r"python -m (alpamayo2edge_cpp\.serve)\b", serve_doc)
    assert entries, "docs/serve.md must declare the server module entry point"
    for module in entries:
        assert has_packaged(module.replace(".", "/") + "/__main__.py")

    # Verify a skipped rebuild cleans stale engine files from both build/ and setuptools' build_lib staging tree.
    stale_dir = tmp_path / "stale"
    _copy_recipe_sources(stale_dir)
    for rel in ("build/libalpamayo2edge.so", "build/a2e_run"):
        for base in (stale_dir, stale_dir / "build" / "lib" / PACKAGE):
            target = base / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"stale")
    stale_wheel_dir = tmp_path / "stale_wheel"
    run_build(stale_dir, "wheel", stale_wheel_dir)
    (stale_wheel,) = stale_wheel_dir.glob("*.whl")
    with zipfile.ZipFile(stale_wheel) as built:
        stale_names = set(built.namelist())
    assert not any(n.endswith(("libalpamayo2edge.so", "a2e_run")) for n in stale_names), \
        f"A2E_SKIP_ENGINE=1 must not package stale engine binaries: {sorted(stale_names)}"


def _load_module(name: str, path: Path, monkeypatch: pytest.MonkeyPatch, stubs: dict[str, object] | None = None):
    for mod_name, mod in (stubs or {}).items():
        if mod_name not in sys.modules:
            monkeypatch.setitem(sys.modules, mod_name, mod)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def test_preprocess_rejects_bad_types_and_preserves_cached_frame_on_failed_replacement(monkeypatch: pytest.MonkeyPatch) -> None:
    """locate() rejects non-image types before bytes() and keeps prior cached frames reachable on failed replacements."""
    np = pytest.importorskip("numpy")
    torch_stub = types.ModuleType("torch")
    pil_stub = types.ModuleType("PIL")
    pil_stub.Image = types.SimpleNamespace()
    mod = _load_module(
        "_test_a2e_preprocess",
        RECIPE / "serve" / "preprocess.py",
        monkeypatch,
        stubs={"torch": torch_stub, "PIL": pil_stub},
    )

    pre = object.__new__(mod.Preprocess)
    pre.frames = collections.OrderedDict()
    pre.seen = collections.OrderedDict()
    pre.capacity = 32
    pre.sends = 0

    # Reject integers (e.g. 10**12) before bytes(data) could allocate a giant buffer.
    with pytest.raises(ValueError, match="neither a uint8"):
        pre.locate("s1", 1, 100, 10**12)
    with pytest.raises(ValueError, match="neither a uint8"):
        pre.locate("s1", 1, 100, "not-bytes")
    assert not pre.seen

    # Seed an original cached frame and commit its mapping.
    orig_key, orig_raw, orig_seen = pre.locate("s1", 1, 100, b"\x89PNGorig")
    assert orig_raw == b"\x89PNGorig" and orig_seen == (("s1", 1, 100), orig_key)
    pre.frames[orig_key] = mod.Frame(image="orig_img")
    pre.seen[orig_seen[0]] = orig_seen[1]

    # A replacement locate() must NOT mutate self.seen until prepare() commits it.
    repl_arr = np.zeros((4, 4, 3), dtype=np.uint8)
    repl_key, repl_raw, repl_seen = pre.locate("s1", 1, 100, repl_arr)
    assert repl_key != orig_key and repl_raw is not None and repl_seen == (("s1", 1, 100), repl_key)
    assert pre.seen[("s1", 1, 100)] == orig_key

    # Simulate a failed replacement through prepare() (e.g. corrupt image or rejected resolution in build_on_gpu):
    # a subsequent None reference must still resolve to the original cached frame.
    a2e_pkg = types.ModuleType("alpamayo2_edge")
    a2e_chat = types.ModuleType("alpamayo2_edge.chat_template")
    a2e_chat.build_conversation = None
    a2e_chat.relative_time_labels = None
    a2e_helper = types.ModuleType("alpamayo2_edge.helper")
    a2e_helper._tokenize_messages = None
    a2e_models = types.ModuleType("alpamayo2_edge.models")
    a2e_utils = types.ModuleType("alpamayo2_edge.models.utils")
    a2e_utils.fuse_traj_tokens = None
    a2e_sample = types.ModuleType("alpamayo2_edge.sample")
    a2e_sample.CAMERA_PIXEL_BOUNDS = {}
    for mod_name, stub in {
        "alpamayo2_edge": a2e_pkg,
        "alpamayo2_edge.chat_template": a2e_chat,
        "alpamayo2_edge.helper": a2e_helper,
        "alpamayo2_edge.models": a2e_models,
        "alpamayo2_edge.models.utils": a2e_utils,
        "alpamayo2_edge.sample": a2e_sample,
    }.items():
        monkeypatch.setitem(sys.modules, mod_name, stub)
    pre.build_on_gpu = lambda fresh: (_ for _ in ()).throw(ValueError("corrupt replacement"))
    with pytest.raises(ValueError, match="corrupt replacement"):
        pre.prepare(None, None, [repl_key], {repl_key: (1, repl_raw)}, "go", None, None, [repl_seen])
    reused_key, reused_raw, reused_seen = pre.locate("s1", 1, 100, None)
    assert reused_key == orig_key and reused_raw is None and reused_seen is None


def test_client_send_timeout_and_preserves_error_on_reconnect_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Client bounds ws.send() with timeout and preserves the original server error if reconnect fails."""
    pytest.importorskip("numpy")

    class _ConnClosed(Exception):
        pass

    class _InvalidStatus(Exception):
        pass

    msgpack_stub = types.ModuleType("msgpack")
    msgpack_stub.packb = lambda obj, default=None: b"packed"
    msgpack_stub.unpackb = lambda data, object_hook=None: {"ok": True}
    ws_mod = types.ModuleType("websockets")
    ws_exc = types.ModuleType("websockets.exceptions")
    ws_exc.ConnectionClosed = _ConnClosed
    ws_exc.InvalidStatus = _InvalidStatus
    ws_sync = types.ModuleType("websockets.sync")
    ws_sync_client = types.ModuleType("websockets.sync.client")
    ws_mod.exceptions = ws_exc
    ws_mod.sync = ws_sync
    ws_sync.client = ws_sync_client
    client_mod = _load_module(
        "_test_a2e_client",
        RECIPE / "serve" / "client.py",
        monkeypatch,
        stubs={
            "msgpack": msgpack_stub,
            "websockets": ws_mod,
            "websockets.exceptions": ws_exc,
            "websockets.sync": ws_sync,
            "websockets.sync.client": ws_sync_client,
        },
    )

    class _FakeSocket:
        def __init__(self):
            self.timeouts = []

        def settimeout(self, t):
            self.timeouts.append(t)

    class _StallingWS:
        def __init__(self):
            self.socket = _FakeSocket()
            self.closed = False

        def send(self, _):
            raise TimeoutError("send stalled")

        def recv(self, timeout=None):
            raise AssertionError("recv must not be called after send timeout")

        def close(self):
            self.closed = True

    c = object.__new__(client_mod.Client)
    c.address, c.timeout = "ws://127.0.0.1:8766", 7.5
    c.session, c.scene, c.sent = "s1", None, {(0, 1)}
    ws = _StallingWS()
    c.ws = ws
    ans = c.exchange({"camera_ids": [0], "timestamps_us": [1]}, [b"img"])
    assert "within 7.5 s" in ans
    assert ws.socket.timeouts == [7.5, None]
    assert ws.closed and c.ws is None and not c.sent

    # Original server rejection must not be masked by a subsequent 503 on reconnect.
    class _RejectWS:
        def __init__(self):
            self.socket = _FakeSocket()
            self.closed = False

        def send(self, _):
            pass

        def recv(self, timeout=None):
            return "ValueError: bad frame resolution"

        def close(self):
            self.closed = True

    c.ws = _RejectWS()
    c.connect = lambda: (_ for _ in ()).throw(RuntimeError("the server refused the connection: HTTP 503"))
    with pytest.raises(RuntimeError, match="bad frame resolution"):
        c.infer([b"x"] * 22, [0] * 22, list(range(22)), "go", [[0.0, 0.0, 0.0]] * 20, [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]] * 20)
    assert c.ws is None

    # Raw socket OSError (e.g. closed idle socket raising EBADF in settimeout) must invalidate the connection cleanly.
    class _DeadSock:
        def settimeout(self, _):
            raise OSError(9, "Bad file descriptor")

    class _DeadWS:
        def __init__(self):
            self.socket = _DeadSock()
            self.closed = False

        def close(self):
            self.closed = True

    dead = _DeadWS()
    c.ws = dead
    c.sent = {(0, 1)}
    ans = c.exchange({"camera_ids": [0], "timestamps_us": [1]}, [b"img"])
    assert "Bad file descriptor" in ans and dead.closed and c.ws is None and not c.sent


def test_engine_rejects_out_of_range_action_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Engine.infer() rejects action_steps values that would overflow or wrap 32-bit c_int."""
    np = pytest.importorskip("numpy")
    engine_mod = _load_module("_test_a2e_engine", RECIPE / "serve" / "engine.py", monkeypatch)
    eng = object.__new__(engine_mod.Engine)
    eng._engine = object()
    eng.library = types.SimpleNamespace(a2e_infer=lambda *a: (_ for _ in ()).throw(AssertionError("must not call C API")))
    ids = np.ones(4, dtype=np.int64)
    keys = np.arange(22, dtype=np.uint64)
    for bad in (2**32, -1, True):
        with pytest.raises(ValueError, match="action_steps"):
            eng.infer(ids, keys, action_steps=bad)


def test_prepare_checkpoint_staging_and_same_vlm_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """prepare_checkpoint.py rejects identical --model/--vlm and stages outputs so failures leave --out intact."""
    pytest.importorskip("numpy")
    torch_stub = types.ModuleType("torch")
    torch_stub.float8_e4m3fn = object()
    st_stub = types.ModuleType("safetensors")
    st_stub.safe_open = lambda *a, **kw: None
    st_np = types.ModuleType("safetensors.numpy")
    st_np.save_file = lambda *a, **kw: None
    st_pt = types.ModuleType("safetensors.torch")
    st_pt.save_file = lambda *a, **kw: None
    prep = _load_module(
        "_test_a2e_prep",
        RECIPE / "tools" / "prepare_checkpoint.py",
        monkeypatch,
        stubs={"torch": torch_stub, "safetensors": st_stub, "safetensors.numpy": st_np, "safetensors.torch": st_pt},
    )

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    alias_dir = tmp_path / "model_alias"
    alias_dir.symlink_to(model_dir)
    for target in (model_dir, alias_dir):
        with pytest.raises(SystemExit, match="different directories"):
            prep.vlm_checkpoint(model_dir, target)

    # Existing checkpoint in --out must remain untouched when vision() fails mid-conversion.
    out_dir = tmp_path / "ckpt"
    out_dir.mkdir()
    (out_dir / "action-fp8.safetensors").write_bytes(b"old-action")
    (out_dir / "lm-fp8.safetensors").write_bytes(b"old-lm")
    (out_dir / "vision-fp8.safetensors").write_bytes(b"old-vision")
    (out_dir / "action-scales.json").write_text('{"custom": true}\n', encoding="utf-8")
    quant_file = tmp_path / "quant.safetensors"
    quant_file.write_bytes(b"q")

    monkeypatch.setattr(prep, "Quantized", lambda p: object())
    monkeypatch.setattr(prep, "action_head", lambda m, d: (d / "action-fp8.safetensors").write_bytes(b"new-action"))
    monkeypatch.setattr(prep, "language_model", lambda s, m, d: (d / "lm-fp8.safetensors").write_bytes(b"new-lm"))
    monkeypatch.setattr(prep, "vision", lambda s, m, d: (_ for _ in ()).throw(SystemExit("vision mismatch")))
    monkeypatch.setattr(sys, "argv", ["prepare_checkpoint.py", "--model", str(model_dir), "--quantized", str(quant_file), "--out", str(out_dir)])
    with pytest.raises(SystemExit, match="vision mismatch"):
        prep.main()
    assert (out_dir / "action-fp8.safetensors").read_bytes() == b"old-action"
    assert (out_dir / "lm-fp8.safetensors").read_bytes() == b"old-lm"
    assert (out_dir / "vision-fp8.safetensors").read_bytes() == b"old-vision"
    assert (out_dir / "action-scales.json").read_text(encoding="utf-8") == '{"custom": true}\n'

    # Once vision() succeeds, all new files are published atomically while existing custom scales are preserved.
    monkeypatch.setattr(prep, "vision", lambda s, m, d: (d / "vision-fp8.safetensors").write_bytes(b"new-vision"))
    prep.main()
    assert (out_dir / "action-fp8.safetensors").read_bytes() == b"new-action"
    assert (out_dir / "lm-fp8.safetensors").read_bytes() == b"new-lm"
    assert (out_dir / "vision-fp8.safetensors").read_bytes() == b"new-vision"
    assert (out_dir / "action-scales.json").read_text(encoding="utf-8") == '{"custom": true}\n'


def test_cpp_files_parser_validation(tmp_path: Path) -> None:
    """Compile src/files.cpp on CPU and verify JSON depth, locale-independent numbers, and SafeTensors invariants."""
    cxx = shutil.which("g++")
    if not cxx:
        pytest.skip("g++ is not available")

    def write_st(path: Path, header_text: str, payload: bytes) -> None:
        hdr = header_text.encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + payload)

    valid_st = tmp_path / "valid.safetensors"
    write_st(
        valid_st,
        json.dumps({
            "empty": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]},
            "layers.0.w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "layers.1.w": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]},
        }),
        b"\x00" * 12,
    )
    null_shape_st = tmp_path / "null_shape.safetensors"
    write_st(null_shape_st, '{"s": {"dtype": "F32", "shape": null, "data_offsets": [0, 4]}}', b"\x00" * 4)
    dup_name_st = tmp_path / "dup.safetensors"
    write_st(
        dup_name_st,
        '{"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}, "a": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}}',
        b"\x00" * 8,
    )
    overlap_st = tmp_path / "overlap.safetensors"
    write_st(
        overlap_st,
        json.dumps({
            "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "b": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        }),
        b"\x00" * 4,
    )
    gap_st = tmp_path / "gap.safetensors"
    write_st(
        gap_st,
        json.dumps({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}),
        b"\x00" * 8,
    )
    overflow_layer_st = tmp_path / "overflow.safetensors"
    write_st(
        overflow_layer_st,
        json.dumps({"layers.2147483647.extra": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}),
        b"\x00" * 4,
    )
    empty_1x0_st = tmp_path / "empty_1x0.safetensors"
    write_st(
        empty_1x0_st,
        json.dumps({"e": {"dtype": "F32", "shape": [1, 0], "data_offsets": [0, 0]}}),
        b"",
    )
    frac_shape_st = tmp_path / "frac_shape.safetensors"
    write_st(
        frac_shape_st,
        '{"s": {"dtype": "F32", "shape": [1.00000000000000001], "data_offsets": [0, 4]}}',
        b"\x00" * 4,
    )

    harness = tmp_path / "test_files.cpp"
    harness.write_text(
        r'''
#include <cassert>
#include <clocale>
#include <cmath>
#include <stdexcept>
#include <string>
#include "files.h"

template <class F>
bool throws(F fn) {
    try { fn(); return false; } catch (const std::exception&) { return true; }
}

int main(int argc, char** argv) {
    assert(argc == 9);
    // Deep JSON nesting (> 64) must throw rather than overflow the stack.
    std::string deep(100, '[');
    deep += std::string(100, ']');
    assert(throws([&] { a2e::Json::parse(deep.data(), deep.data() + deep.size()); }));

    // Locale-independent number parsing and strict RFC 8259 grammar / escapes.
    std::string num = "{\"x\": 0.25}";
    auto j = a2e::Json::parse(num.data(), num.data() + num.size());
    assert(j.at("x").kind == a2e::Json::Number && std::fabs(j.at("x").number - 0.25) < 1e-12);
    for (const std::string bad : {
            std::string("{\"x\": NaN}"),
            std::string("{\"x\": 01}"),
            std::string("{\"x\": 1.}"),
            std::string("{\"\\amax\": 1}")}) {
        assert(throws([&] { a2e::Json::parse(bad.data(), bad.data() + bad.size()); }));
    }

    // Valid safetensors with empty tensor and contiguous nonempty tensors.
    a2e::SafeTensors ok(argv[1]);
    assert(ok.layers() == 2);
    assert(ok.has("empty") && ok["empty"].bytes == 0);
    a2e::SafeTensors e10(argv[7]);
    assert(e10.has("e") && e10["e"].bytes == 0);

    // Invalid safetensors cases.
    assert(throws([&] { a2e::SafeTensors s(argv[2]); }));  // shape: null
    assert(throws([&] { a2e::SafeTensors s(argv[3]); }));  // duplicate tensor name
    assert(throws([&] { a2e::SafeTensors s(argv[4]); }));  // overlapping ranges
    assert(throws([&] { a2e::SafeTensors s(argv[5]); }));  // gap / trailing bytes
    a2e::SafeTensors ov(argv[6]);
    assert(throws([&] { (void)ov.layers(); }));            // INT_MAX layer index overflow
    assert(throws([&] { a2e::SafeTensors s(argv[8]); }));  // fractional shape rounded to 1
    return 0;
}
''',
        encoding="utf-8",
    )
    binary = tmp_path / "test_files"
    build = subprocess.run(
        [cxx, "-std=c++20", "-O2", f"-I{RECIPE / 'src'}", str(harness), str(RECIPE / "src" / "files.cpp"), "-o", str(binary)],
        text=True,
        capture_output=True,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    run = subprocess.run(
        [str(binary), str(valid_st), str(null_shape_st), str(dup_name_st), str(overlap_st), str(gap_st),
         str(overflow_layer_st), str(empty_1x0_st), str(frac_shape_st)],
        text=True,
        capture_output=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
