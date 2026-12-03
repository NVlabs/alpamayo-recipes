# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export fine-tuned weights in the layout of the released checkpoint."""

import argparse
import contextlib
import errno
import json
import os
import secrets
import shutil
import stat
import sys
from pathlib import Path

import torch
from alpamayo2_edge_robotics.checkpoint import REQUIRED_FILES, load_model, validate_checkpoint
from safetensors import safe_open

WEIGHTS = "model.safetensors"
SINGLE_SHARD = "model-00001-of-00001.safetensors"
INDEX = "model.safetensors.index.json"
PROMPT_FILES = tuple(name for name in REQUIRED_FILES if name not in ("config.json", INDEX))


def _name_single_shard(folder: Path, model: torch.nn.Module) -> None:
    """Name the one weight file of a folder as a shard, and write the index that names it."""
    (folder / WEIGHTS).rename(folder / SINGLE_SHARD)
    with safe_open(folder / SINGLE_SHARD, framework="pt") as weights:
        names = sorted(weights.keys())
    state = model.state_dict()
    index = {
        "metadata": {"total_size": sum(state[n].numel() * state[n].element_size() for n in names)},
        "weight_map": {name: SINGLE_SHARD for name in names},
    }
    (folder / INDEX).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


def _new_file_mode() -> int:
    """Return the permission bits the umask of the process gives a new file."""
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


def export(
    checkpoint: str | Path,
    base: str | Path,
    out: str | Path,
    dtype: torch.dtype = torch.bfloat16,
    max_shard_size: str = "5GB",
) -> Path:
    """Write the weights of a training run as a checkpoint that the released package loads.

    The files are written into a new folder beside ``out``, named like ``out`` with
    ``.export-`` and a random number after it, which is renamed to ``out`` when the released
    package has loaded its weights. So ``out`` holds the whole export or nothing of the call.

    Args:
        checkpoint: Folder with ``config.json`` and the weights of a training run: its
            ``final`` folder or one of its ``checkpoint-<step>`` folders.
        base: The released checkpoint the run started from. Its tokenizer and processor
            files are copied unchanged.
        out: Folder of the export. It must not exist or must be empty: an empty folder is
            replaced by the export, which takes over its permission bits, also those of a
            folder that is not writable. The folder that holds ``out`` must be writable.
        dtype: Parameter dtype of the exported weights.
        max_shard_size: Largest size of one weight file.

    Returns:
        ``out``, which holds the configuration, the weights with their index, and the
        tokenizer and processor files.

    Raises:
        FileExistsError: ``out`` exists and is not an empty folder, when the call begins or
            when the export is complete. A link that leads to nothing counts.
        FileNotFoundError: ``checkpoint`` has no configuration or no weights, or ``base``
            lacks a tokenizer or processor file.
        PermissionError: The folder that holds ``out`` is not writable, or ``out`` exists
            and cannot be listed.
        RuntimeError: ``checkpoint`` lacks a tensor of the model or holds another one, or
            the released package does not load the export.
        ValueError: ``out`` is a mount point or the working folder, which cannot be replaced.

    After an error ``out`` is as it was, and the new folder is removed. A process that is
    killed leaves the new folder behind.
    """
    checkpoint, base, out = Path(checkpoint), Path(base), Path(out)
    not_empty = f"{out} exists and is not empty"
    cannot_be_replaced = (
        f"{out} is a mount point or the working folder, which cannot be replaced: name a "
        "folder below it"
    )
    if os.path.lexists(out):
        try:
            taken = not out.is_dir() or any(out.iterdir())
        except PermissionError as error:
            raise PermissionError(
                f"{out} cannot be listed, so it is not known to be empty: make it readable or "
                "name another folder"
            ) from error
        if taken:
            raise FileExistsError(not_empty)
    target = out.resolve()  # A link to an empty folder names that folder.
    if out.exists() and (os.path.ismount(target) or out.samefile(os.curdir)):
        raise ValueError(cannot_be_replaced)
    if not (checkpoint / "config.json").is_file() or not any(checkpoint.glob("*.safetensors")):
        raise FileNotFoundError(
            f"{checkpoint} holds no config.json with weights: give the final folder of a "
            "training run or one of its checkpoint-<step> folders"
        )
    missing = [name for name in PROMPT_FILES if not (base / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{base} lacks {', '.join(missing)}")

    model = load_model(checkpoint, device="cpu", dtype=dtype)
    model.config.set_dtype(dtype)
    target.parent.mkdir(parents=True, exist_ok=True)
    own: Path | None = None
    try:
        while own is None:
            own = target.with_name(f"{target.name}.export-{secrets.token_hex(8)}")
            try:
                own.mkdir()
            except FileExistsError:
                own = None  # The name is taken: that folder is not of this call.
            except PermissionError as error:
                raise PermissionError(
                    f"{target.parent} must be writable: the export is written beside {out} "
                    "and renamed"
                ) from error
        # An empty folder that is given passes its permission bits on. Until the export is
        # checked the owner may write.
        bits: int | None = None
        with contextlib.suppress(FileNotFoundError):
            given = target.stat().st_mode
            if stat.S_ISDIR(given):
                bits = stat.S_IMODE(given)
                own.chmod(bits | stat.S_IRWXU)
        model.save_pretrained(own, max_shard_size=max_shard_size, save_original_format=False)
        if not (own / INDEX).is_file():
            _name_single_shard(own, model)
        mode = _new_file_mode()
        for weights in own.glob("*.safetensors"):
            weights.chmod(mode)  # safetensors writes its files with mode 0600.
        for name in PROMPT_FILES:
            shutil.copyfile(base / name, own / name)
        del model  # The check below loads the export: one copy of the weights at a time.
        try:
            validate_checkpoint(own)
            load_model(own, device="cpu", dtype=dtype)
        except Exception as error:
            reason = (str(error).splitlines() or [""])[0]
            raise RuntimeError(
                f"{out} is not written: the released package does not load the export "
                f"({type(error).__name__}: {reason})"
            ) from error
        if bits is not None:
            own.chmod(bits)
        try:
            os.rename(own, target)  # One step, which fails when the target is not empty.
        except OSError as error:
            if error.errno in (errno.EBUSY, errno.EXDEV):  # A mount point not seen above.
                raise ValueError(cannot_be_replaced) from error
            if error.errno not in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOTDIR):
                raise
            raise FileExistsError(not_empty) from error
    except BaseException:
        if own is not None:
            with contextlib.suppress(OSError):
                own.chmod(stat.S_IRWXU)  # The bits of a read-only target may be on it.
            shutil.rmtree(own, ignore_errors=True)
        raise
    return out


def main(argv: list[str] | None = None) -> int:
    """Export from the command line.

    Returns:
        0 after printing the folder of the export, or 1 after printing which folder is not
        what the export needs or why the export is not written.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="final or checkpoint-<step> folder")
    parser.add_argument("--base", required=True, help="released checkpoint the run started from")
    parser.add_argument("--out", required=True, help="folder of the export; new or empty")
    arguments = parser.parse_args(argv)
    try:
        print(export(arguments.checkpoint, arguments.base, arguments.out))
    except (OSError, RuntimeError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
