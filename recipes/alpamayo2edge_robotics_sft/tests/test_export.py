# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The files of an export, their modes, and an export that is refused or fails."""

import errno
import json
import os
import stat
from pathlib import Path

import pytest
import torch
from alpamayo2_edge_robotics.checkpoint import REQUIRED_FILES, load_model, resolve_checkpoint
from alpamayo2edge_robotics_sft import export as export_module
from alpamayo2edge_robotics_sft.export import INDEX, export, main
from alpamayo2edge_robotics_sft.models.trainable import TrainableAlpamayo2EdgeRobotics
from conftest import PROMPT_FILES
from tiny_model import save_tiny_base
from transformers import PreTrainedModel


@pytest.fixture(scope="module")
def base(tmp_path_factory) -> Path:
    """A tiny random checkpoint in the released layout, with stand-ins for the prompt files."""
    folder = save_tiny_base(tmp_path_factory.mktemp("base"))
    for name in PROMPT_FILES:
        (folder / name).write_text("made-up\n", encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def final(base, tmp_path_factory) -> Path:
    """Weights as a training run saves them: the trainable class in one file, no index."""
    folder = tmp_path_factory.mktemp("run") / "final"
    model = TrainableAlpamayo2EdgeRobotics.from_pretrained(
        base, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    )
    model.save_pretrained(folder)
    assert not (folder / INDEX).exists()
    return folder


def modes(folder: Path) -> dict[str, int]:
    return {path.name: stat.S_IMODE(path.stat().st_mode) for path in folder.iterdir()}


@pytest.mark.parametrize(
    ("max_shard_size", "shards"),
    [
        ("5GB", ["model-00001-of-00001.safetensors"]),
        ("20MB", ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]),
    ],
)
def test_export_names_its_weight_files_as_shards(base, final, tmp_path, max_shard_size, shards):
    out = export(final, base, tmp_path / "export", max_shard_size=max_shard_size)

    assert out == tmp_path / "export"
    assert sorted(path.name for path in out.iterdir()) == sorted([*REQUIRED_FILES, *shards])
    index = json.loads((out / INDEX).read_text(encoding="utf-8"))
    assert sorted(set(index["weight_map"].values())) == shards
    # The released package takes the folder for a checkpoint and loads every tensor of it.
    assert resolve_checkpoint(out) == out.resolve()
    exported = load_model(out, device="cpu", dtype=torch.bfloat16).state_dict()
    trained = load_model(final, device="cpu", dtype=torch.float32).state_dict()
    assert set(index["weight_map"]) == set(exported) == set(trained)
    for name, value in trained.items():
        assert torch.equal(exported[name], value.to(torch.bfloat16)), name
    assert [path.name for path in tmp_path.iterdir()] == ["export"]

    if len(shards) > 1:
        # Several shards and their index are the files the model class itself writes.
        model = load_model(final, device="cpu", dtype=torch.bfloat16)
        model.config.set_dtype(torch.bfloat16)
        model.save_pretrained(
            tmp_path / "saved", max_shard_size=max_shard_size, save_original_format=False
        )
        for name in ("config.json", INDEX, *shards):
            assert (out / name).read_bytes() == (tmp_path / "saved" / name).read_bytes(), name


@pytest.mark.parametrize(
    ("umask", "file_mode", "folder_mode"), [(0o022, 0o644, 0o755), (0o027, 0o640, 0o750)]
)
def test_files_of_an_export_have_the_modes_of_the_umask(
    base, final, tmp_path, umask, file_mode, folder_mode
):
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    before = os.umask(umask)
    try:
        out = export(final, base, tmp_path / "export")
        two = export(final, base, tmp_path / "two", max_shard_size="20MB")
        export(final, base, private)
    finally:
        os.umask(before)
    # The permission bits: a folder made in a folder with the set-group-ID bit has that bit.
    assert out.stat().st_mode & 0o777 == folder_mode
    assert modes(out) == dict.fromkeys(
        [*REQUIRED_FILES, "model-00001-of-00001.safetensors"], file_mode
    )
    assert len(modes(two)) == len(REQUIRED_FILES) + 2
    assert set(modes(two).values()) == {file_mode}
    # An empty folder that is given keeps its own mode.
    assert private.stat().st_mode & 0o777 == 0o700
    assert modes(private) == modes(out)


GIVEN_MODES = {"an empty folder": 0o700, "an empty folder that is not writable": 0o555}


@pytest.mark.parametrize("given", ["no folder", *GIVEN_MODES])
@pytest.mark.parametrize(
    ("step", "error"),
    [
        ("validate_checkpoint", ValueError),
        ("validate_checkpoint", KeyError),
        ("load_model", OSError),
        ("load_model", RuntimeError),
        ("load_model", KeyError),
    ],
)
def test_export_that_is_not_loaded_leaves_out_as_it_was(
    base, final, tmp_path, monkeypatch, capsys, request, given, step, error
):
    out = tmp_path / "export"
    if given in GIVEN_MODES:
        out.mkdir()
        out.chmod(GIVEN_MODES[given])
        request.addfinalizer(lambda: out.chmod(0o700))  # So that rm -r removes the folder.
    arguments = ["--checkpoint", str(final), "--base", str(base), "--out", str(out)]
    real = getattr(export_module, step)
    written = []

    def refuse(folder, **options):
        # The weights of the run load as they are: the step fails for the export.
        if Path(folder) == final:
            return real(folder, **options)
        written.append(stat.S_IMODE(Path(folder).stat().st_mode))
        raise error(f"Ambiguous checkpoint at {folder}\nmodel.safetensors must not be there")

    with monkeypatch.context() as patch:
        patch.setattr(export_module, step, refuse)
        assert main(arguments) == 1
    output = capsys.readouterr()
    # One sentence after the progress of the loading, with the first line of the reason.
    sentence = output.err.splitlines()[-1]
    assert not output.out and "Traceback" not in output.err
    assert sentence.startswith(f"{out} is not written: the released package does not load")
    quote = "'" if error is KeyError else ""  # A KeyError shows its text in quotes.
    assert sentence.endswith(")")
    assert f"({error.__name__}: {quote}Ambiguous checkpoint at " in sentence
    assert out.exists() == (given in GIVEN_MODES)
    if given in GIVEN_MODES:
        assert out.stat().st_mode & 0o777 == GIVEN_MODES[given] and not any(out.iterdir())
        # While it was written, the new folder had the bits of --out and its owner could write.
        assert written == [GIVEN_MODES[given] | 0o700]
    assert [path.name for path in tmp_path.iterdir()] == ["export"] * out.exists()

    # The same command writes the export once the released package loads it. A folder that
    # was given keeps its mode, also one that is not writable.
    assert main(arguments) == 0
    assert capsys.readouterr().out == f"{out}\n"
    assert resolve_checkpoint(out) == out.resolve()
    if given in GIVEN_MODES:
        assert out.stat().st_mode & 0o777 == GIVEN_MODES[given]
        assert set(modes(out)) >= set(REQUIRED_FILES)


@pytest.mark.parametrize("mode", [0o700, 0o750, 0o555, 0o2750], ids=oct)
def test_folder_beside_out_has_the_bits_of_out_and_its_owner_writes(
    base, final, tmp_path, monkeypatch, request, mode
):
    out = tmp_path / "export"
    out.mkdir()
    out.chmod(mode)
    request.addfinalizer(lambda: out.chmod(0o700))
    given = stat.S_IMODE(out.stat().st_mode)  # A file system may drop the set-group-ID bit.
    seen = []
    saved, checked = PreTrainedModel.save_pretrained, export_module.validate_checkpoint

    def save(model, folder, **options):
        seen.append(stat.S_IMODE(Path(folder).stat().st_mode))
        return saved(model, folder, **options)

    def check(folder):
        seen.append(stat.S_IMODE(Path(folder).stat().st_mode))
        return checked(folder)

    monkeypatch.setattr(PreTrainedModel, "save_pretrained", save)
    monkeypatch.setattr(export_module, "validate_checkpoint", check)
    export(final, base, out)
    # Before the weights are saved and when the export is checked; then the bits of --out.
    assert seen == [given | 0o700] * 2
    assert stat.S_IMODE(out.stat().st_mode) == given


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser lists every folder")
def test_out_that_cannot_be_listed_is_refused_with_a_sentence(base, final, tmp_path, capsys):
    out = tmp_path / "export"
    out.mkdir()
    out.chmod(0o300)
    try:
        status = main(["--checkpoint", str(final), "--base", str(base), "--out", str(out)])
        output = capsys.readouterr()
        assert status == 1 and not output.out and "Traceback" not in output.err
        assert output.err.splitlines()[-1].startswith(f"{out} cannot be listed")
        assert stat.S_IMODE(out.stat().st_mode) == 0o300
    finally:
        out.chmod(0o700)
    assert [path.name for path in tmp_path.iterdir()] == ["export"] and not any(out.iterdir())


@pytest.mark.parametrize("given", ["no folder", *GIVEN_MODES])
@pytest.mark.parametrize("step", ["save_pretrained", "copyfile", "rename"])
def test_export_that_fails_while_it_writes_leaves_out_as_it_was(
    base, final, tmp_path, monkeypatch, capsys, request, given, step
):
    out = tmp_path / "export"
    if given in GIVEN_MODES:
        out.mkdir()
        out.chmod(GIVEN_MODES[given])
        # So that rm -r removes what the test leaves, also a folder beside --out.
        request.addfinalizer(lambda: [path.chmod(0o700) for path in tmp_path.iterdir()])
    modules = {"save_pretrained": PreTrainedModel, "copyfile": export_module.shutil}
    module = modules.get(step, export_module.os)
    real = os.rename

    def no_space(source, target, **options):
        # Other files are renamed as they are: the step fails for the folder of the export.
        if step == "rename" and Path(target) != out.resolve():
            return real(source, target, **options)
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(module, step, no_space)
        status = main(["--checkpoint", str(final), "--base", str(base), "--out", str(out)])
    output = capsys.readouterr()
    assert status == 1 and not output.out and "Traceback" not in output.err
    assert output.err.splitlines()[-1] == "[Errno 28] No space left on device"
    # The new folder is removed, also when it has the bits of a folder that is not writable.
    assert [path.name for path in tmp_path.iterdir()] == ["export"] * (given in GIVEN_MODES)
    if given in GIVEN_MODES:
        assert out.stat().st_mode & 0o777 == GIVEN_MODES[given] and not any(out.iterdir())


def test_export_that_is_interrupted_as_its_folder_is_made_leaves_nothing(
    base, final, tmp_path, monkeypatch
):
    real = os.mkdir

    def interrupted(path, *arguments, **options):
        real(path, *arguments, **options)
        if ".export-" in Path(path).name:
            raise KeyboardInterrupt

    monkeypatch.setattr(export_module.os, "mkdir", interrupted)
    with pytest.raises(KeyboardInterrupt):
        export(final, base, tmp_path / "export")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("error", "raised"), [(OSError, RuntimeError), (KeyboardInterrupt, KeyboardInterrupt)]
)
def test_export_that_ends_without_a_message_leaves_nothing(
    base, final, tmp_path, monkeypatch, error, raised
):
    def end(folder):
        raise error

    monkeypatch.setattr(export_module, "validate_checkpoint", end)
    with pytest.raises(raised):
        export(final, base, tmp_path / "export")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("given", "taken"),
    [
        ("no folder", "a folder with a file"),
        ("an empty folder", "a folder with a file"),
        ("no folder", "a file"),
    ],
)
def test_out_that_is_taken_while_the_export_is_written_is_refused_and_kept(
    base, final, tmp_path, monkeypatch, given, taken
):
    out = tmp_path / "export"
    if given == "an empty folder":
        out.mkdir()
    checked = export_module.validate_checkpoint

    def take(folder):
        # What another process does after the export began: the rename finds --out taken.
        if taken == "a file":
            out.write_text("of another process\n", encoding="utf-8")
        else:
            out.mkdir(exist_ok=True)
            (out / "of-another-process.txt").write_text("kept\n", encoding="utf-8")
        return checked(folder)

    monkeypatch.setattr(export_module, "validate_checkpoint", take)
    with pytest.raises(FileExistsError) as raised:
        export(final, base, out)
    assert str(raised.value) == f"{out} exists and is not empty"
    assert [path.name for path in tmp_path.iterdir()] == ["export"]
    if taken == "a file":
        assert out.read_text(encoding="utf-8") == "of another process\n"
    else:
        assert [path.name for path in out.iterdir()] == ["of-another-process.txt"]


@pytest.mark.parametrize("number", [errno.EBUSY, errno.EXDEV])
def test_rename_that_a_mount_point_refuses_is_reported_with_a_sentence(
    base, final, tmp_path, monkeypatch, capsys, number
):
    out = tmp_path / "export"
    out.mkdir()
    real = os.rename

    def refuse(source, target, **options):
        # Other files are renamed as they are: the step fails for the folder of the export.
        if Path(target) != out.resolve():
            return real(source, target, **options)
        raise OSError(number, os.strerror(number))

    monkeypatch.setattr(export_module.os, "rename", refuse)
    with pytest.raises(ValueError, match="is a mount point or the working folder"):
        export(final, base, out)
    assert main(["--checkpoint", str(final), "--base", str(base), "--out", str(out)]) == 1
    sentence = capsys.readouterr().err.splitlines()[-1]
    assert sentence.startswith(f"{out} is a mount point or the working folder")
    assert [path.name for path in tmp_path.iterdir()] == ["export"] and not any(out.iterdir())


@pytest.mark.parametrize("loads", [True, False])
def test_folder_beside_out_whose_name_is_drawn_is_left_to_its_call(
    base, final, tmp_path, monkeypatch, loads
):
    out = tmp_path / "export"
    other = tmp_path / "export.export-0000000000000000"
    other.mkdir()
    (other / "weights").write_text("of another call\n", encoding="utf-8")
    names = iter(["0000000000000000", "0000000000000000", "1111111111111111"])
    monkeypatch.setattr(export_module.secrets, "token_hex", lambda size: next(names))
    if loads:
        assert export(final, base, out) == out
        assert resolve_checkpoint(out) == out.resolve()
    else:

        def refuse(folder):
            raise ValueError("Ambiguous checkpoint")

        monkeypatch.setattr(export_module, "validate_checkpoint", refuse)
        with pytest.raises(RuntimeError, match="is not written"):
            export(final, base, out)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["export"] * loads + [other.name]
    assert [path.name for path in other.iterdir()] == ["weights"]
    assert (other / "weights").read_text(encoding="utf-8") == "of another call\n"
