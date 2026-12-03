# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the scientific stopping rule and distributed stop handoff."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def load_control():
    spec = importlib.util.spec_from_file_location(
        "tested_control", Path(__file__).resolve().parents[1] / "training_control.py"
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, transformers=SimpleNamespace(TrainerCallback=object)):
        spec.loader.exec_module(module)
    return module


CONTROL = load_control()


def history(values):
    return [dict(epoch=i + 1, minade_m=value, complete=True) for i, value in enumerate(values)]


class StoppingTests(unittest.TestCase):
    def test_improvement_requires_more_training(self):
        self.assertFalse(CONTROL.decision(history([1, 0.9, 0.8, 0.7, 0.6]))["stop"])

    def test_plateau_requires_four_misses(self):
        self.assertFalse(CONTROL.decision(history([1, 0.9, 0.9, 0.9, 0.9]))["stop"])
        self.assertTrue(CONTROL.decision(history([1, 0.9, 0.9, 0.9, 0.9, 0.9]))["converged"])

    def test_minimum_epoch_budget(self):
        self.assertFalse(CONTROL.decision(history([1, 1, 1, 1]))["stop"])

    def test_incomplete_validation_is_not_convergence(self):
        result = CONTROL.decision([dict(epoch=1, minade_m=None, complete=False)])
        self.assertTrue(result["stop"])
        self.assertFalse(result["converged"])

    def test_selects_actual_minimum_inside_tolerance(self):
        self.assertEqual(
            CONTROL.decision(history([1, 0.999, 0.998, 0.997, 0.996]))["best"]["minade_m"], 0.996
        )

    def test_concurrent_file_change_cannot_split_ranks(self):
        class Tensor:
            def __init__(self, value):
                self.value = value

            def item(self):
                return self.value

        flag = []

        def broadcast(tensor, src):
            self.assertEqual(src, 0)
            if not flag:
                flag.append(tensor.value)
            else:
                tensor.value = flag[0]

        torch = SimpleNamespace(
            tensor=lambda value, **kwargs: Tensor(value),
            int32=object(),
            distributed=SimpleNamespace(is_initialized=lambda: True, broadcast=broadcast),
        )
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, torch=torch):
            stop = Path(directory) / "STOP.json"
            stop.write_text("{}")
            callback = CONTROL.CheckpointHandoff(directory)
            root = callback.on_epoch_end(
                SimpleNamespace(device="fake"),
                SimpleNamespace(is_world_process_zero=True),
                SimpleNamespace(should_training_stop=False),
            )
            stop.unlink()
            peer = callback.on_epoch_end(
                SimpleNamespace(device="fake"),
                SimpleNamespace(is_world_process_zero=False),
                SimpleNamespace(should_training_stop=False),
            )
            self.assertTrue(root.should_training_stop)
            self.assertTrue(peer.should_training_stop)


if __name__ == "__main__":
    unittest.main()
