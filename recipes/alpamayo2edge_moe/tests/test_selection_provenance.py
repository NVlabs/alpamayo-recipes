# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

from alpamayo2edge_moe.selection_provenance import validate_selection


def fixture():
    config = dict(
        model=dict(
            _target_="alpamayo2edge_sft.models.trainable_alpamayo2_edge.TrainableAlpamayo2Edge.from_pretrained",
            training_stage="joint",
            require_complete_weights=True,
            qk_gradient_layout=False,
        ),
        edge_provenance=dict(
            domain="tartan",
            diagnostic_only=False,
            base_identity_sha256="base",
            parent_identity_sha256="base",
            input_bindings=[dict(path="/data/val.jsonl", sha256="validation")],
        ),
        data=dict(val_dataset=dict(manifest="/data/val.jsonl")),
    )
    values = [1.0, 0.9, 0.8, 0.7, 0.65, 0.6, 0.56, 0.5, 0.51, 0.52, 0.53, 0.54, 0.55]
    history = [
        dict(
            step=104 * (i + 1),
            epoch=float(i + 1),
            minade_m=v,
            complete=True,
            failures=[],
            count=698,
            val_sha256="validation",
        )
        for i, v in enumerate(values)
    ]
    selected = dict(global_step=832, max_steps=2080, epoch=8.0)
    final = dict(global_step=1352, max_steps=2080, epoch=13.0)
    metrics = dict(train_loss=1.5, train_runtime=5200.0)
    selection = dict(
        training_status="finished",
        convergence_established=True,
        reason="validation_plateau",
        history=history,
        best=history[7],
        absolute_tolerance_m=0.005,
        relative_tolerance=0.005,
        patience=4,
        min_epochs=5,
    )
    stop = dict(reason="validation_plateau")
    done = dict(step=1352, epoch=13.0, stopped_by_validation=True)
    ready = dict(
        step=832, epoch=8.0, weights=[dict(path="/fit/model.safetensors", sha256="weights")]
    )
    identity = dict(files_sha256={"model.safetensors": "weights"})
    base = dict(identity_sha256="base")
    return [
        config,
        final,
        metrics,
        selected,
        selection,
        stop,
        done,
        ready,
        identity,
        base,
        "tartan",
    ]


class SelectionTests(unittest.TestCase):
    def test_selected_checkpoint_can_precede_finished_early_stopped_fit(self):
        result = validate_selection(*fixture())
        self.assertEqual(result["selected_step"], 832)
        self.assertEqual(result["training_final_step"], 1352)
        self.assertEqual(result["planned_max_steps"], 2080)

    def test_rejects_worse_checkpoint_and_modified_weights(self):
        for index, key, value in [
            (3, "global_step", 936),
            (7, "weights", [dict(path="model.safetensors", sha256="changed")]),
        ]:
            args = fixture()
            args[index][key] = value
            with self.assertRaises(ValueError):
                validate_selection(*args)

    def test_rejects_partial_validation_and_unmeasured_final_state(self):
        for mutate in [
            lambda a: a[4]["history"][-1].update(complete=False),
            lambda a: a[4]["history"].pop(),
            lambda a: a[4]["history"][0].update(val_sha256="another-cohort"),
        ]:
            args = fixture()
            mutate(args)
            with self.assertRaises(ValueError):
                validate_selection(*args)

    def test_rejects_budget_exhaustion_or_missing_actual_stop(self):
        args = fixture()
        args[4]["reason"] = "maximum_budget"
        with self.assertRaises(ValueError):
            validate_selection(*args)
        args = fixture()
        args[6]["stopped_by_validation"] = False
        with self.assertRaises(ValueError):
            validate_selection(*args)

    def test_rejects_false_plateau_claim(self):
        args = fixture()
        for i, row in enumerate(args[4]["history"]):
            row["minade_m"] = 1.0 - i * 0.03
        args[4]["best"] = args[4]["history"][-1]
        args[3]["global_step"] = 1352
        args[3]["epoch"] = 13.0
        args[7]["step"] = 1352
        args[7]["epoch"] = 13.0
        with self.assertRaises(ValueError):
            validate_selection(*args)


if __name__ == "__main__":
    unittest.main()
