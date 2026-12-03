# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import io
import unittest
from collections import Counter

import torch
from torch.nn import functional as F

from alpamayo2edge_moe.architecture import digest
from alpamayo2edge_moe.composition import (
    build_banks,
    calibrate_cores,
    calibration_schedule,
    fit_router,
    install_banks,
)

from .test_architecture import TinyEdge


class Reader:
    def __init__(self, model, delta=0.0):
        self.config = copy.deepcopy(model.config)
        self.tensors = {k: v.clone() + delta for k, v in model.state_dict().items()}
        self.mapping = {k: "fixture.safetensors" for k in self.tensors}
        self.identity = {"config_digest": digest(self.config), "fixture_delta": delta}
        self.verified = False

    def get(self, key):
        return self.tensors[key].clone()

    def verify(self):
        self.verified = True


def fixture(n=2):
    torch.manual_seed(4)
    model = TinyEdge()
    base = Reader(model)
    readers = {f"d{i}": Reader(model, 0.03 * (i + 1)) for i in range(n)}
    bank = build_banks(
        model, base, readers, rank=99, provenance={"freeze_fingerprint": "fixture-v1"}
    )
    return model, base, readers, bank


class CompositionTests(unittest.TestCase):
    def test_all_sources_full_rank_reconstruction_and_base_policy(self):
        for n in (1, 2, 6):
            with self.subTest(count=n):
                model, base, readers, bank = fixture(n)
                controller = install_banks(model, bank)
                self.assertEqual(controller.domains, tuple(readers))
                self.assertEqual(controller.base_slot, n)
                self.assertEqual(controller.feature_dim, 102)
                self.assertEqual(controller.stage1_router.network[-1].out_features, n + 1)
                self.assertFalse(bank["policy"]["base_slot_is_untouched_native_base"])
                self.assertTrue(base.verified and all(r.verified for r in readers.values()))
                for index, reader in enumerate(readers.values()):
                    for tier in ("stage1", "stage2"):
                        controller.select(tier, [index], [1.0])
                    for name, module in controller.factors.items():
                        x = torch.randn(2, module.base.in_features)
                        bias = bank["shared"].get(name + ".bias")
                        expected = F.linear(x, reader.tensors[name + ".weight"], bias)
                        torch.testing.assert_close(module(x), expected, atol=3e-6, rtol=3e-6)
                    x = torch.randn(2, 2)
                    for name, module in controller.actions.items():
                        torch.testing.assert_close(
                            module(x),
                            F.linear(
                                x, reader.tensors[name + ".weight"], reader.tensors[name + ".bias"]
                            ),
                        )
                # The zero-delta route keeps base routed weights but source-mean shared tensors.
                controller.select("stage1", [n], [1.0])
                name = "vlm.model.visual.embeddings.patch_embedding"
                x = torch.randn(2, 3)
                torch.testing.assert_close(
                    model.get_submodule(name)(x),
                    F.linear(x, base.tensors[name + ".weight"], bank["shared"][name + ".bias"]),
                )
                self.assertFalse(
                    torch.equal(model.vlm.lm_head.weight, base.tensors["vlm.lm_head.weight"])
                )

    def test_identical_experts_zero_delta_reconstruct_base(self):
        model = TinyEdge()
        before = copy.deepcopy(model)
        base = Reader(model)
        bank = build_banks(
            model,
            base,
            {"same": Reader(model)},
            rank=99,
            provenance={"freeze_fingerprint": "identical"},
        )
        ctl = install_banks(model, bank)
        ctl.select("stage1", [ctl.base_slot], [1.0])
        ctl.select("stage2", [ctl.base_slot], [1.0])
        for name, module in ctl.factors.items():
            x = torch.randn(3, module.base.in_features)
            torch.testing.assert_close(module(x), before.get_submodule(name)(x), rtol=0, atol=0)

    def test_reader_coverage_config_shape_and_base_identity_rejections(self):
        for problem in ("missing", "shape", "config", "model_is_not_base", "nonfinite"):
            with self.subTest(problem=problem):
                model = TinyEdge()
                base = Reader(model)
                expert = Reader(model, 0.1)
                k = "vlm.model.projector.linear_fc1.weight"
                if problem == "missing":
                    expert.mapping.pop(k)
                if problem == "shape":
                    expert.tensors[k] = torch.ones(2, 2)
                if problem == "config":
                    expert.config["vlm_config"]["text_config"]["rms_norm_eps"] = 1e-3
                if problem == "model_is_not_base":
                    base.tensors[k] = base.tensors[k] + 0.5
                if problem == "nonfinite":
                    expert.tensors[k].fill_(float("nan"))
                with self.assertRaises(ValueError):
                    build_banks(
                        model,
                        base,
                        {"new": expert},
                        rank=99,
                        provenance={"freeze_fingerprint": "x"},
                    )

    def test_install_rejects_incomplete_tampered_or_other_base_before_mutation(self):
        for problem in (
            "factor",
            "action",
            "source",
            "basehash",
            "source_hash",
            "policy",
            "config",
            "other_base",
        ):
            with self.subTest(problem=problem):
                model, base, readers, bank = fixture()
                before = {k: v.clone() for k, v in model.state_dict().items()}
                if problem == "factor":
                    bank["factors"].pop(next(iter(bank["factors"])))
                if problem == "action":
                    bank["actions"][next(iter(bank["actions"]))] = torch.zeros(1)
                if problem == "source":
                    bank["source_config_sha256"].pop("d0")
                if problem == "basehash":
                    bank["base_tensor_sha256"].pop(next(iter(bank["base_tensor_sha256"])))
                if problem == "source_hash":
                    bank["source_config_sha256"]["d0"] = "0" * 64
                if problem == "policy":
                    bank["policy"]["base_slot_is_untouched_native_base"] = True
                if problem == "config":
                    bank["architecture"]["text_width"] = 999
                if problem == "other_base":
                    with torch.no_grad():
                        model.vlm.lm_head.weight.add_(1)
                    before = {k: v.clone() for k, v in model.state_dict().items()}
                with self.assertRaises(ValueError):
                    install_banks(model, bank)
                self.assertEqual(set(before), set(model.state_dict()))
                for k, v in model.state_dict().items():
                    torch.testing.assert_close(v, before[k], rtol=0, atol=0)

    def test_bank_and_calibration_roundtrip(self):
        model, base, readers, bank = fixture(6)
        fresh = copy.deepcopy(model)
        stream = io.BytesIO()
        torch.save(bank, stream)
        stream.seek(0)
        restored = torch.load(stream, weights_only=False)
        a = install_banks(model, bank)
        b = install_banks(fresh, restored)
        with torch.no_grad():
            next(iter(a.factors.values())).cores.add_(0.2)
            a.stage1_router.network[-1].bias.add_(0.4)
        a.routers_fitted = {"stage1": True, "stage2": True}
        state = a.calibration_state()
        b.restore_calibration(state)
        self.assertEqual(b.routers_fitted, a.routers_fitted)
        for tier in ("stage1", "stage2"):
            a.select(tier, [0, 5], [0.3, 0.7])
            b.select(tier, [0, 5], [0.3, 0.7])
        for name, module in a.factors.items():
            x = torch.randn(2, module.base.in_features)
            torch.testing.assert_close(module(x), b.factors[name](x), rtol=0, atol=0)
        bad = copy.deepcopy(state)
        bad["metadata"]["provenance"]["freeze_fingerprint"] = "different"
        with self.assertRaises(ValueError):
            b.restore_calibration(bad)

    def test_router_fitting_uses_fit_only_normalization_and_dynamic_targets(self):
        for n in (1, 2, 6):
            with self.subTest(count=n):
                model, _, _, bank = fixture(n)
                ctl = install_banks(model, bank)
                features = torch.randn(8, ctl.feature_dim)
                features[4:] += 100
                losses = torch.rand(8, n + 1)
                fit_router(
                    ctl,
                    "stage1",
                    features,
                    losses,
                    range(4),
                    range(4, 8),
                    [f"g{i}" for i in range(8)],
                    steps=2,
                )
                torch.testing.assert_close(ctl.stage1_router.mean, features[:4].mean(0))
                self.assertTrue(ctl.routers_fitted["stage1"])
                ids, w = ctl.route("stage1", features[:1], 2)
                self.assertLess(max(ids), n + 1)
                with self.assertRaises(ValueError):
                    fit_router(
                        ctl,
                        "stage2",
                        features,
                        losses,
                        range(4),
                        range(4, 8),
                        ["same"] * 8,
                        steps=2,
                    )

    def test_dynamic_calibration_balances_and_rejects_leakage(self):
        model, _, readers, bank = fixture(2)
        ctl = install_banks(model, bank)

        def rows(role):
            return [
                dict(dom=d, split="train", group_id=f"{role}_{d}", frozen_sample_id=f"{role}_{d}")
                for d in readers
            ]

        fit, val = rows("fit"), rows("val")
        schedule = calibration_schedule(fit, steps=6, seed=3, domains=ctl.domains)
        self.assertEqual(Counter(x["dom"] for x in schedule), {"d0": 3, "d1": 3})
        self.assertEqual(
            schedule,
            calibration_schedule(list(reversed(fit)), steps=6, seed=3, domains=ctl.domains),
        )

        def loss(c, row):
            return sum(m.cores.square().mean() for m in c.factors.values())

        result = calibrate_cores(ctl, fit, val, loss, steps=4, include_actions=False)
        self.assertEqual(result["domain_update_counts"], {"d0": 2, "d1": 2})
        self.assertEqual(result["selected_step"] % 2, 0)
        self.assertTrue(all(not m.cores.requires_grad for m in ctl.factors.values()))
        val[0]["group_id"] = fit[0]["group_id"]
        with self.assertRaises(ValueError):
            calibrate_cores(ctl, fit, val, loss, steps=2)
