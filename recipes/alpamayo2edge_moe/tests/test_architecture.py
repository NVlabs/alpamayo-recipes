# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from alpamayo2edge_moe.architecture import (
    ActionMixture,
    ClipRouter,
    FactorizedLinear,
    describe_config,
    history_features,
    joint_factorize,
    module_inventory,
    normalized_selection,
    validate_domains,
)


def config():
    text = dict(
        model_type="cosmos3_edge_text",
        hidden_size=4,
        num_hidden_layers=1,
        num_key_value_heads=1,
        head_dim=2,
        hidden_act="relu2",
        rms_norm_eps=1e-5,
    )
    return dict(
        model_type="alpamayo2_edge",
        vlm_class="Cosmos3EdgeForConditionalGeneration",
        vlm_config=dict(
            model_type="cosmos3_edge",
            text_config=text,
            vision_config=dict(
                model_type="cosmos3_edge_vision", hidden_size=4, num_hidden_layers=1
            ),
        ),
        expert_config=dict(
            llm_config={**text, "hidden_size": 2},
            action_space_cfg=dict(
                n_waypoints=64,
                dt=0.1,
                _target_="alpamayo2_edge.action_space.UnicycleAccelCurvatureCourseActionSpace",
            ),
            expert_non_causal_attention=True,
        ),
        hist_traj_tokenizer_cfg=dict(pad_origin_at_beginning=False),
        future_traj_tokenizer_cfg={"vocab_size": 3000},
        traj_ids={"future_start": 100},
        tokens_per_history_traj=57,
        tokens_per_future_traj=128,
        history_num_steps=20,
    )


def layer(width):
    result = nn.Module()
    result.mlp = nn.Module()
    result.mlp.fc1 = nn.Linear(width, width + 1, bias=False)
    result.mlp.fc2 = nn.Linear(width + 1, width, bias=False)
    return result


class TinyEdge(nn.Module):
    """Real Cosmos3-Edge naming/linear boundaries with tiny CPU matrices; no model accuracy claim."""

    def __init__(self):
        super().__init__()
        self.config = config()
        self.vlm = nn.Module()
        self.vlm.model = nn.Module()
        self.vlm.model.visual = nn.Module()
        self.vlm.model.visual.embeddings = nn.Module()
        self.vlm.model.visual.embeddings.patch_embedding = nn.Linear(3, 4)
        self.vlm.model.visual.embeddings.position_embedding = nn.Embedding(2, 4)
        self.vlm.model.visual.encoder = nn.Module()
        self.vlm.model.visual.encoder.layers = nn.ModuleList([layer(4)])
        self.vlm.model.projector = nn.Module()
        self.vlm.model.projector.linear_fc1 = nn.Linear(4, 5)
        self.vlm.model.projector.linear_fc2 = nn.Linear(5, 4)
        self.vlm.model.language_model = nn.Module()
        self.vlm.model.language_model.layers = nn.ModuleList([layer(4)])
        self.vlm.model.language_model.norm = nn.LayerNorm(4)
        self.vlm.lm_head = nn.Linear(4, 6, bias=False)
        self.expert = nn.Module()
        self.expert.expert = nn.Module()
        self.expert.expert.layers = nn.ModuleList([layer(2)])
        self.expert.expert.norm = nn.LayerNorm(2)
        self.expert.action_in_proj = nn.Linear(2, 2)
        self.expert.action_out_proj = nn.Linear(2, 2)


class ArchitectureTests(unittest.TestCase):
    def test_legacy_targets_rejected_in_composition_and_checkpoint_config(self):
        from alpamayo2edge_moe.training import edge_backbone_config

        for prefix in ("alpamayo", "reasoning_vla"):
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory() as directory:
                legacy = config()
                legacy["enable_expert"] = True
                legacy["expert_config"]["action_space_cfg"]["_target_"] = (
                    f"{prefix}.action_space.UnicycleAccelCurvatureCourseActionSpace"
                )
                with self.assertRaisesRegex(ValueError, "Legacy model configuration target"):
                    describe_config(legacy, ["tartan"])
                Path(directory, "config.json").write_text(json.dumps(legacy))
                with self.assertRaisesRegex(ValueError, "Legacy model configuration target"):
                    edge_backbone_config(directory)

    def test_dynamic_domains_and_native_history(self):
        for count in (1, 2, 6):
            with self.subTest(count=count):
                domains = tuple(f"d{i}" for i in range(count))
                a = describe_config(config(), domains)
                self.assertEqual(a["base_slot"], count)
                self.assertEqual(a["slots"], [*domains, "base"])
                self.assertEqual(a["history_steps"], 20)
                self.assertEqual(a["history_tokens"], 57)
                self.assertEqual(a["kinematic_feature_dim"], 98)
        self.assertEqual(describe_config(config())["source_experts"], [])
        for invalid in ((), ("base",), ("x", "x"), "x", ("UPPER",), ([1],)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_domains(invalid)

    def test_reject_other_backbone_history_and_config_semantics(self):
        for mutate in (
            lambda a: a.update(vlm_class="Qwen3VLForConditionalGeneration"),
            lambda a: a.update(tokens_per_history_traj=45),
            lambda a: a["vlm_config"]["text_config"].update(hidden_act="silu"),
            lambda a: a["expert_config"]["llm_config"].update(head_dim=3),
        ):
            with self.subTest(mutate=mutate):
                a = config()
                mutate(a)
                with self.assertRaises(ValueError):
                    describe_config(a, ["x"])
        a = config()
        b = copy.deepcopy(a)
        b["model_type"] = "alpamayo2_edge"
        b["expert_config"]["model_type"] = "alpamayo2_edge_expert"
        b["expert_config"]["action_space_cfg"]["_target_"] = (
            "alpamayo2_edge.action_space.UnicycleAccelCurvatureCourseActionSpace"
        )
        self.assertEqual(describe_config(a, ["x"]), describe_config(b, ["x"]))
        b["vlm_config"]["text_config"]["rms_norm_eps"] = 1e-3
        self.assertNotEqual(describe_config(a, ["x"]), describe_config(b, ["x"]))

    def test_history_features_are_native20_and_observed_only(self):
        x = torch.arange(60).reshape(1, 20, 3).float()
        f = history_features(x)
        self.assertEqual(tuple(f.shape), (1, 98))
        self.assertTrue(torch.equal(f, history_features(x[:, None])))
        self.assertTrue(torch.equal(f[:, :57], (x[:, 1:] - x[:, :-1]).flatten(1)))
        for bad in (
            torch.zeros(1, 16, 3),
            torch.zeros(2, 20, 3),
            torch.full((1, 20, 3), float("nan")),
        ):
            with self.assertRaises(ValueError):
                history_features(bad)

    def test_full_rank_factorization_arbitrary_source_count(self):
        torch.manual_seed(9)
        for n in (1, 2, 6):
            with self.subTest(count=n):
                ds = [torch.randn(3, 5) for _ in range(n)]
                left, right, cores, coverage = joint_factorize(ds, 99)
                self.assertEqual(cores.shape, (n, 3, 5))
                for d, core in zip(ds, cores):
                    torch.testing.assert_close(left @ core @ right.T, d, atol=2e-6, rtol=2e-6)

    def test_zero_deltas_skip_svd_and_preserve_rng(self):
        from unittest.mock import patch

        before = torch.get_rng_state().clone()
        with patch("torch.svd_lowrank", side_effect=AssertionError("zero deltas must not run SVD")):
            left, right, cores, coverage = joint_factorize([torch.zeros(4, 6)] * 6, 2)
        self.assertEqual(cores.shape, (6, 2, 2))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(coverage, [1.0] * 6)

    def test_edge_inventory_includes_projector_patch_and_two_projection_mlps(self):
        m = TinyEdge()
        r = module_inventory(m)
        self.assertEqual(r["vlm.model.visual.embeddings.patch_embedding"], "stage1")
        self.assertIn("vlm.model.projector.linear_fc2", r)
        self.assertEqual(r["expert.expert.layers.0.mlp.fc1"], "stage2")
        self.assertNotIn("vlm.lm_head", r)
        del m.vlm.model.projector.linear_fc1
        with self.assertRaises(ValueError):
            module_inventory(m)

    def test_dynamic_router_and_route_validation(self):
        for n in (1, 2, 6):
            r = ClipRouter(102, n + 1, hidden_dim=8)
            self.assertEqual(r(torch.zeros(1, 102)).shape, (1, n + 1))
            ids, w = r.select(torch.zeros(1, 102), 2)
            torch.testing.assert_close(w.detach().sum(), w.new_tensor(1.0), rtol=1e-6, atol=1e-7)
            self.assertTrue(all(0 <= i <= n for i in ids))
            with self.assertRaises(ValueError):
                normalized_selection([n + 1], [1.0], n + 1)
            with self.assertRaises(ValueError):
                normalized_selection([0, 0], [0.5, 0.5], n + 1)

    def test_dynamic_factorized_and_action_mixtures(self):
        routes = {
            "stage1": normalized_selection([2], [1.0], 3),
            "stage2": normalized_selection([2], [1.0], 3),
        }
        base = nn.Linear(2, 3)
        left = torch.eye(3)[:, :2]
        right = torch.eye(2)
        cores = torch.ones(2, 2, 2)
        wrapped = FactorizedLinear(base, left, right, cores, routes, "stage1", num_experts=2)
        x = torch.randn(2, 2)
        torch.testing.assert_close(wrapped(x), base(x))
        routes["stage1"] = normalized_selection([0, 1], [0.2, 0.8], 3)
        torch.testing.assert_close(wrapped(x), base(x) + (x @ right @ cores[0].T @ left.T))
        modules = [nn.Linear(2, 2) for _ in range(3)]
        mix = ActionMixture(modules, routes)
        torch.testing.assert_close(mix(x), modules[2](x))
        with self.assertRaises(ValueError):
            FactorizedLinear(base, left, right, cores, routes, "stage1", num_experts=6)
