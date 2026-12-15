# SPDX-License-Identifier: Apache-2.0
"""Optional H20 configuration, real-loader benchmark controls, and vision numerics."""

import json
from pathlib import Path

import pytest
import torch
from alpamayo2edge_sft.benchmark import analyze_nsys, run_benchmarks, summarize, verify_gradients
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def config(name, overrides=()):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIGS)):
        return compose(config_name=name, overrides=list(overrides))


def test_h20_is_opt_in_and_keeps_training_schedule():
    default = config("sft_joint")
    fast = config("sft_joint_h20")
    assert "joint_preprocessing" not in default
    assert "cross_epoch_prefetch_batches" not in default.trainer
    assert default.trainer.deepspeed == run_benchmarks.Z3
    assert default.trainer.per_device_train_batch_size == 1
    assert default.trainer.gradient_accumulation_steps == 8
    assert default.trainer.dataloader_num_workers == 4
    assert fast.trainer.async_epoch_handoff and fast.trainer.cross_epoch_prefetch_batches == 9
    assert (
        fast.trainer.dataloader_num_workers == 8 and not fast.trainer.dataloader_persistent_workers
    )
    assert all(fast.joint_preprocessing.values())
    assert fast.trainer.deepspeed == run_benchmarks.Z2
    for key in (
        "seed",
        "data_seed",
        "num_train_epochs",
        "learning_rate",
        "eval_strategy",
        "eval_on_start",
        "save_strategy",
        "warmup_steps",
        "lr_scheduler_type",
    ):
        assert fast.trainer[key] == default.trainer[key]
    assert OmegaConf.to_container(fast.data) == OmegaConf.to_container(default.data)


@pytest.mark.parametrize("case", run_benchmarks.CASES)
def test_ablation_composes_and_keeps_global_batch(case):
    cfg = config("sft_joint_h20", run_benchmarks.overrides(case))
    t = cfg.trainer
    assert 8 * t.per_device_train_batch_size * t.gradient_accumulation_steps == 64
    assert not (t.dataloader_persistent_workers and t.cross_epoch_prefetch_batches)
    assert not t.async_epoch_handoff or t.cross_epoch_prefetch_batches > 0
    ds = json.loads((CONFIGS.parent / t.deepspeed).read_text())
    assert ds["zero_optimization"]["stage"] == (2 if t.deepspeed == run_benchmarks.Z2 else 3)
    if case == "async":
        assert cfg == config("sft_joint_h20")


def test_expert_leaf_is_the_only_deepspeed_delta():
    def load(path):
        return json.loads((CONFIGS.parent / path).read_text())

    leaf = load(run_benchmarks.LEAF)
    assert leaf["zero_optimization"].pop("leaf_module") == {
        "names": [f"expert.expert.layers.{i}" for i in range(28)]
    }
    assert leaf == load(run_benchmarks.PERSIST)


def test_cumulative_path_and_separate_worker_control():
    from dataclasses import asdict

    profiles = list(run_benchmarks.cumulative_profiles().values())
    assert profiles[0] == run_benchmarks.CASES["baseline"]
    assert profiles[-1] == run_benchmarks.CASES["async"]
    changes = [
        "workers",
        "workers",
        "persistent",
        "tail",
        "handoff",
        "ds",
        "vision",
        "mb",
        "ds",
        "mb",
        "ds",
        "rope",
        "trajectory",
    ]
    assert len(profiles) == len(changes) + 1
    for index, expected in enumerate(changes, start=1):
        parent = profiles[2 if index == 4 else index - 1]
        delta = asdict(profiles[index]).items() - asdict(parent).items()
        assert {field for field, _ in delta} == {expected}


def test_model_export_is_opt_in_and_reports_failures(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from alpamayo2edge_sft.benchmark import capture

    monkeypatch.setenv("EDGE_BENCH_DIR", str(tmp_path))
    monkeypatch.delenv("EDGE_EXPORT_FINAL", raising=False)
    trainer = SimpleNamespace(
        save_model=Mock(), train_dataset=[], accelerator=SimpleNamespace(device="cpu")
    )
    recorder = capture._Recorder(trainer)
    recorder.rank = 0
    args = SimpleNamespace(world_size=8, output_dir=tmp_path)
    state = SimpleNamespace(global_step=69)
    monkeypatch.setattr(capture.dist, "all_reduce", lambda status: None)
    recorder.on_train_end(args, state, None)
    trainer.save_model.assert_not_called()
    monkeypatch.setenv("EDGE_EXPORT_FINAL", "1")
    recorder.on_train_end(args, state, None)
    trainer.save_model.assert_called_once_with(str(tmp_path / "checkpoint-69"), _internal_call=True)
    trainer.save_model.side_effect = OSError("write failed")
    with pytest.raises(RuntimeError, match="Failed to export"):
        recorder.on_train_end(args, state, None)


def encoder():
    from transformers.models.cosmos3_edge.configuration_cosmos3_edge import Cosmos3EdgeVisionConfig
    from transformers.models.cosmos3_edge.modeling_cosmos3_edge import Cosmos3EdgeEncoder

    cfg = Cosmos3EdgeVisionConfig(
        hidden_size=24,
        num_attention_heads=3,
        intermediate_size=48,
        num_hidden_layers=2,
        attention_dropout=0.0,
    )
    cfg._attn_implementation = "sdpa"
    return Cosmos3EdgeEncoder(cfg).train()


@pytest.mark.parametrize("lengths", [(4, 4, 4), (3, 5, 3, 5), (2, 3, 5)])
def test_grouped_attention_preserves_frames_and_gradients(lengths, monkeypatch):
    from alpamayo2edge_sft.models import vision_grouped_sdpa as vision

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = encoder()
        attn = model.layers[0].self_attn
        state = list(model.state_dict())
        x = torch.randn(sum(lengths), 24, requires_grad=True)
        upstream = torch.randn_like(x)
        offsets = torch.tensor([0, *lengths]).cumsum(0)

        def run():
            y = attn(x, offsets)
            return (y, *torch.autograd.grad(y, (x, *attn.parameters()), upstream))

        expected = run()
        assert vision.enable_grouped_sdpa(model)
        assert vision.enable_grouped_sdpa(model)
        assert list(model.state_dict()) == state
        assert "forward" not in vars(encoder().layers[0].self_attn)
        calls = []

        # Observe grouped calls without changing the active Transformers backend.
        grouped = vision._grouped_sdpa

        def observe(layer, hidden, plan, **kwargs):
            calls.extend(bucket[2] for bucket in plan.buckets)
            return grouped(layer, hidden, plan, **kwargs)

        monkeypatch.setattr(vision, "_grouped_sdpa", observe)
        actual = run()
        for a, b in zip(expected, actual, strict=True):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
        assert calls == ([3] if lengths[0] == 4 else [2, 2] if lengths[0] == 3 else [])
        calls.clear()
        model.eval()
        run()
        assert not calls


def test_vision_plan_scoped_to_one_encoder_forward(monkeypatch):
    from alpamayo2edge_sft.models import vision_grouped_sdpa as vision

    model = encoder()
    assert vision.enable_grouped_sdpa(model)
    calls = []
    plan = vision._make_plan

    def count(*args):
        calls.append(1)
        return plan(*args)

    monkeypatch.setattr(vision, "_make_plan", count)
    for _ in range(2):
        model(torch.randn(8, 24), torch.tensor([[1, 2, 2], [1, 2, 2]]))
    assert len(calls) == 2
    assert vision._ENCODER_CALL.get() is None
    assert not vision.enable_grouped_sdpa(torch.nn.Identity())


def test_frame_audit_detects_per_rank_order_and_missing_evidence():
    rows = [[{"step": 1, "examples": 2, "fingerprints": ["a", "b"]}]]
    assert summarize.compare_frames(rows, rows) == 2
    for values in ([], ["b", "a"]):
        with pytest.raises(ValueError):
            summarize.compare_frames([[{"step": 1, "examples": 2, "fingerprints": values}]], rows)


@pytest.mark.parametrize("size", [1, 2, 4])
def test_effective_frame_audit_checks_padding_and_order(size):
    steps = [[] for _ in range(8)]
    for step in range(1, 70):
        start = ((step - 1) % 23) * 64
        count = 8 // size if step % 23 else (35 + 8 * size - 1) // (8 * size)
        for rank, rows in enumerate(steps):
            ids = [
                (start + size * (8 * micro + rank) + offset) % 1443
                for micro in range(count)
                for offset in range(size)
            ]
            rows.append(
                {"step": step, "examples": len(ids), "microbatches": count, "fingerprints": ids}
            )
    assert summarize.effective_frames(steps) == list(range(1443)) * 3
    steps[-1][-1]["fingerprints"][-1] = -1
    with pytest.raises(ValueError, match="padding"):
        summarize.effective_frames(steps)


def test_idle_is_the_intersection_of_device_gaps():
    def op(start, end, device):
        return analyze_nsys.Operation(start, end, device, 0, 1, "compute", "")

    result = analyze_nsys.all_gpu_idle({0: [op(10, 40, 0)], 1: [op(30, 70, 1)]}, 0, 100)
    assert result["idle_ns"] == 40
    assert result["longest_idle_ns"] == 30
    with pytest.raises(ValueError, match="consecutive"):
        analyze_nsys.validate_steps([], 8, 3)


def test_gradient_check_requires_same_noise_and_complete_coverage(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    sample = {
        "gradients": [torch.tensor([1.0, 2.0])],
        "rank": 0,
        "world_size": 1,
        "initial_weights": "w",
        "layout": "x",
        "parameters": 1,
        "elements": 2,
        "inputs": ["i"],
        "noise": ["n"],
        "losses": [1.5],
    }
    torch.save(sample, a / "grad-0.pt")
    torch.save(sample, b / "grad-0.pt")
    assert verify_gradients.compare(a, b, 1)["cosine"] == pytest.approx(1)
    torch.save(dict(sample, noise=["different"]), b / "grad-0.pt")
    with pytest.raises(ValueError, match="noise"):
        verify_gradients.compare(a, b, 1)


@pytest.mark.parametrize(("mb", "tail", "processed"), [(1, 5, 4344), (2, 6, 4368), (4, 8, 4416)])
def test_full_run_uses_effective_examples_and_slowest_rank_wait(tmp_path, mb, tail, processed):
    (tmp_path / "case.json").write_text(json.dumps({"case": "async", "mode": "full"}))
    (tmp_path / "complete").touch()
    (tmp_path / "training").mkdir()
    (tmp_path / "training/train_results.json").write_text(
        json.dumps({"train_runtime": 400, "train_loss": 2.1})
    )
    for rank in range(8):
        window = {
            "rank": rank,
            "world_size": 8,
            "first_step": 1,
            "last_step": 69,
            "dataset_size": 1443,
            "examples": 3 * (22 * 8 + tail),
            "start_unix_ns": 100,
            "end_unix_ns": 400000000100,
            "cuda_peak": {"allocated_bytes": 88 * 2**30},
        }
        (tmp_path / f"rank-{rank}.window.json").write_text(json.dumps(window))
        rows = [
            {
                "rank": rank,
                "measured": True,
                "step": step,
                "examples": tail if step % 23 == 0 else 8,
                "microbatches": (tail if step % 23 == 0 else 8) // mb,
                "dataloader_wait_ms": rank + step,
            }
            for step in range(1, 70)
        ]
        (tmp_path / f"rank-{rank}.steps.jsonl").write_text("\n".join(map(json.dumps, rows)))
    gpu = [[rank, 90, 96 * 1024] for rank in range(8)]
    telemetry = [
        {"ns": 100, "gpu": gpu, "cpu": [100, 10]},
        {"ns": 400000000000, "gpu": gpu, "cpu": [200, 80]},
    ]
    (tmp_path / "hardware.jsonl").write_text("\n".join(map(json.dumps, telemetry)))
    result = summarize.summarize(tmp_path)
    assert result["effective_samples_s"] == 4329 / 400
    assert result["processed_samples_s"] == processed / 400
    assert result["transition_wait_ms"] == (24 + 7) + (47 + 7)
    assert result["host_cpu_pct"] == pytest.approx(30)
    assert result["gpu_pct"] == 90
    assert result["allocated_peak_gib"] == 88
    assert result["nvml_peak_gib"] == 96

    rows[21]["examples"] -= mb
    rows[22]["examples"] += mb
    (tmp_path / "rank-7.steps.jsonl").write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="sample count"):
        summarize.read_run(tmp_path)


def test_published_results_have_consistent_denominators():
    import csv

    directory = CONFIGS.parent / "benchmark/results/20261215"

    def rows(filename):
        with (directory / filename).open() as source:
            return list(csv.DictReader(source))

    epochs = rows("epochs.csv")
    assert len(epochs) == 6
    for row in epochs:
        assert row["case"] in run_benchmarks.CASES
        assert int(row["mismatched_slots_in_pair"]) == 0
        assert float(row["effective_samples_per_s"]) * float(
            row["train_runtime_s"]
        ) == pytest.approx(4329)
    for row in rows("steady.csv"):
        assert float(row["step_s"]) * float(row["samples_per_s"]) == pytest.approx(64)
    initial, *cumulative = rows("cumulative.csv")
    assert initial["case"] == "initial" and initial["checkpoint"] == "0"
    assert [r["case"] for r in cumulative] == list(run_benchmarks.cumulative_profiles())
    rates = {r["case"]: float(r["effective_sps"]) for r in cumulative}
    for row in cumulative:
        rate = rates[row["case"]]
        assert rate * float(row["train_s"]) == pytest.approx(4329)
        assert rate / rates["00_stock"] == pytest.approx(float(row["speedup"]))
        if row["parent"]:
            delta = 100 * (rate / rates[row["parent"]] - 1)
            assert delta == pytest.approx(float(row["increment_pct"]), abs=1e-7)
        assert int(row["slots"]) - int(row["padding_slots"]) == 4329
        assert int(row["changed_order_or_frame_slots"]) == 0
    for row in [initial, *cumulative]:
        assert int(row["paired_clips"]) == 1055
        for prefix, key in (("loss", "mean_val_loss"), ("minade_m", "minade_at_6_m")):
            average = (float(row[f"{prefix}_seed42"]) + float(row[f"{prefix}_seed43"])) / 2
            assert average == pytest.approx(float(row[key]))
        successes = int(row["successes_seed42"]) + int(row["successes_seed43"])
        assert float(row["coverage_pct"]) == pytest.approx(100 * successes / 2110)
    traces = rows("timeline.csv")
    assert len(traces) == 15
    for row in traces:
        assert 0 <= int(row["step"]) - int(row["capture_first_step"]) <= 2
        assert (
            0
            <= float(row["longest_all_gpu_idle_ms"])
            <= float(row["all_gpu_idle_ms"])
            <= float(row["window_ms"])
        )
