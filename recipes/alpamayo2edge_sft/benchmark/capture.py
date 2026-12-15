# SPDX-License-Identifier: Apache-2.0
"""Instrument the Edge SFT benchmark without editing the recipe or training loop."""

import json
import os
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import timedelta
from functools import wraps
from pathlib import Path
from time import perf_counter_ns, sleep, time_ns

import torch
import torch.distributed as dist
from accelerate import data_loader as accelerate_data_loader
from torch.cuda import profiler as cuda_profiler
from torch.utils.data.dataloader import _BaseDataLoaderIter
from transformers import TrainerCallback

_LOADER_STEP = ContextVar("edge_bench_loader_step", default=None)
_HOOKS_INSTALLED = False


def _ms(nanoseconds):
    return nanoseconds / 1_000_000


@dataclass
class _Step:
    number: int
    rank: int
    trace: bool
    start_ns: int
    start_unix_ns: int
    gap_before_ns: int | None
    examples: int = 0
    padded_tokens: int = 0
    microbatches: int = 0
    durations_ns: dict = field(default_factory=dict)
    raw_loader_calls: int = 0
    fingerprints: list = field(default_factory=list)

    def range(self, phase):
        return torch.cuda.nvtx.range(f"edge/{phase}") if self.trace else nullcontext()

    @contextmanager
    def time_phase(self, key, phase):
        with self.range(phase):
            start = perf_counter_ns()
            try:
                yield
            finally:
                self.durations_ns[key] = self.durations_ns.get(key, 0) + (perf_counter_ns() - start)

    def row(self, end_ns, end_unix_ns, measured):
        row = {
            "rank": self.rank,
            "step": self.number,
            "measured": measured,
            "captured": self.trace,
            "start_unix_ns": self.start_unix_ns,
            "end_unix_ns": end_unix_ns,
            "host_step_ms": _ms(end_ns - self.start_ns),
            "between_steps_ms": (
                _ms(self.gap_before_ns) if self.gap_before_ns is not None else None
            ),
            "examples": self.examples,
            "fingerprints": self.fingerprints,
            "padded_tokens": self.padded_tokens,
            "microbatches": self.microbatches,
            "raw_loader_calls": self.raw_loader_calls,
        }
        row.update(
            {
                f"{key}_ms": _ms(self.durations_ns.get(key, 0))
                for key in ("dataloader_wait", "prepared_loader", "accelerate_h2d", "batch_group")
            }
        )
        return row


class _TimedIterator:
    def __init__(self, iterator, step):
        self.iterator = iterator
        self.step = step

    def __iter__(self):
        return self

    def __next__(self):
        with self.step.time_phase("prepared_loader", "loader/prepared_next"):
            return next(self.iterator)


def _install_loader_hooks():
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return

    raw_next = _BaseDataLoaderIter.__next__
    send_to_device = accelerate_data_loader.send_to_device

    @wraps(raw_next)
    def timed_raw_next(iterator):
        step = _LOADER_STEP.get()
        if step is None:
            return raw_next(iterator)
        step.raw_loader_calls += 1
        with step.time_phase("dataloader_wait", "loader/raw_next"):
            return raw_next(iterator)

    @wraps(send_to_device)
    def timed_send_to_device(*args, **kwargs):
        step = _LOADER_STEP.get()
        if step is None:
            return send_to_device(*args, **kwargs)
        if args and isinstance(args[0], dict) and "_edge_audit" in args[0]:
            step.fingerprints.extend(args[0].pop("_edge_audit"))
        with step.time_phase("accelerate_h2d", "loader/accelerate_h2d"):
            return send_to_device(*args, **kwargs)

    _BaseDataLoaderIter.__next__ = timed_raw_next
    accelerate_data_loader.send_to_device = timed_send_to_device
    _HOOKS_INSTALLED = True


class _Recorder(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer
        self.output_dir = Path(os.environ["EDGE_BENCH_DIR"])
        self.start_step = int(os.environ.get("EDGE_BENCH_START", "1"))
        self.step_count = int(os.environ.get("EDGE_BENCH_STEPS", "0"))
        self.capture_start = int(os.environ.get("EDGE_BENCH_CAPTURE_START", "0"))
        self.capture_arm_delay_ms = int(os.environ.get("EDGE_BENCH_CAPTURE_ARM_DELAY_MS", "0"))
        if self.capture_arm_delay_ms < 0:
            raise ValueError("Capture arm delay must be nonnegative")
        self.stop_step = int(os.environ.get("EDGE_BENCH_STOP_STEP", "0"))
        self.capture_end = self.capture_start + 2
        self.end_step = self.start_step + self.step_count - 1
        if self.start_step < 1 or min(self.step_count, self.capture_start, self.stop_step) < 0:
            raise ValueError(
                "Expected a positive first step and nonnegative step count/capture start/stop step"
            )

        self.step = None
        self.rows = []
        self.last_step_end_ns = None
        self.boundary_group = None
        self.window_start_ns = None
        self.window_end_ns = None
        self.window_start_unix_ns = None
        self.window_end_unix_ns = None
        self.capture_steps = []
        self.cuda_peak = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.rank = args.process_index
        self.device = args.device
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if os.environ.get("EDGE_CHECK_GRADIENTS") == "1":
            from verify_gradients import attach

            attach(self.trainer, self.output_dir)
        leaf_setting = os.environ.get("EDGE_BENCH_EXPERT_LEAF")
        if leaf_setting is not None:
            engine = self.trainer.accelerator.deepspeed_engine_wrapped.engine
            named_modules = dict(engine.module.named_modules())
            expected = {f"expert.expert.layers.{index}" for index in range(28)}
            expert_layers = {
                name
                for name in named_modules
                if name.startswith("expert.expert.layers.") and name.count(".") == 3
            }
            if expert_layers != expected:
                raise RuntimeError(f"Unexpected expert layer names: {sorted(expert_layers)}")
            active = {
                name for name, module in named_modules.items() if getattr(module, "_z3_leaf", False)
            }
            if leaf_setting not in {"0", "1"} or active != (
                expected if leaf_setting == "1" else set()
            ):
                raise RuntimeError(f"Unexpected ZeRO-3 leaf modules: {sorted(active)}")
            (self.output_dir / f"rank-{self.rank}.leaf.json").write_text(
                json.dumps({"active": sorted(active)}, indent=2) + "\n"
            )
        if self.stop_step and not state.global_step < self.stop_step <= state.max_steps:
            raise ValueError("The requested stopping step must fit in the remaining training steps")
        final_step = self.stop_step or state.max_steps
        if (
            self.step_count
            and not state.global_step < self.start_step <= self.end_step <= final_step
        ):
            raise ValueError("The benchmark window must fit in the remaining training steps")
        if self.capture_start and (
            self.device.type != "cuda"
            or self.capture_start <= state.global_step
            or self.capture_end > final_step
        ):
            raise ValueError("The three-step capture must fit in the remaining CUDA training steps")
        if (self.step_count or self.capture_start) and dist.is_initialized():
            self.boundary_group = dist.new_group(backend="gloo", timeout=timedelta(minutes=5))
        if self.capture_start and not self.trainer.is_deepspeed_enabled:
            backward = self.trainer.accelerator.backward

            @wraps(backward)
            def traced_backward(*args, **kwargs):
                with self.range("backward"):
                    return backward(*args, **kwargs)

            self.trainer.accelerator.backward = traced_backward

    def _boundary_barrier(self):
        if self.boundary_group is not None:
            dist.barrier(group=self.boundary_group)

    def _drain_cuda(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def range(self, phase):
        return self.step.range(phase) if self.step is not None else nullcontext()

    def begin_step(self, number):
        if self.step is not None:
            raise RuntimeError("Previous optimizer step did not receive on_step_end")

        begins_window = bool(self.step_count and number == self.start_step)
        begins_capture = bool(self.capture_start and number == self.capture_start)
        if begins_window or begins_capture:
            self._drain_cuda()
            self._boundary_barrier()
        if begins_capture:
            if self.rank == 0:
                cuda_profiler.start()
                # The profiler start signal can reach worker contexts asynchronously.
                if self.capture_arm_delay_ms:
                    sleep(self.capture_arm_delay_ms / 1000)
            self._boundary_barrier()

        start_ns = perf_counter_ns()
        start_unix_ns = time_ns()
        if begins_window:
            self.window_start_ns = start_ns
            self.window_start_unix_ns = start_unix_ns
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)

        captured = bool(self.capture_start and self.capture_start <= number <= self.capture_end)
        gap_before_ns = (
            start_ns - self.last_step_end_ns
            if self.last_step_end_ns is not None and not (begins_window or begins_capture)
            else None
        )
        self.step = _Step(number, self.rank, captured, start_ns, start_unix_ns, gap_before_ns)
        if captured:
            torch.cuda.nvtx.range_push(f"edge/optimizer_step:{number}/rank:{self.rank}")

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self.step is not None and self.step.trace and not self.trainer.is_deepspeed_enabled:
            torch.cuda.nvtx.range_push("edge/optimizer")

    def on_optimizer_step(self, args, state, control, **kwargs):
        if self.step is not None and self.step.trace and not self.trainer.is_deepspeed_enabled:
            torch.cuda.nvtx.range_pop()

    def on_step_end(self, args, state, control, **kwargs):
        step = self.step
        if step is None or step.number != state.global_step:
            raise RuntimeError("Optimizer callback does not correspond to the current batch group")

        end_ns = perf_counter_ns()
        end_unix_ns = time_ns()
        if step.trace:
            torch.cuda.nvtx.range_pop()
            self.capture_steps.append(step.number)

        ends_window = bool(self.step_count and step.number == self.end_step)
        ends_capture = bool(self.capture_start and step.number == self.capture_end)
        if ends_window or ends_capture:
            self._drain_cuda()
            if ends_window:
                self.window_end_ns = perf_counter_ns()
                self.window_end_unix_ns = time_ns()
                if self.device.type == "cuda":
                    self.cuda_peak = {
                        "allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                        "reserved_bytes": torch.cuda.max_memory_reserved(self.device),
                    }
        if ends_capture:
            self._boundary_barrier()
            if self.rank == 0:
                cuda_profiler.stop()
            self._boundary_barrier()

        measured = self.start_step <= step.number and (
            not self.step_count or step.number <= self.end_step
        )
        self.rows.append(step.row(end_ns, end_unix_ns, measured))
        self.last_step_end_ns = end_ns
        self.step = None
        if self.stop_step and step.number == self.stop_step:
            control.should_training_stop = True
            return control

    def on_train_end(self, args, state, control, **kwargs):
        if self.step_count and (self.window_start_ns is None or self.window_end_ns is None):
            raise RuntimeError("Training ended before the full benchmark window was observed")
        wanted_capture = list(range(self.capture_start, self.capture_end + 1))
        if self.capture_start and self.capture_steps != wanted_capture:
            raise RuntimeError(f"Incomplete Nsight capture: observed {self.capture_steps}")

        stem = self.output_dir / f"rank-{self.rank}"
        step_file = stem.with_suffix(".steps.jsonl")
        step_file.write_text("".join(json.dumps(row) + "\n" for row in self.rows))

        measured = [row for row in self.rows if row["measured"]]
        window = {
            "rank": self.rank,
            "world_size": args.world_size,
            "first_step": measured[0]["step"] if measured else None,
            "last_step": measured[-1]["step"] if measured else None,
            "step_count": len(measured),
            "examples": sum(row["examples"] for row in measured),
            "padded_tokens": sum(row["padded_tokens"] for row in measured),
            "start_unix_ns": self.window_start_unix_ns,
            "end_unix_ns": self.window_end_unix_ns,
            "window_seconds": (
                (self.window_end_ns - self.window_start_ns) / 1_000_000_000
                if self.window_start_ns is not None and self.window_end_ns is not None
                else None
            ),
            "capture_steps": self.capture_steps,
            "cuda_peak": self.cuda_peak,
            "dataset_size": len(self.trainer.train_dataset),
        }
        stem.with_suffix(".window.json").write_text(json.dumps(window, indent=2) + "\n")
        if os.environ.get("EDGE_EXPORT_FINAL") == "1":
            # Trainer has already computed train_runtime. All ranks must
            # participate in gathering the model under ZeRO-3.
            if state.global_step != 69 or args.world_size != 8:
                raise RuntimeError("Expected 69 updates on eight ranks before export")
            error = None
            try:
                self.trainer.save_model(
                    str(Path(args.output_dir) / "checkpoint-69"), _internal_call=True
                )
            except Exception as exc:  # noqa: BLE001 - share all writer failures with peers
                error = exc
            # Propagate a writer failure to peers before the next collective.
            status = torch.tensor(int(error is not None), device=self.trainer.accelerator.device)
            dist.all_reduce(status)
            if status.item():
                raise RuntimeError("Failed to export the trained checkpoint") from error


def install_instrumentation():
    """Enable benchmark telemetry on the existing Edge CLI entry point."""
    if not os.environ.get("EDGE_BENCH_DIR"):
        return

    from alpamayo2edge_sft import train_hf

    base = train_hf.Alpamayo2EdgeTrainer
    if getattr(base, "_edge_capture_installed", False):
        return

    _install_loader_hooks()

    class InstrumentedEdgeTrainer(base):
        _edge_capture_installed = True

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.bench = _Recorder(self)
            self.add_callback(self.bench)
            if self.bench.capture_start:
                from edge_nvtx import attach_model_ranges, attach_prefetch_ranges

                attach_prefetch_ranges()

                attach_model_ranges(self.model, self.bench.range)

        def get_batch_samples(self, epoch_iterator, num_batches, device):
            self.bench.begin_step(self.state.global_step + 1)
            step = self.bench.step
            token = _LOADER_STEP.set(step)
            try:
                with step.time_phase("batch_group", "loader/batch_group"):
                    result = super().get_batch_samples(
                        _TimedIterator(epoch_iterator, step), num_batches, device
                    )
            finally:
                _LOADER_STEP.reset(token)
            batches, _ = result
            step.microbatches = len(batches)
            for batch in batches:
                ids = batch["tokenized_data"]["input_ids"]
                step.examples += ids.shape[0]
                step.padded_tokens += ids.numel()
            return result

        def _prepare_inputs(self, inputs):
            with self.bench.range("trainer/prepare_inputs"):
                return super()._prepare_inputs(inputs)

        def compute_loss(self, *args, **kwargs):
            with self.bench.range("forward_loss"):
                return super().compute_loss(*args, **kwargs)

        def _clip_grad_norm(self, model):
            with self.bench.range("gradient_clip"):
                return super()._clip_grad_norm(model)

        def _maybe_log_save_evaluate(self, *args, **kwargs):
            between_captured_steps = self.bench.capture_start and (
                self.bench.capture_start <= self.state.global_step < self.bench.capture_end
            )
            region = (
                torch.cuda.nvtx.range("edge/between_steps/log_save_evaluate")
                if between_captured_steps
                else nullcontext()
            )
            with region:
                return super()._maybe_log_save_evaluate(*args, **kwargs)

        def training_step(self, model, *args, **kwargs):
            if self.bench.capture_start and self.is_deepspeed_enabled:
                self._mark_deepspeed_phases(model)
            with self.bench.range("microbatch"):
                return super().training_step(model, *args, **kwargs)

        def _mark_deepspeed_phases(self, model):
            if model is getattr(self, "_edge_bench_instrumented_engine", None):
                return
            engine = self.accelerator.deepspeed_engine_wrapped.engine
            for attr, phase in (("backward", "backward"), ("step", "optimizer")):
                original = getattr(engine, attr)
                setattr(engine, attr, self._timed_engine_phase(original, phase))
            self._edge_bench_instrumented_engine = model

        def _timed_engine_phase(self, original, phase):
            @wraps(original)
            def traced(*args, **kwargs):
                with self.bench.range(phase):
                    return original(*args, **kwargs)

            return traced

    train_hf.Alpamayo2EdgeTrainer = InstrumentedEdgeTrainer
