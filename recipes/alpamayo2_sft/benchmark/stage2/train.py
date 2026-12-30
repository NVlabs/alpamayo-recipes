# SPDX-License-Identifier: Apache-2.0
"""Measure complete Trainer updates or capture a short CUDA range on rank zero."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from alpamayo2_sft import train_hf
from transformers import TrainerCallback


def io_snapshot():
    counters = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
    return [int(counters[key]) for key in ("rchar", "read_bytes")]


def instrument_prefixes():
    """Annotate only the benchmark process. Leave the normal training path unchanged."""
    from alpamayo2_sft import expert_kv

    span = torch.cuda.nvtx.range
    expert_kv.read_prefix = span("kv/read_and_check")(expert_kv.read_prefix)
    expert_kv.PrefixLoader.take = span("kv/take")(expert_kv.PrefixLoader.take)
    # Keep other users of zlib in this process outside the NVTX measurement.
    expert_kv.zlib = SimpleNamespace(crc32=span("kv/crc32")(expert_kv.zlib.crc32))


class Meter(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer
        self.micro = 0
        self.trace = os.environ.get("SUPER_TRACE") == "1" and trainer.is_world_process_zero()
        self.kv_trace = self.trace and os.environ.get("KV_TRACE") == "1"

    def write(self, **values):
        with self.path.open("a") as stream:
            print(json.dumps(values), file=stream)

    def on_train_begin(self, args, state, control, model, **kwargs):
        self.path = Path(args.output_dir) / f"rank{args.process_index}.jsonl"
        if args.process_index == 0 and os.environ.get("KV_WARM_FROM"):
            with (self.path.parent / "warm-state.json").open("w") as output:
                subprocess.run(
                    [
                        "numactl",
                        "--interleave=all",
                        sys.executable,
                        str(Path(__file__).with_name("kv_io.py")),
                        os.environ["KV_DIR"],
                        "warm",
                        "--subset",
                        os.environ["KV_WARM_FROM"],
                    ],
                    check=True,
                    stdout=output,
                )
        torch.distributed.barrier()
        torch.cuda.synchronize()
        self.io_start = io_snapshot()
        self.start = time.time()
        if self.kv_trace:
            instrument_prefixes()
        if self.trace:
            for name, module in (
                ("vision", model.vlm.model.visual),
                ("text", model.vlm.model.language_model),
                ("head", model.vlm.lm_head),
                ("expert", model.expert.expert),
            ):
                module.register_forward_pre_hook(lambda *_, label=name: self.push(label))
                module.register_forward_hook(lambda *_: self.pop())

    def on_epoch_begin(self, args, state, control, **kwargs):
        # Only for controlled I/O comparisons. Natural reuse never enters this block.
        mode = os.environ.get("KV_EPOCH_STATE")
        if not mode:
            return
        if mode not in {"cold", "warm"} or os.environ.get("KV_WARM_FROM"):
            raise ValueError("Choose either KV_EPOCH_STATE=cold|warm or KV_WARM_FROM")
        torch.distributed.barrier()
        if args.process_index == 0:
            path = self.path.parent / f"pages-before-step-{state.global_step + 1}.json"
            cmd = [
                sys.executable,
                str(Path(__file__).with_name("kv_io.py")),
                str(self.trainer.train_dataset.root),
            ]
            if mode == "warm":
                cmd = ["numactl", "--interleave=all", *cmd]
            with path.open("w") as out:
                subprocess.run([*cmd, mode], check=True, stdout=out)
        torch.distributed.barrier()
        torch.cuda.synchronize()
        self.io_start = io_snapshot()
        self.start = time.time()

    @staticmethod
    def push(label):
        torch.cuda.nvtx.range_push(label)

    @staticmethod
    def pop():
        torch.cuda.nvtx.range_pop()

    def on_step_begin(self, args, state, control, **kwargs):
        self.write(
            step=state.global_step + 1,
            fetch_s=self.trainer.fetch_s,
            batch=self.trainer.batch_size,
            length=self.trainer.length,
            kv_indices=self.trainer.kv_indices,
        )

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        end = time.time()
        if self.kv_trace and state.global_step == 2:
            self.pop()
            torch.cuda.cudart().cudaProfilerStop()
        counters = io_snapshot()
        self.write(
            step=state.global_step,
            start=self.start,
            end=end,
            seconds=end - self.start,
            read_chars=counters[0] - self.io_start[0],
            read_bytes=counters[1] - self.io_start[1],
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        # The default keyframe is fixed. Audit ego poses without recording clip IDs.
        poses = torch.cat(self.trainer.poses).float().cpu().numpy()
        self.write(
            step=state.global_step,
            poses=[hashlib.sha256(row.tobytes()).hexdigest() for row in poses],
        )
        self.io_start = counters
        self.start = end

    def on_log(self, args, state, control, logs, **kwargs):
        if state.is_world_process_zero:
            self.write(step=state.global_step, logs=logs)


class BenchmarkTrainer(train_hf.Alpamayo2SuperTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.meter = Meter(self)
        self.add_callback(self.meter)

    def get_batch_samples(self, *args, **kwargs):
        if self.meter.kv_trace and self.state.global_step == 1:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            self.meter.push("kv/update")
        start = time.perf_counter()
        with torch.cuda.nvtx.range("fetch"):
            batches, count = super().get_batch_samples(*args, **kwargs)
        self.fetch_s = time.perf_counter() - start
        self.batch_size = sum(b["labels_mask"].size(0) for b in batches)
        self.kv_indices = [int(Path(b["cache_ref"][0]).stem) for b in batches if "cache_ref" in b]
        self.poses = [b["traj_data"]["ego_future_xyz"] for b in batches]
        self.length = batches[0]["labels_mask"].size(1)
        return batches, count

    def compute_loss(self, *args, **kwargs):
        with torch.cuda.nvtx.range("forward"):
            return super().compute_loss(*args, **kwargs)

    def training_step(self, *args, **kwargs):
        meter = self.meter
        meter.micro += 1
        if meter.trace and not meter.kv_trace and meter.micro == 3:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
        with torch.cuda.nvtx.range(f"micro/{meter.micro}"):
            result = super().training_step(*args, **kwargs)
        if meter.trace and not meter.kv_trace and meter.micro == 4:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        return result


if __name__ == "__main__":
    train_hf.Alpamayo2SuperTrainer = BenchmarkTrainer
    train_hf.train()
