# SPDX-License-Identifier: Apache-2.0
"""Measure complete Trainer updates or capture a short CUDA range on rank zero."""

import hashlib
import json
import os
import time
from pathlib import Path

import torch
from alpamayo2_sft import train_hf
from transformers import TrainerCallback


class Meter(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer
        self.micro = 0
        self.trace = os.environ.get("SUPER_TRACE") == "1" and trainer.is_world_process_zero()

    def write(self, **values):
        with self.path.open("a") as stream:
            print(json.dumps(values), file=stream)

    def on_train_begin(self, args, state, control, model, **kwargs):
        self.path = Path(args.output_dir) / f"rank{args.process_index}.jsonl"
        torch.distributed.barrier()
        torch.cuda.synchronize()
        self.start = time.time()
        if self.trace:
            for name, module in (
                ("vision", model.vlm.model.visual),
                ("text", model.vlm.model.language_model),
                ("head", model.vlm.lm_head),
                ("expert", model.expert.expert),
            ):
                module.register_forward_pre_hook(lambda *_, label=name: self.push(label))
                module.register_forward_hook(lambda *_: self.pop())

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
        )

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        end = time.time()
        self.write(
            step=state.global_step,
            start=self.start,
            end=end,
            seconds=end - self.start,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        # The default keyframe is fixed. Audit ego poses without recording clip IDs.
        poses = torch.cat(self.trainer.poses).float().cpu().numpy()
        self.write(
            step=state.global_step,
            poses=[hashlib.sha256(row.tobytes()).hexdigest() for row in poses],
        )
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
        start = time.perf_counter()
        with torch.cuda.nvtx.range("fetch"):
            batches, count = super().get_batch_samples(*args, **kwargs)
        self.fetch_s = time.perf_counter() - start
        self.batch_size = sum(b["labels_mask"].size(0) for b in batches)
        self.poses = [b["traj_data"]["ego_future_xyz"] for b in batches]
        self.length = batches[0]["labels_mask"].size(1)
        return batches, count

    def compute_loss(self, *args, **kwargs):
        with torch.cuda.nvtx.range("forward"):
            return super().compute_loss(*args, **kwargs)

    def training_step(self, *args, **kwargs):
        meter = self.meter
        meter.micro += 1
        if meter.trace and meter.micro == 3:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
        with torch.cuda.nvtx.range(f"micro/{meter.micro}"):
            result = super().training_step(*args, **kwargs)
        if meter.trace and meter.micro == 4:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        return result


if __name__ == "__main__":
    train_hf.Alpamayo2SuperTrainer = BenchmarkTrainer
    train_hf.train()
