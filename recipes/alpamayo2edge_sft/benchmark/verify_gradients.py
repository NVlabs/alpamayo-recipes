# SPDX-License-Identifier: Apache-2.0
"""Compare the first ZeRO-2 update on two independently loaded PAI runs."""

import argparse
import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as dist


def fingerprint(fields):
    digest = hashlib.sha256()
    for key, tensor in fields:
        value = tensor.detach().cpu().contiguous()
        digest.update(f"{key}:{value.dtype}:{tuple(value.shape)}\n".encode())
        digest.update(memoryview(value.reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def _shard(engine, rank):
    """Read every reduced gradient before clipping and discard ZeRO alignment padding."""
    opt = engine.optimizer
    names = {id(p): name for name, p in engine.module.named_parameters() if p.requires_grad}
    layout = []
    gradients = []
    weights = []
    for i, group in enumerate(opt.round_robin_bit16_groups):
        if dist.get_rank(opt.real_dp_process_group[i]) != rank:
            raise RuntimeError("Expected a single data-parallel group")
        layout.append([(names[id(p)], tuple(p.shape)) for p in group])
        n = int(opt.partition_size[i])
        valid = max(0, min(n, sum(p.numel() for p in group) - rank * n))
        raw = opt.flatten(opt.averaged_gradients[i]).detach().view(-1)
        master = opt.single_partition_of_fp32_groups[i].detach().view(-1)
        if raw.numel() != n or master.numel() != n or master.dtype != torch.float32:
            raise RuntimeError("Unexpected ZeRO-2 partition layout")
        gradients.append(raw[:valid].cpu())
        weights.append((str(i), master[:valid]))
    if sorted(name for group in layout for name, _ in group) != sorted(names.values()):
        raise RuntimeError("Trainable parameter coverage is incomplete")
    return {
        "gradients": gradients,
        "initial_weights": fingerprint(weights),
        "layout": hashlib.sha256(json.dumps(layout).encode()).hexdigest(),
        "parameters": len(names),
        "elements": sum(p.numel() for p in engine.module.parameters() if p.requires_grad),
    }


def attach(trainer, directory):
    """Only instrument the dedicated one-update diagnostic process."""
    engine = trainer.accelerator.deepspeed_engine_wrapped.engine
    if version("deepspeed") != "0.19.1" or engine.zero_optimization_stage() != 2:
        raise RuntimeError("Gradient inspection requires DeepSpeed 0.19.1 and ZeRO-2")
    if engine.global_steps or engine.optimizer.loss_scale != 1.0:
        raise RuntimeError("Use a fresh BF16 run with unit loss scaling")
    original_targets = engine.module._flow_matching_targets
    original_step = engine.step
    original_loss = trainer.compute_loss
    samples, flows, losses = [], [], []

    def targets(*args, **kwargs):
        result = original_targets(*args, **kwargs)
        flows.append(fingerprint((k, result[k]) for k in ("timesteps", "noise")))
        return result

    def loss(model, inputs, *args, **kwargs):
        fields = [
            (f"{section}/{k}", tensor)
            for section in ("tokenized_data", "traj_data")
            for k, tensor in sorted(inputs[section].items())
        ]
        samples.append(fingerprint([*fields, ("labels_mask", inputs["labels_mask"])]))
        result = original_loss(model, inputs, *args, **kwargs)
        losses.append(float((result[0] if isinstance(result, tuple) else result).detach()))
        return result

    def step(*args, **kwargs):
        if not engine.is_gradient_accumulation_boundary():
            return original_step(*args, **kwargs)
        if len(samples) != len(flows) or len(samples) != trainer.args.gradient_accumulation_steps:
            raise RuntimeError("Missing microbatch or flow target")
        rank = trainer.args.process_index
        payload = _shard(engine, rank)
        payload.update(
            inputs=samples,
            noise=flows,
            losses=losses,
            rank=rank,
            world_size=trainer.args.world_size,
        )
        result = original_step(*args, **kwargs)
        if engine.global_steps != 1 or not engine._step_applied:
            raise RuntimeError("Expected exactly one applied update")
        torch.save(payload, directory / f"grad-{rank}.pt")
        return result

    engine.module._flow_matching_targets = targets
    engine.step = step
    trainer.compute_loss = loss


def compare(left, right, world_size=8):
    """Stream matching partitions and accumulate statistics in double precision."""
    count = matched = 0
    norm_a = norm_b = diff = dot = maximum = loss_a = loss_b = 0.0
    contract = None
    for rank in range(world_size):
        a, b = [
            torch.load(d / f"grad-{rank}.pt", weights_only=True, map_location="cpu", mmap=True)
            for d in (left, right)
        ]
        for key in ("initial_weights", "layout", "parameters", "elements", "inputs", "noise"):
            if a[key] != b[key]:
                raise ValueError(f"Rank {rank} mismatched {key}")
        for item in (a, b):
            if (item["rank"], item["world_size"]) != (rank, world_size):
                raise ValueError("Unexpected rank partition")
            if (
                not item["inputs"]
                or len(item["inputs"]) != len(item["noise"])
                or len(item["inputs"]) != len(item["losses"])
            ):
                raise ValueError("Incomplete input or noise evidence")
        current = (a["layout"], a["parameters"], a["elements"])
        if contract is not None and contract != current:
            raise ValueError("Different parameter layouts across ranks")
        contract = current
        matched += len(a["inputs"])
        loss_a += sum(a["losses"])
        loss_b += sum(b["losses"])
        for x, y in zip(a["gradients"], b["gradients"], strict=True):
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError("Gradient shard layout changed")
            for u, v in zip(x.split(1 << 20), y.split(1 << 20), strict=True):
                if not u.numel():
                    continue
                u, v = u.double(), v.double()
                delta = u - v
                count += u.numel()
                norm_a += u.dot(u).item()
                norm_b += v.dot(v).item()
                diff += delta.dot(delta).item()
                dot += u.dot(v).item()
                maximum = max(maximum, delta.abs().max().item())
    if not contract or count != contract[2] or min(norm_a, norm_b) <= 0:
        raise ValueError("Missing or degenerate gradients")
    if not all(map(math.isfinite, (norm_a, norm_b, diff, dot, loss_a, loss_b))):
        raise ValueError("Nonfinite loss or gradient")
    return {
        "parameters": contract[1],
        "elements": count,
        "matched_microbatches": matched,
        "cosine": dot / math.sqrt(norm_a * norm_b),
        "relative_l2": math.sqrt(diff / norm_a),
        "max_abs": maximum,
        "loss_a": loss_a / matched,
        "loss_b": loss_b / matched,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2, allow_nan=False))
