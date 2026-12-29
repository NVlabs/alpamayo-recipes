# 04 Distributed Training Parallelism and Optimization

## Summary

**When choosing a parallel configuration**, estimate per-GPU model state with item 2 to shortlist configurations that fit. Then hold global batch fixed and compare per-GPU throughput and GPU-hours as in item 1. See [chapter 05, items 2 and 4](05_Efficiency_Measurement.md) for timing and cost metrics.

**When troubleshooting a configuration**, separate data waits, computation and communication using [chapter 05, items 1, 3 and 10](05_Efficiency_Measurement.md). If gradient communication still runs after backward compute finishes, start with the ZeRO-2 example in item 3. For weight copies drifting across TP ranks, see item 4. If a one-rank FSDP shard group spends time on parameter management, see the experiment in item 5. For an out-of-memory error, check state memory with item 2, then inspect allocations as in [GPU memory diagnosis in chapter 05](05_Efficiency_Measurement.md#gpu-oom).

1. Distributed training parallel methods and configuration selection
2. Estimate memory requirements to choose the FSDP shard size
3. Check whether gradient communication overlaps backward compute: a DeepSpeed ZeRO-2 example
4. TP training correctness: synchronize gradients for replicated parameters
5. Reduce FSDP wrapper overhead at `dp_shard=1`

---

## 1. Distributed training parallel methods and configuration selection

**Idea**:

TP, FSDP and DDP are parallel methods for distributed training; a parallel configuration specifies how these methods are combined and their degrees, such as TP4 × FSDP4. TP splits computation within a layer across GPUs working on the same batch. FSDP lets GPUs process different samples while sharding parameters, gradients and optimizer states. DDP keeps a full model and optimizer state on each GPU and processes different samples. These strategies can be combined, and entire FSDP shard groups can also be replicated.

The goal is to **fit in memory and use fewer GPU-hours at the same global batch and training step count**. GPU-hours = GPU count × runtime in hours: 16 GPUs running for 2 hours consume 32 GPU-hours. Different configurations may process different numbers of samples per step, so step time alone is insufficient.

**Our method**:

Use the memory bottleneck to shortlist candidates, then measure to choose a combination. The table gives starting points for testing, not fixed prescriptions:

| Scenario | Configuration to test first | What to check |
|---|---|---|
| Full training with large parameter, gradient and optimizer states | TP1 + FSDP, starting with within-node sharding; test larger shard groups if necessary | Leave room for activations and communication buffers; compare the communication cost of more sharding |
| Computation or activations within a layer are the bottleneck | Compare TP2, TP4 and other combinations with FSDP | Confirm that TP splits the expensive computation or memory-heavy tensors and offsets its within-layer communication |
| Most of the backbone is frozen and only a small head is trained | Start without sharding if memory permits; shard frozen weights as needed | Whether sharding is necessary and whether it adds communication |
| Several configurations fit | Compare TP / FSDP combinations and adjust per-GPU batch | Per-GPU throughput and GPU-hours at the target scale |

1. Estimate memory requirements (see item 2) and rule out configurations that cannot fit. For 16 GPUs, candidates include TP1 × FSDP16, TP2 × FSDP8 and TP4 × FSDP4.
2. With the same samples and input lengths, measure peak memory and per-GPU throughput: `samples / step time / GPU count`. Screen at small scale rather than choosing solely by shorter step time.
3. At the target node count, adjust data-parallel scale or gradient accumulation to keep the global batch fixed, then compare GPU-hours and validate numerical behavior and training quality. When increasing batch size, also check that the dataloader can keep up.

**Experiment data**: (internal data, for reference)

![Two configurations on the same 16 GPUs: TP4 × FSDP4 processes 8 samples per step, while TP1 × FSDP16 processes 32. The latter has a longer step but higher per-GPU throughput.](assets/04_choose_the_parallel_layout_from_measured_per_gpu_throughput_.png)

32B S1, 16 GPUs (two nodes), fp32 master weights, 200 steps, per-GPU mini-batch 2, no gradient accumulation. Timing is the trainer's `iteration time`, not true end-to-end wall clock.

| Combination | Samples per step | `iteration time` | Peak allocated memory | Per-GPU throughput |
|---|---:|---:|---:|---:|
| TP4 × FSDP4 | 8 | 2.96 s | 77.2 GiB | Baseline |
| TP1 × FSDP16 | 32 | 7.97 s | 73.7 GiB | About 1.49× |

TP1 × FSDP16 processes four times as many samples in about 2.7 times the time, making it more efficient in this test. This result helps shortlist configurations; since samples per step differ, compare GPU-hour savings at the same global batch to assess final training cost.

**When to use** The model, input length or freezing strategy changes, or several configurations fit but training is expensive. Shortlist with item 2, then hold global batch fixed and compare GPU-hours using mean steady-state wall clock. See [chapter 05, items 2 and 4](05_Efficiency_Measurement.md).

---

## 2. Estimate memory requirements to choose the FSDP shard size

**Idea**:

![Per-GPU state-memory estimates at FSDP8 and FSDP16, compared with the measured training peak.](assets/04_trainable_state_floor_corrected.png)

This item asks how much FSDP sharding is needed to fit. Shard size here means the number of GPU ranks in an FSDP shard group. FSDP4, for example, shards parameters, gradients and optimizer states across four ranks, typically one GPU per rank. **Estimate model-state memory first, then reserve runtime space to reduce trial-and-error OOMs when screening configurations in item 1.**

**Implementation**: (sketch)

```python
# This example: bf16 working weights 2 B + fp32 master 4 B + fp32 gradients 4 B + two fp32 Adam moments 8 B
bytes_per_param = 18
state_gib = n_trainable * bytes_per_param / shard_size / 2**30
# Add frozen-weight memory separately if present; activations, temporary parameters and communication are excluded
if state_gib >= gpu_capacity_gib:
    # States alone do not fit: test a larger shard group, still reserving runtime space and measuring the peak
    shard_size *= 2
```

**Experiment data**: (internal data, for reference)

**Theoretical estimate**

For the 32B model (33.4B trainable parameters), using the precision configuration above and ideal uniform sharding:

| Model state | Bytes/parameter | Per GPU at FSDP8 | Per GPU at FSDP16 |
|---|---:|---:|---:|
| bf16 working weights | 2 | 7.8 GiB | 3.9 GiB |
| fp32 master weights | 4 | 15.6 GiB | 7.8 GiB |
| fp32 gradients | 4 | 15.6 GiB | 7.8 GiB |
| Two fp32 Adam moments | 8 | 31.1 GiB | 15.6 GiB |
| Total (calculated before rounding) | 18 | About 70.0 GiB | About 35.0 GiB |

This is **model-state memory, not the training peak**. Reserve additional space for activations, temporarily gathered parameters, communication buffers, the CUDA context and other runtime allocations. Values use `1 GiB = 2**30` bytes.

**Measured validation**

Both configurations use fp32 master weights:

| 32B configuration | Result |
|---|---|
| FSDP8, fp32 master | All three runs ran out of memory at the first optimizer step |
| FSDP16, fp32 master, with forward-pass memory optimizations | Runs; measured peak 61.6–62.4 GiB |

Notes:

- The FSDP16 state estimate is about 35 GiB; the measured peak also includes activations and other runtime allocations, so it exceeds the state estimate. Actual peaks depend on batch size, sequence length, checkpointing and implementation. The FSDP16 experiment also used forward-pass memory optimizations, so the result cannot be attributed solely to the shard-count change.
- Fitting in memory does not establish the lowest GPU-hour cost; compare feasible configurations as described in item 1.

**When to use** Choosing the FSDP shard size or investigating an out-of-memory error on the first optimizer step. Estimate state memory per GPU first, then run training steps and inspect peak memory as in [chapter 05, item 10](05_Efficiency_Measurement.md). If the state estimate fits and the run still fails, find the failed allocation as in [GPU memory diagnosis in chapter 05](05_Efficiency_Measurement.md#gpu-oom).

---

## 3. Check whether gradient communication overlaps backward compute: a DeepSpeed ZeRO-2 example

**Idea**:

Backward produces gradients layer by layer. Starting communication for gradients that are ready while other layers are still computing can shorten the communication wait after backward compute finishes.

This Alpamayo-1.5 SFT recipe uses **DeepSpeed ZeRO-2**, which shards gradients and optimizer state across the DP group and keeps a copy of the model weights on each rank. The recipe already had `overlap_comm` enabled, but the Nsight Systems trace showed almost no overlap between NCCL AllReduce and backward compute. FSDP users can follow the same profiling approach and check the settings and implementation of their own backend.

**Diagnosis and fix**

1. Use [chapter 05, items 3 and 10](05_Efficiency_Measurement.md) to locate time spent in backward and gradient communication. Check whether gradient communication kernels run at the same time as backward compute on the GPU timeline.
2. If ZeRO-2 has `overlap_comm` enabled and there is still no overlap, check the DeepSpeed version and communication logging. In this case, the recipe upgraded DeepSpeed to pick up the upstream [communication buffer lifetime fix](https://github.com/deepspeedai/DeepSpeed/pull/7965) and removed `comms_logger`. See [Alpamayo-1.5 SFT recipe PR #24](https://github.com/NVlabs/alpamayo-recipes/pull/24) for the configuration changes.
3. Keep the model, data and parallel configuration fixed when rerunning. Check that overlap appears in the trace, measure step time, and check loss and gradients.

**Experiment data**: (PR data, for reference)

Alpamayo-1.5 SFT, a 20-step benchmark reporting mean step time over steps 5–15:

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Mean step time | 13.878 s | 11.703 s | −15.67% (1.19× speedup) |

Reported overlap between AllReduce and backward compute was about 54.2% after the fix. In a separate test that removed only `comms_logger`, total AllReduce time fell from 21.11 s to 15.64 s and overlap stayed at 0%. See the [experiment results](https://github.com/NVlabs/alpamayo-recipes/pull/24).

Notes:

- The data comes from a short benchmark whose timer is not specified as end-to-end wall clock.

**When to use** Data arrives on time, [the step breakdown in chapter 05, item 3](05_Efficiency_Measurement.md) points to a slow backward pass, and the profiler shows a substantial gradient communication tail.

---

## 4. TP training correctness: synchronize gradients for replicated parameters

**Idea**:

![TP training correctness: synchronize gradients for replicated parameters](assets/04_sync_the_gradients_the_device_mesh_leaves_unsynced.png)

TP splits some parameters across ranks. For others, such as a layer's normalization weight, each rank may keep a copy. If the copies use different gradients, they drift apart. This section shows how synchronizing their gradients preserves correct parameter updates under TP and measures the effect on step time.

The gray bars show sharded parameters, which use the existing TP collectives. The boxes show copies of the same parameter on four ranks. On the left, the orange copies lack gradient synchronization across TP ranks. On the right, the blue line shows the four gradients being averaged so all copies update with the same gradient.

The timeline at the bottom places the new synchronization **after DP reduction and before gradient clipping**.

**Implementation**: (schematic)

```python
import torch.distributed as dist


# Call with TP > 1, after DP reduction and before clipping and optimizer.step().
def sync_tp_replicated_grads(model_parts, tp_mesh):
    group = tp_mesh.get_group()
    # All ranks must reduce the same gradients in the same order, with matching shapes.
    for part in model_parts:
        if part is None:
            continue
        for param in part.parameters():
            grad = param.grad
            if grad is None:
                continue
            mesh = getattr(grad, "device_mesh", None)
            dims = getattr(mesh, "mesh_dim_names", None) or ()
            # In this experiment, gradients of replicated parameters have no tp mesh dimension.
            if "tp" in dims:
                continue
            local_grad = grad.to_local() if hasattr(grad, "to_local") else grad
            # Average each parameter separately. AVG follows this loss scaling. Check existing reductions when adapting this.
            dist.all_reduce(local_grad, op=dist.ReduceOp.AVG, group=group)
```

**Experimental data**: (internal reference data)

| Metric | Replica gradients without TP synchronization | Replica gradients with TP synchronization |
|---|---:|---:|
| Replica norm spread (maximum relative value) | 2.3e-4 → 1.6e-3, increasing | 0.000 reported at all 30 checks |
| Step time (later-step trainer median) | 3.150 s | 3.160 s (+0.3%) |

32B, 8 nodes, TP4 × FSDP4 × 4 replicas, 1,500 steps.

- **Replica norm spread** tracks whether weight copies drift apart. For each replicated parameter, take its local L2 norm on each TP rank and compute `(max norm − min norm) / mean norm`, with a denominator floor of `1e-12`. The table reports the largest ratio among replicated parameters. A log value of `0.000` means the metric is zero at the displayed precision. Compare weights directly to check elementwise equality.
- **Step time** is the median of the trainer's `iteration time` in the later part of the run. The source leaves the exact window unspecified. The reported +0.3% compares the measured step times before and after the fix.

The left panel reports the relative L2 difference between weights in a production run. The table reports the spread of replica norms in the 1,500-step reproduction.

**Use when** TP degree exceeds one and the group has replicated parameters. If their norm spread keeps growing, check whether the gradient reductions cover these copies, then start from matching weights and compare actual weight and gradient differences. Use the profiler in [chapter 05, item 10](05_Efficiency_Measurement.md) to measure communication from the all-reduces before clipping.

---

## 5. Reduce FSDP wrapper overhead at `dp_shard=1`

**Idea**:

![Before and after reusing weight copies with FSDP dp_shard=1.](assets/04_keep_gathered_parameters_resident_when_the_shard_group_is_on.png)

This example uses TP1 and `dp_shard=1`, so each GPU holds the full weights. As in DDP, the GPUs process different data and synchronize gradients before updating weights.

The top of the figure shows the per-unit layout, with 58 pairs of FSDP hooks per step. Even though the weights are local, the wrapper prepares copies before forward, frees them afterwards, and prepares them again before backward.

1. **Group the wrapper units.** Grouping reduces the number of hook pairs from 58 to 14 per step. Keep the copies prepared for forward until backward. The experiment compared groups of two, four and seven fused layers. Seven layers per group ran forward and backward faster but waited longer for data. Four layers per group gave the lowest average step time.
2. **Change when copies are freed.** Keep them after backward so the next step can reuse them. Refresh trainable copies from the latest weights and reuse frozen copies directly.

**Implementation examples**

**First row: change how FSDP wraps layers.** The fused layers are wrapped four at a time, and weights stay in memory after forward for backward to reuse.

```python
from torch.distributed.fsdp import fully_shard

# Fused layer path at dp_shard=1. fsdp_config keeps the existing mesh and mixed precision.
# The 24 vision blocks form one group and the 6 leaf modules are wrapped separately.
for start in range(0, len(fused_units), 4):
    unit = fused_units[start : start + 4]
    fully_shard(unit, **fsdp_config, reshard_after_forward=False)
```

**Second row: change how FSDP2 frees and refreshes copies.** The free method leaves the underlying storage allocated. The next `unshard` refreshes the trainable parameters when the copies already exist.

```python
import torch

# This shows the refresh branch. The full implementation makes free_unsharded_param retain storage.
# fsdp_reshard_after_forward: always restores resharding and retains grouping.
# orig_unshard is the saved FSDP2 method.
# resident_copy_exists checks for a copy. _unsharded_local retrieves its local tensor.
def unshard_with_resident_copies(group, orig_unshard, async_op=False):
    if (
        group.is_unsharded
        or group._all_gather_result is not None
        or not all(resident_copy_exists(p) for p in group.fsdp_params)
    ):
        # The original FSDP2 path builds copies on first use or after invalidation.
        return orig_unshard(async_op)

    dst, src = [], []
    for param in group.fsdp_params:
        if param.sharded_param.requires_grad:
            dst.append(_unsharded_local(param).data.view(-1))
            src.append(param._sharded_param_data)

    if dst:
        with torch.no_grad():
            torch._foreach_copy_(dst, src)  # Refresh trainable copies and reuse frozen ones.
    group._to_unsharded()

# The load_state_dict pre-hook clears old copies before loading, including shared weights.
# If code writes the original weights directly, call free_resident_copies(model) afterwards.
```

**Experimental data** (internal reference, Alpamayo3 fused forward path using PyTorch 2.8 FSDP2 internals)

| Change tested | Timing metric | Timing before → after | Peak device memory |
|---|---|---:|---:|
| Group wrapper units and disable resharding after forward | Mean end-to-end wall clock | 1.123 → 1.104 s/step (−1.7%) | 52.9 → 61.4 GiB |
| Keep copies across steps on top of that layout | Median `fwd_bwd_time_s` from per-rank telemetry | 0.732 → 0.692 s (−5.5%) | 61.4 → 59.2 GiB |

2B S2, TP1 with `dp_shard=1`, per-GPU batch 4, four nodes, 1,000 steps, compile bundle + FA3. Each row is a separate same-window pair.

- **Group wrapper units first.** Mean end-to-end step time uses log timestamps over steps 21–1,000. Multi-second data waits persisted, limiting the step-time reduction to **1.7%**, while peak device memory rose by **8.5 GiB**.
- **Then reuse copies across steps.** Both runs used the grouped layout and the updated dataloader. For each step, take the `fwd_bwd_time_s` on the last rank to receive its batch, then report the median across steps. This metric fell by **5.5%** and peak device memory fell by **2.2 GiB** against this pair's baseline. Use wall clock to measure any end-to-end gain separately.

**Use when** `dp_shard=1` and compute per step is short, as when training a small head on a frozen backbone. Check `arrival` first, then use a CPU trace to see whether FSDP hooks, weight copies and rebuilding copies are expensive. See [chapter 05, items 1 and 10](05_Efficiency_Measurement.md). If there is memory headroom, compare mean whole-step wall clock using [chapter 05, item 2](05_Efficiency_Measurement.md), and record peak device memory and `arrival`. If the local work gets faster and data waits increase, use whole-step time to judge the gain.

### Prefetch the next layer’s parameters when `dp_shard > 1`

When weights are sharded across ranks, follow the forward execution order and start the next FSDP unit’s parameter `all-gather` while the current unit computes. When the next unit starts, it waits only for any unfinished communication. The resident-parameter approach above reuses local copies when `dp_shard=1`. Prefetching starts cross-rank communication earlier so current-layer compute can cover part of the wait. The benefit at production scale still needs validation.
