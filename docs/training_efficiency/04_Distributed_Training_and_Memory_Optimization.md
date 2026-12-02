# 04 Distributed Training and Memory Optimization

## Summary
Techniques added continuously: covers parallel methods and configuration selection, memory requirement estimation, and overlapping computation with communication in multi-GPU distributed training.
1. Distributed training parallel methods and configuration selection
2. Estimate memory requirements to choose the FSDP shard size
3. The DeepSpeed ZeRO-2 overlap_comm fix: upgrade to 0.19.1 and remove comms_logger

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

**When to use**: reselecting TP degree, FSDP shard size and data-parallel scale after changing the model, input length or freezing strategy.

---

## 2. Estimate memory requirements to choose the FSDP shard size

**Idea**:

![Per-GPU state-memory estimates at FSDP8 and FSDP16, compared with the measured training peak.](assets/04_compute_the_trainable_state_floor_before_choosing_the_shard_.png)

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

**When to use**: checking memory feasibility before choosing the FSDP shard size or changing the model, batch size, sequence length or precision configuration.

---

## 3. The DeepSpeed ZeRO-2 overlap_comm fix: upgrade to 0.19.1 and remove comms_logger

**Idea**:

DeepSpeed ZeRO-2's `overlap_comm` runs gradient communication alongside backward computation to reduce communication waits. The Alpamayo-1.5 SFT recipe had this option enabled, but profiling showed almost no overlap.

The fix has two steps: **upgrade DeepSpeed to fix premature recycling of communication buffers, and remove `comms_logger` to reduce communication-logging overhead.** This recipe was validated on 0.19.1, which includes the fix from upstream [PR #7965](https://github.com/deepspeedai/DeepSpeed/pull/7965). Removing logging alone did not restore overlap.

**Implementation**: see the changes in the public [recipe PR #24](https://github.com/NVlabs/alpamayo-recipes/pull/24).

**Experiment data**: (PR data, for reference)

Alpamayo-1.5 SFT, a 20-step benchmark reporting mean step time over steps 5–15:

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Mean step time | 13.878 s | 11.703 s | −15.67% (1.19× speedup) |

Nsight Systems confirmed overlap between NCCL AllReduce and backward computation after the fix, with a reported overlap ratio of about 54.2%. A separate test removing `comms_logger` on 0.18.2 reduced total all-reduce time from 21.11 s to 15.64 s, showing that logging itself also has overhead.

Notes:

- The data comes from a short benchmark whose timer is not specified as end-to-end wall clock.

**When to use**: DeepSpeed ZeRO-2 training with substantial communication waits despite `overlap_comm` being enabled. Use a profiler to check compute/communication overlap, then investigate version fixes and communication-logging overhead.
