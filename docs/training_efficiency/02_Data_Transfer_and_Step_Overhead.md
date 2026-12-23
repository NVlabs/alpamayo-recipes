# 02 Data Transfer and Step Overhead

## Summary

Techniques are added continuously:

1. Step overhead: freeze Python GC after warmup to reduce collection pauses
2. Data transfer: use pinned memory and asynchronous H2D to reduce CPU waiting
3. Data transfer: overlap H2D with collate to reduce serial waiting
4. Step overhead: pack loss and other logging metrics after the optimizer step to reduce synchronization overhead

---

## 1. Step overhead: freeze Python GC after warmup to reduce collection pauses

**Idea**:

![Step timelines on three ranks. Before: an orange full GC sweep in rank A's step forces an equal orange wait on ranks B and C; after: all three ranks run forward, backward, optimizer and a thin young-generation collection, and the step is shorter by the sweep.](assets/02_freezing_the_python_garbage_collector_after_warmup.png)

- **What Python's GC does**: Python's garbage collector (GC) reclaims objects that are no longer used but that reference counting cannot free (reference cycles, for example). It is generational: new objects sit in the young generation and are examined often and cheaply, while long-lived objects are promoted to the old generation and are only examined by a "full collection", which walks every tracked object in the process. What training actually needs reclaimed is the short-lived Python objects created in every training step (batch wrappers, temporary dicts and lists); after warmup the process also holds millions of long-lived objects (model and optimizer wrappers, compiled graphs, dataset metadata) that never need collecting.
- **Before**: one full collection scans those millions of long-lived objects and is a stop-the-world pause of the very thread that launches kernels. In synchronous data-parallel training, one rank pauses, its forward stretches, and every other rank waits for it in the gradient collective: training-step times spike (these periodic slow steps caused by full collections are called **collection storms** below), the mean is pushed above the median, and it gets worse with replica count.
- **After**: after warmup (at the 5th training step of the process, once per process), run one full collection and then call `gc.freeze()`, which moves every live object into a permanent generation that later collections ignore. From then on each training step uses `gc.collect(1)` to collect short-lived objects in the younger generations; a full collection no longer has to scan those millions of objects.
- **Note (resuming training)**: GC freezing is process initialization: every new process must perform it again after warmup. Use a process-local `steps_in_process` counter that is not stored in the checkpoint to count steps completed by this process. The global step continues from the checkpoint; training progress is preserved and completed steps are not repeated.

**Implementation**: (sketch)

```python
# At trainer initialization on every rank; do not restore this counter from a checkpoint
self._steps_in_process = 0

# Run the following after each completed training step
self._steps_in_process += 1
if self._steps_in_process == 5:
    gc.collect()         # one full collection first
    gc.freeze()          # later collections no longer examine these objects
    log("[GC] Froze GC at in-process step 5 (global step %d)" % global_step)
gc.collect(1)            # collect younger-generation objects each step
```

**Experiment data**: (internal data, for reference)

32B, 32 nodes (256 GPUs), TP4 / data-parallel shard 4, micro-batch 2; identical configurations, each run for 200 steps, measuring steps 50–190 (141 steps). The metric is the trainer's `iteration time`, not end-to-end true wall clock.

| Metric | Baseline | With freeze | Change |
|---|---:|---:|---:|
| `iteration time` mean (ms) | 5158.6 | 4838.4 | −6.21% |
| `iteration time` p95 (ms) | 7270 | 5151 | −29.1% |

Notes:

- Choosing the step: warmup initialization creates temporary Python objects, so wait until initialization has settled, run `gc.collect()` to clear garbage, then call `gc.freeze()`. Reference counting still works after freezing, but these objects are excluded from cyclic-GC scans; freezing too early can retain reference cycles that become unused later. Step 5 is the timing chosen by this implementation; choose the trigger according to the actual warmup.

**When to use**: long-running Python training at high replica counts, especially runs resumed from checkpoints. If one rank's forward gets longer while every rank's backward gets longer together, check for GC pauses. After resuming, check the freeze logs to confirm that every new process freezes the GC.

---

## 2. Data transfer: use pinned memory and asynchronous H2D to reduce CPU waiting

**Idea**:

![Two-row flow of a batch from the dataloader through the trainer's copy call to the copy engine. Before: an orange staging copy blocks the kernel-launch thread and the 32-node batch-arrival max is 987 ms; after: the dataloader hands over a page-locked batch, the staging step is gone, the copy engine reads it directly, and the arrival max is 17 ms with the step time unchanged.](assets/02_pinned_memory_and_asynchronous_host_to_device_copies.png)

A batch must move from CPU memory to GPU memory. Ordinary pageable memory typically requires an intermediate pinned (page-locked) buffer, and this staging can make the trainer's CPU thread wait. With `pin_memory=True`, the dataloader prepares the batch in pinned memory ahead of time. Combined with `non_blocking=True`, this lets the trainer issue the copy and continue other work without waiting for the whole transfer. The GPU must still wait for the data before using it; overlap with GPU computation also depends on streams and data dependencies.

This change mainly reduces occasional long waits for batch arrival. In the experiment below, the arrival-time tail shrank substantially while the trainer's `iteration time` stayed essentially unchanged, so these measurements do not establish an overall training speedup.

**Implementation**: (sketch)

```python
import inspect
from functools import wraps
from torch.utils.data import DataLoader

# When the dataloader is configurable, pass pin_memory=True directly.
loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                    pin_memory=True)

# Otherwise change the default before creating loaders; explicit arguments still take priority.
_orig_init = DataLoader.__init__
_loader_init_signature = inspect.signature(_orig_init)


@wraps(_orig_init)
def _init(self, *args, **kwargs):
    bound = _loader_init_signature.bind_partial(self, *args, **kwargs)
    if "pin_memory" not in bound.arguments:
        kwargs["pin_memory"] = True
    _orig_init(self, *args, **kwargs)


DataLoader.__init__ = _init

# Asynchronous trainer copy; this example is a tensor dict. Use the framework's recursive mover for nested batches.
batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
```

**Experiment data**: (internal data, for reference)

A single-knob A/B (32B, tensor parallel 4, data-parallel shard 4, micro-batch 2, four cameras, 200 steps with metrics over steps 50–190, compile off; the two configurations differ only in the experiment name and this one flag):

| Metric | 2 nodes, baseline | 2 nodes, pinned | 32 nodes, baseline | 32 nodes, pinned |
|---|---:|---:|---:|---:|
| batch arrival time, mean (ms) | 134.4 | 5.5 (−95.91%) | 121.3 | 3.9 (−96.78%) |
| batch arrival time, p95 of per-step max (ms) | 228 | 10 (−95.61%) | 808 | 13 (−98.39%) |

Changes in parentheses are relative to baseline: `(pinned / baseline − 1) × 100%`.

Notes:

- Pinning substantially reduced the batch-arrival tail. Its effect on end-to-end wall clock depends on whether transfer waits delay training: it may shorten training when those waits cannot be hidden behind other work and leave GPUs waiting for data or other ranks waiting at synchronization. If data is already ready ahead of use, the benefit is mainly less arrival-time variability. Validate at the intended training scale.
- When the dataloader already pins memory, pinning again in the trainer provided no additional benefit in testing.

**When to use**: CPU-to-GPU transfers occasionally cause long waits, especially in multi-rank training. Pinning can reduce these waits; an overall speedup is possible when they delay actual training.

---

## 3. Data transfer: overlap H2D with collate to reduce serial waiting

**Idea**:

![Two step timelines. Before: collate, then the H2D copy, then forward and backward, in sequence on the trainer thread; after: the copy runs on the copy engine while the CPU collates, and independent CPU collate work overlaps the copy, reducing preparation time.](assets/02_overlapping_the_host_to_device_copy_with_collate.png)

Both orders start by receiving a raw batch from the dataloader. Originally, the trainer completed collate (padding, masks and sequence-packing information) before starting the H2D copy, leaving preparation on a sequential path: collate → copy → forward.

The change starts the asynchronous copy of transferable raw-batch tensors first, then lets the CPU perform collate work that does not depend on the copied data. The copy engine transfers data while the CPU handles that independent work; operations that depend on the transfer still wait. For the overlapping portion, the ideal preparation time becomes the larger of copy time and independent CPU work time, rather than their sum. Only a fully hidden copy adds no extra wait. Pinned source memory and `non_blocking=True` support this overlap; a later device transfer is a no-op only for tensors already on the target device, while newly created CPU tensors still need copying.

**Implementation**: (sketch)

```python
# Before: collate first, copy afterwards, back to back
batch = collate(raw_batch)               # CPU: padding, masks, packing information
batch = to_device(batch)                 # the copy only starts after collate

# After: issue the raw batch's asynchronous copy first (source in pinned memory)
raw_batch = to_device(raw_batch, non_blocking=True)
batch = collate(raw_batch)               # independent CPU work can overlap the copy
batch = to_device(batch)                 # a no-op for tensors already on the device
```

Before moving the copy ahead of collate, confirm that collate supports GPU tensors and that operations using the transferred data wait for the copy to finish.

**Experiment data**: (internal data, for reference)

32B, tensor parallel 4, data-parallel shard 4, micro-batch 2, three node counts, five ablation variants per node count, medians over steps 50–190; metric: the median of the trainer's `iteration time`.

| Nodes | Baseline `iteration time` (ms) | With pre-collate copy (ms) | Change | MFU change |
|---:|---:|---:|---:|---:|
| 2 | 3328 | 3233 | −2.9% | +2.4% |
| 8 | 3644 | 3576 | −1.9% | +1.4% |
| 16 | 3778 | 3620 | −4.2% | +4.6% |

Notes:

- Collate now receives device-resident tensors, so anything in collate that needs host tensors has to be checked before the order is changed in another trainer.
- The overlap depends on the copy being asynchronous with respect to the host. If the source is pageable, the call blocks for the staging copy and the win shrinks to whatever the staging leaves.

**When to use**: the trainer collates on the host after receiving a batch and copies afterwards, and the collate work is a measurable fraction of the gap between steps. The benefit depends on how much independent CPU work can overlap the copy.

---

## 4. Step overhead: pack loss and other logging metrics after the optimizer step to reduce synchronization overhead

**Idea**:

![Metric communication after the optimizer step: pack loss and other logging metrics to reduce synchronization overhead](assets/02_one_collective_per_step_for_everything_the_step_reports.png)

After the optimizer updates parameters, the trainer aggregates loss, token counts and timings already computed by each rank to report training-wide means, sums or maxima. This step serves logging and monitoring and does not participate in backpropagation.

Previously, each metric category communicated separately and copied its results from GPU to CPU, causing repeated communication launches and synchronization waits. Instead, each rank packs its metrics into one tensor. A single `all-gather` collects metrics from every rank in the group, followed by one GPU-to-CPU copy per rank for statistics, reducing repeated communication and waiting.

**Implementation**: (schematic)

```python
import torch
import torch.distributed as dist


def all_gather_metric_rows(local_row, group):
    # This example uses all-gather so every rank in the group receives the full metric table.
    # Every rank uses the same column order, length, dtype and device type.
    row = local_row.detach().to(dtype=torch.float64).contiguous()
    gathered = [torch.empty_like(row) for _ in range(dist.get_world_size(group))]
    dist.all_gather(gathered, row, group=group)
    return torch.stack(gathered).cpu()  # One host copy; reduce the metrics on the host.


# Cast fields to float64 before packing; integers with absolute value <= 2**53 remain exact.
# Preserve larger counts separately as integers.
local_row = torch.cat((
    loss.detach().reshape(-1).to(dtype=torch.float64),
    torch.tensor([supervised_token_count], device=loss.device, dtype=torch.float64),
))
# Combine only metrics for this group; handle other mesh dimensions, such as TP, separately.
rows = all_gather_metric_rows(local_row, dp_group)
# Preserve each column's mean / max / sum rule and the ranks included in that statistic.
# Retain sample or token weights when the original statistic uses a weighted average.
```

**Experimental data**: (internal reference data)

2B co-training, 16 nodes × 8 GPUs, 500 steps, same-window comparison. The sync tail is the inter-step gap minus data wait.

| Metric | Baseline | Fused gather |
|---|---:|---:|
| Sync tail | 34 ms | 19 ms (−44.1%) |
| Mean end-to-end wall clock | 1.470 s/step | 1.438 s/step (−2.2%) |

Notes:

- The original 4-node metric-packing experiment showed no clear benefit. Fewer ranks, less frequent metric aggregation or existing communication batching may leave limited room for improvement. Confirm that metric communication actually causes step-end synchronization waits.
- `All-gather` is a choice made by this implementation. If only rank 0 writes logs, `gather` can collect the detailed rows there. When only aggregate values are needed, use `reduce` as appropriate for the statistic; every rank need not receive the full table.

**Use when**: several small collectives for per-step logging and monitoring cause post-update synchronization waits that grow with rank count. Following [chapter 05](05_Efficiency_Measurement.md), compare `wall clock` and `iteration time` over the same window (item 2), use `arrival` and forward/backward timings to distinguish data waits from computation costs (items 1 and 3), then use the profiler to confirm metric communication and GPU-to-CPU synchronization at step end (item 10).

#### Further optimization: include the stop signal in the same row

The experiment uses Cosmos-RL's `AlpamayoSFTTrainer`, which separately aggregates whether any rank received a scheduler stop signal at each step end to coordinate checkpoint saving and exit. Adding the stop flag to the logging-metric row reuses the same `all-gather` and removes the separate communication. In 500-step 2B co-training comparisons, both arms already combine logging-metric communication. Adding stop flags reduced mean end-to-end wall clock from 1.434 to 1.408 s/step at 16 nodes (−1.8%, steps 20–500) and from 1.624 to 1.609 s/step at 4 nodes (−0.9%); internal reference data.

```python
# Append the stop flag and replace the gather call above.
stop_flag = local_row.new_tensor([float(local_stop_received)])
rows = all_gather_metric_rows(torch.cat((local_row, stop_flag)), dp_group)
cached_stop_flags = rows[:, -1].bool().tolist()


# Detection may wait until the next step check; allow time for exit and checkpoint saving.
def stop_requested(cached_flags, covers_world, original_check):
    # Integrate with an available handler; cache starts as None, and all ranks agree on coverage/validity.
    if not covers_world or cached_flags is None:
        return any(original_check())  # Keep the global check if some ranks are not covered.
    return any(cached_flags)           # Read the flags already gathered.
```
