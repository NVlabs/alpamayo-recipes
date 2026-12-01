## Summary
Techniques added continuously: covers the fixed per-step overheads that do not shrink when kernels get faster: host-to-GPU transfer (pinned memory, asynchronous copy, overlap with collate), synchronization at the end of a training step, after the optimizer update (fused metric reporting, control-flow check), and Python runtime interference that runs through the whole training process (GC freeze).

1. Freeze the Python GC after warmup: keep full collections from stalling a single rank, and make the freeze take effect after a resume too
2. Pinned memory and asynchronous H2D copies: let the copy return at once and cut the tail of batch arrival
3. Overlap the H2D copy with collate: issue the raw batch's asynchronous copy first, then collate on the CPU

---

## 1. Freeze the Python GC after warmup: keep full collections from stalling a single rank, and make the freeze take effect after a resume too

**Idea**:

![Step timelines on three ranks. Before: an orange full GC sweep in rank A's step forces an equal orange wait on ranks B and C; after: all three ranks run forward, backward, optimizer and a thin young-generation collection, and the step is shorter by the sweep.](assets/02_freezing_the_python_garbage_collector_after_warmup.png)

- **What Python's GC does**: Python's garbage collector (GC) reclaims objects that are no longer used but that reference counting cannot free (reference cycles, for example). It is generational: new objects sit in the young generation and are examined often and cheaply, while long-lived objects are promoted to the old generation and are only examined by a "full collection", which walks every tracked object in the process. What training actually needs reclaimed is the short-lived Python objects created in every training step (batch wrappers, temporary dicts and lists); after warmup the process also holds millions of long-lived objects (model and optimizer wrappers, compiled graphs, dataset metadata) that never need collecting.
- **Before**: one full collection scans those millions of long-lived objects and is a stop-the-world pause of the very thread that launches kernels. In synchronous data-parallel training, one rank pauses, its forward stretches, and every other rank waits for it in the gradient collective: training-step times spike (these periodic slow steps caused by full collections are called **collection storms** below), the mean is pushed above the median, and it gets worse with replica count.
- **After**: after warmup (at the 5th training step of the process, once per process), run one full collection and then call `gc.freeze()`, which moves every live object into a permanent generation that later collections ignore. From then on each training step collects only the **young generation** (newly created objects, that is `gc.collect(1)`, which is cheap) and clears the newly created short-lived garbage; a full collection no longer has to scan those millions of objects.
- **Note (resume bug and fix)**: the global step is restored from the checkpoint and keeps increasing, but GC freezing must run in every new process. A global `step == 5` trigger is therefore never reached after resuming from step 9,500. Use a process-local `steps_in_process` counter: initialize it to zero on every rank at startup, do not restore it from the checkpoint, and increment it after each completed step before checking for 5. For example, global steps 9,501–9,505 correspond to local counts 1–5, with freezing after the fifth completed step. Training progress is preserved; completed steps are not repeated.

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
gc.collect(1)            # every step collects only the young generation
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

## 2. Pinned memory and asynchronous H2D copies: let the copy return at once and cut the tail of batch arrival

**Idea**:

![Two-row flow of a batch from the dataloader through the trainer's copy call to the copy engine. Before: an orange staging copy blocks the kernel-launch thread and the 32-node batch-arrival max is 987 ms; after: the dataloader hands over a page-locked batch, the staging step is gone, the copy engine reads it directly, and the arrival max is 17 ms with the step time unchanged.](assets/02_pinned_memory_and_asynchronous_host_to_device_copies.png)

A batch must move from CPU memory to GPU memory. Ordinary pageable memory typically requires an intermediate pinned (page-locked) buffer, and this staging can make the trainer's CPU thread wait. With `pin_memory=True`, the dataloader prepares the batch in pinned memory ahead of time. Combined with `non_blocking=True`, this lets the trainer issue the copy and continue other work without waiting for the whole transfer. The GPU must still wait for the data before using it; overlap with GPU computation also depends on streams and data dependencies.

This change mainly reduces occasional long waits for batch arrival. In the experiment below, the arrival-time tail shrank substantially while the trainer's `iteration time` stayed essentially unchanged, so these measurements do not establish an overall training speedup.

**Implementation**: (sketch)

```python
# If you control the dataloader, simply pass pin_memory=True
loader = DataLoader(dataset, ..., pin_memory=True)

# Our dataloaders are built deep inside the launch path with no exposed knob,
# so the default is changed instead: before any worker is spawned, make pin_memory
# default to True (a loader that explicitly passes pin_memory=False still wins)
_orig_init = DataLoader.__init__
def _init(self, *args, **kwargs):
    kwargs.setdefault("pin_memory", True)
    _orig_init(self, *args, **kwargs)
DataLoader.__init__ = _init

# On the trainer side, copy asynchronously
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

## 3. Overlap the H2D copy with collate: issue the raw batch's asynchronous copy first, then collate on the CPU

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
