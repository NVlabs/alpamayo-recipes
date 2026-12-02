# 06 Optimization Validation

## Summary
Techniques added continuously: covers validation methods from making the comparison fair (same-window pairs, number conventions) → making the change correct (same-seed loss parity, bitwise gates) → confirming the mechanism (dose-response, environment-variable falsification, the falsification loop, single-process micro-benchmarks) → making the conclusion trustworthy and transferable (attestation, generalization across model sizes).
1. Same-window paired runs: do not mistake a node difference for the change's gain or regression
2. Same-seed loss parity for kernel swaps: tell a kernel that did not engage, one that engaged and is healthy, and one that engaged and is wrong
3. Bitwise-invariance gates for data-path changes: prove the change leaves the tensors identical before comparing step times

---

## 1. Same-window paired runs: do not mistake a node difference for the change's gain or regression

**Idea**:

![Two-panel schematic. Before: control and treatment a week apart on different node sets while the cluster load drifts, giving an orange +3.8% that is read as a regression. After: the two runs are released together in one window and the same delta is split by step phase: 95.7% falls in fwd/bwd (orange, the node set), only a thin sliver is the arrival wait (aqua); the delta is not stationary in time and reverses to −8.0% on other nodes.](assets/06_same_window_paired_runs_and_the_node_set_confound.png)

Cluster speed drifts with load, and two allocations of the same size land on nodes with different network and host health (the set of machines a job lands on is called its **node set** below). So last week's control and today's treatment already differ for these two reasons before the change under test does anything. Our first dataloader change was held back for a while by a +3.8% "regression" that had nothing to do with the change itself.

The method is a **same-window pair**: control and treatment are released together, run in the same `wall clock` window and share the cluster's state. This is the only valid comparison when cluster speed drifts with load; when possible, the pair also runs one after the other on the **same nodes**.

When a delta appears, decompose first and attribute second (see [item 3 of chapter 05](05_Efficiency_Measurement.md) for the decomposition): on a workload whose samples are bit-identical, a dataloader change can only move the `arrival` wait, so a delta that lands in forward / backward is the node set, not the change. Two more checks separate the change from the nodes: whether the delta is stationary in time, and whether the same pair for the same change keeps its sign when run on other nodes.

**Implementation**: (procedure, sketch)

```
1. Submit control and treatment together (same scheduling window), and run them back to back on the same nodes where possible
2. Before comparing, decompose the delta: arrival / forward / backward / host residual (see chapter 05, item 3)
3. On a bit-identical workload, a delta in fwd/bwd -> suspect the node set first
4. Check that the delta is stationary; rerun "the same change" on other nodes and see whether the sign holds
```

**Experiment data**: (internal data, for reference)

The method itself has no "gain number"; its value is avoiding a wrong call. The evidence for the preallocated decode output (see [item 1 of chapter 01](01_Data_Loading.md)) is an example: a full-training A/B on 4 nodes / 32 ranks, 1,000 steps (metric: that change's own per-rank telemetry, not recomputed into true `wall clock`):

| Comparison | Result |
|---|---|
| Full-training A/B, 4 nodes, 32 ranks, 1,000 steps | mean over all steps −6.7%; `arrival` spread p95 −67.5%; `severe stall` 25→13 |
| Same-node sequential pair | `severe stall` burden −36%; the clean-path cost attributable to the dataloader is about zero (+0.2 ms) |
| The historical +3.8% "regression" | 95.7% of the delta is in fwd/bwd of bit-identical work; not stationary in time |
| The same "one change" on other nodes | opposite sign, −8.0% |

Notes:
- A same-window pair controls for drift **over time**, not for a bad node inside one run. A degraded node set still has to be identified (a delta in fwd/bwd on bit-identical work, or a multi-minute single-rank hang) and the pair rerun on healthy nodes.
- "Look only at steps without a stall" removes the dataloader's own signal and leaves the node set as the largest remaining term, so it is the wrong method for judging a dataloader change.
- The same confound shows up in regression testing (see [item 6 of chapter 05](05_Efficiency_Measurement.md)): a 10,000-step regression run on a degraded node pool read 2.28 and 1.70 s/step with multi-minute single-rank hangs, so the baseline has to be retaken on healthy nodes.
- For a very small effect the pair may need to be repeated on other node sets before the sign is certain.

**When to use**: every conclusion about a change's throughput, and every regression report against it. Release the pair together, split the delta by step phase, check its sign on other nodes, and only then believe it.

---

## 2. Same-seed loss parity for kernel swaps: tell a kernel that did not engage, one that engaged and is healthy, and one that engaged and is wrong

**Idea**:

![Three lollipop panels of the same-seed loss difference over steps 1–10: all exactly zero (orange, the kernel did not engage); the measured FA3-minus-FA2 points alternating in sign inside the grey ±8.5e-3 band (blue, engaged and healthy); a growing one-sided drift (orange, engaged but wrong).](assets/06_same_seed_loss_parity_for_kernel_swaps.png)

When you swap a numerical kernel, for example FlashAttention-2 (FA2) for FlashAttention-3 (FA3), two opposite failures look identical from outside: the new kernel may silently **not engage** because a configuration switch is inert, or it may engage and be **numerically wrong**. Both produce a job without an error. Step time cannot tell them apart: a switch that did not engage reproduces baseline performance exactly, and is easily read as "the new kernel gives no gain here".

The method: run the candidate and the baseline with the same data seed and compare the per-step training loss over roughly the first 10 steps. There are exactly three signatures:

| Difference over steps 1–10 | Meaning |
|---|---|
| exactly 0.0 everywhere, bit-identical | the kernel did not engage; bit-identical requires the very same kernel |
| about 1e-3 to 1e-2, alternating sign, no trend | engaged and numerically healthy: bf16 reduction-order noise |
| a growing one-sided drift | engaged, but wrong |

The first row is the key insight: the two attention implementations sum in different orders, so the step-1 loss **must** differ at the scale of reduction noise. Equality is not reassurance but an alarm. The check needs one precondition: outside the kernel under test, the training loop must be deterministic. A complementary check is to run each configuration twice: the forward output of the same configuration should be identical between repeats, and the gradient difference should be at the scale of reduction order.

**Implementation**: (sketch)

```python
# Same data seed; run baseline and candidate, take the per-step loss of the first 10 steps
diffs = [c - b for c, b in zip(loss_candidate[:10], loss_baseline[:10])]

if all(d == 0.0 for d in diffs):            # bit-identical -> did not engage
    verdict = "NOT ENGAGED"
elif max(abs(d) for d in diffs) < 1e-2 and sign_alternates(diffs):
    verdict = "engaged, healthy (bf16 reduction noise)"
else:
    verdict = "engaged, drifting → wrong kernel?"
```

In addition, confirm from the logs that the kernel that actually ran is the one that was requested (for example the attention routing log), instead of relying on the job not having failed.

**Experiment data**: (internal data, for reference)

Both outcomes occurred in this work, three days apart.

The did-not-engage case: the first wave of FA3 jobs was launched from a **code tree that did not yet contain the code**, so `fa_version: 3` was silently skipped and the jobs ran on FA2. Two independent signals caught it: the attention routing log printed the old format, and the loss at steps 1 and 2 was bit-identical to the FA2 reference. Four jobs were killed, and the launch step gained a fail-fast check that the shipped code tree contains the routing symbol. The check saved the 1,000-step budget of each of the four jobs.

The healthy case: a same-seed pair, FA2 versus FA3, for a variable-length attention call (step-1 loss: 16.043490 for FA2, 16.044950 for FA3).

| step | loss difference, FA3 − FA2 |
|---|---|
| 1 | +1.46e-3 |
| 2 | −2.80e-4 |
| 5 | +6.05e-3 |
| 9 | −8.49e-3 |
| 10 | +6.46e-3 |

Steps 1–10 all stay within ±8.5e-3 with alternating sign, and there is no drift over 1,000 steps. A block-level check: eager FA3 against eager FA2 on the first language-decoder block gave an output RMS error of 1.78e-3; forward outputs of repeated runs were identical, and the repeat-to-repeat gradient error was 1e-8 to 1e-7 (consistent with reduction-order non-determinism); the bf16 loss check allows a 3% difference between FA3 and FA2 and measured 2.32%.

Notes:
- The check is valid only when same-seed training is deterministic outside the kernel under test. S2 breaks this: the trajectory expert draws fresh diffusion noise and timesteps on every run, so two runs with bit-identical inputs differ by 0.05–0.19 in the per-step loss. On S2 the loss difference of a preprocessing change therefore cannot be read, and such changes are signed off with a full-length quality evaluation (see item 3).
- Any setting that changes the batch order between runs breaks comparability again; such a pair can only compare window-mean loss.
- The ten-step reading establishes "did it engage" and "the shape of the noise"; before releasing the kernel, this work also ran the same pair for 1,000 steps to confirm there was no drift.

**When to use**: every kernel or backend swap: attention implementations, fused operators, compile backends. First read the small step-1 difference as proof that it engaged, then the shape of the difference sequence as the numerical check, and first confirm that the training loop is deterministic for the seed.

---

## 3. Bitwise-invariance gates for data-path changes: prove the change leaves the tensors identical before comparing step times

**Idea**:

![Flow chart. Before: every preprocessing variant needs a full-length model-quality review (orange). After: a data-path change takes one of three routes: a local `torch.equal` gate on three or more shapes (blue); if it changes the tensors by design, it is quarantined behind a full-length quality run (orange); if it only changes how the tensors travel, an equality gate after arrival (blue).](assets/06_bitwise_invariance_gates_for_data_path_changes.png)

We had to try many preprocessing variants: batch granularity, a math path without the wrapper, cached buffers, a smaller transfer format. Each touches `pixel_values`, the image-patch tensor the model trains on. A silent numerical difference both distorts every step-time comparison and can quietly let a quality regression through, while a model-quality review per variant would stall the whole effort.

The backbone-fixed image processor (of the Qwen-family vision-language models) has a property that can be proved once and reused forever: it has **no cross-frame arithmetic**. Converting to float and normalizing are element-wise, resize acts on each image independently, and patchify is a per-image reshape. So **any** partition of the frame axis (frame by frame, K frames at a time, the whole stack) must produce bit-identical `pixel_values` and `image_grid_thw` (the per-image patch-grid shape the vision encoder consumes along with the patches).

The criterion is `torch.equal`, not `allclose`: element-wise operations on the same backend give the same bits batched or not, so any disagreement means the variant changed the math. The gate runs locally in minutes on **at least three input shapes** before any multi-node job is launched. A variant that reuses a buffer gets one more check: the same input through the same buffer twice.

The fixed decision tree for a data-path change:
- If it can produce bit-identical output: run the gate on three or more shapes; one that fails the gate is never launched.
- If it changes the tensors by design: quarantine it (default off, forced isolation) behind a model-quality evaluation of a full-length run.
- If it only changes how the tensors **travel**: gate equality **after arrival**, on what the model actually consumes.

**Implementation**:

The partition-invariance proof (in the gate script):

```python
pv1 = torch.cat([run(frames[i:i+1])[0] for i in range(n)], 0)   # frame by frame
pv4 = torch.cat([run(c)[0] for c in frames.split(4, 0)], 0)     # 4 frames at a time
pvw, grw = run(frames)                                          # the whole stack
assert torch.equal(pv1, pv4) and torch.equal(pv4, pvw)
```

The "only changes how tensors travel" case (for example shipping uint8 patches and normalizing on the GPU): the gate is applied **after arrival**, with `torch.equal` against the old path for `pixel_values`, `image_grid_thw`, `input_ids`, `attention_mask` and `labels_mask` on 8 real S2 samples; the consumer-side normalization is `torch.equal` against each processor's own output; and the CUDA and CPU normalizers agree bitwise on all 256 uint8 values.

The "changes the tensors" case: first decide which side is the reference, then let one full 100k-step run sign it off, comparing minADE against the float baseline on the same fixed held-out evaluation set ("golden" samples).

**Experiment data**: (internal data, for reference)

A gate that passed bitwise on three shapes before launch, and the CPU cost measured by the same script (one 28-frame 1080p sample, single process, login-node class):

| Partition | CPU per sample |
|---|---:|
| the whole stack | 1.197 s |
| 4 frames at a time | 1.745 s |
| frame by frame | 3.900 s |

The three partitions give bit-identical output yet differ by more than 3x in cost: the gate proves mathematical equivalence, and the cost is compared by measurement. The gates bought more than ten 16-node configurations launched in one night, with no quality review.

An example that changes the tensors by design is "resize in uint8 first, then convert to float": its deviation from the float path is **content-dependent** (in normalized units, at the production geometry 1080p→320×576): smooth gradient 0.005, unsaturated noise 0.010, hard edges 0.045, saturated content 0.20, so the acceptance criterion is an end-to-end gate, not a tensor difference. Two 100k-step quality gates (2B, 1,434 golden samples, both checkpoints of each stage evaluated on the same uint8 evaluation path; minADE is the full-horizon best-mode metric):

| stage | minADE at 100k steps, uint8 vs float baseline | ade | `severe stall` over the whole run |
|---|---|---|---|
| S2 | 1.0094 vs 1.0333 (−2.3%) | 2.1974 vs 2.2061 (−0.4%) | 0.07% |
| S1 | 1.2888 vs 1.2939 (−0.4%) | 2.4904 vs 2.4422 (+2.0%) | 0.00% |

Both stages' minADE is equal or better at every horizon. An earlier reading evaluated the new checkpoints under the old float evaluator (S2 1.0014 vs 1.0093, S1 1.2583 vs 1.2717); moving all four checkpoints onto the same path and reevaluating moved each minADE by 0.8%–2.4% at the 3 s and 5 s horizons, so **numbers taken under two different evaluators are not comparable**.

Notes:
- The gate proves the math, not performance or memory: the 4-frames-at-a-time partition passes bitwise yet reintroduced an 8.4% `severe stall`.
- `torch.equal` across framework versions is not guaranteed; the gate proves equality on one version, which is the property that matters.
- Random test tensors do not exercise data-dependent branches; the fixed processor on this path has none, which is a precondition to recheck after an upstream upgrade.
- The deviation numbers and the CI tests that pin them were measured at the production geometry (1080p→320×576), and there is no evidence to extend them to other geometries. 8B and 32B have no dedicated gate; their certified runs all take the uint8 path and rely on the same "aligned with evaluation" argument.

**When to use**: any data-pipeline change whose output feeds training. If a change cannot pass the bitwise gate, that is not a reason to skip the gate but a reason to quarantine the change behind a quality evaluation.
