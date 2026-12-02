# 06 Optimization Validation

## Summary
Techniques added continuously: validate performance gains through controlled comparisons, check kernel execution and numerical agreement, and verify input agreement and model quality after data-level changes.

1. Controlled comparisons: validate performance gains
2. Kernel swaps: verify execution and numerical agreement
3. Data-level changes: validate input agreement and model quality

---

## 1. Controlled comparisons: validate performance gains

**Idea**:

A training speedup or slowdown may come from code changes, cluster load or node differences. Use **paired control and treatment runs under closely matched conditions**, following three steps: make the comparison fair → decompose and attribute → repeat to confirm.

**Implementation**:

1. **Make the comparison fair.** Change only the item under test; keep the remaining code, data order, seed, configuration and timing convention fixed. Where possible, run sequentially close in time on the same nodes and reverse the order to reduce environmental effects. Even within the same time window, check for bad nodes and avoid contention between concurrent jobs.
2. **Decompose and attribute.** Compare `arrival`, forward, backward and host residual (see [item 3 of chapter 05](05_Efficiency_Measurement.md)), checking whether differences match the change's mechanism. Dataloaders can also affect forward/backward through CPU or memory contention; the affected phase alone does not establish a node problem. Evaluate dataloader changes across all steps to capture tail-latency improvements.
3. **Repeat to confirm.** Repeat paired runs, using other nodes when needed, and check whether the direction and size of the gain are stable. If the difference is comparable to run-to-run variation, defer a speedup or regression conclusion.

**Experiment data**: (internal data, for reference)

The decode-output preallocation investigation (see [item 1 of chapter 01](01_Data_Loading.md)) illustrates how controlled comparisons help assess optimization gains:

![Left: the risk of misreading total runtime differences. Right: paired testing and phase-level analysis.](assets/06_same_window_paired_runs_and_the_node_set_confound.png)

- **Left: a single comparison can mislead.** The initial test was 3.8% slower, with 95.7% of the difference in forward/backward; on other nodes, it was 8.0% faster. Since the result changed with the environment, the original slowdown cannot be attributed directly to code.
- **Right: pair, decompose and repeat.** Compare runs close in time on the same nodes where possible, split time by phase, then repeat to check that the difference is stable and matches expectations. The figure's claim of cancellation means reducing environmental interference, not guaranteeing its elimination.

**When to use**: validating throughput optimizations, comparing training configurations and investigating performance regressions.

---

## 2. Kernel swaps: verify execution and numerical agreement

**Idea**:

When replacing an attention kernel, fused operator or compiler backend, confirm two things separately: **the new implementation is actually called, and its results remain acceptable.** An error-free run, a faster step or similar short-run loss does not establish correctness on its own.

Same-seed loss comparisons provide a quick check, but floating-point operation order can produce differences between implementations (see [PyTorch's numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)). Neither “identical means inactive” nor “alternating signs mean correct” is a general decision rule.

**Implementation**:

1. **Confirm execution.** Check the running code, attention routing logs or a profiler to verify that the target kernel executes, rather than only appearing in the configuration.
2. **Compare numerical results.** Fix initial model state, data order and random inputs. Compare early-step losses and check output and gradient errors on fixed inputs. Baseline repeatability provides a reference; choose tolerances for the precision and task. Even with the same seed, fix random inputs such as S2 diffusion noise and timesteps. If they cannot be fixed, use repeated experiments and model-quality evaluation rather than judging from stepwise loss differences alone.
3. **Extend validation.** After short checks pass, look for persistent loss divergence and NaN/Inf over a longer run. Compare model quality on the same evaluation set before adoption.

**Experiment data**: (internal data, for reference)

Validation when replacing FA2 with FA3:

![Three same-seed loss-difference patterns: identical values, small fluctuations and persistent drift; interpret them alongside kernel routing and numerical checks.](assets/06_same_seed_loss_parity_for_kernel_swaps.png)

| Case | Observation and validation |
|---|---|
| FA3 configuration did not take effect | The launched code lacked the new routing and still ran FA2; routing logs and identical losses in the first two steps together exposed the problem |
| FA3 actually executed | FA3-minus-FA2 loss differences stayed within ±8.5e-3 over the first 10 steps, with both signs; no persistent drift was observed over 1,000 steps |
| Fixed-input block check | Output RMS error in the first language decoder block was 1.78e-3 |

**When to use**: execution checks and numerical validation after replacing attention kernels, fused operators or compiler backends.

---

## 3. Data-level changes: validate input agreement and model quality

**Idea**:

When optimizing decoding, preprocessing or data transfer, first check **whether the model receives different inputs**, then assess performance gains. If an optimization is only intended to improve speed without changing inputs, check that the old and new inputs match. If it changes input values, also validate model quality.

![Data-path validation: compare tensors when outputs should be preserved, evaluate model quality when values change, and check transfer changes at the model's consumption point.](assets/06_bitwise_invariance_gates_for_data_path_changes.png)

**Implementation**:

The figure groups optimizations by their effect on model inputs. Choose a validation method using its paths from top to bottom:

| Figure path | Data optimization | Validation method |
|---|---|---|
| ① Optimization should preserve values | Replace whole-batch processing with chunks or per-frame processing; change buffers or caching | Compare old and new tensor shapes, dtypes and values on the same real samples across input shapes; check repeated calls when reusing buffers |
| ② Optimization changes values | Replace float resize with uint8 resize | Do not require identical tensors; compare trained-model quality with matched training configurations, evaluation sets and evaluation preprocessing |
| ③ Transfer is optimized; final values should not change | Transfer uint8 patches and normalize on the GPU | After transfer and normalization, compare the tensors actually received by the model, not just data before transfer |

Path ③ is a special case of path ①, listed separately to emphasize **checking at the model's consumption point**. The figure guides correctness validation; measure performance gains separately.

An equality check for paths ① and ③ can look like this (sketch):

```python
reference = reference_pipeline(sample)
candidate = optimized_pipeline(sample)

for name in ("pixel_values", "image_grid_thw", "input_ids", "attention_mask", "labels_mask"):
    a, b = reference[name], candidate[name]  # compare on the same device
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a, b), name
```

**Experiment data**: (internal data, for reference)

**Path ① — chunked preprocessing:** on three input shapes, whole-batch, four-frame chunks and per-frame preprocessing passed output-equality checks.

**Path ② — uint8 resize:** uint8 resize and the float baseline were each trained for 100k steps, then compared on the same 1,434 evaluation samples using the same uint8 evaluation preprocessing. minADE improved in both stages, but S1 ADE increased, so acceptance must account for task requirements. Numbers from different evaluation preprocessing paths are not directly comparable. Results:

| Stage | minADE: uint8 / float baseline | ADE: uint8 / float baseline |
|---|---|---|
| S2 | 1.0094 / 1.0333 (−2.3%) | 2.1974 / 2.2061 (−0.4%) |
| S1 | 1.2888 / 1.2939 (−0.4%) | 2.4904 / 2.4422 (+2.0%) |

**Path ③ — uint8 patch transfer:** transferring uint8 patches and normalizing on the GPU must preserve the inputs ultimately received by the model. Model inputs from the old and new paths were identical on eight real S2 samples. A separate check over all 256 uint8 values (0–255) confirmed identical CPU and GPU normalization results. The first check validates the full data path; the second checks normalization. These establish input agreement, not transfer speedup.

**When to use**: optimizing decoding, preprocessing, caching, batch organization or data transfer. Check input agreement first, validate model quality when values change, and measure performance separately.
