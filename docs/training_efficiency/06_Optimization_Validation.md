# 06 Optimization Validation

## Summary

Techniques added continuously:

1. Kernel swaps: verify execution and numerical agreement
2. Controlled comparisons: from local cost to end-to-end gains
3. Data-level changes: validate input agreement and model quality

---

## 1. Kernel swaps: verify execution and numerical agreement

**Idea**

When replacing an attention kernel, fused operator or compiler backend, confirm two things separately: **the new implementation is actually called, and its results remain acceptable.** An error-free run, a faster step or similar short-run loss does not establish correctness on its own.

Same-seed loss comparisons provide a quick check, but floating-point operation order can produce differences between implementations (see [PyTorch's numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)). Neither “identical means inactive” nor “alternating signs mean correct” is a general decision rule.

**Implementation**

1. **Confirm execution.** Check the running code, attention routing logs, or a profiler to verify that the target kernel executes. Change only the target module’s configuration. For a temporary compiler workaround, disable only the optimization that triggers the issue, verify that the setting took effect, and measure full-step time again.
2. **Compare numerical results.** Fix initial model state, data order and random inputs. Compare early-step losses and check output and gradient errors on fixed inputs. Baseline repeatability provides a reference; choose tolerances for the precision and task. Even with the same seed, fix random inputs such as S2 diffusion noise and timesteps. If they cannot be fixed, use repeated experiments and model-quality evaluation rather than judging from stepwise loss differences alone.
3. **Extend validation.** After short checks pass, look for persistent loss divergence and NaN/Inf over a longer run. Compare model quality on the same evaluation set before adoption.

**Experiment data** (internal data, for reference)

Validation when replacing FA2 with FA3:

![Three same-seed loss-difference patterns: identical values, small fluctuations and persistent drift; interpret them alongside kernel routing and numerical checks.](assets/06_same_seed_loss_parity_for_kernel_swaps.png)

| Case | Observation and validation |
|---|---|
| FA3 configuration did not take effect | The launched code lacked the new routing and still ran FA2; routing logs and identical losses in the first two steps together exposed the problem |
| FA3 actually executed | FA3-minus-FA2 loss differences stayed within ±8.5e-3 over the first 10 steps, with both signs; no persistent drift was observed over 1,000 steps |
| Fixed-input block check | Output RMS error in the first language decoder block was 1.78e-3 |

**When to use**  execution checks and numerical validation after replacing attention kernels, fused operators or compiler backends.

---

## 2. Controlled comparisons: from local cost to end-to-end gains

**Idea**

**Diagnose the bottleneck first.** Use the [step timing breakdown in Chapter 05](05_Efficiency_Measurement.md) to identify the slow phase. Pick one possible cause and change one condition to see whether the metric moves as predicted. If an existing environment variable or config option can test that explanation, use it for a short run and verify that the relevant processes picked up the new setting. For example, if you suspect too many workers are slowing the forward pass, keep prefetch depth and all other settings fixed and increase the worker count in steps. Check whether forward time rises at every setting or jumps at a particular count. If the worker count changes and forward time stays about the same, investigate another cause. See [01.15: worker count and prefetch depth](01_Data_Loading.md#15-dataloader-resource-management-tune-worker-count-and-prefetch-depth).

**Then measure the gain.** Once you have chosen an optimization, compare local timings with a microbenchmark, then use a full training A/B test to measure the effect on step time.

**Implementation**

1. **Measure the operation.** Time both versions on the same inputs. For dataloader changes, repeat with the production worker count to check for contention.
2. **Measure full steps.** Keep the other settings, data, and timing method fixed. Run the training A/B pair close together on the same nodes where possible. A single node can measure the full-step effect. Repeat at the target scale if cross-node communication or other scale effects matter.

   After changing the model, batch size, or parallel configuration, use the metrics below to find the new bottleneck. Retest data-loading optimizations first when data waits are substantial, or compute optimizations first when forward and backward compute dominate. Check GPU memory headroom when increasing batch size or changing sharding.

3. **Compare metrics.** Use mean `wall clock` across all measured steps to judge the full-step effect. Check `arrival` p95 and the `severe stall` rate for data loading, forward and backward times for compute, and peak GPU memory under the same workload for memory use. Repeat if the difference is close to run-to-run variation. For timing and diagnostics, see [Chapter 05, items 1, 2, 3, and 11](05_Efficiency_Measurement.md).

**Experiment data** (internal data, for reference)

**Decode-output preallocation** (see [Chapter 01, Section 7](01_Data_Loading.md))

![Left: the risk of misreading total runtime differences. Right: paired testing and phase-level analysis.](assets/06_same_window_paired_runs_and_the_node_set_confound.png)

On the left, the first test was 3.8% slower, mostly in forward/backward, but was 8.0% faster on other nodes. The right shows how to reduce this interference by pairing runs on the same nodes where possible, breaking down time by phase, and repeating the test.

In a separate full training A/B test (4 nodes, 32 ranks, 1,000 steps), mean time over all steps fell by 6.7%, p95 arrival skew across ranks fell by 67.5%, and severe stalls dropped from 25 to 13.

---

## 3. Data-level changes: validate input agreement and model quality

**Idea**

When optimizing decoding, preprocessing or data transfer, first check **whether the model receives different inputs**, then assess performance gains. If an optimization is only intended to improve speed without changing inputs, check that the old and new inputs match. If it changes input values, also validate model quality.

![Data-path validation: compare tensors when outputs should be preserved, evaluate model quality when values change, and check transfer changes at the model's consumption point.](assets/06_bitwise_invariance_gates_for_data_path_changes.png)

**Implementation**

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

**Experiment data** (internal data, for reference)

**Path ① — chunked preprocessing:** on three input shapes, whole-batch, four-frame chunks and per-frame preprocessing passed output-equality checks.

**Path ② — uint8 resize:** uint8 resize and the float baseline were each trained for 100k steps, then compared on the same 1,434 evaluation samples using the same uint8 evaluation preprocessing. minADE improved in both stages, but S1 ADE increased, so acceptance must account for task requirements. Numbers from different evaluation preprocessing paths are not directly comparable. Results:

| Stage | minADE: uint8 / float baseline | ADE: uint8 / float baseline |
|---|---|---|
| S2 | 1.0094 / 1.0333 (−2.3%) | 2.1974 / 2.2061 (−0.4%) |
| S1 | 1.2888 / 1.2939 (−0.4%) | 2.4904 / 2.4422 (+2.0%) |

**Path ③ — uint8 patch transfer:** transferring uint8 patches and normalizing on the GPU must preserve the inputs ultimately received by the model. Model inputs from the old and new paths were identical on eight real S2 samples. A separate check over all 256 uint8 values (0–255) confirmed identical CPU and GPU normalization results. The first check validates the full data path; the second checks normalization. These establish input agreement, not transfer speedup.

**When to use** When optimizing decoding, preprocessing, caching, batch organization, or data transfer, check input agreement first, validate model quality when values change, and measure performance separately.
