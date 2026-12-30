# H20 training measurements

All rows use a real PAI DataLoader, single-node BF16 joint training and global batch
64. The reference recipe was based on NVlabs commit `f8528d4`. The fork at
`87b1bb2` has the same source tree. The cumulative sweep uses the candidate training code.
Earlier experiments are reported separately.
See the [runbook](../../README.md) for experiment names, commands and limitations.

## Environment

- Eight NVIDIA H20-3e GPUs with 143,771 MiB each, Python 3.12.16 and PyTorch 2.8.0
- Transformers 5.17.0, DeepSpeed 0.19.1, Accelerate 1.14.0, Nsight Systems 2025.3.2.474
- Model revision `b92b6aa326bd3e2235db28f248ad5a30b5890e64`
- PAI revision `33f9bf447ed3bcb7d545ce13f4226f824214fafb`
- Training seed 42, 1,443 examples per epoch, 23 optimizer updates per epoch

## Cumulative full runs

[All 14 runs and validation results](cumulative.csv) use three epochs per run,
one training seed (42), the same starting weights, and separate model exports
after step 69. The stock and final runs took 784.49 and 415.32 seconds.
Throughput rose from 5.518 to 10.423 effective samples/s
(1.889×), with peak NVML usage of 38.25 and 96.07 GiB per device.
Each profile ran once. Small differences may be sensitive to scheduling and file caches.

| Cumulative profile | Compared with | Samples/s | Increment | vs. stock | Val loss | minADE@6 (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `00_stock` | — | 5.518 | — | 1.000× | 2.05132 | 0.95271 |
| `01_w6` | 00 | 6.127 | +11.04% | 1.110× | 2.05026 | 0.95016 |
| `02_w8` | 01 | 5.990 | -2.23% | 1.086× | 2.05064 | 0.95118 |
| `03_persistent` | 02 | 5.987 | -0.05% | 1.085× | 2.05067 | 0.94466 |
| `04_prefetch` | 02 | 6.231 | +4.02% | 1.129× | 2.05108 | 0.95235 |
| `05_handoff` | 04 | 6.144 | -1.39% | 1.113× | 2.05071 | 0.95152 |
| `06_resident` | 05 | 6.822 | +11.03% | 1.236× | 2.05066 | 0.95163 |
| `07_vision` | 06 | 7.123 | +4.41% | 1.291× | 2.05075 | 0.95231 |
| `08_mb2` | 07 | 8.667 | +21.67% | 1.571× | 2.05064 | 0.94214 |
| `09_leaf` | 08 | 9.091 | +4.90% | 1.648× | 2.05046 | 0.94217 |
| `10_mb4` | 09 | 9.769 | +7.45% | 1.770× | 2.05110 | 0.94527 |
| `11_zero2` | 10 | 10.259 | +5.02% | 1.859× | 2.05099 | 0.94497 |
| `12_rope` | 11 | 10.307 | +0.47% | 1.868× | 2.05130 | 0.94602 |
| `13_final` | 12 | 10.423 | +1.12% | 1.889× | 2.05106 | 0.94496 |

Profiles 03 and 04 each start at 02. Persistent workers are a separate control.
At 11, ZeRO-2 replaces ZeRO-3, its persistence and Leaf settings, and the gradient
norm implementation selected by the automatic policy. Improvements depend on
this order. For example, async handoff changed throughput by -1.39% at MB1.
It can overlap worker startup without improving end-to-end performance.

Full throughput includes input processing and both epoch transitions. It uses
4,329 effective examples divided by Trainer runtime. The final update in each
epoch has 40, 48 or 64 slots at MB1, MB2 and MB4. After checking padding separately,
all profiles matched the stock run on 4,329 ordered input fingerprints including
95,238 camera timestamps. Microbatch changes still alter the padding count,
noise assignment and floating-point reduction order.

Every checkpoint and the initial weights were evaluated with seeds 42 and 43
on the same 1,055 validation clips. Supervised loss and six-candidate trajectory
generation used separate full passes. The trajectory comparison covers 1,055
matched clips. Stock and final generation succeeded on 100.00% and
100.00% of clip-seed pairs. Final minus stock was -0.000257
for validation loss and -7.75 mm for minADE@6.
These paired observations do not estimate variation across training seeds.

## Earlier training comparisons

Compare the two arms within each row. Independent repeats can have different baselines.
Throughput is in samples per second. GPU columns report mean NVML activity across
the eight devices. Timings exclude evaluation and checkpoint saves.

| Experiment | A → B | Samples/s | Change | Seconds/update | GPU % |
| --- | --- | ---: | ---: | ---: | ---: |
| Steady, four workers per GPU | baseline → workers4 | 5.913 → 7.917 | +33.90% | 10.824 → 8.083 | 80.01 → 91.80 |
| Steady, worker sweep | workers4 → workers6 | 7.768 → 10.085 | +29.83% | 8.239 → 6.346 | 91.45 → 95.76 |
| Steady, worker sweep | workers4 → workers8 | 7.768 → 11.449 | +47.38% | 8.239 → 5.590 | 91.45 → 97.50 |
| Three epochs | workers8 → persistent_workers | 9.313 → 9.374 | +0.66% | 6.737 → 6.693 | 82.76 → 83.22 |
| Three epochs | workers8 → prefetch | 9.324 → 10.367 | +11.19% | 6.729 → 6.052 | 82.78 → 90.49 |
| Three epochs | prefetch → async | 10.346 → 10.406 | +0.57% | 6.064 → 6.029 | 90.52 → 91.08 |

[Steady measurements](steady.csv) include updates 7–18, 768 samples per run and
two runs per variant. Increasing workers from four to eight reduced the P95 of
the slowest rank's per-step raw fetch wait from 5,721 ms to 0.83 ms in the sweep.
Peak device memory rose from 38.25 GiB to 96.06 GiB in the four-worker end-to-end
comparison. Empty CPU fields mean the original run did not report that metric.

[Three-epoch measurements](epochs.csv) use 4,329 effective samples divided by
Trainer runtime, including initial fetching and both epoch transitions. The trainer
executed 4,416 slots including padding. Process startup is outside this interval.
Synchronous prefetch reduced the combined raw waits at steps 24 and 47 from
45.498 s to 0.0016 s. Some work moved earlier in the epoch. With asynchronous
handoff the full run took 416.026 s, peak allocated GPU memory was 88.30 GiB,
peak NVML memory was 96.07 GiB, and whole-host CPU activity averaged 31.00%.
Each full-run arm ran once. The synchronous control overlapped some unrelated CPU
work. The small +0.57% gain needs replication. The new cumulative sweep above includes both endpoints.

All three full-run pairs matched on sample order, requested and selected keyframes,
and 97,152 camera timestamps across 4,416 slots. Input checks do not establish
equivalence of final model quality.

## Nsight Systems

[Per-step gaps](timeline.csv) cover five independent three-step captures. For
step 19 in the 18–20 window, the longest simultaneous idle gap fell from
1,042.50 ms to 6.52 ms (−99.37%) and cumulative simultaneous idle time fell
from 1,124.25 ms to 63.31 ms (−94.37%). This improvement is local to worker
handoff. The 23–25 window also covers the first step of the next epoch.
Some profiler processes reported start or shutdown warnings. The selected windows
contain all 24 rank-step ranges, with the expected model ranges and correlated
CUDA work. Profiler runs are excluded from throughput measurements.

## Numerical checks

[First update](p0_gradients.json) compares `zero2` and `workers4`, holding grouped
vision attention, MB4/GAS2, the four-worker loader and initial FP32 weights fixed.
Only the mRoPE cache and shared trajectory fit change. All 64 frame selections
matched. All 16 rank-local microbatches matched on input tensors, diffusion time
and noise. Mean microbatch loss across ranks was 2.14357862 for both runs.
All 907 trainable tensors (2,651,163,378 elements) were compared before clipping.
Cosine similarity was 0.99999444, relative L2 error was 0.3336% and maximum
absolute difference was 0.0009765625. Gradients differ numerically.

[Expert Leaf quality](leaf_quality.csv) is a separate ZeRO-3 MB2/GAS4 experiment.
Both arms used persistence and grouped vision SDPA. A switched off Leaf and B
enabled only the 28 expert blocks. Evaluation used seeds 42 and 43 on the same
1,055 clips, with six trajectory samples per clip. At step 69, minADE@6 was
0.940832 m and 0.942528 m, respectively. Both generated successfully on 100% of
clip-seed pairs. Offline validation loss was 2.050175 and 2.050651. These results
do not establish final quality for the ZeRO-2 asynchronous profile.

## Candidate verification

The candidate was also run through step 20 using PAI and the `async` profile.
The separate 18–20 capture contained all 24 rank-step ranges. Each of the 19
model stages occurred 48 times (eight ranks, three updates, two microbatches).
The longest simultaneous idle intervals were 4.66, 6.72 and 6.17 ms. Cumulative
idle time in step 19 was 64.41 ms. This is a functional check of the port.
The capture is independent of the 69-update throughput runs.

The Edge SFT, PAI preparation and static contract suites passed 963 CPU checks,
including the local inference package and checkpoint integration tests. The one
CUDA-only geometry check passed separately. Python emitted 49 multi-threaded
fork deprecation warnings during the CPU run. The background epoch handoff uses
forkserver. The built wheel included all three new DeepSpeed configurations,
the H20 profile and the runtime modules.

An isolated CUDA attention check used the release vision dimensions and 22
frames with lengths 364 and 720. On seeded random inputs, the relative L2 output
difference versus per-frame SDPA was zero in FP32 and 0.180% in BF16. This
kernel test and the first-update comparison do not measure convergence.
