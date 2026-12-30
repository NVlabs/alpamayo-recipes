# Super Stage 1 on eight H20-3e GPUs

The opt-in `sft_stage1_h20` configuration trained on 299 PAI clips in **577.48 s**
versus **892.38 s** with `sft_stage1`. Throughput increased **1.55×**. The full
update after DataLoader startup took 224.14 s instead of 366.66 s (1.64×).

![Training throughput and individual update times](performance.png)

| Cumulative change | Training (s) | Clips/s | Change | Step 2 (s) | Mean GPU | Peak allocated (GiB/GPU) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 892.38 | 0.3351 | — | 366.66 | 93.49% | 79.82 |
| Dynamic padding | 618.49 | 0.4834 | +44.28% | 252.31 | 90.67% | 78.72 |
| Trim prefix logits | 615.16 | 0.4861 | +0.54% | 251.34 | 90.47% | 76.10 |
| Save activations in the last 12 text blocks | 592.41 | 0.5047 | +3.84% | 241.10 | 90.18% | 97.99 |
| Five prefetched batches per worker | 577.48 | 0.5178 | +2.59% | 224.14 | 92.48% | 97.99 |

Change is throughput relative to the preceding row. The first step includes worker
startup. Step 3 has 48 sample slots, including five duplicates from distributed
padding. Each run processes the same 299 unique trajectories. The per-update
multisets of future trajectory hashes match across all runs. We ran each row once,
so small differences such as the 0.54% gain could be noise. Trimming prefix logits
also reduced peak allocated memory by 2.63 GiB. The last two rows spend more
memory to avoid backward recomputation. The final configuration needs 18.17 GiB
more allocated memory per GPU than the baseline.

## Per-update comparison

| Update | Sample slots | Default (s) | H20 (s) | Default GPU | H20 GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 · DataLoader startup | 128 | 394.16 | 269.26 | 89.99% | 84.98% |
| 2 · Full batch | 128 | 366.66 | 224.14 | 95.27% | 99.03% |
| 3 · Partial batch | 48 | 131.56 | 84.08 | 98.99% | 99.01% |

The **1.55×** comparison uses elapsed time for the whole epoch, including the
first fetch and the partial batch. The **1.64×** comparison uses step 2 alone.
It is the only full update after startup in each run, so the sweep cannot
estimate run-to-run variance. GPU percentages average the eight devices over
each synchronized update. See the [individual measurements](steps.csv).

## Why these changes helped

The seven-camera input in the first microbatch used 5,447 tokens. The baseline
pads to 6,144. With one example per GPU, dynamic padding lets PyTorch use a
different attention path. The full transformer context still participates in
attention. The optional suffix projection skips the vocabulary matrix multiplication
before the earliest supervised predictor. It retains the preceding position for
next-token prediction and keeps separate trajectory and text losses.

At four workers per rank, the original two batches per worker leave only eight
queued batches for a group of 16. Raising the depth to five allows the next group
to fill during compute. The slowest rank's step-2 fetch fell from 16.83 s to
0.061 s in the last comparison. Step-1 fetch remained about 39 s.

## Rank-0 GPU timeline

| Two profiled microbatches | Default | Optimized |
| --- | ---: | ---: |
| Host training ranges | 44.01 s | 28.30 s |
| Forward ranges | 11.08 s | 7.47 s |
| GPU idle in forward ranges | 181 ms | 151 ms |
| Of which in vision ranges | 120 ms | 99 ms |
| NCCL active | 4.26 s | 5.04 s |
| NCCL concurrent with other kernels | 97.31% | 97.06% |

The two baseline CUTLASS attention kernels accounted for 15.51 s of summed
kernel time. They disappear in the optimized capture, where the SDPA flash
kernels handle text attention as well as vision. Vision accounted for most of
the forward gaps but less than 0.3% of the total baseline window was idle inside
vision. Most NCCL time already overlapped other kernels, so we kept ZeRO-3.
These separate traces use four accumulation passes and capture microbatches
3 and 4. They do not measure whole-step data loading.

## Validation and limits

| Step 3 | Trainer train_loss | Chunk 99 eval_loss |
| --- | ---: | ---: |
| Default | 1.766356 | 1.704607 |
| Before deeper prefetch | 1.766079 | 1.704240 |
| Optimized | 1.766333 | 1.704391 |

Validation uses the supervised trajectory template on all 100 held-out clips.
The maximum logged learning rate during this short test was 2.5e-9 for the first
optimizer group. This checks early numerical behavior, not long-run convergence.
Stage 1 freezes the expert. Its primary metric here is VLM cross-entropy.

## Reproduction

Use the [benchmark commands](../README.md). This run used seed 42, BF16,
ZeRO-3, 1 example per GPU, accumulation 16, seven cameras × four frames and
PAI chunks 0–2. Both the step limit and the data subset are shorter than the
multi-node training example. The hardware was one 8 × H20-3e node with 143,771 MiB
per GPU and local RAID storage. We used driver 580.95.05, Python 3.12.16,
PyTorch 2.8.0+cu128, Transformers 4.57.1, Accelerate 1.14.0, DeepSpeed 0.19.1 and
Nsight Systems 2025.3.2. The benchmark environment used native SDPA
(`uv sync --frozen --no-install-package flash-attn`).

- Super snapshot `9aee4dca57bde7f165189d8fdb4d58643e20e76f`
- PAI snapshot `33f9bf447ed3bcb7d545ce13f4226f824214fafb`
- Inference commit `9596749e33552468f3ae70da8c237bdd0401e59a`
- [Run metrics](summary.csv) · [Step metrics and input checks](steps.csv) · [Nsight windows](timeline.csv)
