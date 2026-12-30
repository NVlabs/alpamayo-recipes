# Super Stage 2 on eight H20-3e GPUs

The default recipe took **791.41 s** for three expert updates. The opt-in
online H20 recipe took **421.35 s**. With the frozen VLM prefixes already
on disk, the same training took **48.03 s** with a cold page cache and
**35.15 s** with a warm page cache.

![Training time and mean time per update for seven Stage 2 configurations](performance.png)

With a **fresh cache**, five epochs on all 897 clips took **948.15 s** versus
**2,544.43 s** online (2.68×), including preparation and model startup. The
[five-epoch experiment](reuse/README.md) also reports three cold and three warm
trials, complete-update Nsight traces and validation at update 20.

## Which configuration to use

- **`sft_stage2`** keeps the default ZeRO-3 behavior and used 24.99 GiB per
  GPU. Use it when the full frozen backbone does not fit on every GPU.
- **`sft_stage2_h20`** runs the VLM online. It improves throughput by 1.88×
  over the default including startup, at 78.85 GiB per GPU.
- **`sft_stage2_h20_kv`** reuses deterministic inputs and a frozen checkpoint
  across expert updates. Allow **1.25 TB** for these 897 prefixes. In the
  five-epoch run, the offline path first pulled ahead at update 5, by 3.45 s.
  The crossover depends on storage, cache reuse and epoch length. See
  [cache preparation, storage and cold/warm I/O](kv-cache.md).

## Three-update performance sweep

All rows used the same Stage 1 VLM, seven cameras × four frames, BF16,
seed 42, one clip per device and 32 accumulation passes. The global batch
was 256. Across all seven runs, the 768 distinct future-trajectory hashes
matched in order on each rank. Training used PAI chunks 0–8. Timings exclude
model loading, offline cache creation, deliberate page warming, validation
and checkpoint export. They include the first DataLoader fill.

| Configuration | All 3 updates (s) | Speedup vs default | Clips/s | Mean GPU | Steps 2–3 (s/update) | Peak GiB/GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 791.41 | 1.00× | 0.970 | 77.86% | 255.16 | 24.99 |
| Dynamic padding | 624.92 | 1.27× | 1.229 | 71.27% | 200.15 | 24.30 |
| Skip frozen VLM vocabulary projection | 622.80 | 1.27× | 1.233 | 71.68% | 199.31 | 22.72 |
| ZeRO-2 | 511.39 | 1.55× | 1.502 | 68.30% | 163.46 | 78.85 |
| Prefetch nine batches per worker | 421.35 | 1.88× | 1.823 | 81.15% | 116.60 | 78.85 |
| Offline KV, cold | 48.03 | 16.48× | 15.990 | 63.54% | 15.04 | 78.55 |
| Offline KV, warm | 35.15 | 22.51× | 21.848 | 69.77% | 10.55 | 78.55 |

The first five rows are cumulative. Dynamic padding, skipping the vocabulary
projection, switching to ZeRO-2 and increasing prefetch improved throughput
by 26.64%, 0.34%, 21.79% and 21.37% respectively versus the preceding row.
The last two rows use the same offline configuration under different page
cache conditions. Relative to **optimized online**, they improved throughput
by **8.77×** and **11.99×** over three updates, or **7.75×** and **11.05×**
on updates 2–3. Each configuration ran once.

The eight-process replay with three readers per rank measured 25.85 GB/s
cold and 61.62 GB/s warm. Training consumed 23.73 and 33.81 GB/s respectively
on updates 2–3. The cold run approached the measured storage rate. Full
measurements and limits are in the [I/O report](kv-cache.md#file-reads).

## Where the time went

**Attention.** The first microbatch used 5,447 positions with dynamic padding,
down from 6,144. With a single example per device the collator can omit all
padding without discarding tokens. The two baseline CUTLASS attention kernels
accounted for 4.02 s of summed kernel time in the separate profile.

**Unused logits.** The diffusion expert consumes a cropped KV cache. The
existing LM-head bypass avoids materializing vocabulary logits for the frozen
VLM. This saved 1.58 GiB per GPU in the ZeRO-3 comparison. The measured 0.34%
throughput difference could be noise. The collator only requests the bypass for
supervised batches when enabled. The model rejects it for VLM training and
joint training.

**Sharding.** The baseline used ZeRO-3. Keeping parameters resident under ZeRO-2
eliminates per-layer parameter gathers at the expense of an additional 56.13 GiB
per GPU compared with the preceding row. Gradients and optimizer states remain
partitioned. Use the default configuration when GPU memory is limited.

**Data loading.** The trainer fetches 32 microbatches before each update. Four
workers with the default prefetch factor of two can queue eight batches per
rank. Increasing the factor to nine allows 36 batches to be outstanding. This
requires more host memory. The maximum fetch times across ranks for updates
2 and 3 fell from 47.63 and 46.68 s to 0.137 and 0.144 s. The first fetch
still took 69.17 s. GPU utilization across updates 2 and 3 increased from
79.97% in the default run to 97.57% with the full configuration.

## Rank-0 GPU timeline for the online configurations

| Two profiled microbatches | Default | Optimized |
| --- | ---: | ---: |
| Host training ranges | 13.95 s | 7.89 s |
| GPU idle across those ranges | 1,973 ms | 602 ms |
| Forward ranges | 12.46 s | 7.04 s |
| GPU idle in forward ranges | 1,001 ms | 337 ms |
| Of which inside the expert decoder | 841 ms | 89 ms |
| Of which inside vision | 84 ms | 166 ms |
| NCCL active | 4,703 ms | 438 ms |
| NCCL concurrent with other kernels | 93.94% | 45.82% |
| NCCL outside other kernels | 285 ms | 237 ms |

The baseline text ranges spent 8.80 s in the host trace, with only 10 ms
of GPU idle. Optimizing the attention path mattered more here than reducing
launch gaps. The optimized text ranges took 4.54 s. The summed CUTLASS
attention time fell to 0.30 s, with more work using the SDPA flash kernel.

The aggregate overlap fraction hides a difference between modules.
In the baseline text ranges, 99.59% of NCCL time overlapped other kernels.
In the expert decoder the fraction was 9.02%, with 841 ms of idle GPU time
in 1,046 ms of host ranges. With ZeRO-2 the optimized forward ranges
contained no NCCL kernels. The lower overall overlap percentage applies to
a much smaller set of collectives, mainly gradient all-reduces. The remaining
vision gaps grew, including a 49 ms gap in the first captured forward.

The analyzer clips device activity to the host NVTX windows. Idle excludes
kernels, copies and memsets. Overlap measures the intersection of NCCL and
other kernel intervals. The nested phase windows share time and asynchronous
work can extend beyond the launch range. The trace alone cannot attribute every
idle interval to communication or predict end-to-end savings.

## Validation after three updates

| After step 3 | Train loss | Validation loss | minADE@6 (m) |
| --- | ---: | ---: | ---: |
| Default | 0.508419444 | 0.475801885 | 0.809088367 |
| Optimized online | 0.508435468 | 0.475626111 | 0.809010371 |
| Offline KV, cold | 0.508438766 | 0.475641757 | 0.809066265 |
| Offline KV, warm | 0.508431117 | 0.475656420 | 0.808977292 |

Each of these four configurations was evaluated on all 100 clips in
held-out chunk 99. Loss used the supervised trajectory template. Generation
reloaded the exported models, used the online VLM, and drew six candidates
per clip in three pairs. Ordered dataset digests, shard assignments and
seeds matched. Each overall minADE is a clip-count-weighted mean. Intermediate
online ablations were timed without validation.

Both KV runs were within 0.000031 in validation loss and 0.000056 m in
mean minADE@6 of optimized online. These are small numerical differences.
The frozen VLM weights matched bit for bit, while the maximum absolute
difference in expert weights versus optimized online was 4.77 × 10⁻⁷.
All three updates fell inside the 4,000-step learning-rate warmup. The
largest logged learning rate was 2 × 10⁻⁷. Longer runs and multiple seeds
would be needed to assess convergence or changes in driving quality.

[Run metrics](summary.csv) · [Step metrics and sample hashes](steps.csv) ·
[Nsight windows](timeline.csv) · [Generation results by shard](trajectory.csv)

## Reproduction

Use the environment in the [Super recipe](../../README.md). The benchmark ran on
a single node with eight H20-3e GPUs (143,771 MiB per GPU), driver 580.95.05 and
local RAID storage. It used Python 3.12.16, PyTorch 2.8.0+cu128, Transformers
4.57.1, Accelerate 1.14.0, DeepSpeed 0.19.1 and Nsight Systems 2025.3.2.
We used PyTorch SDPA (`uv sync --frozen --no-install-package flash-attn`).

- Super snapshot `9aee4dca57bde7f165189d8fdb4d58643e20e76f`
- PAI snapshot `33f9bf447ed3bcb7d545ce13f4226f824214fafb`
- Inference commit `9596749e33552468f3ae70da8c237bdd0401e59a`

All rows load the same frozen VLM from the [Stage 1 H20 run](https://github.com/chenrui17/alpamayo-recipes-public/tree/cbfe697790b82919733b76f7f7f333ef1269d1b4/recipes/alpamayo2_sft/benchmark/stage1)
at update 3. Run from `recipes/alpamayo2_sft` with the recipe environment
active. Export `STAGE1_CKPT`, `MODEL_ID` (local release directory) and `PAI_DIR`
(local data with chunks 0–8 and 99). Use an empty results directory with space
for two model exports of about 67 GiB each.

The runner, report generator and Nsight analyzer are included here.
Run the five online configurations in a fresh directory.

```bash
export ROOT=/absolute/path/to/new-results
mkdir -p "$ROOT"
export STEPS=3
args=(data.train_dataset.chunk_ids=0-9 model.stage1_vlm_checkpoint_path="$STAGE1_CKPT")
OUT="$ROOT/base" VALIDATE=1 SAVE=1 bash benchmark/stage2/run.sh sft_stage2 "${args[@]}"
tweaks=(data.collator.pad_to_fixed_length=false)
OUT="$ROOT/pad" bash benchmark/stage2/run.sh sft_stage2 "${args[@]}" "${tweaks[@]}"
tweaks+=(+data.collator.expert_skip_vlm_lm_head=true)
OUT="$ROOT/skip" bash benchmark/stage2/run.sh sft_stage2 "${args[@]}" "${tweaks[@]}"
OUT="$ROOT/zero2" bash benchmark/stage2/run.sh sft_stage2 "${args[@]}" "${tweaks[@]}" \
    trainer.deepspeed=configs/deepspeed/zero2_h20.json
OUT="$ROOT/prefetch" VALIDATE=1 SAVE=1 bash benchmark/stage2/run.sh sft_stage2_h20 "${args[@]}"
```

The runner measures synchronized training windows including DataLoader startup,
fetch, backward and optimizer work. It excludes model loading, validation and
checkpoint export. The GPU metric averages `nvidia-smi` readings every 500 ms
across devices, weighted by step duration. Peak allocated memory uses the maximum
PyTorch high-water mark across ranks. The runner exports weights only. Use the
standard training command for resumable checkpoints.

Capture the timeline separately from the timed runs. The profiler shortens
gradient accumulation to four passes and captures passes 3 and 4 on rank 0.

```bash
for config in sft_stage2 sft_stage2_h20; do
    OUT="$ROOT/trace-$config"
    OUT="$OUT" SUPER_TRACE=1 STEPS=1 bash benchmark/stage2/run.sh "$config" "${args[@]}" \
        trainer.gradient_accumulation_steps=4
    nsys export --type=sqlite --output="$OUT/trace.sqlite" "$OUT/trace.nsys-rep"
    python benchmark/timeline.py "$OUT/trace.sqlite" > "$OUT/timeline.json"
    nsys stats --report cuda_gpu_kern_sum "$OUT/trace.nsys-rep"
done
```

For trajectory evaluation, run the same generation configuration on each
checkpoint. The script creates a temporary view of the exported model with the
release tokenizer and processor. It starts one independent evaluator per GPU,
without distributed parameter sharding. Shard `i` evaluates every eighth clip
starting at index `i`, with seed `42 + i`. It checks the digest of the ordered
dataset across workers and weights each shard mean by its clip count.

```bash
for run in base prefetch; do
    python benchmark/stage2/minade.py --checkpoint "$ROOT/$run/checkpoint-3" \
        --release "$MODEL_ID" --data "$PAI_DIR" --output "$ROOT/$run/trajectory"
done
```

Generate the online CSVs after evaluation, using the sampler's timezone.
The report checks sample order across ranks and validates shard assignments
and the ordered split digest before pooling the shard means.

```bash
python benchmark/stage2/report.py "$ROOT"/{base,pad,skip,zero2,prefetch} \
    --output "$ROOT/online-report"
```

For the [offline comparison](kv-cache.md#reproduce-the-performance-comparison)
reuse this run's `prefetch` checkpoint, generate both cached runs under the same
`ROOT`, then combine all seven measurements.

```bash
python benchmark/stage2/report.py "$ROOT"/{base,pad,skip,zero2,prefetch,cold,warm} \
    --cache "$KV_DIR" --output "$ROOT/combined-report"
```
