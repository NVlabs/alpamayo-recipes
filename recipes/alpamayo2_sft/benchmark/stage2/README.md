# Super Stage 2 on eight H20-3e GPUs

The opt-in `sft_stage2_h20` configuration trained on 768 PAI clips in **421.35 s**.
The default `sft_stage2` configuration took **791.41 s** for the same updates.
This gives **1.88× throughput** including the initial DataLoader fill. Updates
2 and 3 averaged 116.60 s versus 255.16 s (2.19×). Peak allocated memory grew
from 24.99 to 78.85 GiB per GPU.

For repeated expert training with a frozen VLM, see the [offline KV
measurements](kv-cache.md). On the same 768 clips, cold reads took 48.03 s
and warm reads took 35.15 s after a one-time 568.07 s cache build for all
897 training clips.

![Training throughput and individual update times](performance.png)

| Cumulative change | Training (s) | Clips/s | Change | Steps 2–3 mean (s) | Mean GPU | Peak allocated (GiB/GPU) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 791.41 | 0.9704 | — | 255.16 | 77.86% | 24.99 |
| Dynamic padding | 624.92 | 1.2290 | +26.64% | 200.15 | 71.27% | 24.30 |
| Skip frozen VLM vocabulary projection | 622.80 | 1.2331 | +0.34% | 199.31 | 71.68% | 22.72 |
| ZeRO-2 | 511.39 | 1.5018 | +21.79% | 163.46 | 68.30% | 78.85 |
| Nine prefetched batches per worker | 421.35 | 1.8227 | +21.37% | 116.60 | 81.15% | 78.85 |

Change is throughput relative to the preceding row. All five runs used the same
frozen Stage 1 VLM, seven cameras × four frames, BF16, seed 42, one clip per
device and 32 accumulation passes for a global batch of 256. The trainer drew
three full updates from chunks 0–8. The per-update multisets of future trajectory
hashes matched across runs, with 768 distinct trajectories in total.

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

## Rank-0 GPU timeline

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

## Validation and limits

| After step 3 | Trainer train_loss | Chunk 99 eval_loss | Chunk 99 minADE@6 (m) |
| --- | ---: | ---: | ---: |
| Default | 0.508419 | 0.475802 | 0.809088 |
| Optimized | 0.508435 | 0.475626 | 0.809010 |

Loss evaluation used the supervised trajectory template on the 100 held-out
clips in chunk 99. We also reloaded each exported checkpoint and used the
standard generation template and sampler on all 100 clips. Each clip had six
candidate trajectories generated in groups of two. The two runs used identical
ordered clip lists, shards and sampling seeds. The absolute difference in
minADE was 0.000078 m.

The frozen VLM tensors in both exports were bitwise identical to the Stage 1
input. The maximum absolute difference between the two exported expert weights
was 4.77 × 10⁻⁷. We ran each training configuration once. The three updates
fall inside the default 4,000-step warmup, with a maximum logged learning rate
of 2 × 10⁻⁷. This comparison checks early numerical behavior. Longer runs and
multiple seeds are needed to assess convergence or a change in driving quality.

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

The training configuration can be used independently. For instrumentation,
use the [shared benchmark runner](https://github.com/chenrui17/alpamayo-recipes-public/tree/cbfe697790b82919733b76f7f7f333ef1269d1b4/recipes/alpamayo2_sft/benchmark).
If it is absent from your checkout, extract those four scripts first.

```bash
if [[ ! -f benchmark/run.sh ]]; then
    rev=cbfe697790b82919733b76f7f7f333ef1269d1b4
    git fetch https://github.com/chenrui17/alpamayo-recipes-public.git "$rev"
    git archive "$rev" benchmark/{train.py,summary.py,timeline.py,run.sh} | tar -x
fi
export ROOT=/absolute/path/to/new-results
mkdir -p "$ROOT"
export STEPS=3
args=(data.train_dataset.chunk_ids=0-9 model.stage1_vlm_checkpoint_path="$STAGE1_CKPT")
OUT="$ROOT/base" VALIDATE=1 SAVE=1 bash benchmark/run.sh sft_stage2 "${args[@]}"
tweaks=(data.collator.pad_to_fixed_length=false)
OUT="$ROOT/pad" bash benchmark/run.sh sft_stage2 "${args[@]}" "${tweaks[@]}"
tweaks+=(+data.collator.expert_skip_vlm_lm_head=true)
OUT="$ROOT/skip" bash benchmark/run.sh sft_stage2 "${args[@]}" "${tweaks[@]}"
OUT="$ROOT/zero2" bash benchmark/run.sh sft_stage2 "${args[@]}" "${tweaks[@]}" \
    trainer.deepspeed=configs/deepspeed/zero2_h20.json
OUT="$ROOT/prefetch" VALIDATE=1 SAVE=1 bash benchmark/run.sh sft_stage2_h20 "${args[@]}"
for run in base pad skip zero2 prefetch; do
    python benchmark/summary.py "$ROOT/$run"
done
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
    export OUT="$ROOT/trace-$config"
    SUPER_TRACE=1 STEPS=1 bash benchmark/run.sh "$config" "${args[@]}" \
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
