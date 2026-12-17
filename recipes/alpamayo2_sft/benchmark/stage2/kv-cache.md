# Offline Stage 2 expert prefixes

Use `sft_stage2_h20_kv` to reuse a frozen Stage 1 VLM across multiple expert
updates. The standard online H20 and default recipes remain unchanged. Scope
is a deterministic supervised trajectory template with a fixed keyframe,
native DeepSpeed BF16, ZeRO-2 and one training example per device. Keep
images and future labels deterministic across epochs. Keep both the source
data and the checkpoint immutable for the lifetime of a cache.

For the measured cost of starting from an empty directory, see the
[five-epoch benchmark](reuse/README.md). It includes the full build, a cold
start, natural reuse, repeated cold/warm trials, an Nsight timeline and
validation after 20 updates.

## Three-update training results

With the cache already built, training on 768 clips took **48.03 s from cold
storage** and **35.15 s from the Linux page cache**. The [optimized online
run](README.md) took 421.35 s on the same node. Each configuration ran once.
The online measurement comes from the preceding Stage 2 experiment.

![Three-update training time and steady update time with online and cached prefixes](kv-performance.png)

| Training path | All 3 updates (s) | Speedup | Clips/s | Mean GPU | Steps 2–3 (s/update) | Steps 2–3 speedup | Steps 2–3 GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online H20 | 421.35 | 1.00× | 1.82 | 81.15% | 116.60 | 1.00× | 97.57% |
| KV cold | 48.03 | 8.77× | 15.99 | 63.54% | 15.04 | 7.75× | 64.55% |
| KV warm | 35.15 | 11.99× | 21.85 | 69.77% | 10.55 | 11.05× | 78.40% |

All runs used the same Stage 1 checkpoint, 8 H20-3e GPUs, BF16, ZeRO-2,
seed 42 and 32 microbatches per rank per update. The ordered future-trajectory
hashes matched on every rank for all 768 distinct training examples. Peak
PyTorch allocation per GPU was 78.85 GiB online and 78.55 GiB with KV.
Timings include the initial DataLoader fill, reads, checksum verification,
copies, expert forward and backward, synchronization and optimizer work.
They exclude model startup, cache creation, explicit page preparation,
validation and export. GPU utilization is sampled every 500 ms and weighted
by update duration. Each average after startup covers only two updates.

### Cost of reuse

The writer used all 8 GPUs to generate 897 records for chunks 0–8. The command
took **568.07 s** from launch to exit, including 486.33 s of computation and
writes. File contents totaled 1,250,068,240,863 bytes (1.137 TiB). Each clip
occupied 1,393,610,079 bytes including the sidecar. Rebuilding for one cold
three-update run would take 616.10 s for preparation and training combined.
That projection excludes other startup, teardown and evaluation costs.
The separate [five-epoch run](reuse/README.md) measured a new build at
579.50 s and included both model launches and the repeated DataLoader fills.
Its first crossover was at the start of epoch 2 (update 5).

### File reads

The measured working set comprised 768 records totaling 1,070,292,540,672
bytes. Rates below use decimal GB/s across the node. The volume is a local
RAID 0 of four NVMe devices. Cold refers to the Linux page cache. No global
cache flush or NVMe controller reset was used.

| Measurement | Cold (GB/s) | Warm (GB/s) |
| --- | ---: | ---: |
| 1 process, 8 threads, 8 MiB reads | 9.71 | 42.26 |
| 1 process, 24 threads, 8 MiB reads | 9.70 | 76.07 |
| 8 processes × 3 threads, whole-prefix reads | 25.85 | 61.62 |
| Training, KV bytes divided by all 3 updates | 22.28 | 30.45 |
| Training, KV bytes divided by updates 2–3 | 23.73 | 33.81 |

The replays use the same per-rank sample lists and include both files per
sample. They exclude CRC32, CUDA transfers and training. With three readers,
successive samples from each list are assigned to alternating threads.
The single-process runs interleave memory across NUMA nodes. The eight-process
run uses the default memory policy and reusable, unpinned whole-prefix
buffers. It measures elapsed time from the first reader start to the last
reader completion. It matches the training process and thread counts and
read sizes. The tests differ in several variables, so the rate difference
cannot be attributed to concurrency alone. Training additionally pins
buffers and overlaps reads with copies and compute. Its effective rate is
the volume of KV data consumed per second of training.

The cold run consumed 23.73 GB/s on updates 2–3, about 92% of the
eight-process replay rate. Matching the warm rate at 10.55 s/update would
require 33.81 GB/s, above the measured cold bandwidth. This is consistent
with the cold path waiting for storage. The hot path had more read headroom
and still paid for CRC32, host-to-device copies and the expert update.

Before cold training, file-scoped `POSIX_FADV_DONTNEED` and `mincore`
verified zero resident pages out of 305,192,589 across all records. Before
warm training, the runner reread the working set after model initialization
and verified all 261,302,016 pages resident before starting the clock.
Summing Linux `/proc/self/io` counters over the eight training processes
gave 1,070,258,323,456 physical bytes cold and 978,944 bytes warm. Warm
updates 2–3 read zero physical bytes. These counters include other process
I/O and exclude separate DataLoader workers that load the small sidecars.
The eight-process replay read 1,070,293,057,536 physical bytes cold
and 0 warm.

### Numerical results

| Path | Trainer train_loss | Full eval_loss | Full minADE@6 (m) | Δ minADE@6 (m) |
| --- | ---: | ---: | ---: | ---: |
| Online H20 | 0.508435468 | 0.475626111 | 0.809010371 | — |
| KV cold | 0.508438766 | 0.475641757 | 0.809066265 | +0.000055894 |
| KV warm | 0.508431117 | 0.475656420 | 0.808977292 | -0.000033079 |

The three configurations logged the same four-decimal update losses
(0.4931, 0.5501, 0.4821). At full precision, the two cached runs differed
from online by +0.000015646 and +0.000030309 in validation loss. Both
cached runs used exactly the same KV files and sample order. Their final
weights and metrics differ slightly from each other as well.
Across all 1,782 tensors, the 33,396,711,664 frozen VLM parameters were
bitwise identical. Of the 2,417,222,692 expert parameters, 89,333 (cold)
and 89,119 (warm) differed from the online run. The maximum absolute
weight difference was 4.77 × 10⁻⁷ for all three pairs.

Loss used supervised trajectories on the complete 100-clip validation split
(chunk 99). Each exported checkpoint was evaluated with the stock online
VLM and trajectory generation template on all 100 clips. Each clip had
six samples generated in three pairs. We checked the ordered dataset digest,
the eight disjoint strided shards and seeds 42–49 against the online run.
The overall minADE is weighted by the number of clips in each shard.
The warm evaluation was interrupted after one complete shard. We retained
its 12 scores as a shard mean and reran the other seven shards from their
original seeds, saving progress per clip. The cold evaluation ran in full.
The largest absolute change in a shard mean versus online was 1.04 mm
or less for either checkpoint.

These are early-training checks within the 4,000-step warmup. The highest
logged learning rate was 2 × 10⁻⁷. They do not establish long-run convergence
or statistical equivalence.

**Precision check.** The original writer loaded BF16 weights but left
the vision and text RoPE frequency buffers in FP32. DeepSpeed converts
the entire module to BF16. With eight real examples, one per GPU, this
difference changed 4,989,633,135 of 5,574,230,016 KV values. Changing
autocast alone left the differences unchanged. After matching the module
cast, all 5,574,230,016 values matched the online forward exactly. Version
2 of the fingerprint rejects the original cache. All reported performance
and distributed quality results use a fresh version 2 build.

[Per-update times and pose digests](steps.csv) ·
[Full-precision metrics, I/O counters and generation shards](kv-results.json)

## What is stored

The writer uses the same trajectory fusion and VLM entry point as online
expert training. It crops K and V **through the future-start token** and
drops subsequent positions. This is important because the teacher-forced
input contains future trajectory tokens. Each example has two private files.

- `<index>.bf16` contains contiguous BF16 K/V in layer, key/value, batch,
  KV head, prefix position and head dimension order.
- `<index>.safetensors` contains the mask, RoPE deltas, label mask, FP32
  trajectory tensors, KV shape and CRC32. It is published after the payload
  has been written. Training verifies file length and checksum before use.

On the seven-camera, four-frame Super inputs checked here, each sample had
64 layers × 2 × 1 × 8 KV heads × 5,316 positions × 128 values × 2 bytes.
The payload occupied 1,393,557,504 bytes and the sidecar 52,575 bytes.
Disk allocation can be slightly higher due to filesystem block rounding.

Each rank reads only small sidecars into the Trainer accumulation group.
A bounded queue reads three prefixes ahead, checks CRC32 and stages transfers
on a CUDA stream. The expert consumes a fresh DynamicCache on each forward,
including repeated access to the same example. Diffusion noise and timesteps
are sampled at training time. Validation and generation still run the VLM.
The VLM stays in the exported checkpoint.

## Isolated CPU check

[Recorded checks](kv-correctness.json) used the released Super model with the
Stage 1 H20 VLM at update 3, BF16, seed 42 and a temporary CPU-generated
prefix. The numerical comparison used one real training clip from chunks 0–8
and one distinct held-out clip from chunk 99.

| CPU check | Online | Cached |
| --- | ---: | ---: |
| Training loss | 0.28782257437705994 | 0.28782257437705994 |
| minADE@6 after one AdamW update (m) | 0.5326876640319824 | 0.5326876640319824 |

Both paths returned equal training predictions and all 717 gradient tensors
matched exactly. The two experts also had identical parameters after one
AdamW step at 4e-4 with gradient clipping at 1.0. This deliberately exercises
an update with a nonzero learning rate. It does not reproduce the distributed
warmup schedule. The six trajectories generated in three pairs were
elementwise equal. Both evaluations used the original online VLM.

## Build and reuse

From `recipes/alpamayo2_sft`, activate the recipe environment and export
`MODEL_ID` (local release snapshot), `STAGE1_CKPT` (local Stage 1 export),
`PAI_DIR` and `KV_DIR` (writable, private cache directory). The cache has
the same data handling requirements as the original driving data.
For a single host, launch one writer per GPU. Rerun the same precomputation
command to resume an interrupted build.

```bash
args=(
  "model.pretrained_model_name_or_path=$MODEL_ID"
  "model.stage1_vlm_checkpoint_path=$STAGE1_CKPT"
  "data.train_dataset.local_dir=$PAI_DIR"
  "data.val_dataset.local_dir=$PAI_DIR"
  "data.train_dataset.chunk_ids=0-9"
  "expert_cache_dir=$KV_DIR"
)
torchrun --standalone --nproc_per_node=8 -m alpamayo2_sft.precompute_expert_kv \
    "${args[@]}"
torchrun --standalone --nproc_per_node=8 -m alpamayo2_sft.train_hf \
    --config-path pkg://alpamayo2_sft/configs --config-name sft_stage2_h20_kv \
    "${args[@]}" paths.output_dir=./outputs/stage2_h20_kv
```

Use a different directory for another checkpoint, dataset split, preprocessing
or tokenizer. The fingerprint checks configuration, ordered clip IDs and
file metadata for local weights, model assets and the clip index. It does
not hash video contents. Rebuild after in-place data edits or changes to
the preprocessing code. Run only one writer job per directory. Missing
or truncated payloads can be regenerated. A CRC failure requires rebuilding
the affected record or using a new directory. An interrupted first build
has no completed manifest, so it cannot be used as a full training set.

### Precision and checkpoint resume

Keep `model.dtype=bfloat16`, `trainer.bf16=true` and the supplied ZeRO-2
configuration for both commands. The writer casts the full VLM to BF16,
including its nonpersistent RoPE buffers. Turning off DeepSpeed can leave
those buffers in FP32 even under BF16 autocast. Both paths check the
DeepSpeed JSON before accepting a v2 fingerprint. Existing v2 caches
from the supported configuration remain valid.

Each resumable offline checkpoint records the validated cache fingerprint
in `expert_kv_fingerprint`. To resume, repeat the training command with
`trainer.resume_from_checkpoint=/path/to/checkpoint-N` or use
`trainer.resume_from_checkpoint=true` to select the latest checkpoint in
the output directory. Each rank checks the fingerprint before loading any
checkpoint weights, including the frozen VLM. Keep the checkpoint intact.
Missing or mismatched fingerprints stop offline resume. This includes
older checkpoints, online runs and the benchmark's weights-only exports.
Start a fresh offline run with a matching cache in those cases.

## Reproduce the performance comparison

Use the [Stage 2 environment and benchmark runner](README.md#reproduction).
The included runner records Linux process I/O counters and the ordered
cache indices. The warm run needs `numactl` and enough reclaimable host RAM
for the working set and model. This node had 2 TiB of RAM. Run the writer
above first. If you have already run the online comparison, keep the same
`ROOT` and reuse its `prefetch` run, including the trajectory evaluation.
Otherwise start with a new directory and run the online reference below.

```bash
export KV_DIR  # Use the same absolute path as the writer.
: "${ROOT:?Set ROOT to a new directory or the online comparison directory}"
mkdir -p -m 700 "$ROOT"
export STEPS=3
KV_IO="$PWD/benchmark/stage2/kv_io.py"
common=(data.train_dataset.chunk_ids=0-9 "model.stage1_vlm_checkpoint_path=$STAGE1_CKPT")
if [[ ! -d "$ROOT/prefetch" ]]; then
    OUT="$ROOT/prefetch" VALIDATE=1 SAVE=1 bash benchmark/stage2/run.sh \
        sft_stage2_h20 "${common[@]}"
fi
python "$KV_IO" "$KV_DIR" cold > "$ROOT/cold-state.json"
OUT="$ROOT/cold" VALIDATE=1 SAVE=1 bash benchmark/stage2/run.sh sft_stage2_h20_kv \
    "${common[@]}" "expert_cache_dir=$KV_DIR"
KV_WARM_FROM="$ROOT/cold" OUT="$ROOT/warm" VALIDATE=1 SAVE=1 \
    bash benchmark/stage2/run.sh sft_stage2_h20_kv "${common[@]}" "expert_cache_dir=$KV_DIR"

for readers in 1 3; do
    for mode in cold warm; do
        numactl --interleave=all python "$KV_IO" "$KV_DIR" "$mode" \
            --replay "$ROOT/cold" --readers-per-rank "$readers"
    done
done
for mode in cold warm; do
    python "$KV_IO" "$KV_DIR" "$mode" --replay "$ROOT/cold" \
        --readers-per-rank 3 --rank-processes
done
```

Run the standard generation evaluator on each export. Comparing the sharded
safetensors checks exact equality. The comparison prints pairwise differences
by argument index and exits with status 1 when any tensor differs.

```bash
for run in prefetch cold warm; do
    if [[ $run == prefetch && -d "$ROOT/prefetch/trajectory" ]]; then continue; fi
    python benchmark/stage2/minade.py --checkpoint "$ROOT/$run/checkpoint-3" \
        --release "$MODEL_ID" --data "$PAI_DIR" --output "$ROOT/$run/trajectory"
done
python benchmark/stage2/report.py "$ROOT"/{prefetch,cold,warm} \
    --cache "$KV_DIR" --output "$ROOT/kv-report"
CUDA_VISIBLE_DEVICES="" python benchmark/stage2/compare_kv.py \
    "$ROOT/prefetch/checkpoint-3" "$ROOT/cold/checkpoint-3" "$ROOT/warm/checkpoint-3"
```

## Run the CPU check

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_expert_kv.py
CUDA_VISIBLE_DEVICES="" python benchmark/stage2/check_expert_kv.py \
    --release "$MODEL_ID" --stage1 "$STAGE1_CKPT" --data "$PAI_DIR" --minade
```

The second check uses the full model and requires substantial system memory.
It creates a temporary one-example cache on CPU, resets the sampling seed
for each forward and compares predictions, loss, gradients and parameters
after a nonzero AdamW update. With `--minade` it generates six candidates
in pairs on one held-out example for each updated expert. This is an
isolated correctness check. It does not establish distributed numerical
parity, full validation quality or throughput.
