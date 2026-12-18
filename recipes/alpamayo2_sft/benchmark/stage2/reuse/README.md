# Five epochs of Super Stage 2 with offline KV

Training the expert for 20 updates on eight H20-3e GPUs took **15.80 minutes**
with a fresh KV cache and **42.41 minutes** with the optimized online VLM.
The **2.68×** speedup includes the 9.66-minute cache build. The two paths
first crossed at update 5, only **3.45 s** apart. By update 6 the gap was
107.40 s. This is one observed crossover for 897 clips on local NVMe RAID.
A larger working set, a shorter run or a new VLM checkpoint changes the tradeoff.

![Elapsed time through each update, including startup and a fresh cache build](kv-reuse.png)

## What the clock includes

| Time (s) | Online H20 | Offline KV |
| --- | ---: | ---: |
| Build all 897 records, launch to exit | — | 579.50 |
| Prepare and verify cold files | — | 18.63 |
| Model and trainer setup before data loading | 132.20 | 123.48 |
| All 20 updates including data loading | 2,412.23 | 226.54 |
| **Through the final optimizer update** | **2,544.43** | **948.15** |
| Through supervised validation, export and process exit | 2,685.01 | 1,111.38 |

Each run used the [same environment and Stage 1 checkpoint](../README.md#reproduction),
BF16, ZeRO-2, seed 42, seven cameras and four frames. Both used the same
ordered future trajectories on each rank and the same learning rates.
PAI chunks 0–8 contain 897 distinct clips. The sampler pads each epoch to
904 slots. With one clip per GPU and 32 accumulation passes, the four
updates have 256, 256, 256 and 136 slots. All four count toward elapsed
time. The separate generation runs are outside both clocks.

The fresh build occupied 1,250,068,240,863 bytes (1.25 TB). All 897 payload
CRC32 values matched the earlier v2 build used for the controlled trials.
We evicted only these new files and verified zero of 305,192,589 pages
resident before launching training. We then left the page cache alone.
The eight training processes reported 1.25 TB of physical reads in epoch 1
and under 1 MB **combined** in epochs 2–5. The host had 2 TiB of RAM.
These counters include incidental process I/O and omit separate workers
reading the small sidecars.

[Per-update cumulative times and losses](reuse.csv) ·
[Build, timing, validation and weight comparisons](reuse.json) ·
[Page residency and I/O by epoch](kv-epochs.csv)

## Repeated cold and warm trials

| Path | Launches × measured updates | Mean ± SD (s) | Median (s) | Clips/s | GPU | KV GB/s | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Optimized online | 1 × 10 | 116.99 ± 0.27 | 116.98 | 2.19 | 97.74% | — | 1.00× |
| KV cold | 3 × 10 | 15.54 ± 0.23 | 15.50 | 16.47 | 73.73% | 22.95 | 7.53× |
| KV warm | 3 × 10 | 10.38 ± 0.28 | 10.28 | 24.67 | 79.71% | 34.38 | 11.27× |

![Ten steady updates from each of three independent launches per file state](kv-steady.png)

For each trial we kept updates 2 and 3 of **every epoch**, excluding the
initial worker fill and partial batch each time. SD is the sample standard
deviation across the retained updates. The online reference is the single
five-epoch run above. The default ZeRO-3 recipe appears only in the
[three-update sweep](../README.md#three-update-performance-sweep).
The controls ran in cold/warm, warm/cold, cold/warm order. No profiled
steps, page preparation, validation or export enter these steady timings.

Before each controlled epoch, file-scoped eviction or a full reread set up
the requested state. We checked residency with `mincore` before restarting
the timer. GPU utilization is the duration-weighted mean across eight
devices sampled every 500 ms. KV GB/s counts consumed bytes including the
sidecars divided by elapsed time. Physical reads were 22.95 GB/s cold and
zero during the 30 warm updates. Cold throughput approached the
[25.85 GB/s independent read replay](../kv-cache.md#file-reads).

[Summary](steady.csv) · [Per-launch statistics](steady-runs.csv) ·
[All 160 updates, training order digests and I/O](steady-steps.csv).
The `natural` rows describe the single cold start followed by reuse.
They mix cold and warm reads and are separate from the controlled trials.

## Validation at update 20

| Path | Train loss | Validation loss | minADE@6 (m) |
| --- | ---: | ---: | ---: |
| Optimized online | 0.513114884 | 0.404660612 | 0.808972076 |
| Fresh KV with natural reuse | 0.513110775 | 0.404685467 | 0.809078436 |

Both exports used all 100 held-out clips from chunk 99 for supervised loss
and online trajectory generation. We checked the ordered split digest,
[eight disjoint shards and seeds 42–49](reuse-shards.csv). Each clip had six
candidates in three pairs. Weighting the shard means by clip count gives
a **+0.106 mm** difference in mean minADE@6. The loss difference was
**+0.00002486**. Logged step losses agreed within 0.0001 at four decimals.

All 33,396,711,664 frozen VLM parameters matched bit for bit. Of the
2,417,222,692 expert parameters, 3,326,463 differed, with maximum absolute
difference 3.05 × 10⁻⁵. The largest logged learning rate was 1.9 × 10⁻⁶.
These 20 updates with one seed are within the 4,000-step warmup. They
measure early numerical agreement and cannot establish convergence parity.

## Nsight Systems

![Cold and warm reader threads, CRC32, copies, expert compute, NCCL and idle time](kv-nsys.png)

Each separate rank-0 trace spans the second update, from just before
fetch to CUDA synchronization after the optimizer. Both include 32
microbatches and 32 large host-to-device copies (44.59 GB per rank).
These windows include profiling overhead. Use the repeated trials for
speedups. The [trace metrics](kv-nsys.csv) distinguish the NVTX window
from the wider callback interval, which also includes profiler startup.
The callback logs supply the full step time and process read counters.
The large-copy count and volume use H2D copies of at least 1 GB.

| Rank-0 metric | Cold | Warm |
| --- | ---: | ---: |
| Captured update | 14.41 s | 12.32 s |
| Mean read including allocation, per prefix | 849 ms | 411 ms |
| Mean CRC32, per prefix | 328 ms | 354 ms |
| GPU idle | 5.10 s | 4.60 s |
| GPU idle while the host acquires a prefix | 1.19 s | 0.63 s |
| H2D time overlapping compute | 28.15% | 45.94% |
| NCCL time overlapping compute | 46.08% | 63.55% |
| NCCL time outside compute | 1.74 s | 0.37 s |

Three readers run concurrently. Their CPU durations cannot be summed to
predict wall time. Warm pages shortened reads, while CRC32 still took
about a third of a second per prefix. The first prefix alone accounted
for 0.62 s of the 0.63 s of warm GPU idle during acquisition. Both traces
had about 2.66 s of idle gaps shorter than 100 µs in aggregate. The rank-0
trace alone cannot attribute the change in collective duration to any
individual rank. Idle excludes kernels, copies and memsets. Overlap uses
the intersection of interval unions with non-NCCL kernels.

## Reproduce

Run from `recipes/alpamayo2_sft` with the [benchmark environment](../README.md#reproduction).
Export `MODEL_ID`, `STAGE1_CKPT`, `PAI_DIR`, a new results directory `ROOT`
and a new, private `KV_DIR` on fast storage. Allow space for 1.25 TB of
prefixes and two model exports. The warm controls need `numactl` and enough
reclaimable memory for the cache. Keep the host clock and timezone fixed.

```bash
set -euo pipefail
umask 077
mkdir -p "$ROOT"
test ! -e "$KV_DIR"
unset SUPER_TRACE KV_TRACE KV_WARM_FROM KV_EPOCH_STATE
export STEPS=20
bench=benchmark/stage2
common=(data.train_dataset.chunk_ids=0-9 "model.stage1_vlm_checkpoint_path=$STAGE1_CKPT")
cached=("${common[@]}" "expert_cache_dir=$KV_DIR")

date +%s.%N > "$ROOT/online-1.start"
OUT="$ROOT/online-1" VALIDATE=1 SAVE=1 bash "$bench/run.sh" sft_stage2_h20 "${common[@]}"
date +%s.%N > "$ROOT/online-1.end"

date +%s.%N > "$ROOT/build.start"
torchrun --standalone --nproc_per_node=8 -m alpamayo2_sft.precompute_expert_kv \
    "model.pretrained_model_name_or_path=$MODEL_ID" "data.train_dataset.local_dir=$PAI_DIR" \
    "data.val_dataset.local_dir=$PAI_DIR" "${cached[@]}" "hydra.run.dir=$ROOT/build-hydra"
date +%s.%N > "$ROOT/build.end"
python "$bench/kv_io.py" "$KV_DIR" cold > "$ROOT/natural-cold.json"
date +%s.%N > "$ROOT/natural-1.start"
OUT="$ROOT/natural-1" VALIDATE=1 SAVE=1 bash "$bench/run.sh" sft_stage2_h20_kv "${cached[@]}"
date +%s.%N > "$ROOT/natural-1.end"

for run in online-1 natural-1; do
    python "$bench/minade.py" --checkpoint "$ROOT/$run/checkpoint-20" \
        --release "$MODEL_ID" --data "$PAI_DIR" --output "$ROOT/$run/trajectory"
done
# Exit 1 means the checkpoint comparison detected differing values.
CUDA_VISIBLE_DEVICES="" python "$bench/compare_kv.py" "$ROOT/online-1/checkpoint-20" \
    "$ROOT/natural-1/checkpoint-20" > "$ROOT/weights.json" || test "$?" -eq 1
python -m json.tool "$ROOT/weights.json"

for run in cold-1 warm-1 warm-2 cold-2 cold-3 warm-3; do
    KV_EPOCH_STATE="${run%-*}" OUT="$ROOT/$run" \
        bash "$bench/run.sh" sft_stage2_h20_kv "${cached[@]}"
done
python "$bench/reuse_report.py" "$ROOT" --cache "$KV_DIR" --output "$ROOT/tables"

for mode in cold warm; do
    trace="$ROOT/trace-$mode"
    SUPER_TRACE=1 KV_TRACE=1 KV_EPOCH_STATE="$mode" STEPS=2 OUT="$trace" \
        bash "$bench/run.sh" sft_stage2_h20_kv "${cached[@]}"
    nsys export --type=sqlite --output="$trace/trace.sqlite" "$trace/trace.nsys-rep"
    python benchmark/kv_timeline.py "$trace/trace.sqlite" > "$trace/timeline.json"
done
```

The commands reuse the newly built cache for the controlled trials. To
replicate the cross-build check, retain a second v2 build and compare the
`crc32` tensor in each matching sidecar. The reader also verifies the CRC
against the payload on each use. See [cache validity and privacy](../kv-cache.md#build-and-reuse).
