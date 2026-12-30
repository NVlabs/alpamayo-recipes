# Measuring Super SFT on eight H20-3e GPUs

Run these commands from `recipes/alpamayo2_sft` with the recipe environment active.
Use a local, complete release snapshot in `MODEL_ID` and a local PAI root in `PAI_DIR`.
Export both variables. The [results](stage1/README.md) specify revisions and hardware.
Use seven cameras and egomotion as in the [data instructions](../README.md#prepare-pai-chunks-099).
Only chunks 0–2 and 99 are needed for this Stage 1 sweep. Use fast local storage and
allow about 67 GiB for each exported model. The runner uses a single node, GPUs 0–7,
`nvidia-smi` and optionally Nsight Systems.

## Stage 1 sweep

```bash
export ROOT=/absolute/path/to/new-results
mkdir -p "$ROOT"
export STEPS=3
args=(data.train_dataset.chunk_ids=0-3)
OUT="$ROOT/base" VALIDATE=1 bash benchmark/run.sh sft_stage1 "${args[@]}"
args+=(data.collator.pad_to_fixed_length=false)
OUT="$ROOT/pad" bash benchmark/run.sh sft_stage1 "${args[@]}"
args+=(+model.trim_prefix_logits=true)
OUT="$ROOT/head" bash benchmark/run.sh sft_stage1 "${args[@]}"
args+=(+model.keep_last_text_layers=12)
OUT="$ROOT/layers" VALIDATE=1 SAVE=1 bash benchmark/run.sh sft_stage1 "${args[@]}"
OUT="$ROOT/prefetch" VALIDATE=1 SAVE=1 bash benchmark/run.sh sft_stage1_h20 data.train_dataset.chunk_ids=0-3
for run in base pad head layers prefetch; do
    python benchmark/summary.py "$ROOT/$run"
done
```

`VALIDATE=1` selects supervised validation inputs and evaluates loss once after the
last training step. `SAVE=1` exports model weights only. Use the normal recipe for
resumable checkpoints. Logging is per update. The training budget stays inside the
default 4,000-step warmup. For general use, leave the original schedule in place.

## Timing and sample checks

The trainer reads an entire gradient accumulation group before the step-begin callback.
The meter starts at train-begin after a barrier and CUDA synchronization, then uses
successive synchronized step ends on rank 0. It includes iterator startup, batch
fetch, host-to-device transfer, optimizer work and logging between updates. Evaluation,
export and model initialization are outside these windows. Run the summarizer in the
same timezone as the sampler. It averages half-second GPU utilization readings per
device and then across all eight. Weight step averages by elapsed time for the run.
Peak allocated memory is the maximum PyTorch high-water mark across ranks, not
the amount reserved by the caching allocator.

Compare `poses_sha256` in `steps.csv` at each update. This hashes the sorted multiset
of per-sample FP32 future XYZ hashes from all ranks, including sampler padding.
It checks trajectory membership, not image bytes or ordering within the update.
Use the dataset size divided by the sum of step times for a single complete epoch.
Do not count padded positions as new clips. In the Stage 1 sweep only step 2 is
a full update after the cold first step.

## Nsight Systems

Profile separately. Shorten the group to four microbatches and capture the third
and fourth on rank 0. The last one includes gradient synchronization at the update
boundary. Use the full accumulation runs above for timing and loader stalls.

```bash
for config in sft_stage1 sft_stage1_h20; do
    export OUT="$ROOT/trace-$config"
    SUPER_TRACE=1 STEPS=1 bash benchmark/run.sh "$config" \
        data.train_dataset.chunk_ids=0-3 trainer.gradient_accumulation_steps=4
    nsys export --type=sqlite --output="$OUT/trace.sqlite" "$OUT/trace.nsys-rep"
    python benchmark/timeline.py "$OUT/trace.sqlite" > "$OUT/timeline.json"
    nsys stats --report cuda_gpu_kern_sum "$OUT/trace.nsys-rep"
done
```

The analyzer clips GPU activity to host NVTX windows. It intersects the union of
NCCL kernel intervals with the union of other kernels. Idle time excludes kernels,
copies and memsets. Phase windows are nested, and asynchronous kernels may outlive
the host range that launched them. Do not sum nested rows or treat overlap as a
measure of communication cost saved.
