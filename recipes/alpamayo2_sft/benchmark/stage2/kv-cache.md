# Offline Stage 2 expert prefixes

Use `sft_stage2_h20_kv` to reuse a frozen Stage 1 VLM across multiple expert
updates. The standard online H20 and default recipes remain unchanged. Scope
is a deterministic supervised trajectory template with a fixed keyframe,
BF16 and one training example per device. Images and future labels must not
be randomized across epochs. Keep both the source data and the checkpoint
immutable for the lifetime of a cache.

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
At this length 897 clips require approximately 1.14 TiB of file contents.
The physical disk allocation may differ. Divide the total requested bytes
by the target training time to estimate the read bandwidth needed. This
excludes filesystem overhead and does not measure storage throughput.

Each rank reads only small sidecars into the Trainer accumulation group.
A bounded queue reads three prefixes ahead, checks CRC32 and stages transfers
on a CUDA stream. The expert consumes a fresh DynamicCache on each forward,
including repeated access to the same example. Diffusion noise and timesteps
are sampled at training time. Validation and generation still run the VLM.
The VLM stays in the exported checkpoint.

## Correctness results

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

Separately, 169 prefixes written by the H20 precomputation passed shape,
length and CRC32 checks. Three source clips were checked for exact FP32
trajectory, mask and crop consistency. The 897-clip cache remains partial.
The CPU numeric comparison does not compare CUDA and CPU kernels or
establish full-split or distributed training equivalence.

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

## CPU correctness check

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
