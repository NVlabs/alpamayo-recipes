# Alpamayo 2 Edge joint SFT on eight H20 GPUs

This directory contains an optional training profile and single-node experiments for the
trajectory-only PAI task. Every benchmark reads PAI through the training DataLoader.
The [measured results](results/20261215/README.md) separate steady-state throughput,
three-epoch throughput, profiling and numerical checks.

## Set up and train

Follow the [recipe setup](../README.md) for the pinned training and inference packages,
the released model and prepared PAI data. Run the following commands in the recipe
directory with the recipe environment active. Set `MODEL_DIR` and `PAI_DIR` to local
directories. The chunk ranges in `sft_base.yaml` exclude their upper bounds,
selecting 729–743 for training and 1134–1144 for validation. Choose a fresh
output directory outside your checkout.

```bash
export OUT="$HOME/edge-h20-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
torchrun --standalone --nproc_per_node=8 -m alpamayo2edge_sft.train_hf \
  --config-path pkg://alpamayo2edge_sft/configs --config-name sft_joint_h20 \
  model.pretrained_model_name_or_path="$MODEL_DIR" \
  data.train_dataset.local_dir="$PAI_DIR" data.val_dataset.local_dir="$PAI_DIR" \
  paths.output_dir="$OUT/training" hydra.run.dir="$OUT/hydra"
```

This command retains the standard initial and epoch evaluations and epoch checkpoints.
The training-only timings below disable them. The optimized profile reached about
96.07 GiB per GPU by NVML during training. Budget additional memory for evaluation,
checkpointing, longer prompts, pinned host buffers and worker processes. It uses 64
workers on the host. Allow space for nine buffered CPU microbatches per rank and
normal prefetch queues. Use the stock `sft_joint` recipe to restore all defaults.

### What changes

| Area | Mechanism and limits |
| --- | --- |
| ZeRO-3 persistence | The optional [persistence config](../configs/deepspeed/zero3_persistent.json) raises the per-parameter and model persistence thresholds to 1B and 3B elements. More parameters can stay resident at the cost of memory. |
| ZeRO-3 expert Leaf | The [Leaf config](../configs/deepspeed/zero3_persistent_leaf28.json) adds exactly the 28 `expert.expert.layers.N` modules. DeepSpeed gathers each block's descendants together. The runner verifies the active Leaf set on every rank. |
| Vision SDPA | [Group equal-length frames](../models/vision_grouped_sdpa.py) into separate batch rows for scaled dot-product attention. Restore the original packed order before projection. Scope the plan to one encoder call and bind methods only on the selected model. Evaluation, nonzero dropout, unprofitable grouping and unsupported attention paths use the native implementation. |
| Microbatch and accumulation | Keep eight samples per rank per optimizer update with 1×8, 2×4 or 4×2. Larger microbatches use more activation memory. |
| ZeRO-2 | The [stage 2 config](../configs/deepspeed/zero2.json) keeps weights replicated, shards gradients and optimizer states, and uses FP32 communication. The automatic gradient norm policy resolves to the engine on ZeRO-2 and to `fsdp_fp32` on ZeRO-3. The two ZeRO-3 options do not apply to ZeRO-2. |
| Joint preprocessing | [Cache the mRoPE layout](../models/joint_preprocessing.py) only for matching modality, mask, grid and tensor metadata. Fit dense, compatible trajectories once and share the unquantized FP32 actions with the expert. Keep paired Cholesky factors on CPU. Unsupported inputs retain native processing. |
| Data loading | Compare 4, 6 and 8 workers per rank. Test persistent workers separately. The selected profile uses 8 non-persistent workers per rank. |
| Epoch prefetch | [Drain the last nine CPU microbatches](../epoch_prefetch.py) into a queue. Create a private sampler and epoch snapshot for the following epoch, retaining Accelerate sharding and padding. Overlap worker retirement and startup with training via one background thread and forkserver. |

The H20 profile uses ZeRO-2, MB4/GAS2, grouped vision SDPA, both preprocessing
options and asynchronous prefetch. Override fields already present in the profile
without Hydra's `+` prefix. Set `trainer.async_epoch_handoff=false` for synchronous
prefetch. Also set `trainer.cross_epoch_prefetch_batches=0` to disable prefetch.
Use a full epoch schedule, ordered multiprocess loading, the PAI dataset and
Accelerate's seedable sampler. Async handoff requires forkserver and serializable
CPU inputs. Mid-epoch resume, partial epochs, custom worker-local randomness and
other datasets have not been validated for this mode. Avoid enabling it for those cases.

## Reproduce measurements

The scripts run from this source checkout. They require Linux, eight idle GPUs,
`nvidia-smi` and the active recipe Python environment. The runner checks availability
before each job and refuses to reuse an output directory. Use a dedicated single-node
allocation. The fixed 69-update schedule assumes 1,443 training examples per epoch,
a global batch of 64, BF16 and seed 42. The runner stops via a callback, preserving
the original scheduler budget. Run one case at a time and check `train.log` on failure.

Accelerate pads to a distributed microbatch. Each epoch has 22 full updates and
one final update with 40, 48 or 64 slots for microbatches of 1, 2 or 4, respectively.
Use 4,329 effective examples for the three-epoch comparison. The corresponding
processed counts including padding are 4,344, 4,368 and 4,416.

### Cumulative experiment

The numbered profiles reproduce the complete [training and validation sweep](results/20261215/README.md).
Every run starts from the same released weights. The configuration changes
accumulate in order, except that both 03 and 04 start from 02. The stage-2
configuration replaces the stage-3 persistence and Leaf settings. Allow about
70 GiB of local storage for the 14 final models plus space for logs and temporary files.

```bash
set -e
cases=(00_stock 01_w6 02_w8 03_persistent 04_prefetch 05_handoff
       06_resident 07_vision 08_mb2 09_leaf 10_mb4 11_zero2 12_rope 13_final)
for case_id in "${cases[@]}"; do
  python benchmark/run_benchmarks.py "$case_id" --model "$MODEL_DIR" --pai "$PAI_DIR" \
    --audit --export-final --output "$OUT/$case_id"
  python benchmark/summarize.py "$OUT/$case_id" --compare-effective "$OUT/00_stock"
done
```

`--compare-effective` checks per-epoch padding against the beginning of that
epoch, then compares the 4,329 unpadded clip and frame fingerprints in global
sampler order. Rank assignments and the number of repeated examples can change
with microbatch size. The model-only export occurs after Trainer measures runtime.
It does not contain the optimizer state needed for training resumption.

Run the following on an available GPU after training. Each invocation reads the
entire validation split. Use independent processes on separate GPUs for parallel
evaluation. Compare trajectories with the [recipe evaluation tools](../README.md#evaluation)
on a shared cohort, retaining both seeds per checkpoint.

```bash
for case_id in initial "${cases[@]}"; do
  ckpt="$OUT/$case_id/training/checkpoint-69"
  if [[ "$case_id" == initial ]]; then ckpt="$MODEL_DIR"; fi
  for mode in loss trajectory; do
    for seed in 42 43; do
      dest="$OUT/evaluation/$case_id/$mode-$seed"
      CUDA_VISIBLE_DEVICES=0 python -m alpamayo2edge_sft.evaluate_hf \
        --config-path pkg://alpamayo2edge_sft/configs --config-name "sft_eval_$mode" \
        evaluate.eval_ckpt="$ckpt" evaluate.max_eval_steps=-1 seed="$seed" \
        data.train_dataset.local_dir="$PAI_DIR" data.val_dataset.local_dir="$PAI_DIR" \
        trainer.deepspeed=null paths.output_dir="$dest/result" hydra.run.dir="$dest/hydra"
    done
  done
done
```

### Independent comparisons

```bash
COMMON=(--model "$MODEL_DIR" --pai "$PAI_DIR")
python benchmark/run_benchmarks.py async "${COMMON[@]}" --output "$OUT/plan" --dry-run
for CASE in baseline workers4 workers6 workers8; do
  python benchmark/run_benchmarks.py "$CASE" "${COMMON[@]}" --steady --output "$OUT/steady-$CASE"
  python benchmark/summarize.py "$OUT/steady-$CASE"
done
for CASE in workers8 persistent_workers prefetch async; do
  python benchmark/run_benchmarks.py "$CASE" "${COMMON[@]}" --audit --output "$OUT/full-$CASE"
  python benchmark/summarize.py "$OUT/full-$CASE"
done
for CASE in persistent_workers prefetch async; do
  python benchmark/summarize.py "$OUT/full-$CASE" --compare-frames "$OUT/full-workers8"
done
```

`--steady` measures updates 7–18. Repeat with fresh paths in reverse order for
paired runs. Report total measured samples divided by total elapsed time. Without
a mode flag the runner measures all 69 updates. The frame audit hashes the clip,
requested anchor, actual anchor and camera timestamps in consumed order, before
device transfer. Compare equal rank assignments and microbatch layouts. Frame
hashes alone cannot establish that all pixel tensors are identical.

| Contrast | Case names, in order |
| --- | --- |
| ZeRO-3 persistence, vision, both | `baseline`, `persist`, `vision`, `combined` |
| MB2/GAS4, expert Leaf, MB4/GAS2 | `combined`, `mb2`, `leaf28`, `mb4` |
| Switch distributed stage | `mb4`, `zero2` |
| mRoPE only, trajectory only, both | `zero2`, `mrope`, `trajectory`, `workers4` |
| Worker count | `workers4`, `workers6`, `workers8` |
| Persistent workers only | `workers8`, `persistent_workers` |
| Synchronous prefetch, asynchronous handoff | `workers8`, `prefetch`, `async` |

A case name describes an experiment. The results directory contains only measured
comparisons with real PAI input. Do not infer a gain for an unmeasured case.

## Check the first update

The following diagnostic writes roughly 5 GiB of private gradient shards per run.
Use a private local output path and load only trusted shards. Each process independently
loads PAI and generates flow targets. The comparison checks initial FP32 weight hashes,
parameter layout, input tensors, timesteps and noise before computing similarity.
It fails on a mismatch. It inspects every unpadded ZeRO-2 gradient after accumulation
and reduction, before clipping and the update, with FP64 sums. This inspection uses
DeepSpeed 0.19.1 internals. Keep these runs separate from throughput measurements.

```bash
for CASE in zero2 workers4; do
  python benchmark/run_benchmarks.py "$CASE" "${COMMON[@]}" --gradients --audit --output "$OUT/grad-$CASE"
done
python benchmark/summarize.py "$OUT/grad-workers4" --compare-frames "$OUT/grad-zero2"
python benchmark/verify_gradients.py "$OUT/grad-zero2" "$OUT/grad-workers4"
```

## Profile three consecutive updates

Nsight Systems must be on PATH. Each trace runs in a fresh process. Rank 0 arms
CUDA profiling after a rank barrier. A one-second arming delay precedes the first
step. The recorder drains CUDA and synchronizes all ranks before stopping.
Use the same delay on both sides. Profiler timing can affect worker readiness.

```bash
for SPEC in prefetch-16 prefetch-18 prefetch-23 async-18 async-23; do
  DIR="$OUT/trace-$SPEC"
  python benchmark/run_benchmarks.py "${SPEC%-*}" "${COMMON[@]}" --trace "${SPEC##*-}" --output "$DIR"
  nsys export --type sqlite --output "$DIR/steps.sqlite" "$DIR/steps.nsys-rep"
  python benchmark/analyze_nsys.py "$DIR/steps.sqlite" --output "$DIR/summary.json"
done
```

Use the NVTX ranges `edge/optimizer_step`, `edge/loader`, `edge/prefetch`,
`edge/model`, `edge/backward` and `edge/optimizer` to inspect rank skew.
The 19 model ranges include trajectory tokens, mRoPE, vision, VLM and the expert
transformer. Inspect capture diagnostics and the presence of all eight rank ranges
before interpreting gaps. The analyzer uses the union of CUDA kernels including
NCCL, copies and memory sets across streams. It reports simultaneous idle time,
per-device activity and projected CUDA operations. The last step extends through
its last correlated GPU operation. Earlier all-GPU windows end at the next earliest
rank start. CPU range duration and NVML activity do not measure SM occupancy.

## Regression and quality checks

With the recipe installed, run the following from the repository root. The real
inference package and local model enable the checkpoint compatibility tests.

```bash
export PYTHONPATH="$PWD/recipes:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
ALPAMAYO2_EDGE_TEST_CHECKPOINT="$MODEL_DIR" DS_ACCELERATOR=cpu CUDA_VISIBLE_DEVICES="" \
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -q recipes/alpamayo2edge_sft/tests --require-deepspeed-contracts \
    tests/test_prepare_pai_annotations.py tests/test_recipe_static_contracts.py
python -m pytest -q recipes/alpamayo2edge_sft/tests/test_geometry.py
```

For the independent Leaf quality experiment, use the normal training command with
`sft_joint`, `trainer.per_device_train_batch_size=2`,
`trainer.gradient_accumulation_steps=4`, `+joint_preprocessing.grouped_vision_sdpa=true`
and either `trainer.deepspeed=configs/deepspeed/zero3_persistent.json` or
`trainer.deepspeed=configs/deepspeed/zero3_persistent_leaf28.json`. Use separate
output directories. Retain step zero and checkpoints 23, 46 and 69. Follow the
[recipe evaluation procedure](../README.md#evaluation) for each checkpoint with
`sft_eval_trajectory` and `sft_eval_loss`, seeds 42 and 43, and all 1,055 validation
clips. Check event identity and generation coverage before comparing minADE@6
and offline validation loss. A single training seed cannot establish equivalence.

Keep checkpoint files, profiler databases, raw traces, shard tensors, sample hashes,
local paths and logs outside version control. Only publish aggregate metrics.
