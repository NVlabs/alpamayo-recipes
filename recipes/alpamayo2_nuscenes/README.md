# nuScenes evaluation and fine-tuning for Alpamayo 2

Use the same nuScenes windows to answer two questions. How do native and virtual front
cameras affect a released checkpoint? How does each checkpoint change after supervised
fine-tuning (SFT) on the corresponding camera layout?

Start with [the notebook](nuScenes.ipynb). It runs geometry and scoring checks on CPU,
previews real cameras if you supply nuScenes Mini, and can launch a short before/after
experiment for **Alpamayo 2 Edge (A2E)** and **Alpamayo 2 Super (A2S)**. The
[closed-loop example](closed_loop.md) uses AlpaSim and reconstructed PhysicalAI-AV
scenes separately. Logged nuScenes frames cannot show what a camera would see after
the simulated vehicle deviates from the recording.

## Start on CPU

Use a source checkout, Linux, Python 3.12 and uv. Run the commands below from this
recipe directory after the initial `cd`.

```bash
cd recipes/alpamayo2_nuscenes
uv sync --locked --group notebook
.venv/bin/python -m pytest -q tests
```

Select the local `.venv` kernel in a notebook editor and open [nuScenes.ipynb](nuScenes.ipynb).
For a command-line preview without data, run
`.venv/bin/jupyter-execute nuScenes.ipynb`. Model runs are opt-in. Keep local frames,
checkpoints, predictions and executed notebooks containing data out of version control.

Obtain [nuScenes](https://www.nuscenes.org/nuscenes#download) under its applicable terms.
Set `NUSCENES_ROOT` to the directory containing `v1.0-mini/` or `v1.0-trainval/`,
`samples/` and `sweeps/`. Both keyframes and intermediate camera frames are required.
Set the variable before starting the notebook kernel to see a native versus virtual
preview. To build an index for the CLI, run

```bash
export NUSCENES_ROOT=/path/to/nuscenes
export WORK="$PWD/outputs/mini"
.venv/bin/python -m a2_nuscenes.windows --root "$NUSCENES_ROOT" \
  --version v1.0-mini --out "$WORK/index"
```

Inspect `report.json` for scene counts, stationary windows, camera and pose gaps.
The indexer reads metadata only. Image decoding happens when a sample is requested.
An empty split stops preparation. A missing image at read time usually means a camera
sweep archive is missing or the root is one level off.

## Splits and timing

[windows.py](a2_nuscenes/windows.py) uses the [official devkit splits](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/utils/splits.py).
Sort training scene names, reserve index 12 and every 25th scene thereafter for
monitoring, and score only on the official validation scenes. Mini reserves the last
sorted training scene instead. Counts below precede window filtering.

| Release | Training scenes | Holdout scenes | Scoring scenes |
|---|---:|---:|---:|
| Mini | 7 | 1 | 2 |
| Trainval | 672 | 28 | 150 |

* Anchor at a `CAM_FRONT` capture. Leave at least 0.5 s between accepted training
  anchors and 2 s between holdout or scoring anchors. Keep the same index across runs.
* Use all sensors' ego poses. Interpolate position and the sine and cosine of yaw
  to 10 Hz. Require an exact pose at the anchor and a recorded pose within 50 ms of
  each grid point. Store 20 history poses including the anchor and 64 future labels.
  Reject windows with less than 1 cm net horizontal displacement over the future.
  This makes the cohort conditional on motion and excludes many stopped examples.
* For each requested time, take each camera's nearest capture, at most 150 ms away.
  Select backwards so that no image is used twice. Check both schedules and all
  wide-view sources before accepting a window. The six cameras fire in sequence within
  each 83 ms cycle. The nearest captures of the right and rear cameras therefore
  usually follow the requested time, the anchor included, by up to about 35 ms, and by
  more where a frame is missing. Take the latest earlier capture instead if your
  application must not see pixels from after the anchor.
* Store the index as `windows_{train,holdout,val}.parquet` and one calibration and
  frame lookup per scene in `scenes/`. Generation reads no future-pose column.
  History, targets and generated trajectories use the ego frame at the anchor
  (x forward, y left, z up). Displacement scoring uses x and y only.

The split separates scenes. Adjacent scenes can share a drive. For a new dataset,
audit recording IDs, time gaps and route overlap before drawing conclusions about
generalization. Keep validation scenes out of model selection.

## Camera construction

[inputs.py](a2_nuscenes/inputs.py) maps the six input slots as follows. Slot 4 is
absent. The measured rear-centre camera can contribute to reprojection.

| Slot | Native input | Virtual input |
|---|---|---|
| 0 | CAM_FRONT_LEFT | 120° view, facing about 66° left |
| 1 | CAM_FRONT | 120° view, facing ahead |
| 2 | CAM_FRONT_RIGHT | 120° view, facing about 66° right |
| 3 | CAM_BACK_LEFT | Same measured view |
| 5 | CAM_BACK_RIGHT | Same measured view |
| 6 | 30° crop of CAM_FRONT | Same crop of the measured front |

Use a crop width of `2 fx tan(15°)` around the calibrated principal point
`(cx, cy)`, preserving the image aspect ratio. Reject an out-of-bounds crop.
Cropping approximates angular coverage and cannot recover telephoto detail.

[virtual120.py](a2_nuscenes/virtual120.py) renders the three views through the
calibration of the three 120° cameras of one
[PhysicalAI-AV](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
clip. [virtual120_cameras.json](a2_nuscenes/virtual120_cameras.json) holds each
camera's principal point, f-theta polynomial and mounting rotation. Scale each output
pixel centre to the 1920 × 1080 calibration grid and let `r` be its distance from
the principal point, in pixels. The off-axis angle is the polynomial `bw_poly`
evaluated at `r`. Rotate the unit ray into the ego frame with the camera's mounting
rotation, then into each calibrated pinhole using the inverse mounting rotation.
Project positive-depth rays with the measured intrinsics. Among valid sources, choose
the optical axis closest to the ray and bilinearly sample RGB. Leave uncovered pixels
at RGB (128, 128, 128). The notebook reports coverage for each view.

The reprojection applies rotations only. Ignoring translation, depth and trigger
offsets can create seams and duplicate nearby objects. Inspect lane lines and nearby
vehicles at overlaps. Check for a visible hood or an inconsistent bottom-of-image
mask. If testing a hood mask, freeze it per camera and run a separate matched
ablation. This recipe adds no hood mask. A single front camera cannot fill views to
its sides. For the
[ONCE and Tartan Drive examples](../alpamayo2edge_sft/README.md#optional-once-and-tartan-drive-data),
keep their measured front view and apply the same timing and split checks.

| Model | Camera times relative to anchor, seconds | History | Image layout before processor |
|---|---|---:|---|
| Edge | Slots 1 and 6 at −2, −1, −0.5, −0.1, 0. Others at −1, −0.1, 0 | 20 | 22 × 1 × 3 × H × W |
| Super | All slots at −0.3, −0.2, −0.1, 0 | 16 | 6 × 4 × 3 × H × W |

Edge native retains the source resolution until the processor applies its per-slot
pixel budgets. All other layouts use 1056 × 594 inputs. The Edge layout comparison
therefore includes a resize change. Virtual timestamps refer to scheduled times.
Native timestamps record the selected captures.

## Model setup

Follow the CUDA, DeepSpeed, authentication and host requirements in the
[Edge recipe](../alpamayo2edge_sft/README.md#installation) and
[Super recipe](../alpamayo2_sft/README.md#requirements). Install only the models
you will run. Keep separate environments because the trainers pin different
Transformers versions. Use complete local snapshots with tokenizer, processor,
config and all model shards. Record the snapshot revisions.

```bash
(cd ../alpamayo2edge_sft && uv sync --locked)
(cd ../alpamayo2_sft && uv sync --locked)
export A2E_BASE=/path/to/Alpamayo2-Edge
export A2S_BASE=/path/to/Alpamayo2-Super
```

Use [Edge](https://huggingface.co/nvidia/Alpamayo2-Edge) and
[Super](https://huggingface.co/nvidia/Alpamayo2-Super) snapshots that you can access.
Inference uses one GPU per process and BF16 autocast. The single-node training
launcher defaults to eight GPUs with ZeRO-3 and uses CPU optimizer offload for Super.
Budget host memory and disk for gathered checkpoints, including both Super stages.
The Super recipe's one-camera debug run already calls for eight H100 80 GB GPUs.
A shorter schedule still processes all six slots. Verify capacity on your system.

As a reference point, one two-step Super run with native cameras on a node with
eight H100 80 GB GPUs used the following. GPU and host memory were sampled every
20 seconds.

| Step | GPU memory | Host memory in use | Weights written |
|---|---|---|---|
| Evaluation | about 70 GiB on one GPU | little above idle | none |
| VLM stage | about 30 GiB per GPU | peak near 800 GiB | about 67 GiB |
| Expert stage | about 23 GiB per GPU | peak near 245 GiB | about 67 GiB |

The node showed about 100 GiB in use before the job. Two updates per stage do not
bound the epoch schedule, whose checkpoints also hold optimizer state.

## Two-step experiment

These Bash commands use one draw on two fixed validation windows, then two optimizer
updates per stage, then the same evaluation on the trained checkpoint. Each output
directory must be new. Add `--dry-run` to the training invocation to inspect the
trainer commands without starting workers.

```bash
run_nuscenes_pair() {
  local rig="$1" variant="$2" base="$3" python="$4" run="$WORK/$1-$2"
  local args=(--root "$NUSCENES_ROOT" --index "$WORK/index" --rig "$rig" --variant "$variant")
  "$python" -m a2_nuscenes.evaluate "${args[@]}" --base "$base" \
    --out "$run/before" --limit 2 --draws 1 || return
  .venv/bin/python -m a2_nuscenes.train "${args[@]}" --base "$base" \
    --out "$run/sft" --every 1 --steps 2 --gpus 8 || return
  "$python" -m a2_nuscenes.evaluate "${args[@]}" --trained "$run/sft" \
    --out "$run/after" --limit 2 --draws 1
}
run_nuscenes_pair a2e native "$A2E_BASE" ../alpamayo2edge_sft/.venv/bin/python
run_nuscenes_pair a2s native "$A2S_BASE" ../alpamayo2_sft/.venv/bin/python
```

Repeat with `virtual120` in place of `native`. The [launcher](a2_nuscenes/train.py)
uses the existing public trainers, saves the final update and hands the Super VLM
checkpoint to the expert stage. Look for a finite training loss in each stage,
a resolved `config.yaml`, gathered weights and `sft/trained.json`. The short run skips
optimizer-state saving. A completed run checks data loading, optimization and reload.
It cannot establish convergence.

## Experiment matrix

Build a new index with `--version v1.0-trainval` under a fresh `WORK`. For both
evaluations above, remove `--limit 2` and use `--draws 6`. Change `--steps 2` to
`--steps 0` for the epoch schedules below. Use a separate run directory per subset,
model and layout. The training sampler keeps every *k*th accepted window within
each scene starting at index zero. It leaves the scoring cohort intact.

| Question | Model | Cameras | Training subset | Comparison |
|---|---|---|---|---|
| Does the camera layout matter before training? | Both | Native vs virtual120 | None | Same release and validation IDs |
| Does SFT help with equal training data? | Both | Each separately | `--every 8` | Release vs final checkpoint |
| How does training density change the result? | Edge | Each separately | `--every 8`, `4`, `1` | Fixed validation IDs and draw seeds |

Both models use trajectory-only prompts without navigation or reasoning labels,
seed 42, and weight decay 0.1. The epoch schedule uses batch one per GPU and eight
accumulation steps (global batch 64 on eight GPUs). The smoke run uses one
accumulation step. Edge trains jointly for three epochs at 3.5e−6 with the
[recipe multipliers](../alpamayo2edge_sft/configs/sft_base.yaml). Super trains
the VLM for three epochs at 3e−6 and then the expert for five at 4e−5 with cosine
decay and 10% warm-up. With `--steps 0`, Edge and both Super stages report holdout
loss after each epoch. Edge also evaluates before training. Short runs skip these
holdout checks. Compare matched training sizes. After SFT, each camera
layout has its own weights, so their difference combines training and inference.

## Read the scores

[evaluate.py](a2_nuscenes/evaluate.py) writes `request.json` with the selected IDs
and settings, the validation index hash, and an NPZ of trajectories and seeds per
window. After all requested windows succeed it writes `per_window.jsonl` with scene IDs
and errors, and `summary.json` with means. Use a new directory after an interrupted run.
Check matching IDs, draw count, seed and index before comparing two summaries.
Record the code revision, GPU configuration, resolved trainer config and final
step alongside each experiment.

* Generate independently for each candidate. Seed from the first four bytes of
  SHA-256 over `42:<window ID>:candidate:<zero-based draw>` as a big-endian integer.
* For 3, 5 and 6.4 s use the first 30, 50 and 64 horizontal distances in metres.
  ADE averages steps. FDE uses the last step. Minimize each independently over
  candidates within a window, then average windows. Report mean ADE over all
  candidates as a single-draw diagnostic. A miss means every endpoint at 6.4 s
  is more than 2 m from the target.
* With one draw report ADE and FDE. With six, report minADE@6 and minFDE@6.
  The best candidate uses hindsight. A driver has to select a plan before observing
  the future. Use [AlpaSim](closed_loop.md) to evaluate that behavior.
* For uncertainty, pair per-window differences and resample whole scenes because
  windows overlap. Keep custom splits and different prompt or seeding protocols
  in separate tables. These metrics describe this window protocol, with no claim
  of official benchmark or model-card parity.
