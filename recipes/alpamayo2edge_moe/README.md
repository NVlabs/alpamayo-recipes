# Alpamayo 2 Edge Mixture of Experts

Combine the [Alpamayo 2 Edge](https://huggingface.co/nvidia/Alpamayo2-Edge)
base checkpoint with a separately fine-tuned domain expert, then learn
observation-conditioned routers for trajectory prediction.
This recipe uses TartanDrive for expert and router training, and PAI only for
evaluation. It combines the driving base with a Tartan off-road expert. Two
routers select contributions to the language backbone and the action expert.
This is a post-hoc model-composition recipe; expert SFT uses the sibling
[Alpamayo 2 Edge SFT recipe](../alpamayo2edge_sft/README.md).

The example reports **MoE top-1** alongside the base and off-road checkpoints.
Top-1 is selected independently at the backbone and action stages, that is, the prediction can use different routes at the two
stages. Low-rank parameter deltas share the base weights. The base plus one
fine-tuned checkpoint constitutes the two-slot expert pool.

Routed matrices use a shared low-rank representation of expert deltas.
Non-routed floating-point language/action tensors use the domain-expert mean;
small action projections retain per-slot weights. Consequently the base slot
inside the composed model is not numerically identical to the untouched base
checkpoint. Evaluate the untouched base separately, as this recipe does.

## How it works

| Stage | Inputs | Output |
|---|---|---|
| Expert SFT | Frozen training/validation manifests, base checkpoint | Complete fine-tuned checkpoint |
| Bank construction | Same-base expert and base weights | Shared factors and expert cores |
| Router supervision | Source-disjoint training proxies | Per-slot token-loss and trajectory-error scores |
| Router fitting | Observed image/history features and proxy scores | Backbone and action routing heads |
| Evaluation | Frozen held-out observations | Matched base/expert/MoE predictions and metrics |

The trajectory-only workflow uses 20 history poses, 64 future waypoints at
10 Hz, six predicted trajectories, and a 32,768-token input budget. It supplies
only the structural future-start delimiter to begin native diffusion, and does
not supply reference reasoning, or navigation text at
inference, and does not generate Chain of Causation (CoC) text.

The TartanDrive example
uses two forward stereo cameras with five causal frames per camera. PAI uses
the native six-camera rig with 22 images. Both use the native 10-step Euler
flow-matching sampler to generate six candidates.

## Installation

Use Linux, Python 3.12 and CUDA-capable NVIDIA GPUs. Set up the sibling SFT
recipe's pinned environment first, including its released inference package,
Transformers version, CUDA development toolkit and DeepSpeed requirements.
Keep the complete repository checkout.

```bash
export REPO_DIR=/path/to/alpamayo-recipes
cd "$REPO_DIR/recipes/alpamayo2edge_sft"
# Complete the installation in that recipe's README and activate its environment.
uv pip install --no-deps -e "$REPO_DIR/recipes/alpamayo2edge_moe"
python -m alpamayo2edge_moe --help
```

Alternatively, `uv sync --locked --extra dev` from this directory installs the
locked dependencies and the sibling SFT package. Run training and inference
inside a GPU allocation. The expert-training example uses eight GPUs and the
checkpoint monitor uses a separate allocation; core calibration uses one GPU.

## Prepare checkpoints and data

Download the released base checkpoint at the revision used in the reported
experiment:

```bash
export MODEL_DIR=/path/to/base-checkpoint
export MODEL_REVISION=b92b6aa326bd3e2235db28f248ad5a30b5890e64
hf download nvidia/Alpamayo2-Edge \
  --revision "$MODEL_REVISION" --local-dir "$MODEL_DIR"
```

For TartanDrive 2.0, follow the [provider's download instructions](https://github.com/castacks/tartan_drive_2.0).
Select provider stereo exports with **both** `image_left_color.tar` and `image_right.tar`,
plus `super_odom/odometry.npy` and its `timestamps.txt`. Preserve each camera
archive's own `timestamps.txt`; associate numeric image indices with rows from
that camera's clock. The linked [SFT data guide](../alpamayo2edge_sft/README.md)
also describes GPS metadata for split auditing, but its single-camera adapter
is a different input configuration from the MoE experiment.

Prepare one immutable JSONL training manifest and a separate validation manifest.
The [manifest contract](DATA.md) describes source images, timestamps, ego poses,
source-group splits and proxy roles. Image files, ZIP members and indexed
uncompressed TAR members are supported.

Use only training recordings for router fitting and router-validation proxies.
Keep entire source groups disjoint between those roles and exclude every final
validation recording. The plan selects Tartan training proxies using fixed
quotas and a seed. PAI is evaluation-only, and its validation clips do not fit
routers, calibrate cores, or select the routed state. Different camera rigs
are part of the domain shift being measured.


## Train the off-road expert

Use `training_config.write_training_config` to record the source inputs and
runtime before launching the sibling trainer. Replace the example paths below.

```bash
export MODEL_DIR=/path/to/base-checkpoint
export TRAIN_MANIFEST=/path/to/tartan-train.jsonl
export VAL_MANIFEST=/path/to/tartan-val-qualified.jsonl
export RUN_ROOT=/path/to/new-offroad-run
export SFT_OUTPUT="$RUN_ROOT/sft"
export SFT_CONFIG="$RUN_ROOT/sft.yaml"
python - <<'PY'
import os
from alpamayo2edge_moe.training_config import write_training_config
write_training_config(
    os.environ['SFT_CONFIG'], 'tartan',
    {'train_manifest': os.environ['TRAIN_MANIFEST'],
     'eval_manifest': os.environ['VAL_MANIFEST']},
    os.environ['MODEL_DIR'], os.environ['SFT_OUTPUT'], domains=['tartan'],
    reasoning=False, diagnostic_only=False,
    trainer_overrides={'num_train_epochs': 20, 'learning_rate': 1e-5,
                       'gradient_accumulation_steps': 4, 'seed': 43, 'data_seed': 43,
                       'dataloader_num_workers': 4},
    lm_token_loss_weights={'future_traj': 1., 'text': 0.})
from alpamayo2edge_moe.training_control import configure_monitor
configure_monitor(os.environ['SFT_CONFIG'], os.environ['RUN_ROOT'])
PY
python - <<'PY'
import os, subprocess
from alpamayo2edge_moe.training_config import native_train_command
subprocess.run(native_train_command(os.environ['SFT_CONFIG'], nproc_per_node=8)['argv'], check=True)
PY
```

This eight-GPU example uses effective batch 32 (8 × 1 × 4). Start the
checkpoint monitor in a separate GPU allocation after creating the config and
before launching SFT; the training command above occupies its own allocation:

```bash
torchrun --standalone --nproc_per_node=8 -m alpamayo2edge_moe.checkpoint_monitor \
  --root "$RUN_ROOT"
```

The monitor evaluates every saved checkpoint on the complete frozen validation
cohort, using six trajectories and fixed sample seeds. It requests a stop after
four epochs without improvement exceeding max(0.005 m, 0.5%), after at least five
epochs, and retains the actual lowest-minADE checkpoint.

For multi-node training, use one launcher per node with explicit `--nnodes`,
`--node_rank`, `--master_addr` and `--master_port`.

After monitored selection, bind the selected checkpoint to the original budget,
actual stopping point, complete validation history, and immutable weight hashes:

```python
from alpamayo2edge_moe.selection_provenance import write_selected_provenance

write_selected_provenance(
    "/path/to/new-offroad-run/sft/checkpoint-832",
    "tartan",
    "/path/to/base-checkpoint",
    "/path/to/new-offroad-run",
)
```

The checkpoint number above is an example from the measured run. Read the actual
path in `selection.json`. For an ordinary completed fixed-budget fit, use
`training.write_training_provenance` with the final checkpoint, native output
folder and frozen config. Both receipt types establish training and lineage;
driving quality requires separate evaluation. Use a new run directory when
changing the distributed optimizer layout.

## Build the MoE and fit routers

Copy [configs/tartan_base.json](configs/tartan_base.json) to a new run directory.
Replace every `/path/to/...` value. JSON does not expand environment variables.
Keep output paths separate from inputs. The ordered `domains`, `experts` and
`datasets` entries must agree. The example has one domain expert plus the base.
The configured quotas select 188 fitting and 12 holdout
observations from source-disjoint training groups. PAI validation data is used
only for final evaluation.

```bash
export PLAN=/path/to/new-run/plan.json
python -m alpamayo2edge_moe --plan "$PLAN" --mode build
torchrun --standalone --nproc_per_node=8 -m alpamayo2edge_moe \
  --plan "$PLAN" --mode oracle --tier stage1
python -m alpamayo2edge_moe --plan "$PLAN" --mode router --tier stage1
torchrun --standalone --nproc_per_node=8 -m alpamayo2edge_moe \
  --plan "$PLAN" --mode oracle --tier stage2
python -m alpamayo2edge_moe --plan "$PLAN" --mode router --tier stage2
```

Backbone supervision scores future-trajectory token cross-entropy for each slot.
Action-router supervision scores native six-candidate XY minADE at five seconds.
The example freezes `routed_state=selected`, `run_core_calibration=true`, and
a 25-update core-calibration budget before bank construction. After fitting
both routers, run:

```bash
python -m alpamayo2edge_moe --plan "$PLAN" --mode calibrate
torchrun --standalone --nproc_per_node=8 -m alpamayo2edge_moe \
  --plan "$PLAN" --mode select
```

Core calibration runs on one GPU, and the selection step compares router-only and calibrated states
using minADE on frozen training-source holdout proxies, then saves one `selected`
state.

## Evaluate and inspect results

Run the three variants on identical held-out observations and sampling settings:

```bash
for VARIANT in base expert moe_top1; do
  torchrun --standalone --nproc_per_node=8 -m alpamayo2edge_moe \
    --plan "$PLAN" --mode eval --cohort full_rule --variant "$VARIANT"
done
```

The broader rule-passed cohort retains trajectories outside the training codec
qualification gates. A separate qualified subset is derived from the same
predictions. Report both memberships and all inference failures. Aggregate
metrics are withheld if any requested observation failed.


### Matched PAI validation

The bundled PAI evaluator uses the SFT recipe's native six-camera reader, fixes
one observation time per official validation clip, and uses the same structural
trajectory boundary and diffusion sampler as the Tartan experiment. Download
camera and egomotion chunks as described in the SFT README, then run:

```bash
for VARIANT in base expert moe; do
  torchrun --standalone --nproc_per_node=8 -m alpamayo2edge_moe.evaluate_pai \
    --plan "$PLAN" --data-root /path/to/pai --output /path/to/pai-results \
    --chunk-ids 1134 1135 1136 1137 1138 1139 1140 1141 1142 1143 1144 \
    --variant "$VARIANT"
done
```

Each result records source selection, prompt/pixel hashes, per-observation
predictions, targets, route traces and failures. Compare exact matched IDs and
observations. If a model fails on any requested observation, its full-cohort
mean remains unset. A complete-case comparison must state the reduced common
population and preserve all excluded IDs and failure reasons.

## Historical reported results

These numbers come from a historical protocol that used additional on-road
router proxies. The current recipe fits routers on TartanDrive only and has not
been evaluated on GPUs in that configuration. The table and comparisons below
describe the historical run; following the current commands does not reproduce
them or establish the accuracy of the Tartan-only router.

Exact benchmark inputs and their preparation are not bundled. Public downloads
alone do not recreate the observation manifests: the provider-to-manifest
converter, frozen training/development/validation and router selections, and
the additional 194 TartanDrive 1.0 training windows are required.

The historical expert was selected across two learning-rate arms using the same
698-window development set, which is included in the Tartan headline cohort.
That cohort is not an independent final test. The archived MoE prediction-parity
audit adapted version/architecture metadata in memory and bypassed the normal
`Pipeline.load` fingerprint check after verifying original checksums and receipt
identities. Tensors and on-disk artifacts were unchanged; this audit did not
demonstrate compatibility with the unmodified CLI.

Mean **minADE@6 over XY at 0.1–5.0 s, in metres** (lower is better):

| Model | TartanDrive 2.0 (3,144 observations) | PAI (1,055 observations) |
|---|---:|---:|
| Base | 2.2296 | 0.7439 |
| Off-road SFT expert | 1.8831 | 0.8838 |
| MoE (top-1) | 1.9399 | 0.8347 |

On Tartan, MoE error is 13.0% lower than base and 3.0% higher than the expert.
On PAI, MoE error is 5.6% lower than the expert and 12.2% higher than base.
These historical results do not support MoE outperforming both standalone
models. They show partial recovery of on-road accuracy while retaining an
off-road gain over base for the historical router, not the current Tartan-only
configuration.

This version uses public `edge_*`/`moe_*` artifact names and released model
configuration targets. Generate new plans, configs and artifacts with this
version; receipts and composed banks from other source versions are rejected
by the runtime identity checks.

## Tests

```bash
cd "$REPO_DIR"
python -m pytest recipes/alpamayo2edge_moe/tests -q
```

CPU tests cover factorization, routing, causal feature boundaries, metric shape
and finiteness checks, and source-image identity validation. Model inference and
checkpoint reload additionally require the pinned native GPU runtime.

## License

Code is provided under [Apache-2.0](LICENSE). Model checkpoints and datasets
are governed by their respective licenses.
