# Preparing the Checkpoint

The engine loads an FP8 (E4M3) checkpoint of four required files (`vision-fp8.safetensors`, `lm-fp8.safetensors`,
`action-fp8.safetensors`, and `action-scales.json`) for greedy decoding, plus two optional drafter files
(`drafter-fp8.safetensors` and `drafter-scales.json`) for speculative decoding. This guide produces them from the
BF16 base model and optional DFlash2 drafter on Hugging Face in two steps. A third step is optional:

| Step | Runs on |
| --- | --- |
| [Quantize the language model and vision encoder](#quantize-the-language-model-and-vision-encoder) | Machine with an NVIDIA GPU |
| [Write the weight files](#write-the-weight-files) | Any machine, on the CPU |
| [Measure the activation ranges](#measure-the-activation-ranges) (optional) | DRIVE AGX Thor, with the engine built |

Run the commands from the recipe directory, `recipes/alpamayo2edge_cpp`. If the steps run on different machines,
each machine needs a checkout of this repository and the files that the step reads.

## Table of Contents

- [Inputs and Outputs](#inputs-and-outputs)
- [Download the Models](#download-the-models)
- [Quantize the Language Model and Vision Encoder](#quantize-the-language-model-and-vision-encoder)
- [Write the Weight Files](#write-the-weight-files)
- [Measure the Activation Ranges](#measure-the-activation-ranges)
- [Format and Provenance of the Scale Files](#format-and-provenance-of-the-scale-files)
- [Known Limitations](#known-limitations)

## Inputs and Outputs

| Input | Required | Contents |
| --- | --- | --- |
| [nvidia/Alpamayo2-Edge](https://huggingface.co/nvidia/Alpamayo2-Edge) (`b92b6aa326bd3e2235db28f248ad5a30b5890e64`) | Yes | BF16 weights of the vision encoder, language model, and action head |
| [nvidia/Alpamayo2-Edge-DFlash2](https://huggingface.co/nvidia/Alpamayo2-Edge-DFlash2) (`865cfb0994570520fad41ef03689da548559e11c`) | Optional | BF16 weights of the 5-layer DFlash2 drafter |

| Output | Required | Produced by |
| --- | --- | --- |
| `lm-fp8.safetensors`, `vision-fp8.safetensors` | Yes | Quantizer output, converted by `tools/prepare_checkpoint.py` |
| `action-fp8.safetensors` | Yes | `tools/prepare_checkpoint.py` |
| `action-scales.json` | Yes | Copied from `tools/scales/` by `tools/prepare_checkpoint.py`, or measured by `tools/calibrate.py` |
| `drafter-fp8.safetensors` | Optional | `tools/prepare_checkpoint.py --drafter` |
| `drafter-scales.json` | Optional | Copied from `tools/scales/` with `--drafter`, or measured by `tools/calibrate.py --drafter` |

All output files go into one directory, which is passed to the engine as the checkpoint directory. If both drafter
files are present, the engine runs speculative decoding; if both are absent, the engine runs greedy decoding.

## Download the Models

Set `WORKSPACE` to the directory for model downloads and intermediate files. Both decoding modes use the base model.

```bash
hf download nvidia/Alpamayo2-Edge \
  --revision b92b6aa326bd3e2235db28f248ad5a30b5890e64 \
  --local-dir "$WORKSPACE/alpamayo2-edge-bf16"
```

For speculative decoding, also download the drafter and set `A2E_DRAFTER` to its BF16 weight file.

```bash
hf download nvidia/Alpamayo2-Edge-DFlash2 \
  --revision 865cfb0994570520fad41ef03689da548559e11c \
  --local-dir "$WORKSPACE/alpamayo2-edge-dflash2"
export A2E_DRAFTER="$WORKSPACE/alpamayo2-edge-dflash2/model.safetensors"
```

## Quantize the Language Model and Vision Encoder

The language model and the vision encoder are quantized to FP8 with
[TensorRT Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM), which uses NVIDIA Model Optimizer (ModelOpt).
This step requires an NVIDIA GPU. It was tested with TensorRT Edge-LLM `v0.12.0` (ModelOpt `0.45.0`), and the
commands below are for this version. Earlier versions pin a Transformers version that does not load this model.

Install TensorRT Edge-LLM with its quantization dependencies:

```bash
git clone --depth 1 --branch v0.12.0 https://github.com/NVIDIA/TensorRT-Edge-LLM.git
python -m pip install "./TensorRT-Edge-LLM[quantize]"
```

TensorRT Edge-LLM loads the vision encoder and the language model as a checkpoint of their own. Write this
checkpoint from the downloaded model (the `--vlm` output directory must be distinct from `--model`). The script
requires PyTorch and `safetensors`, which the TensorRT Edge-LLM environment contains:

```bash
python tools/prepare_checkpoint.py \
  --model "$WORKSPACE/alpamayo2-edge-bf16" \
  --vlm "$WORKSPACE/alpamayo2-edge-vlm"
```

Quantize the checkpoint:

```bash
trtedge quantize llm \
  --model-dir "$WORKSPACE/alpamayo2-edge-vlm" \
  --output-dir "$WORKSPACE/alpamayo2-edge-vlm-fp8" \
  --quantization fp8 \
  --lm-head-quantization fp8 \
  --visual-quantization fp8 \
  --visual-mha-quantization fp8 \
  --kv-cache-quantization fp8
```

The options select the following:

- `--quantization fp8` and `--lm-head-quantization fp8`: E4M3 weights for every linear layer of the language model
  and for its output head, with one scale per weight matrix and one scale for its input.
- `--visual-quantization fp8` and `--visual-mha-quantization fp8`: the same for the vision encoder and the
  projector, and scales for the attention of the vision encoder.
- `--kv-cache-quantization fp8`: scales for Q, K, and V of every attention layer of the language model. The engine
  stores the KV cache as E4M3 codes.

The token embedding table and the vision position table are not quantized. Scales are computed with max
calibration: the scale is the largest absolute value divided by 448. The command calibrates on its default image
dataset, the first 128 samples of the validation split of MMMU, which it downloads from Hugging Face. Calibration
takes about one minute.

Example output:

```text
Inserted 1340 quantizers
...
Saved to /path/to/alpamayo2-edge-vlm-fp8 (total 60.0s)
```

The output directory contains `model.safetensors`. For each quantized linear layer, the file contains
`<layer>.weight` (E4M3), `<layer>.weight_scale`, and `<layer>.input_scale`. For each attention layer of the
language model, it also contains `self_attn.v_proj.v_scale`.

> **Note:** The weights and the weight scales are the same on every machine. The input scales are measured in FP16
> on the GPU and can differ by a few tenths of a percent between machines. Such a difference can change the
> reasoning text of a request in which two tokens are almost equally likely. On the 644 evaluation clips, a
> checkpoint quantized on a second machine produced a different text for 111 clips and the same accuracy (minADE6
> of 0.846 m, compared to 0.845 m).

## Write the Weight Files

`tools/prepare_checkpoint.py` requires PyTorch and `safetensors`. Both are part of the server environment described
in [serve.md](serve.md#install-the-server-environment). The script runs on the CPU.

The command below writes all six files for speculative decoding. For greedy decoding, omit the
`--drafter "$A2E_DRAFTER"` line and use a directory without drafter files. The script leaves existing drafter
files in place when you omit `--drafter`.

```bash
export A2E_CHECKPOINT=/path/to/alpamayo2-edge-fp8

python tools/prepare_checkpoint.py \
  --model "$WORKSPACE/alpamayo2-edge-bf16" \
  --quantized "$WORKSPACE/alpamayo2-edge-vlm-fp8/model.safetensors" \
  --drafter "$A2E_DRAFTER" \
  --out "$A2E_CHECKPOINT"
```

The script accepts the following arguments:

- `--model <dir>`: directory with the BF16 model. **Required.**
- `--out <dir>`: output directory. **Required**, except with `--vlm`.
- `--quantized <file>`: FP8 checkpoint from the previous step. Without it, `lm-fp8.safetensors` and
  `vision-fp8.safetensors` are not written.
- `--drafter <file>`: BF16 weights of the optional drafter. Without it, `drafter-fp8.safetensors` and
  `drafter-scales.json` are not written.
- `--vlm <dir>`: writes the vision encoder and the language model to this directory for the quantizer, and writes
  no weight files. See the previous step.

The script performs the following conversions:

| File | Conversion |
| --- | --- |
| `lm-fp8.safetensors` | Renames the tensors. Fuses the q, k, and v matrices of each layer into one matrix: each matrix is dequantized with its own scale, and the stacked matrix is rounded to E4M3 with the largest of the three scales. |
| `vision-fp8.safetensors` | Renames the tensors. Takes the patch embedding unquantized from the BF16 model. |
| `action-fp8.safetensors` | Rounds each weight matrix of the action head to E4M3 with one scale (largest absolute value / 448). The q, k, and v matrices of each layer are stacked into one matrix. |
| `drafter-fp8.safetensors` | Rounds each weight matrix of the drafter to E4M3 in the same way (only with `--drafter`). |

All weight files are staged in a temporary directory beside `--out` and published only after every conversion and
source-model verification check succeeds, so a failure leaves any existing checkpoint in `--out` untouched. The
script fails if the input contains an unmapped tensor or if `--quantized` does not match `--model`.

The script also copies `action-scales.json` (and `drafter-scales.json` with `--drafter`) from `tools/scales/` to
`--out`, preserving any scale file already present in `--out`.

After this step, `--out` contains a complete runnable checkpoint (4 files without `--drafter`, or 6 files with
`--drafter`).

## Measure the Activation Ranges

The action head and the drafter run with E4M3 activations. Their scales come from JSON files holding the largest
absolute value of each quantized activation, measured on calibration requests. The scale of an activation is its
value divided by 448.

This step is optional. The ranges in `tools/scales/` apply to the released weights. Measure the ranges again for
an action head or a drafter with other weights, for example after fine-tuning. The script replaces the JSON files
in the checkpoint directory.

With the released weights, re-measuring on your own samples makes no practical difference: on the 644 evaluation
clips, calibrating on the single public sample from [Record a Sample](../README.md#2-record-a-sample) yields
minADE6 of 0.846 m versus 0.845 m with `tools/scales/`, and identical reasoning text.

`tools/calibrate.py` measures the ranges on DRIVE AGX Thor. It runs the vision encoder and the language model in
the engine, so build the engine first (see [Build](../README.md#2-build)). The script requires PyTorch and
`safetensors` from the server environment.

Copy the following to the board:

- The weight files from the previous step, in the checkpoint directory.
- The BF16 model (and optional drafter weights). The script reads only the action head from the model, stored in
  `00001.safetensors`.
- The calibration requests: one `<name>/packed.safetensors` per request, recorded as described in
  [Record a Sample](../README.md#2-record-a-sample).

```bash
python tools/calibrate.py \
  --checkpoint "$A2E_CHECKPOINT" \
  --model "$WORKSPACE/alpamayo2-edge-bf16" \
  --samples /path/to/samples
```

Pass `--drafter "$A2E_DRAFTER"` when calibrating a drafter as well.

The script accepts the following arguments:

- `--checkpoint <dir>`: directory with the FP8 weight files. The script writes the JSON files here. **Required.**
- `--model <dir>`: directory with the BF16 model. **Required.**
- `--samples <dir>`: directory with one `<name>/packed.safetensors` per calibration request. A sample directory can
  include `noise.npy` with the starting noise for that sample. **Required.**
- `--drafter <file>`: BF16 weights of the drafter. Without it, `drafter-scales.json` is not written.
- `--steps <N>`: number of Euler steps of the action head during calibration. Defaults to `10`, the model's own
  setting.
- `--library <file>`: path to `libalpamayo2edge.so`. Defaults to `build/libalpamayo2edge.so`.

For each sample, the script runs the request in the engine, reads the KV cache and tapped layer outputs, runs the
action head in FP32 with its BF16 weights (and, with `--drafter`, the drafter in FP16 with its BF16 weights), and
records the largest absolute value of each activation over all samples. The script starts the engine with
placeholder ranges so the measured values do not depend on previous scale files.

Example output:

```text
sample_000: 3256 prompt rows, 21 text tokens
...
wrote /path/to/alpamayo2-edge-fp8/action-scales.json
wrote /path/to/alpamayo2-edge-fp8/drafter-scales.json
```

## Format and Provenance of the Scale Files

### Provenance of `tools/scales/`

The two checked-in files in `tools/scales/` contain only aggregate per-layer activation maxima (no sample data or
weights):

- **`tools/scales/action-scales.json`**: measured with `tools/calibrate.py --steps 10` on DRIVE AGX Thor against
  [`nvidia/Alpamayo2-Edge`](https://huggingface.co/nvidia/Alpamayo2-Edge) revision
  `b92b6aa326bd3e2235db28f248ad5a30b5890e64` (FP8 VLM quantized with TensorRT Edge-LLM `v0.12.0` / ModelOpt
  `0.45.0`) over 10 reference driving samples (`sample_000` through `sample_009`, drawn from internal driving clips
  with the 6-camera rig). Users reproducing scales from public data can run `tools/calibrate.py` on samples
  recorded from [`nvidia/PhysicalAI-Autonomous-Vehicles`](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
  via `alpamayo2_edge.inference`.
- **`tools/scales/drafter-scales.json`** contains the ranges measured in the same run for the 5-layer drafter.
  Its weights match [`nvidia/Alpamayo2-Edge-DFlash2`](https://huggingface.co/nvidia/Alpamayo2-Edge-DFlash2)
  revision `865cfb0994570520fad41ef03689da548559e11c`.

### JSON Format

`action-scales.json` contains one finite positive value per layer (28 layers) of the action head for each
activation:

```json
{
  "data": "<name of the samples directory>",
  "samples": ["<sample>", "..."],
  "amax": {
    "qkv_in": [0.91, "..."],
    "q": [3.51, "..."],
    "k": [2.15, "..."],
    "v": [3.21, "..."],
    "o_in": [0.036, "..."],
    "fc1_in": [1.68, "..."],
    "fc2_in": [8.32, "..."]
  }
}
```

| Key | Activation |
| --- | --- |
| `qkv_in`, `o_in`, `fc1_in`, `fc2_in` | Input of the q/k/v, output, and two MLP matrices of each layer |
| `q`, `k`, `v` | Q, K, and V of the attention of each layer |

`drafter-scales.json` has the same structure, with two scalar entries (`taps` and `context`) and 5-element per-layer
arrays for `qkv_in`, `o_in`, `gate_up_in`, `down_in`, `k`, and `v`. The engine reads only `amax` and rejects
missing, non-numeric, non-positive, or non-finite entries at startup.

## Known Limitations

- The activation ranges in `tools/scales/` apply to the released action head and drafter. Measuring ranges for
  other weights requires DRIVE AGX Thor.
- The language model and vision encoder were calibrated on general image question answering data (MMMU), not on
  driving data.
