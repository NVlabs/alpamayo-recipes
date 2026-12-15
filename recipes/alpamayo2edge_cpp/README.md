# Alpamayo 2 Edge C++ Inference

Run Alpamayo 2 Edge on NVIDIA DRIVE AGX Thor with a C++ inference engine. The recipe builds the engine and its
CUDA kernels ahead of time with `make`. The engine takes a tokenized prompt and camera-image patches and returns the
reasoning tokens and six candidate trajectories. It does not use Python or PyTorch at run time.

For **greedy decoding**, [prepare the FP8 checkpoint](docs/checkpoint.md) from
[`nvidia/Alpamayo2-Edge`](https://huggingface.co/nvidia/Alpamayo2-Edge). For **speculative decoding**, include the
optional 5-layer drafter from
[`nvidia/Alpamayo2-Edge-DFlash2`](https://huggingface.co/nvidia/Alpamayo2-Edge-DFlash2) during checkpoint preparation.
The engine automatically uses the drafter when both `drafter-fp8.safetensors` and `drafter-scales.json` are in
the checkpoint directory. See [Outputs and Expected Signals](#outputs-and-expected-signals) for a comparison of
latency, memory use, and outputs.

## Table of Contents

- [Supported Workflow](#supported-workflow)
- [Tested With](#tested-with)
- [Host Preparation](#host-preparation)
- [DRIVE AGX Thor](#drive-agx-thor)
- [Outputs and Expected Signals](#outputs-and-expected-signals)
- [Simulator Server](#simulator-server)
- [C API](#c-api)
- [Key Files](#key-files)
- [Known Limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)

## Supported Workflow

The recipe uses:

- a C++ engine, `build/libalpamayo2edge.so`, with a C API in [`include/alpamayo2edge.h`](include/alpamayo2edge.h);
- CUDA kernels compiled ahead of time for the DRIVE AGX Thor GPU (`sm_110a`), including five persistent
  megakernels;
- a 4-file FP8 (E4M3) checkpoint of Alpamayo 2 Edge (`vision-fp8.safetensors`, `lm-fp8.safetensors`,
  `action-fp8.safetensors`, `action-scales.json`), plus an optional 5-layer DFlash2 drafter
  (`drafter-fp8.safetensors`, `drafter-scales.json`) for speculative decoding;
- `build/a2e_run` to run recorded requests and report stage timing;
- `tools/prepare_checkpoint.py` to write the FP8 weight files from the BF16 model, and `tools/calibrate.py` to
  measure the activation ranges of an action head or drafter with other weights;
- an optional Python server in `serve/` for closed-loop simulation with
  [AlpaSim](https://github.com/NVlabs/alpasim).

Each request runs four stages:

1. **Vision.** The vision encoder runs on camera frames that the engine has not seen before. Embeddings are cached
   per frame, so a 10 Hz drive encodes one new frame per camera per request.
2. **Prefill.** The full prompt, about 3,260 rows, runs through the language model.
3. **Text.** Without a drafter, the language model decodes greedily one verify pass per token. With the optional
   drafter loaded, the drafter proposes a block of tokens and the language model verifies the block in one pass,
   keeping only tokens that match the FP8 language model's greedy choice so the generated tokens are identical to
   the no-drafter greedy path for the same FP8 checkpoint.
4. **Action.** The flow-matching action head samples six 64-waypoint trajectories. It uses six Euler steps by
   default, and the number of steps can be set per request.

The [public DFlash2 configuration](https://huggingface.co/nvidia/Alpamayo2-Edge-DFlash2/blob/865cfb0994570520fad41ef03689da548559e11c/config.json)
sets `block_size` to 16. This engine uses 32 rows per block (`kBlock` in [`src/config.h`](src/config.h)) to reuse
the 32-row verification and output head megakernels on DRIVE AGX Thor. The first row holds the last accepted token,
leaving 31 positions for proposals. In a replay of the 644 evaluation clips with the released DFlash2 weights,
32-row blocks averaged 1.50 draft-and-verify rounds per clip, compared with 1.85 for 16-row blocks.

## Tested With

Other versions are untested. The kernels target `sm_110a` with 20 SMs and do not run on other GPUs.

| Component | Tested version |
| --- | --- |
| Board & OS | NVIDIA DRIVE AGX Thor developer kit, DRIVE OS 7.2.6.0 Linux, at least 7 GiB CUDA hugepage pool |
| CUDA & compiler | CUDA 13.4 toolkit (`nvcc`, CUDA runtime, cuBLAS), `g++` 13 (C++20), GNU `make` |
| Board Python (optional server / tools) | Python 3.12, `uv`, pinned `uv.lock` (PyTorch 2.10.0+cu130, torchvision 0.25.0+cu130) |
| Host FP8 quantization | NVIDIA GPU host, TensorRT Edge-LLM `v0.12.0` (ModelOpt `0.45.0`) |
| Model checkpoint | [`nvidia/Alpamayo2-Edge`](https://huggingface.co/nvidia/Alpamayo2-Edge) revision `b92b6aa326bd3e2235db28f248ad5a30b5890e64` |
| Optional drafter | [`nvidia/Alpamayo2-Edge-DFlash2`](https://huggingface.co/nvidia/Alpamayo2-Edge-DFlash2) revision `865cfb0994570520fad41ef03689da548559e11c` |

## Host Preparation

Prepare the FP8 checkpoint and record a sample on a host machine (checkpoint quantization requires an NVIDIA GPU;
sample recording can run on GPU or CPU), then copy the checkpoint directory and `packed.safetensors` to DRIVE AGX
Thor.

### 1. Prepare the Checkpoint

The engine loads four required files (plus two optional drafter files) from one directory:

| File | Required | Contents |
| --- | --- | --- |
| `vision-fp8.safetensors` | Yes | Vision encoder weights (E4M3) and scales, patch embedding and position table (FP16) |
| `lm-fp8.safetensors` | Yes | Language model weights (E4M3) and scales, embedding table (FP16), output head (E4M3) |
| `action-fp8.safetensors` | Yes | Action head weights (E4M3) and scales |
| `action-scales.json` | Yes | Action head activation ranges |
| `drafter-fp8.safetensors` | Optional | 5-layer DFlash2 drafter weights (E4M3) and scales (enables speculative decoding) |
| `drafter-scales.json` | Optional | Drafter activation ranges (required when `drafter-fp8.safetensors` is present) |

[Download the base model and optional drafter](docs/checkpoint.md#download-the-models), then prepare the FP8 files
in two steps:

1. Quantize the vision encoder and language model with
   [TensorRT Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM) `v0.12.0` (ModelOpt `0.45.0` max calibration).
2. [Write the weight files](docs/checkpoint.md#write-the-weight-files) with `tools/prepare_checkpoint.py` on the
   CPU. Pass `--drafter "$A2E_DRAFTER"` for speculative decoding. The script rounds the action head and optional
   drafter weights to E4M3 and copies the activation ranges for the released weights from `tools/scales/`.

For an action head or drafter with fine-tuned weights, measure new ranges on the board with `tools/calibrate.py`.

### 2. Record a Sample

`a2e_run` reads the model inputs saved by the [alpamayo2-edge](https://github.com/NVlabs/alpamayo2-edge) inference
script:

```bash
git clone https://github.com/NVlabs/alpamayo2-edge.git alpamayo2-edge-src
cd alpamayo2-edge-src
uv sync --locked --extra dataset --dev
source .venv/bin/activate
hf auth login

python -m alpamayo2_edge.inference \
  --model-id nvidia/Alpamayo2-Edge \
  --manifest examples/nav_samples.json \
  --output outputs/sample
```

The script uses a GPU by default. On a host without a GPU, add `--device cpu --dtype bfloat16` (about 3 minutes
per sample). Each sample directory under `outputs/sample` contains a `packed.safetensors` file with two tensors
read by `a2e_run`:

| Tensor | Shape and type | Description |
| --- | --- | --- |
| `tokenized_data.input_ids` | `[1, rows]` int64 | Prompt token IDs. Image rows contain the image token (19). |
| `tokenized_data.pixel_values` | `[patches, 768]` float32 | Normalized 16x16 patches of all frames, in prompt order. |

## DRIVE AGX Thor

### 1. Reserve GPU Memory

DRIVE OS reserves a pool of 2 MiB hugepages for CUDA at boot. The default pool is 3072 pages (6 GiB). The engine
allocates 5.6 GiB without a drafter (6.2 GiB with a drafter) and the simulator server uses about 7 GiB, so increase
the pool before running. Run as root on the board:

```bash
echo 4096 > /proc/sys/vm/nr_hugepages
grep HugePages_Total /proc/meminfo
```

4096 pages reserve 8 GiB until the next boot, which is enough for `a2e_run` or one server. Check that
`HugePages_Total` shows the requested value; if lower, reboot the board and run the command again before starting
other processes. The measurements below used 10240 pages (20 GiB). A `vm.nr_hugepages` entry in `/etc/sysctl.d`
does not persist because `nv_hugetlbfs_init.service` overwrites it; run the command from a systemd unit that starts
after that service to persist across boots.

### 2. Build

Run the build on the board:

```bash
export WORKSPACE=/path/to/workspace

git clone https://github.com/NVlabs/alpamayo-recipes.git "$WORKSPACE/alpamayo-recipes"

cd "$WORKSPACE/alpamayo-recipes/recipes/alpamayo2edge_cpp"
make -j8 CUDA=/usr/local/cuda-13.4
```

The build compiles 38 kernel sources and the C++ engine into `build/libalpamayo2edge.so`, then builds
`build/a2e_run` (about 25 seconds on the board; nothing is compiled at run time).

Installing the recipe as a Python package runs the same build and also installs the dependencies of the simulator
server and checkpoint tools:

```bash
cd "$WORKSPACE/alpamayo-recipes/recipes"
uv venv .venv --python 3.12
source .venv/bin/activate
CUDA_HOME=/usr/local/cuda-13.4 uv sync --project alpamayo2edge_cpp --frozen --active --inexact
```

Use `uv sync` as shown (`uv pip install` does not use `uv.lock`, and from `recipes/` does not read this recipe's
`[tool.uv]` settings). Pass additional `make` variables in `A2E_MAKE_ARGS`, for example
`A2E_MAKE_ARGS="EXTRA_INCLUDE=-I<dir>"`. If `nvcc` is not found under `CUDA_HOME`, or if `A2E_SKIP_ENGINE=1` is
set, only the Python package is installed and any stale engine binaries in `build/` are removed; run `make`
afterwards to build the engine.

Build variables accepted by `make`:

- `CUDA=<dir>`: CUDA toolkit root. Defaults to `/usr/local/cuda`.
- `CUDA_LIBDIR=<dir>`: directory that contains `libcublas.so`. Defaults to the first of
  `$(CUDA)/thor/targets/aarch64-linux/lib`, `$(CUDA)/targets/aarch64-linux/lib`, and `$(CUDA)/lib64` that exists.
- `EXTRA_INCLUDE=-I<dir>`: additional include path when the board's CUDA toolkit has `libcublas.so` without
  `cublas_v2.h` and `cublas_api.h` in `$(CUDA)/include` (for example
  `-I/usr/local/cuda-13.4/thor/targets/aarch64-linux/include`).
- `ARCH=<arch>`: GPU architecture passed to `nvcc`. Defaults to `110a`.
- `BUILD=<dir>`: output directory. Defaults to `build` (cannot be overridden through `A2E_MAKE_ARGS`).

### 3. Run One Request

```bash
export A2E_CHECKPOINT=/path/to/alpamayo2-edge-fp8

build/a2e_run --checkpoint "$A2E_CHECKPOINT" --sample /path/to/packed.safetensors
```

`a2e_run` accepts:

- `--checkpoint <dir>`: directory with the FP8 checkpoint files (4 required files; optional drafter files enable
  speculative decoding). **Required.**
- `--sample <file>`: `packed.safetensors` of one recorded request.
- `--repeat <N>`: number of timed requests after the first one. Defaults to `5`.
- `--steps <N>`: number of Euler steps of the action head. Defaults to `6`.
- `--out <dir>`: directory for `tokens.npy`, `actions.npy`, and `image_embeddings.npy`.
- `--set <dir>`: run every `<dir>/<name>/packed.safetensors` through one engine and write each result to
  `<out>/<name>/`. Requires `--out`. A sample directory can include `noise.npy` with the starting noise of the
  trajectories; otherwise every sample starts from the fixed default noise.

## Outputs and Expected Signals

Example output on the public navigation sample (`ea7bbd31-b7a5-4972-8dbd-7089e6b53de4_4000000`, 3261 prompt rows,
22 output tokens) without a drafter (4-file checkpoint, greedy mode):

```text
engine ready: 5.60 GiB of GPU memory
prompt: 3261 rows; 5 vision passes
tokens: 12230 8051 1419 ... 135084
text: 22 tokens in 21 rounds, proposals kept per round: 0 0 ... 0
closest token choice: a logit margin of 0.305
actions: largest magnitude 5.4855

| stage (median of 5 requests, one new frame per camera) | ms |
|---|---|
| vision (6 new frames, 1 pass) | 12.43 |
| prefill (3261 rows) | 35.72 |
| reasoning text (22 tokens, 21 rounds) | 180.41 |
| action (6 Euler steps) | 17.22 |
| request | 245.78 |
repeats equal the first request's tokens and actions
```

With the optional 5-layer DFlash2 drafter present in the same checkpoint directory, the engine produces the exact
same 22 tokens (`"Decelerate and turn right at the intersection to follow our route, as the roadway is clear."`),
the exact same `actions.npy`, and the exact same `image_embeddings.npy` (`max_abs_diff = 0`), in 3 draft-and-verify
rounds instead of 21 greedy passes (~32–37 ms for text, ~93–110 ms total depending on GPU clocks; 75.2 ms mean
excluding vision across 10 reference driving clips at 2.10 mean rounds, vs. 258.0 ms without a drafter).

- The first request encodes all 22 frames in five vision passes. Subsequent timed requests drop and re-encode only
  the newest frame of each camera (1 vision pass).
- The last line verifies that repeated requests return bit-identical tokens and actions to the first request.
- **Precision and reference comparison:** Speculative decoding matches greedy decoding of the **same FP8 language
  model** bit for bit (`tokens.npy` and `actions.npy` exact on 10/10 driving clips and the public sample). FP8
  inference is not bit-identical to the BF16 PyTorch reference (`alpamayo2_edge.inference`): on the public sample
  above, the BF16 CPU reference produces `"Slow down and turn right at the intersection to follow our route, as the
  roadway is clear."`, while the FP8 C++ engine produces `"Decelerate and turn right at the intersection to follow
  our route, as the roadway is clear."` (matching the FP8 TensorRT Edge-LLM recipe). A checkpoint quantized on
  another machine can also differ on near-tie logits; see
  [docs/checkpoint.md](docs/checkpoint.md#quantize-the-language-model-and-vision-encoder).

Indicative measurements on one DRIVE AGX Thor developer kit (DRIVE OS 7.2.6.0, CUDA 13.4, 6 Euler steps unless
noted):

| Measurement | Value |
| --- | --- |
| Public sample, greedy (no drafter, 4-file checkpoint, 22 tokens) | ~246 ms (vision 12.4, prefill 35.7, text 180.4, action 17.2), 5.60 GiB |
| Public sample, speculative (with optional 5-layer drafter, 3 rounds) | ~93–110 ms, 6.23 GiB |
| Request with 1–2 drafter rounds (peak clocks) | ~72–83 ms |
| Request in a simulated 10 Hz drive (with cached guess reuse) | ~71 ms, including image preprocessing |
| minADE6 on 644 evaluation clips (`--steps 6` / `--steps 10`) | 0.848 m / ~0.828 m |
| Checkpoint load time | a few seconds |

- **644-clip minADE6 configuration:** Measured by running
  `build/a2e_run --checkpoint "$A2E_CHECKPOINT" --set <clips_dir> --out <out_dir> --steps 6` on the 644 clips
  listed in `data/1005_7cam_gold_eval_metadb_public.parquet` at the repository root (with fixed per-clip
  `noise.npy`), prepared from `nvidia/Alpamayo2-Edge` revision `b92b6aa326bd3e2235db28f248ad5a30b5890e64` using
  the ranges in `tools/scales/`. With the drafter, text averages 1.50 rounds on these clips. Setting `--steps 10`
  (the model's native Euler step count) adds about 11 ms and improves minADE6 by about 0.02 m. The external
  trajectory scoring script is not part of this recipe.
- The simulated drive is described in [docs/serve.md](docs/serve.md#expected-latency).

These values are measurements for the tested checkpoint and software versions, not general acceptance thresholds.

## Simulator Server

`serve/` contains a Python server that connects the engine to a closed-loop simulator. See
[docs/serve.md](docs/serve.md) for setup and usage, and [docs/protocol.md](docs/protocol.md) for the message
format. Because the server passes the previous reasoning text of each session as `request.guess`, consecutive
frames whose reasoning does not change skip text decoding altogether—even without a drafter.

## C API

The C API is declared in [`include/alpamayo2edge.h`](include/alpamayo2edge.h). Pass each camera frame to the engine
once under a key, then reference the 22 frames of a request by key:

```c
#include "alpamayo2edge.h"

a2e_engine* engine;
a2e_options options = {checkpoint_dir, 0};
if (a2e_create(&options, &engine)) fail(a2e_last_error());

/* Once per new camera frame: float32 [patches, 768] normalized patches. */
a2e_put_frame(engine, key, camera, patches, 0);

a2e_request request = {0};
request.input_ids = ids;          /* prompt token IDs */
request.rows = rows;
request.frames = keys;            /* 22 frame keys in prompt order */
request.guess = previous_tokens;  /* optional: reasoning tokens of the previous request */
request.guess_tokens = previous_count;
request.action_steps = 0;         /* optional: Euler steps of the action head, 0 selects 6 */

a2e_result result;
if (a2e_infer(engine, &request, &result)) fail(a2e_last_error());
/* result.tokens: reasoning tokens; result.actions: [6][64][2] */
```

| Function | Purpose |
| --- | --- |
| `a2e_create`, `a2e_destroy` | Load the checkpoint and allocate GPU buffers; release them. |
| `a2e_camera_patches`, `a2e_camera_size` | Return the number of patches and the size in pixels of a frame of a camera. |
| `a2e_put_frame`, `a2e_has_frame`, `a2e_drop_frame` | Add a camera frame, check whether the engine holds it, remove it. |
| `a2e_infer` | Run one request. |
| `a2e_last_error` | Return the message of the last failed call on the calling thread. |
| `a2e_device_bytes` | Return the GPU memory that the engine has allocated. |
| `a2e_keep_states`, `a2e_states_info`, `a2e_read_state` | Read the KV cache and the tapped layer outputs of a request. Used by `tools/calibrate.py`. |

The engine does not tokenize prompts or decode images. The server in `serve/` shows how to prepare the inputs with
the `alpamayo2_edge` package and how to convert actions to trajectories.

Set `request.guess` to the reasoning tokens of the previous request in a drive. The engine verifies them during
prefill, and tokens that are still valid do not need another round. The prefill and the text stage use different
kernels, and their results differ slightly in rounding; a request with a guess can therefore select another token
than the same request without one when two tokens have nearly equal logits.

The library runs one call at a time. A call from another thread waits until the call in progress returns. The engine
runs on the CUDA device that is current for the thread that calls `a2e_create`. Use one engine per process.

## Key Files

| Path | Purpose |
| --- | --- |
| `Makefile` | Builds the kernels, the engine, and `a2e_run` |
| `include/alpamayo2edge.h` | C API of the engine |
| `src/engine.cpp` | Request flow, frame cache, and C API implementation |
| `src/vision.cpp`, `src/lm.cpp`, `src/drafter.cpp`, `src/action.cpp` | Model stages |
| `src/glue.cu` | Small CUDA operations between kernels |
| `kernels/kernels.h` | Declaration and description of every kernel launch function |
| `kernels/<stage>/*.cu` | CUDA kernels for `vision`, `prefill`, `decode`, `drafter`, `action`, `frames`, and `common` |
| `kernels/megakernel/` | Five generated megakernel sources and the headers they share (`itypes/`, `a2e_fp8*/`) |
| `tools/a2e_run.cpp` | Command-line runner |
| `tools/prepare_checkpoint.py` | Writes the FP8 weight files from the BF16 model |
| `tools/scales/` | Activation ranges of the released action head and drafter |
| `tools/calibrate.py` | Measures the activation ranges of the action head and the drafter on the board |
| `serve/` | Simulator server and its single-file client |
| `setup.py`, `pyproject.toml` | Python package: builds the engine with `make` and lists the server dependencies |
| `docs/` | Checkpoint preparation, serving guide, and protocol reference |

## Known Limitations

- The kernels are compiled for DRIVE AGX Thor (`sm_110a`). The megakernels are generated for 20 SMs and for the
  layer sizes of this model, so they do not support other GPUs or model sizes.
- A prompt can have at most 3328 rows.
- A request must contain 22 frames from 6 cameras: 5 frames of 576 x 320 pixels (width x height) from two cameras
  and 3 frames of 416 x 224 pixels from four cameras.
- A reasoning text has at most 49 tokens. A longer text is cut at this length and has no end token.
- FP8 inference is not bit-identical to the BF16 model. The reasoning text can differ when two tokens have nearly
  equal logits.

## Troubleshooting

- `nvcc fatal: Failed to preprocess host compiler properties`: the temporary directory is full. Set `TMPDIR` to a
  directory with free space (for example `/dev/shm`) and run `make` again.
- `cublas_v2.h: No such file or directory`: the CUDA toolkit on the board keeps cuBLAS headers under its target
  directory. Pass `EXTRA_INCLUDE=-I/usr/local/cuda-13.4/thor/targets/aarch64-linux/include` (or copy `cublas_v2.h`
  and `cublas_api.h` from `.venv/lib/python3.12/site-packages/nvidia/cu13/include` into an empty directory and pass
  that directory in `EXTRA_INCLUDE`).
- `cudaMalloc: out of memory` from `a2e_create`: increase the hugepage pool as described in
  [Reserve GPU Memory](#1-reserve-gpu-memory), or stop other processes that use the GPU.
- `the megakernels' instruction queues are dealt for 20 SMs`: the engine is running on a GPU other than DRIVE AGX
  Thor.
- `holds N patches; the prompt's 22 frames have 11568`: the sample was recorded with a different camera layout.
- `the engine does not hold frame K`: the request references a frame key that was not passed to `a2e_put_frame`, or
  that the engine has evicted. Call `a2e_put_frame` again for that frame.

## License

This recipe is licensed under Apache 2.0. See [LICENSE](LICENSE). Parts of the megakernel code come from
third-party projects, with modifications for DRIVE AGX Thor, and two of those files are also under the MIT License.
[NOTICE](NOTICE) lists the files that contain third-party code and gives the license terms of those projects. Model
weights are not part of this repository and have their own license terms.
