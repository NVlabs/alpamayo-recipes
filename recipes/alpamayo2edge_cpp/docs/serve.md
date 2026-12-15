# Serving Alpamayo 2 Edge for Closed-Loop Simulation

This guide runs the engine as a WebSocket server on the board and sends requests to it from a closed-loop simulator
such as [AlpaSim](https://github.com/NVlabs/alpasim). Each request contains 22 camera frames, a navigation
instruction, and two seconds of ego history. The response contains the reasoning text and six candidate
trajectories.

The server is a Python process that loads `build/libalpamayo2edge.so`. Python handles the network protocol and
prepares the model inputs with the [`alpamayo2_edge`](https://github.com/NVlabs/alpamayo2-edge) package. The model
runs in the C++ engine.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Install the Server Environment](#install-the-server-environment)
- [Download the Processor Files](#download-the-processor-files)
- [Start the Server](#start-the-server)
- [Send a Request](#send-a-request)
- [Request Arguments](#request-arguments)
- [Response Fields](#response-fields)
- [Connect a Simulator](#connect-a-simulator)
- [Expected Latency](#expected-latency)
- [Known Limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)

## Prerequisites

Follow the [recipe README](../README.md) to build the engine, prepare the checkpoint, and increase the GPU memory
pool. The server requires:

- `build/libalpamayo2edge.so`;
- the FP8 checkpoint directory in `A2E_CHECKPOINT`;
- at least 7 GiB of GPU memory reserved for CUDA; and
- Python 3.12 and `uv` on the board.

Run one server per board.

## Install the Server Environment

Run the following commands on the board from the `recipes/` directory of the repository:

```bash
cd "$WORKSPACE/alpamayo-recipes/recipes"
uv venv .venv --python 3.12
source .venv/bin/activate
CUDA_HOME=/usr/local/cuda-13.4 uv sync --project alpamayo2edge_cpp --frozen --active --inexact
```

`uv sync` installs the versions pinned in [`uv.lock`](../uv.lock): PyTorch 2.10.0 and torchvision 0.25.0 for CUDA
13, the `alpamayo2_edge` package, `msgpack`, and `websockets`. It also runs `make` for the engine, which only
rebuilds files that changed. The `alpamayo2_edge` package pins an older PyTorch
release. `pyproject.toml` overrides that pin because the server uses only the preprocessing code of the package.

## Download the Processor Files

The server reads the chat template, tokenizer, and image processor configuration of the model. It does not read
the weights.

```bash
hf auth login
hf download nvidia/Alpamayo2-Edge --local-dir "$WORKSPACE/alpamayo2-edge-release" --include "*.json" --include "*.jinja"
```

## Start the Server

Run the server from the `recipes/` directory with the environment active:

```bash
python -m alpamayo2edge_cpp.serve \
  --checkpoint "$A2E_CHECKPOINT" \
  --release "$WORKSPACE/alpamayo2-edge-release" \
  --port 8766 \
  --host 0.0.0.0
```

The server accepts the following arguments:

- `--checkpoint <dir>`: directory with the FP8 checkpoint files. **Required.**
- `--release <dir>`: directory with the processor files. **Required.**
- `--port <N>`: TCP port for HTTP and WebSocket. **Required.**
- `--host <address>`: address to bind. Defaults to `127.0.0.1`.
- `--action-steps <N>`: number of Euler steps of the action head for requests that do not set it. Defaults to `6`.
- `--library <file>`: engine library. Defaults to `build/libalpamayo2edge.so`.
- `--max-request-mb <N>`: largest request in MiB. The server closes the connection of a larger request. Defaults to
  `256`, which covers 22 uncompressed frames of 1920 x 1080 pixels.
- `--max-waiting <N>`: number of requests that can wait for the GPU while one request runs. A request beyond this
  number fails with `the server is busy`. Defaults to `8`.
- `--max-connections <N>`: number of WebSocket connections that can be open at the same time. The server refuses a
  further connection with HTTP status 503. Each connection sets `max_queue=1` as its WebSocket receive-queue
  high-water mark (up to two complete unfragmented requests of up to `--max-request-mb` can be buffered while its
  current request runs), so the two options together bound the memory for arriving requests. Defaults to `16`.

The server loads the checkpoint, runs two warm-up requests, and prints the following line after about 10 seconds:

```text
alpamayo2-edge ready on 0.0.0.0:8766
```

Check the server from another machine. Set `BOARD` to the address of the board:

```bash
export BOARD=192.0.2.10
curl "http://$BOARD:8766/healthz"
```

The command prints `OK`. The server does not use authentication or encryption. Bind it only to a trusted network.

## Send a Request

Install the client dependencies on the machine that runs the simulator and download the client from the server:

```bash
pip install numpy msgpack websockets
curl -O "http://$BOARD:8766/client.py"
```

The following script sends one request with random frames:

```python
import os

import numpy as np
from client import Client

# Cameras 0, 2, 3, and 5 send 3 frames each. Cameras 1 and 6 send 5 frames each.
T0_US = 2_000_000
AGES_US = {3: (1_000_000, 100_000, 0), 5: (2_000_000, 1_000_000, 500_000, 100_000, 0)}
FRAMES_PER_CAMERA = {0: 3, 1: 5, 2: 3, 3: 3, 5: 3, 6: 5}

frames, camera_ids, timestamps_us = [], [], []
for camera, count in FRAMES_PER_CAMERA.items():
    for age in AGES_US[count]:
        frames.append(np.random.randint(0, 256, (1080, 1920, 3), dtype=np.uint8))
        camera_ids.append(camera)
        timestamps_us.append(T0_US - age)

# 20 ego poses at 0.1 s intervals, ending at t0. This example drives straight at 8 m/s.
ego_xyz = np.zeros((20, 3), dtype=np.float32)
ego_xyz[:, 0] = -0.8 * np.arange(19, -1, -1)
ego_rot = np.tile(np.eye(3, dtype=np.float32), (20, 1, 1))

client = Client(os.environ["BOARD"], 8766)
client.reset(session="drive-1")
out = client.infer(frames, camera_ids, timestamps_us, "Continue straight.", ego_xyz, ego_rot)

print(out["reasoning"])
print(out["trajectory_xyz"].shape)  # (6, 64, 3)
print(out["server_timing"])
```

Call `client.infer` again with the next 22-frame window for each step of the drive. The client tracks which frames
it has already sent in the session and uploads only the new ones. At 10 Hz, each step uploads 6 frames after the
first 2 seconds of the drive.

## Request Arguments

`client.infer` accepts the following arguments:

| Argument | Shape and type | Description |
| --- | --- | --- |
| `frames` | 22 items | RGB frames as uint8 `[H, W, 3]` arrays, or JPEG or PNG bytes, at a resolution that the image processor resizes to the engine's fixed camera grids (576 x 320 for cameras 1 and 6; 416 x 224 for cameras 0, 2, 3, and 5), such as 1920 x 1080 or 1280 x 720. See [protocol.md](protocol.md#frame-size). |
| `camera_ids` | `[22]` int | Camera of each frame: 0 cross left, 1 front wide, 2 cross right, 3 rear left, 5 rear right, 6 front tele. |
| `timestamps_us` | `[22]` int | Capture time of each frame in microseconds. |
| `navigation` | str | Navigation instruction, for example `"Continue straight."`. |
| `ego_history_xyz` | `[20, 3]` float | Ego positions at 0.1 s intervals ending at t0, in the rig frame at t0. |
| `ego_history_rot` | `[20, 3, 3]` float | Ego rotation matrices for the same timestamps. |
| `noise_seed` | int, optional | Seed for the trajectory sampling noise. |
| `action_steps` | int, optional | Number of Euler steps of the action head for this request. |
| `replace` | bool, optional | Upload every frame that is not `None`, also a frame that was sent before. Use it when the data of a frame has changed. |

Each request must contain the following frames:

| Cameras | Frames per camera | Capture times |
| --- | --- | --- |
| 0, 2, 3, 5 | 3 | t0 - 1.0 s, t0 - 0.1 s, t0 |
| 1, 6 | 5 | t0 - 2.0 s, t0 - 1.0 s, t0 - 0.5 s, t0 - 0.1 s, t0 |

## Response Fields

| Key | Shape and type | Description |
| --- | --- | --- |
| `trajectory_xyz` | float32 `[6, 64, 3]` | Six candidate trajectories from 0.1 s to 6.4 s after t0, in the rig frame at t0. |
| `trajectory_rot` | float32 `[6, 64, 3, 3]` | Rotation matrices along each trajectory. |
| `reasoning` | str | Reasoning text. |
| `server_timing` | dict | Server-side times in milliseconds: `preprocess_ms`, `model_ms`, `total_ms`, and `infer_ms`. |
| `client_ms` | float | Round-trip time measured by the client, including the network. |

The response also contains `tokens`, `actions`, `rounds`, `frames_new`, `vision_passes`, `guess_kept`, and
`action_steps` for diagnostics. See [protocol.md](protocol.md) for these fields and for the message format used by
clients in other languages.

## Connect a Simulator

Call the server once per simulation step:

1. At the start of a drive, call `client.reset(session=<drive id>)`. Use one `Client` instance for each drive that
   runs in parallel.
2. At each step, call `client.infer(...)` with the 22 most recent frames, the navigation instruction, and the 20
   most recent ego poses.
3. Select one of the six candidates in `out["trajectory_xyz"]` and `out["trajectory_rot"]`.

For AlpaSim, pass `candidate_positions=out["trajectory_xyz"]`, `candidate_rotations=out["trajectory_rot"]`, and
`reasoning_text=out["reasoning"]`. The AlpaSim function `build_ego_history` returns the ego history in the layout
that the server expects.

## Expected Latency

The server was measured on a DRIVE AGX Thor developer kit with DRIVE OS 7.2.6.0 and CUDA 13.4. The test drive runs
at 10 Hz and sends 1920 x 1080 frames as arrays. The table shows medians over 30 requests:

| Stage | Time (ms) |
| --- | --- |
| Image preprocessing (6 new frames) | 5.2 |
| Model | 63.4 |
| Request | 71.4 |

- The model produced the same reasoning text at every step of this drive. The server passes the previous text of
  the session to the engine, and text that is still valid does not need another round. When the text changes, each
  round adds about 10 ms. See [Outputs and Expected Signals](../README.md#outputs-and-expected-signals).
- The times do not include the network. Six 1920 x 1080 arrays are 37 MB per request.
- Send frames as arrays instead of JPEG where possible. On DRIVE OS, JPEG frames are decoded partly on the CPU,
  which takes several times longer than uploading arrays.

These values are measurements for the tested checkpoint and software versions, not general acceptance thresholds.

## Known Limitations

- The server answers one request at a time, in the order received.
- The server keeps at most 512 frames across all sessions and evicts the least recently used frames first. If the
  server evicts frames of a running drive, the Python client sends all 22 frames of the current request again only
  when the call still has all 22 frame payloads (a continuation call passing `None` for previously sent frames raises
  `RuntimeError` on a cache miss).
- Frames are decoded and resized on the GPU. The results differ from the CPU preprocessing of the `alpamayo2_edge`
  package by at most a few intensity levels out of 255.
- The reasoning text is the greedy text of the FP8 model. When the previous text is reused, small rounding
  differences between the prefill and text-stage kernels can change the result if two tokens have nearly equal
  logits.

## Troubleshooting

- `uv sync` stops with an error from `make`: the engine build failed, and no package was installed. See
  [Troubleshooting](../README.md#troubleshooting) in the README. To install the server environment without building
  the engine, set `A2E_SKIP_ENGINE=1`.
- `FileNotFoundError: ... libalpamayo2edge.so is not built`: run `make` in `recipes/alpamayo2edge_cpp`, or pass
  `--library`.
- `401`, `403`, or gated-repository errors from `hf download`: run `hf auth login` and accept the model license on
  Hugging Face.
- `cudaMalloc: out of memory` at startup: increase the hugepage pool as described in
  [Reserve GPU Memory](../README.md#1-reserve-gpu-memory), and stop other servers on the board.
- `RuntimeError: server error` in the client: the server rejected the request. The error message gives the cause,
  and the server log has the traceback. See [protocol.md](protocol.md#errors). The client marks the connection
  closed, forgets sent frames, and reconnects before the next request, which uploads all 22 frames again.
- `the server refused the connection: HTTP 503` in the client: the server has `--max-connections` connections open.
  Close the clients that are no longer used, or start the server with a larger `--max-connections`.
- `the server did not answer within 120 s` in the client: the server accepted the request (or stalled while reading
  it) and sent no answer in time. The client waits for each send and answer for the `timeout` argument of `Client`,
  in seconds. The default is 120. The client closes the connection and reconnects before the next request, which
  uploads all 22 frames again.
- `was sent as None, but this server does not hold it`: the server evicted a frame that was passed to `client.infer`
  as `None`. Pass all 22 frames of the window to `client.infer`. The client then sends the frames again when the
  server no longer holds them.
