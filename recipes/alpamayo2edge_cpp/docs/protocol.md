# Server Protocol

This page describes the messages exchanged between a client, such as a simulator driver, and the server started
with `python -m alpamayo2edge_cpp.serve`. See [serve.md](serve.md) for setup. The Python client in
`serve/client.py` implements this protocol. Use this page to write a client in another language.

## Table of Contents

- [Transport](#transport)
- [Array Encoding](#array-encoding)
- [Metadata](#metadata)
- [Request](#request)
- [Response](#response)
- [Errors](#errors)

## Transport

The server listens on one TCP port and serves HTTP and WebSocket on it. It does not use TLS or authentication.

| Request | Response |
| --- | --- |
| `GET /healthz` | `200` with body `OK` after the model is loaded |
| `GET /client.py` | `200` with the Python client as text |
| WebSocket upgrade on any other path | The request and response exchange described below |

A WebSocket connection works as follows:

1. The server sends one binary message with its [metadata](#metadata).
2. The client sends a [request](#request) as one binary message, and the server replies with one binary
   [response](#response). The client can repeat this step. The server answers the requests of a connection in order.
3. If a request fails, the server sends the cause as one text message and closes the connection with code 1011.

Binary messages are [MessagePack](https://msgpack.org) maps with string keys. Messages are not compressed. A text
message from the server always indicates an error.

The server limits its load as follows:

- A request can have up to 256 MiB. The server closes the connection with code 1009 when a request is larger.
  Change the limit with `--max-request-mb`.
- The server answers one request at a time, and up to 8 further requests wait. A request that arrives when 8
  requests are waiting fails with the error `the server is busy`. Change the limit with `--max-waiting`.
- Up to 16 WebSocket connections can be open at the same time. The server refuses a further connection with HTTP
  status 503. Each connection uses `max_queue=1` as its WebSocket receive-queue high-water mark (allowing up to two
  complete unfragmented messages to be buffered while the active request runs). Change the limit with
  `--max-connections`.

## Array Encoding

A numeric array is encoded as a MessagePack map with four entries. The keys of this map are MessagePack `bin`
values, not strings:

| Key | Value |
| --- | --- |
| `__ndarray__` | `true` |
| `data` | `bin` with the array bytes in C order |
| `dtype` | `str` with the NumPy type string, for example `<f4` for little-endian float32, `<i8`, or `\|u1` |
| `shape` | Array of integers |

The type is a boolean, an integer, or a floating-point type, and `data` has exactly the bytes of the shape. The
server rejects an array with another type or size.

A NumPy scalar is encoded as a map with the `bin` keys `__npgeneric__` (`true`), `data` (the value), and `dtype`
(the type string). Lists of plain integers and floats can be sent as MessagePack arrays.

## Metadata

The first message from the server contains:

| Key | Value |
| --- | --- |
| `model` | `"alpamayo2-edge"` |
| `runtime` | `"alpamayo2edge_cpp"` |
| `candidates` | `6`, the number of trajectories per response |
| `waypoints` | `64`, the number of points per trajectory at 0.1 s intervals |

## Request

| Key | Type | Required | Description |
| --- | --- | --- | --- |
| `images` | Array of 22 items | Yes | Each item is a uint8 `[H, W, 3]` RGB array, a `bin` with a JPEG or PNG file, or `nil` for a frame that the server already holds. See [Frame Size](#frame-size). |
| `camera_ids` | Array of 22 integers | Yes | Camera of each frame: 0 cross left, 1 front wide, 2 cross right, 3 rear left, 5 rear right, 6 front tele. |
| `timestamps_us` | Array of 22 integers | Yes | Capture time of each frame in microseconds. |
| `navigation` | `str` | Yes | Navigation instruction, for example `"Continue straight."`. Must not be empty. |
| `ego_history_xyz` | float32 array `[20, 3]` | Yes | Ego positions at 0.1 s intervals ending at t0, in the rig frame at t0. |
| `ego_history_rot` | float32 array `[20, 3, 3]` | Yes | Ego rotation matrices for the same timestamps. |
| `session` | `str` | No | Identifier of the drive, up to 256 characters. Defaults to `""`. Drives that run at the same time must use different identifiers, because the server stores the frames under this identifier. |
| `noise_seed` | Integer | No | Seed for the trajectory sampling noise. Without it, every request uses the same noise. |
| `action_steps` | Integer | No | Number of Euler steps of the action head, 1 to 64. Defaults to the setting of the server. |
| `scene` | `str` | No | Scene name. The server writes it to its log when a session starts. |

The 22 frames can be sent in any order. Each request must contain:

| Cameras | Frames per camera | Capture times |
| --- | --- | --- |
| 0, 2, 3, 5 | 3 | t0 - 1.0 s, t0 - 0.1 s, t0 |
| 1, 6 | 5 | t0 - 2.0 s, t0 - 1.0 s, t0 - 0.5 s, t0 - 0.1 s, t0 |

The server sorts the frames of each camera by capture time. It does not check the time spacing.

### Frame Size

The image processor of the model resizes each frame with `smart_resize` using each camera's pixel bounds, and the
engine intentionally accepts only input resolutions that `smart_resize` maps to its fixed camera grids: 576 x 320
pixels for cameras 1 and 6, and 416 x 224 pixels for cameras 0, 2, 3, and 5. Common 16:9 resolutions such as
1920 x 1080 or 1280 x 720 map to these exact sizes; resolutions that map to another grid (for example, 4:3 frames
or lower 16:9 resolutions such as 544 x 306, which `smart_resize` maps to 544 x 320) and frames with more than
4096 pixels on a side are rejected.

### Frame Reuse

The server stores each frame under its session, camera, and capture time. A frame that was sent earlier in the same
session can be sent as `nil` in later requests. In a drive at 10 Hz, 16 of the 22 frames of a request are the newest
frames of earlier requests. A client that sends each frame once therefore uploads 6 frames per request after the
first 2 seconds of the drive.

A frame that is sent with data is always used as sent. An array replaces the frame stored for the same session,
camera, and capture time, and the server processes it again. Send `nil` for frames that the server already holds.

The server stores at most 512 frames and evicts the least recently used frames first. Sending `nil` for a frame that
the server no longer holds is an error. Send the request again with all 22 frames.

## Response

| Key | Type | Description |
| --- | --- | --- |
| `trajectory_xyz` | float32 array `[6, 64, 3]` | Six candidate trajectories with positions from 0.1 s to 6.4 s after t0, in the rig frame at t0. |
| `trajectory_rot` | float32 array `[6, 64, 3, 3]` | Rotation matrices along each trajectory. |
| `reasoning` | `str` | Reasoning text. |
| `server_timing` | Map | Server-side times in milliseconds. See the table below. |
| `tokens` | int64 array `[n]` | Token IDs of the reasoning text, including the end token. A text has at most 49 tokens. A longer text is cut at this length and has no end token. |
| `actions` | float32 array `[6, 64, 2]` | Model output before conversion to trajectories: normalized acceleration and curvature per waypoint. |
| `rounds` | Integer | Number of draft-and-verify rounds used for the text. |
| `frames_new` | Integer | Number of frames in this request that the server had not received before. |
| `vision_passes` | Integer | Number of vision encoder passes for this request. |
| `guess_kept` | Integer or `nil` | Number of tokens that the engine reused from its guess, or `nil` if the prompt left no rows for a guess. The guess is the previous text of the session, or the text `<NOMINAL>` for the first request of a session. |
| `action_steps` | Integer | Number of Euler steps that the action head used. |

The six trajectories are samples from the model and are not ranked. The client selects one.

`server_timing` contains:

| Key | Description |
| --- | --- |
| `preprocess_ms` | Time to decode and resize new frames and to build the prompt. |
| `model_ms` | Time in the engine for vision, prefill, text, and action. |
| `total_ms` | `preprocess_ms` plus `model_ms` plus the time to build the response. |
| `infer_ms` | Time from receiving the request to having the response ready, including time spent waiting for requests of other connections. |

## Errors

The error message is one line of at most 1000 characters: the type of the error and its cause. The server writes the
traceback to its log and does not send it.

| Message contains | Cause |
| --- | --- |
| `missing inputs` | A required key is missing. |
| `expected frames per camera` | The request does not contain 3, 5, 3, 3, 3, and 5 frames for cameras 0, 1, 2, 3, 5, and 6. |
| `was sent as None, but this server does not hold it` | A `nil` frame was never sent in this session, or the server has evicted it. |
| `navigation must be a nonempty text` | The navigation instruction is empty. |
| `ego history must be finite` | The ego history contains NaN or infinity. |
| `is resized to` | A frame does not have the aspect ratio of its camera. See [Frame Size](#frame-size). |
| `on a side` | A frame has more than 4096 pixels on a side. See [Frame Size](#frame-size). |
| `neither a uint8 [H, W, 3] array nor a JPEG or PNG file` | A frame cannot be read. |
| `session must be a text` | The session is not a text of at most 256 characters. |
| `the server is busy` | Too many requests are waiting for the GPU. Send the request again later. |
| `a message cannot hold values of the type` | An array or a scalar has a type that is not a boolean, an integer, or a floating-point type. See [Array Encoding](#array-encoding). |

The server closes the connection after an error. Open a new connection. If the previous connection sent frames as
`nil`, start a new session or send all 22 frames again.
