# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Client for the Alpamayo 2 Edge server started with `python -m alpamayo2edge_cpp.serve`.

This file is self-contained. It requires only numpy, msgpack, and websockets, and the server provides it at
`GET /client.py`. See docs/serve.md for usage and docs/protocol.md for the message format. All preprocessing runs on
the server.

Example:

    client = Client("<address>", <port>)
    client.reset(session="drive-1")
    out = client.infer(frames, camera_ids, timestamps_us, navigation, ego_history_xyz, ego_history_rot)
"""
import math
import time
import uuid

import msgpack
import numpy as np
import websockets.exceptions
import websockets.sync.client


def pack(obj):
    """Encode NumPy arrays and scalars as msgpack maps. Pass as `default` to `msgpack.packb`."""
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def numeric(name) -> np.dtype:
    """Return the NumPy type that a message names. A message holds booleans, integers, and floating-point numbers.

    Raises:
        ValueError: The name is not a type string, or it names another type, such as an object or a structured type.
    """
    if not isinstance(name, str):
        raise ValueError("the type of an array or a scalar must be a NumPy type string")
    dtype = np.dtype(name)
    if dtype.kind not in "biuf":
        raise ValueError(f"a message cannot hold values of the type {dtype}")
    return dtype


def unpack(obj):
    """Decode the maps written by `pack`. Pass as `object_hook` to `msgpack.unpackb`.

    Raises:
        ValueError: An array or a scalar does not have a numeric type, or the data of an array does not have the size
            of its type and shape.
    """
    if b"__ndarray__" in obj:
        dtype, shape, data = numeric(obj[b"dtype"]), obj[b"shape"], obj[b"data"]
        if not isinstance(shape, (list, tuple)) or any(type(n) is not int or n < 0 for n in shape):
            raise ValueError("the shape of an array must be a list of integers that are not negative")
        size = math.prod(shape) * dtype.itemsize
        if not isinstance(data, bytes) or len(data) != size:
            raise ValueError(f"an array of type {dtype} and shape {list(shape)} takes {size} bytes, and the message does not hold that many")
        return np.ndarray(buffer=data, dtype=dtype, shape=tuple(shape))
    if b"__npgeneric__" in obj:
        return numeric(obj[b"dtype"]).type(obj[b"data"])
    return obj


class Client:
    """Connection to the server. Use one instance for each drive that runs in parallel.

    Args:
        host: Address of the server.
        port: Port of the server.
        timeout: Seconds to wait for the connection, for the server metadata, and for sending and receiving each request.
    """

    def __init__(self, host: str, port: int, timeout: float = 120.0):
        self.address, self.timeout = f"ws://{host}:{port}", timeout
        self.ws = None
        self.connect()
        self.reset()

    def connect(self):
        """Open the connection and read the server metadata.

        Raises:
            TimeoutError: The server did not accept the connection or did not send its metadata in time.
            RuntimeError: The server refused the connection, for example because it has its most connections open.
        """
        try:
            ws = websockets.sync.client.connect(self.address, compression=None, max_size=None, open_timeout=self.timeout)
        except websockets.exceptions.InvalidStatus as refused:      # The server answered with an HTTP error.
            response = refused.response
            cause = (response.body or b"").decode(errors="replace").strip()
            raise RuntimeError(f"the server refused the connection: HTTP {response.status_code} {cause}") from None
        try:
            self.metadata = msgpack.unpackb(ws.recv(timeout=self.timeout), object_hook=unpack)
        except Exception:                                           # Do not keep a connection without its metadata.
            ws.close()
            raise
        self.ws = ws

    def reset(self, session: str | None = None, scene: str | None = None):
        """Start a new session. The next request uploads all 22 frames.

        Args:
            session: Identifier of the drive. Defaults to a new random identifier.
            scene: Scene name. The server only writes it to its log.
        """
        self.session, self.scene, self.sent = session or uuid.uuid4().hex, scene, set()

    def infer(self, frames, camera_ids, timestamps_us, navigation: str, ego_history_xyz, ego_history_rot, noise_seed: int | None = None,
              action_steps: int | None = None, replace: bool = False) -> dict:
        """Send one request and return the response.

        Args:
            frames: 22 RGB frames as uint8 [H, W, 3] arrays or JPEG/PNG bytes, at a resolution that the image processor
                resizes to the engine's fixed camera grids (576 x 320 for cameras 1 and 6; 416 x 224 for cameras 0, 2,
                3, and 5; for example 1920 x 1080 or 1280 x 720). A frame that was already sent in this session is not
                uploaded again and can be passed as None.
            camera_ids: Camera of each frame: 0 cross left, 1 front wide, 2 cross right, 3 rear left, 5 rear right,
                6 front tele. Cameras 0, 2, 3, and 5 send 3 frames (t0 - 1.0 s, t0 - 0.1 s, t0). Cameras 1 and 6
                send 5 frames (t0 - 2.0 s, t0 - 1.0 s, t0 - 0.5 s, t0 - 0.1 s, t0). The frames can be in any order.
            timestamps_us: Capture time of each frame in microseconds.
            navigation: Navigation instruction, for example "Continue straight.".
            ego_history_xyz: Ego positions [20, 3] at 0.1 s intervals ending at t0, in the rig frame at t0.
            ego_history_rot: Ego rotation matrices [20, 3, 3] for the same timestamps.
            noise_seed: Seed for the trajectory sampling noise. If None, every request uses the same noise.
            action_steps: Number of Euler steps of the action head for this request. If None, the server's setting
                is used.
            replace: Upload every frame that is not None, also a frame that was sent before in this session. The
                server then uses the new data for that camera and capture time. Use it when the data of a frame
                has changed.

        Returns:
            A dict with `trajectory_xyz` (float32 [6, 64, 3], six candidate trajectories from 0.1 s to 6.4 s in the
            rig frame at t0), `trajectory_rot` (float32 [6, 64, 3, 3]), `reasoning` (str), `server_timing`
            (server-side times in milliseconds, without the network), and `client_ms` (round-trip time measured by
            this client). See docs/protocol.md for the remaining keys.

        Raises:
            RuntimeError: The server rejected the request. The client marks the connection closed, forgets sent
                frames, and reconnects before the next request, which uploads all 22 frames again.
        """
        cameras = [int(c) for c in np.asarray(camera_ids).reshape(-1)]
        times = [int(t) for t in np.asarray(timestamps_us).reshape(-1)]
        frames = list(frames)
        obs = {"camera_ids": cameras, "timestamps_us": times, "navigation": str(navigation),
               "ego_history_xyz": np.asarray(ego_history_xyz, dtype=np.float32).reshape(20, 3),
               "ego_history_rot": np.asarray(ego_history_rot, dtype=np.float32).reshape(20, 3, 3), "session": self.session}
        if noise_seed is not None:
            obs["noise_seed"] = int(noise_seed)
        if action_steps is not None:
            obs["action_steps"] = int(action_steps)
        if self.scene is not None:
            obs["scene"] = str(self.scene)
        start = time.perf_counter()
        answer = self.exchange(obs, frames, replace)
        if isinstance(answer, str) and "does not hold it" in answer and all(frame is not None for frame in frames):
            # The server no longer holds frames that were sent earlier, for example because requests of other
            # sessions used up its frame capacity. Reconnect and send the request again with all 22 frames.
            try:
                answer = self.exchange(obs, frames)
            except (RuntimeError, TimeoutError):
                pass                                                # Preserve the original rejection if reconnect fails.
        if isinstance(answer, str):                                 # A text message from the server is an error.
            raise RuntimeError(f"server error:\n{answer}")
        out = msgpack.unpackb(answer, object_hook=unpack)
        out["client_ms"] = (time.perf_counter() - start) * 1000
        self.sent.update(zip(cameras, times))                       # Mark frames as sent only after the server has answered.
        return out

    def exchange(self, obs: dict, frames: list, replace: bool = False):
        """Send a request with the frames that the server does not hold yet and return the answer as received.

        With `replace`, every frame that is not None is sent, also a frame that the server holds.

        A text answer is an error. The server closes the connection after an error, so the client closes its socket,
        forgets which frames it has sent, and reconnects before the next send. It does the same if the server closes
        the connection or if sending or receiving does not finish within `timeout` seconds, because a late answer
        would be read as the answer to the next request.
        """
        images = []
        for frame, key in zip(frames, zip(obs["camera_ids"], obs["timestamps_us"])):
            if key in self.sent and (frame is None or not replace):  # The server already holds this frame.
                images.append(None)
            elif frame is None:
                raise ValueError(f"the frame of camera {key[0]} at {key[1]} us has not been sent in this session and cannot be None")
            else:
                images.append(np.ascontiguousarray(frame, dtype=np.uint8) if isinstance(frame, np.ndarray) else bytes(frame))
        if self.ws is None:
            self.connect()
        payload = msgpack.packb({**obs, "images": images}, default=pack)
        sock = getattr(self.ws, "socket", None)
        try:
            if sock is not None:
                sock.settimeout(self.timeout)
            try:
                self.ws.send(payload)
            finally:
                if sock is not None:
                    try:
                        sock.settimeout(None)
                    except OSError:
                        pass
            answer = self.ws.recv(timeout=self.timeout)
        except websockets.exceptions.ConnectionClosed as closed:    # For example a request above the server's size limit.
            answer = f"the server closed the connection: {closed}"
        except TimeoutError:
            answer = f"the server did not answer within {self.timeout:g} s"
        except OSError as error:
            answer = f"the connection failed: {error}"
        if isinstance(answer, str):
            self.sent.clear()
            self.close()
        return answer

    def close(self):
        if self.ws is not None:
            try:
                self.ws.close()
            finally:
                self.ws = None
