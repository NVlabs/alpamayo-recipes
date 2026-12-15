# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge server for closed-loop simulation. See docs/serve.md.

    python -m alpamayo2edge_cpp.serve --checkpoint <dir> --release <dir> --port <port> [--host 0.0.0.0] [--action-steps <n>]
                                        [--max-request-mb <n>] [--max-waiting <n>] [--max-connections <n>]

A request contains 22 camera frames with their camera IDs and capture times, a navigation instruction, and 20 past
ego poses. The response contains the reasoning text and six trajectories.

The model runs in the C++ engine (`build/libalpamayo2edge.so`). This module implements the protocol in
docs/protocol.md, prepares the model inputs with the `alpamayo2_edge` package (`preprocess.py`), and converts the
actions of the model to trajectories with the action space of that package. The server passes the previous reasoning
text of each session to the engine as a guess. If the model produces the same text again, the request needs no
draft-and-verify round.

The server listens on one port. On a WebSocket connection it sends its metadata, then answers each msgpack request
with a msgpack response. If a request fails, it sends the cause as one line of text and closes the connection. The
traceback goes to the server log only. `GET /healthz` returns OK when the server is ready, and `GET /client.py`
returns `client.py`.

Requests are answered one at a time in the order received. At most `--max-waiting` requests wait for the GPU, and a
request that arrives when that many are waiting fails. A request can have up to `--max-request-mb` MiB. At most
`--max-connections` WebSocket connections are open or opening at the same time. The server sets `max_queue=1` as the
WebSocket receive-queue high-water mark so reading pauses once unread frames reach the mark (up to two complete
unfragmented messages can be buffered on a connection while its current request runs). The two options together bound
the memory for arriving requests.

In `server_timing`, `total_ms` covers `preprocess_ms`, `model_ms`, and building the response. `infer_ms` is measured
from receiving the request to having the response ready and includes time spent waiting for other requests.
"""

import argparse
import asyncio
import collections
import concurrent.futures
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import msgpack
import numpy as np

from .client import pack, unpack
from .engine import LIBRARY, Engine
from .window import synthetic

MODEL = "alpamayo2-edge"
ERROR_CHARACTERS = 1000                                         # Most characters of an error message sent to a client.
END_TOKEN = 135084                                              # End token of the reasoning text.
MAX_SESSION = 256                                               # Most characters of a session identifier.
# Action space parameters of the checkpoint, passed to the `alpamayo2_edge` class named in `kind`.
ACTION_SPACE = dict(kind="UnicycleAccelCurvatureCourseActionSpace", accel_mean=0.02902694707164455, accel_std=0.6810426736454882,
                    curvature_mean=0.0002692167976330542, curvature_std=0.026148280660833106, accel_bounds=[-9.8, 9.8],
                    curvature_bounds=[-0.33, 0.33], dt=0.1, n_waypoints=64, slip_gradient=0.0025, theta_lambda=3e-06, theta_ridge=1e-08,
                    v_lambda=1e-06, v_ridge=0.0001, a_lambda=0.0001, a_ridge=0.0001, kappa_lambda=0.0001, kappa_ridge=0.0001)


class Requests:
    """Answers requests one at a time on a single thread that runs both the engine and PyTorch."""

    def __init__(self, a):
        self.gpu = ThreadPoolExecutor(1, thread_name_prefix="gpu")
        self.waiting = a.max_waiting
        self.admitted = threading.BoundedSemaphore(a.max_waiting + 1)     # The request on the GPU thread and the requests that wait for it.
        self.gpu.submit(self.build, a).result()

    def build(self, a):
        from alpamayo2_edge import action_space

        from .preprocess import Preprocess
        self.engine = Engine(a.checkpoint, library=a.library)
        self.action_steps = a.action_steps
        self.pre = Preprocess(a.release, self.engine)
        self.space = getattr(action_space, ACTION_SPACE["kind"])(**{k: v for k, v in ACTION_SPACE.items() if k != "kind"})
        self.metadata = {"candidates": 6, "waypoints": 64}
        self.texts = {}                                             # Last reasoning tokens of each session, used as the next guess.
        self.nominal = self.pre.tokenizer.encode("<NOMINAL>", add_special_tokens=False) + [END_TOKEN]   # Default guess for a session without a previous text.
        self.sessions = collections.OrderedDict()

    def admit(self):
        """Take a place among the requests that wait for the GPU. Pass every admitted request to `submit`.

        The server admits a request before it hands the request to a thread. A request that is rejected is therefore
        neither queued nor decoded, and the requests that wait hold a bounded amount of memory.

        Raises:
            RuntimeError: `--max-waiting` requests are already waiting for the GPU.
        """
        if not self.admitted.acquire(blocking=False):
            raise RuntimeError(f"the server is busy: {self.waiting} requests are waiting")

    def submit(self, request) -> concurrent.futures.Future:
        """Queue one admitted request, given as a dict or as the bytes of its msgpack message, and return its future.

        The GPU thread answers the requests in the order of these calls, and each one gives its place back when it is
        answered. The server calls this in its receive loop, so requests are answered in the order received.
        """
        slot = [request]                                            # Mutable holder so cancellation drops the payload immediately.
        try:
            future = self.gpu.submit(self.run, slot)
        except BaseException:
            slot.clear()
            self.admitted.release()
            raise

        def on_done(f):
            if f.cancelled():
                slot.clear()                                        # Release payload memory before freeing the admission permit.
                self.admitted.release()

        future.add_done_callback(on_done)
        return future

    def run(self, slot: list) -> dict:
        """Decode and answer one admitted request on the GPU thread, and give its place back."""
        try:
            request = slot.pop()
            obs = request if isinstance(request, dict) else msgpack.unpackb(request, object_hook=unpack)
            return self.answer(obs)
        finally:
            slot.clear()
            self.admitted.release()

    def __call__(self, request) -> dict:
        """Admit and answer one request."""
        self.admit()
        return self.submit(request).result()

    def answer(self, obs: dict) -> dict:
        import torch
        t0 = time.perf_counter()
        session = obs.get("session", "")
        if not isinstance(session, str) or len(session) > MAX_SESSION:
            raise ValueError(f"session must be a text of at most {MAX_SESSION} characters")
        if session not in self.sessions:
            scene = obs.get("scene")
            if scene is not None:
                scene = str(scene)
                if len(scene) > MAX_SESSION:
                    scene = scene[:MAX_SESSION] + "…"
            print(f"{time.strftime('%F %T')} new session {session!r}" + (f", scene {scene!r}" if scene is not None else ""), flush=True)
            while len(self.sessions) >= 4096:                       # The least recently used session leaves, with its text.
                self.texts.pop(self.sessions.popitem(last=False)[0], None)
        self.sessions[session] = self.sessions.get(session, 0) + 1
        self.sessions.move_to_end(session)
        ids, keys, xyz_h, rot_h, new = self.pre(obs, session)
        t1 = time.perf_counter()
        ms = lambda a, b: round((b - a) * 1000, 2)
        guess = self.texts.get(session) or self.nominal            # Previous text of the session, or the default guess.
        out = self.engine.infer(ids, keys, noise_seed=obs.get("noise_seed"), guess=guess,
                                action_steps=int(obs.get("action_steps", self.action_steps)))
        tokens, actions = out["tokens"], torch.from_numpy(out["actions"])
        self.texts[session] = tokens
        t2 = time.perf_counter()
        n = actions.shape[0]
        xyz, rot = self.space.action_to_traj(actions, xyz_h.expand(n, -1, -1), rot_h.expand(n, -1, -1, -1))
        text = self.pre.tokenizer.decode([t for t in tokens if t != END_TOKEN], skip_special_tokens=False).strip()
        if text == "<NOMINAL>":                                     # Use the model's own tokens as the default guess. The tokenizer encodes this text differently.
            self.nominal = tokens
        return {"reasoning": text, "trajectory_xyz": xyz.float().numpy(), "trajectory_rot": rot.float().numpy(), "actions": actions.numpy(),
                "tokens": np.array(tokens, dtype=np.int64), "rounds": out["rounds"], "frames_new": new, "vision_passes": out["vision_passes"],
                "guess_kept": out["guess_kept"], "action_steps": out["action_steps"],
                "server_timing": {"preprocess_ms": ms(t0, t1), "model_ms": ms(t1, t2), "total_ms": ms(t0, time.perf_counter())}}


def serve(requests: Requests, host: str, port: int, max_bytes: int, max_connections: int):
    import websockets
    import websockets.asyncio.server
    metadata = {"model": MODEL, "runtime": "alpamayo2edge_cpp", **requests.metadata}
    client = (Path(__file__).parent / "client.py").read_text()
    counted = {}                                                    # Connections past the check below, until they close.

    def plain(connection, request):                                 # Runs before a connection is accepted.
        if request.path == "/healthz":
            return connection.respond(200, "OK\n")
        if request.path == "/client.py":
            return connection.respond(200, client)
        # A connection holds up to `max_bytes` while its request arrives, before the request can be admitted or
        # rejected. The number of connections therefore limits the memory for arriving requests. A connection counts
        # from here, while its opening handshake runs, until it closes.
        if len(counted) >= max_connections:
            return connection.respond(503, f"the server is busy: {max_connections} connections are open\n")
        counted[connection] = asyncio.get_running_loop().create_task(connection.wait_closed())
        counted[connection].add_done_callback(lambda _: counted.pop(connection, None))
        return None

    async def answer(websocket):
        await websocket.send(msgpack.packb(metadata, default=pack))
        while True:
            try:
                packed = await websocket.recv()
                start = time.perf_counter()                         # The full request has arrived, so the times exclude the network.
                requests.admit()                                    # Before the request is queued, so a rejected request does not queue.
                future = requests.submit(packed)                    # Queued here, in the order received.
                gpu_task = asyncio.wrap_future(future)
                closed_task = asyncio.create_task(websocket.wait_closed())
                done, _ = await asyncio.wait({gpu_task, closed_task}, return_when=asyncio.FIRST_COMPLETED)
                if closed_task in done and gpu_task not in done:
                    future.cancel()                                 # If still queued, release the slot immediately; if running, Requests.run releases it.
                    gpu_task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
                    return
                closed_task.cancel()
                await asyncio.gather(closed_task, return_exceptions=True)
                out = gpu_task.result()
                out["server_timing"]["infer_ms"] = round((time.perf_counter() - start) * 1000, 2)
                await websocket.send(msgpack.packb(out, default=pack))
            except websockets.ConnectionClosed:
                return
            except Exception as error:                              # Send the cause as text, then close the connection.
                # The traceback names files of the server, so it goes to the log and not to the client.
                print(f"{time.strftime('%F %T')} request failed:\n{traceback.format_exc()}", flush=True)
                await websocket.send(f"{type(error).__name__}: {error}"[:ERROR_CHARACTERS])
                await websocket.close(code=1011, reason="Internal server error. The previous message gives the cause.")
                return

    async def run():
        # A message larger than `max_bytes` closes its connection with code 1009 before it is decoded. `max_queue=1`
        # sets the WebSocket frame high-water mark so reading pauses once unread frames reach the mark (up to two
        # complete unfragmented messages can be buffered while the active request runs).
        async with websockets.asyncio.server.serve(answer, host, port, compression=None, max_size=max_bytes, max_queue=1,
                                                   process_request=plain) as server:
            print(f"{MODEL} ready on {host}:{port}", flush=True)
            await server.serve_forever()

    asyncio.run(run())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True, help="directory with the FP8 checkpoint files (drafter files optional)")
    ap.add_argument("--release", type=Path, required=True, help="directory with the config, tokenizer, image processor, and chat template of the model")
    ap.add_argument("--library", type=Path, default=LIBRARY, help="engine library (default: build/libalpamayo2edge.so)")
    ap.add_argument("--port", type=int, required=True, help="TCP port for HTTP and WebSocket")
    ap.add_argument("--action-steps", type=int, default=0, help="Euler steps of the action head for requests that do not set them (default: 6)")
    ap.add_argument("--host", default="127.0.0.1", help="address to bind (default: 127.0.0.1; use 0.0.0.0 for all interfaces)")
    ap.add_argument("--max-request-mb", type=int, default=256, help="largest request in MiB; a larger one closes its connection (default: 256)")
    ap.add_argument("--max-waiting", type=int, default=8, help="requests that can wait for the GPU; further requests fail (default: 8)")
    ap.add_argument("--max-connections", type=int, default=16, help="WebSocket connections open at the same time; further ones get HTTP 503 (default: 16)")
    a = ap.parse_args()
    if a.max_request_mb < 1 or a.max_waiting < 0 or a.max_connections < 1:
        ap.error("--max-request-mb and --max-connections are at least 1 and --max-waiting at least 0")
    requests = Requests(a)
    held = set()                                                    # Warm up with two requests of a synthetic drive.
    for tick in (20, 21):
        requests(synthetic(tick, held=held) | {"session": "warm-up"})
    serve(requests, a.host, a.port, a.max_request_mb << 20, a.max_connections)


if __name__ == "__main__":
    main()
