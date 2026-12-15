# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ctypes bindings for the engine C API in `include/alpamayo2edge.h`.

The engine is the C++ library `build/libalpamayo2edge.so`. This module passes NumPy arrays to and from the library
and has no other dependencies.

Example:

    engine = Engine(checkpoint_dir)
    engine.put_frame(key, camera, patches)            # Once per new frame: float32 [patches, 768].
    out = engine.infer(input_ids, keys)               # Dict with "tokens", "actions", "rounds", ...

An `Engine` is not thread safe. Call it from one thread at a time.
"""

import ctypes
from pathlib import Path

import numpy as np

LIBRARY = Path(__file__).resolve().parents[1] / "build" / "libalpamayo2edge.so"
FRAMES, MOST_TOKENS, ACTIONS = 22, 64, 6 * 64 * 2
IMAGE_ROWS, EMBEDDING_WIDTH = 2892, 2048
STATE_KEYS, STATE_VALUES, STATE_TAPS = 0, 1, 2


class _Options(ctypes.Structure):
    _fields_ = [("checkpoint_dir", ctypes.c_char_p), ("frame_capacity", ctypes.c_int)]


class _Request(ctypes.Structure):
    _fields_ = [("input_ids", ctypes.POINTER(ctypes.c_int64)), ("rows", ctypes.c_int), ("frames", ctypes.POINTER(ctypes.c_uint64)),
                ("noise", ctypes.POINTER(ctypes.c_float)), ("has_noise_seed", ctypes.c_int), ("noise_seed", ctypes.c_uint64),
                ("guess", ctypes.POINTER(ctypes.c_int32)), ("guess_tokens", ctypes.c_int), ("image_embeddings", ctypes.POINTER(ctypes.c_uint16)),
                ("action_steps", ctypes.c_int)]


class _Result(ctypes.Structure):
    _fields_ = [("tokens", ctypes.c_int32 * MOST_TOKENS), ("token_count", ctypes.c_int), ("actions", ctypes.c_float * ACTIONS),
                ("rounds", ctypes.c_int), ("kept", ctypes.c_int * MOST_TOKENS), ("vision_passes", ctypes.c_int), ("guess_kept", ctypes.c_int),
                ("closest_margin", ctypes.c_float), ("vision_ms", ctypes.c_double), ("prefill_ms", ctypes.c_double), ("text_ms", ctypes.c_double),
                ("action_ms", ctypes.c_double), ("total_ms", ctypes.c_double), ("action_steps", ctypes.c_int)]


class _States(ctypes.Structure):
    _fields_ = [("rows", ctypes.c_int), ("text_position", ctypes.c_int), ("layers", ctypes.c_int), ("kv_heads", ctypes.c_int),
                ("head_dim", ctypes.c_int), ("taps", ctypes.c_int), ("hidden", ctypes.c_int)]


class Engine:
    """An engine instance with a loaded checkpoint."""

    def __init__(self, checkpoint_dir, frame_capacity: int = 0, library=LIBRARY):
        """Load the engine library and the checkpoint.

        Args:
            checkpoint_dir: Directory with the FP8 checkpoint files (drafter files are optional).
            frame_capacity: Number of frames whose embeddings the engine keeps between requests. 0 selects the
                default of 512.
            library: Path to `libalpamayo2edge.so`.
        """
        library_path = Path(library).resolve()
        if not library_path.exists():
            raise FileNotFoundError(f"{library_path} is not built: run `make` in this recipe's folder")
        self.library = lib = ctypes.CDLL(str(library_path))
        lib.a2e_last_error.restype = ctypes.c_char_p
        lib.a2e_create.argtypes = [ctypes.POINTER(_Options), ctypes.POINTER(ctypes.c_void_p)]
        lib.a2e_destroy.argtypes = [ctypes.c_void_p]
        lib.a2e_camera_size.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        lib.a2e_put_frame.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        lib.a2e_has_frame.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.a2e_drop_frame.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.a2e_infer.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Request), ctypes.POINTER(_Result)]
        lib.a2e_device_bytes.argtypes, lib.a2e_device_bytes.restype = [ctypes.c_void_p], ctypes.c_uint64
        lib.a2e_keep_states.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.a2e_states_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_States)]
        lib.a2e_read_state.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_float)]
        self._engine = ctypes.c_void_p()
        options = _Options(str(checkpoint_dir).encode(), frame_capacity)
        self._check(lib.a2e_create(ctypes.byref(options), ctypes.byref(self._engine)))

    def _check(self, status: int):
        if status:
            raise RuntimeError(self.library.a2e_last_error().decode())

    def close(self):
        if self._engine:
            self.library.a2e_destroy(self._engine)
            self._engine = ctypes.c_void_p()

    def camera_patches(self, camera: int) -> int:
        return self.library.a2e_camera_patches(camera)

    def camera_size(self, camera: int) -> tuple:
        """Return the height and width in pixels of a frame of a camera (index in prompt order, 0 to 5)."""
        height, width = ctypes.c_int(), ctypes.c_int()
        if self.library.a2e_camera_size(camera, ctypes.byref(height), ctypes.byref(width)):
            raise ValueError(f"camera {camera}: a prompt has cameras 0 to 5")
        return height.value, width.value

    def device_bytes(self) -> int:
        return self.library.a2e_device_bytes(self._engine)

    def has_frame(self, key: int) -> bool:
        return bool(self.library.a2e_has_frame(self._engine, key))

    def drop_frame(self, key: int):
        self._check(self.library.a2e_drop_frame(self._engine, key))

    def keep_states(self, keep: bool = True):
        """Keep the language model's states of each following request. `tools/calibrate.py` reads them."""
        self._check(self.library.a2e_keep_states(self._engine, int(keep)))

    def states(self) -> dict:
        """Return the layout of the states of the last request.

        Returns:
            A dict with `rows` (cache rows of the prompt and the text), `text_position` (position of the first text
            token), `layers`, `kv_heads`, `head_dim`, `taps`, and `hidden`.
        """
        info = _States()
        self._check(self.library.a2e_states_info(self._engine, ctypes.byref(info)))
        return {name: getattr(info, name) for name, _ in _States._fields_}

    def read_state(self, kind: int, index: int = 0):
        """Return one state of the last request.

        Args:
            kind: `STATE_KEYS` or `STATE_VALUES` for the keys or values of one layer, or `STATE_TAPS` for the outputs
                of the tapped layers.
            index: Layer of the keys or values.

        Returns:
            The state and the value of one code unit. Keys and values are E4M3 codes, uint8
            [kv_heads, rows, head_dim]. The tapped layer outputs are float16 [rows - 1, taps * hidden] with unit 1.
        """
        info = self.states()
        if kind == STATE_TAPS:
            out = np.zeros((info["rows"] - 1, info["taps"] * info["hidden"]), dtype=np.float16)
        else:
            out = np.zeros((info["kv_heads"], info["rows"], info["head_dim"]), dtype=np.uint8)
        unit = ctypes.c_float()
        self._check(self.library.a2e_read_state(self._engine, kind, index, out.ctypes.data, out.nbytes, ctypes.byref(unit)))
        return out, unit.value

    def put_frame(self, key: int, camera: int, patches=None, device_pointer: int | None = None):
        """Add a camera frame to the engine.

        Args:
            key: Unsigned 64-bit key that requests use to reference the frame.
            camera: Camera index in prompt order, 0 to 5.
            patches: Normalized patches from the image processor, float32 [patches, 768].
            device_pointer: Address of the patches in GPU memory. Pass it instead of `patches`.
        """
        if device_pointer is not None:
            self._check(self.library.a2e_put_frame(self._engine, key, camera, device_pointer, 1))
            return
        values = np.ascontiguousarray(patches, dtype=np.float32)
        if values.shape != (self.camera_patches(camera), 768):
            raise ValueError(f"camera {camera} takes patches of shape ({self.camera_patches(camera)}, 768), got {values.shape}")
        self._check(self.library.a2e_put_frame(self._engine, key, camera, values.ctypes.data, 0))

    def infer(self, input_ids, keys, noise=None, noise_seed: int | None = None, guess=None, image_embeddings: bool = False,
              action_steps: int = 0) -> dict:
        """Run one request.

        Args:
            input_ids: Prompt token IDs.
            keys: Keys of the 22 frames in prompt order.
            noise: Starting noise of the trajectories, float32 [6, 64, 2].
            noise_seed: Seed for the starting noise. Used when `noise` is None. If both are None, the engine uses
                its fixed default noise.
            guess: Tokens that the reasoning text is expected to match, for example the text of the previous
                request.
            image_embeddings: If True, also return the image embeddings of the prompt.
            action_steps: Number of Euler steps of the action head. 0 selects the default of 6.

        Returns:
            A dict with `tokens` (list of int), `actions` (float32 [6, 64, 2]), `rounds`, `kept` (drafted tokens kept
            in each round), `vision_passes`, `guess_kept` (None without a guess), `closest_margin`, `action_steps`,
            and `timing` (stage times in milliseconds).
        """
        ids = np.ascontiguousarray(input_ids, dtype=np.int64).reshape(-1)
        frames = np.ascontiguousarray(keys, dtype=np.uint64).reshape(-1)
        if frames.size != FRAMES:
            raise ValueError(f"a prompt has {FRAMES} frames, got {frames.size}")
        request = _Request(ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), ids.size, frames.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)))
        keep = [ids, frames]                                        # Keep the arrays that the request points to alive.
        if noise is not None:
            keep.append(np.ascontiguousarray(noise, dtype=np.float32).reshape(-1))
            if keep[-1].size != ACTIONS:
                raise ValueError(f"noise holds {ACTIONS} values, got {keep[-1].size}")
            request.noise = keep[-1].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        elif noise_seed is not None:
            request.has_noise_seed, request.noise_seed = 1, int(noise_seed)
        if guess is not None and len(guess):
            keep.append(np.ascontiguousarray(guess, dtype=np.int32).reshape(-1))
            request.guess, request.guess_tokens = keep[-1].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), keep[-1].size
        if isinstance(action_steps, bool) or not isinstance(action_steps, (int, np.integer)):
            raise ValueError(f"action_steps must be an integer, got {type(action_steps).__name__}")
        steps = int(action_steps)
        if steps < 0 or steps > 2**31 - 1:
            raise ValueError(f"action_steps {steps} is out of range for a 32-bit signed integer")
        request.action_steps = steps
        embeddings = None
        if image_embeddings:
            embeddings = np.zeros((IMAGE_ROWS, EMBEDDING_WIDTH), dtype=np.float16)
            request.image_embeddings = embeddings.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        result = _Result()
        self._check(self.library.a2e_infer(self._engine, ctypes.byref(request), ctypes.byref(result)))
        out = {"tokens": list(result.tokens[:result.token_count]), "actions": np.array(result.actions, dtype=np.float32).reshape(6, 64, 2),
               "rounds": result.rounds, "kept": list(result.kept[:result.rounds]), "vision_passes": result.vision_passes,
               "guess_kept": None if result.guess_kept < 0 else result.guess_kept, "closest_margin": result.closest_margin,
               "action_steps": result.action_steps,
               "timing": {name: getattr(result, name) for name in ("vision_ms", "prefill_ms", "text_ms", "action_ms", "total_ms")}}
        if embeddings is not None:
            out["image_embeddings"] = embeddings
        return out
