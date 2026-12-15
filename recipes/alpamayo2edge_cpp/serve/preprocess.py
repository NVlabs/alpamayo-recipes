# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Converts the frames, navigation instruction, and ego history of a request to engine inputs.

The prompt is built with the `alpamayo2_edge` package (chat template, tokenizer, and history tokens). The input IDs
are the same as those from `alpamayo2_edge.helper.prepare_model_inputs` and `fuse_traj_tokens` for the same request.
Work that repeats between the requests of a drive is done once:

- Each frame is decoded, resized for its camera, and split into patches once, and is passed to the engine once.
- The prompt token IDs before the history tokens depend only on the cameras, the relative frame times, the frame
  sizes, and the navigation instruction. They are cached for each combination. A new combination is tokenized with
  `_tokenize_messages`.

Frames are decoded on the GPU (nvJPEG for JPEG). One kernel (`kernels/frames/resize_patches.cu`) then resizes each
frame, splits it into patches, and normalizes the patches. Its output matches, bit for bit, the antialiased bicubic
resize of torchvision on CUDA tensors followed by the patchify and normalization steps of the processor. GPU
decoding and resizing differ from the CPU preprocessing of the package by at most a few intensity levels out of 255.
"""
import collections
import ctypes
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


INPUTS = ("images", "camera_ids", "timestamps_us", "navigation", "ego_history_xyz", "ego_history_rot")


MAX_DOWNSCALE = 5.5                                             # Largest downscale factor that the resize kernel supports.
MAX_SIDE = 4096                                                 # Largest width or height of a frame, checked before it is decoded.


class Frame:
    """A camera frame held by the server, in GPU memory.

    Attributes:
        image: Frame resized for its camera, uint8 [3, h, w].
        values: Normalized patches of the frame, float32 [patches, features]. None after the patches are passed to
            the engine.
    """
    __slots__ = ("image", "values")

    def __init__(self, image=None, values=None):
        self.image, self.values = image, values


def engine_key(key: bytes) -> int:
    """Return the 64-bit engine key for a frame key."""
    return int.from_bytes(hashlib.sha1(key).digest()[:8], "little")


def checked(array: np.ndarray) -> np.ndarray:
    """Return `array` if it is a uint8 [H, W, 3] frame, and raise ValueError otherwise."""
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"a frame given as an array is uint8 [H, W, 3], got {array.dtype} {array.shape}")
    return array


def dimensions(data) -> tuple:
    """Return the height and width of a frame from its array shape, or from the header of its JPEG or PNG bytes."""
    if isinstance(data, np.ndarray):
        return data.shape[:2]
    try:
        with Image.open(io.BytesIO(data)) as image:              # Reads the header only.
            return image.height, image.width
    except Exception as error:
        raise ValueError("a frame is neither a uint8 [H, W, 3] array nor a JPEG or PNG file") from error


def decoded(data) -> np.ndarray:
    """Decode a frame sent as JPEG or PNG bytes, or copy a frame sent as an array, to a uint8 [H, W, 3] array."""
    if isinstance(data, np.ndarray):
        return np.array(checked(data))
    return np.array(Image.open(io.BytesIO(bytes(data))).convert("RGB"))


class Preprocess:
    """Prepares the engine inputs of a request.

    Calling an instance returns the input IDs [rows], the engine keys of the 22 frames in prompt order, the ego
    history positions and rotations, and the number of frames that were new in this request.
    """

    def __init__(self, release: Path, engine, capacity: int = 512):
        """Load the tokenizer, the processor, and the trajectory tokenizers.

        Args:
            release: Directory with the config, tokenizer, image processor, and chat template of the model. Weights
                are not read.
            engine: `engine.Engine` instance that receives the frames.
            capacity: Maximum number of frames that the server keeps, at least the 22 frames of a request.
        """
        import hydra.utils
        from alpamayo2_edge.config import Alpamayo2EdgeConfig, build_alpamayo2_edge_tokenizer, normalize_checkpoint_config
        from alpamayo2_edge.helper import get_processor
        from alpamayo2_edge.sample import CAMERA_FRAME_COUNTS
        if capacity < sum(CAMERA_FRAME_COUNTS.values()):         # A request's frames must stay while it is prepared.
            raise ValueError(f"a capacity of {capacity} frames: a request has {sum(CAMERA_FRAME_COUNTS.values())}")
        config = Alpamayo2EdgeConfig(**normalize_checkpoint_config(json.loads((release / "config.json").read_text())))
        config._name_or_path = str(release)
        self.config = config
        self.tokenizer = build_alpamayo2_edge_tokenizer(str(release), config.history_vocab_size, config.future_vocab_size)
        self.history = hydra.utils.instantiate(config.hist_traj_tokenizer_cfg, load_weights=False)
        self.future = hydra.utils.instantiate(config.future_traj_tokenizer_cfg, load_weights=False)
        self.processor = get_processor(self.tokenizer, config)
        self.engine, self.frames, self.capacity = engine, collections.OrderedDict(), capacity   # frames maps frame key to Frame.
        self.cameras = sorted(CAMERA_FRAME_COUNTS)                 # Camera IDs in prompt order.
        self.seen = collections.OrderedDict()                      # Maps (session, camera, time) to frame key.
        self.sends = 0                                             # Arrays received so far.
        self.layouts = collections.OrderedDict()                   # Maps prompt layout to the input IDs before the history tokens.
        self.staging = None                                        # Pinned host buffer for uploading new frames.
        self.fused = None                                          # Kernel for resize, patchify, and normalization.
        ip = self.processor.image_processor
        scale = 1.0 / ip.rescale_factor                            # Same scaling of mean and std as in `_normalize_patches`.
        self.norm = torch.cat([torch.tensor(ip.image_mean, dtype=torch.float32) * scale,
                               torch.tensor(ip.image_std, dtype=torch.float32) * scale]).to("cuda")
        if (ip.patch_size, ip.merge_size, ip.temporal_patch_size, len(ip.image_mean)) == (16, 2, 1, 3):
            self.fused = engine.library.launch_frames_resize_patches      # The kernel is part of the engine library.
            self.fused.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 5 + [ctypes.c_void_p] + [ctypes.c_int] * 2 + [ctypes.c_void_p] * 3

    def locate(self, session: str, camera: int, time_us: int, data):
        """Return the key of a frame, its data if the server does not hold the frame yet, and any pending seen entry.

        Does not mutate `self.seen`: callers commit the returned mapping only after new frames have been decoded and
        stored in `self.frames`, so a rejected request leaves previously cached frames reachable.

        Args:
            session: Session of the request.
            camera: Camera ID of the frame.
            time_us: Capture time in microseconds.
            data: JPEG or PNG bytes, a uint8 [H, W, 3] array, or None for a frame sent earlier in the session.
        """
        where = (session, camera, time_us)
        if data is None:
            if where not in self.seen or self.seen[where] not in self.frames:
                raise ValueError(f"frame of camera {camera} at {time_us} us was sent as None, but this server does not hold it")
            self.frames.move_to_end(self.seen[where])
            return self.seen[where], None, None
        if isinstance(data, np.ndarray):
            raw = np.ascontiguousarray(data)
            # Hashing a 1080p array takes 4 ms, so an array is not compared with stored frames. Every array that is
            # sent is a new frame and replaces the frame stored for its session, camera, and time.
            self.sends += 1
            key = hashlib.sha1(f"{where!r} {self.sends}".encode()).digest() + bytes([camera])
        elif isinstance(data, (bytes, bytearray, memoryview)):
            raw = bytes(data)
            key = hashlib.sha1(raw).digest() + bytes([camera])      # The resized size depends on the camera, so the camera is part of the key.
        else:
            raise ValueError("a frame is neither a uint8 [H, W, 3] array nor a JPEG or PNG file")
        if key in self.frames:
            self.frames.move_to_end(key)
            return key, None, (where, key)
        return key, raw, (where, key)

    def size(self, camera: int, height: int, width: int):
        """Return the height and width that the processor resizes a frame of `camera` to."""
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
        from alpamayo2_edge.sample import CAMERA_PIXEL_BOUNDS
        lower, upper = CAMERA_PIXEL_BOUNDS[camera]
        ip = self.processor.image_processor
        return smart_resize(height, width, factor=ip.patch_size * ip.merge_size, min_pixels=lower, max_pixels=upper)

    def build_on_gpu(self, fresh: dict) -> list:
        """Decode the new frames and resize each one for its camera on the GPU.

        Arrays are copied into one pinned buffer and uploaded from there. JPEG frames are decoded in one nvJPEG
        call. Arrays are converted to channel-first layout before the bicubic resize, which is faster and does not
        change the pixel values.

        Args:
            fresh: Maps frame key to (camera, data) for each new frame.

        Returns:
            One `Frame` for each entry of `fresh`, in the same order.
        """
        from torchvision.io import ImageReadMode, decode_jpeg
        from torchvision.transforms.functional import InterpolationMode, resize
        for camera, raw in fresh.values():                          # Before any frame is decoded or uploaded.
            h, w = dimensions(raw)
            if max(h, w) > MAX_SIDE:
                raise ValueError(f"a frame of camera {camera} has {h} x {w} pixels; a frame has at most {MAX_SIDE} on a side")
        images, jpegs = {}, {}
        arrays = {key: checked(raw) for key, (_, raw) in fresh.items() if isinstance(raw, np.ndarray)}
        if arrays:
            total = sum(a.nbytes for a in arrays.values())
            if self.staging is None or self.staging.numel() < total:    # Later requests reuse the buffer. Each request ends synchronized.
                self.staging = torch.empty(total, dtype=torch.uint8).pin_memory()
            host, device, at = self.staging.numpy(), torch.empty(total, dtype=torch.uint8, device="cuda"), 0
            for key, a in arrays.items():                           # The upload of one array overlaps the copy of the next.
                n = a.nbytes
                np.copyto(host[at:at + n].reshape(a.shape), a)
                device[at:at + n].copy_(self.staging[at:at + n], non_blocking=True)
                images[key] = device[at:at + n].view(a.shape).permute(2, 0, 1).contiguous()
                at += n
        for key, (camera, raw) in fresh.items():
            if isinstance(raw, np.ndarray):
                continue
            elif raw[:2] == b"\xff\xd8":
                jpegs[key] = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            else:                                                   # PNG and other formats are decoded on the CPU.
                images[key] = torch.from_numpy(decoded(raw)).to("cuda").permute(2, 0, 1)
        if jpegs:
            for key, image in zip(jpegs, decode_jpeg(list(jpegs.values()), mode=ImageReadMode.RGB, device="cuda")):
                images[key] = image
        out = []
        for key, (camera, _) in fresh.items():
            src = images[key]
            h, w = self.size(camera, *src.shape[-2:])
            want = self.engine.camera_size(self.cameras.index(camera))
            if (h, w) != want:                                      # The engine reads the patches of a frame in its own size.
                raise ValueError(f"a frame of camera {camera} with {src.shape[-2]} x {src.shape[-1]} pixels is resized to {h} x {w}, "
                                 f"but the engine takes {want[0]} x {want[1]} for this camera")
            if self.fused is not None and max(src.shape[-2] / h, src.shape[-1] / w) <= MAX_DOWNSCALE:
                frame = Frame(torch.empty(3, h, w, dtype=torch.uint8, device="cuda"),
                              torch.empty((h // 16) * (w // 16), 768, dtype=torch.float32, device="cuda"))
                src = src.contiguous()                              # uint8 [3, H, W]
                status = self.fused(src.data_ptr(), src.shape[1], src.shape[2], *src.stride(), frame.image.data_ptr(), h, w,
                                    frame.values.data_ptr(), self.norm.data_ptr(), torch.cuda.current_stream().cuda_stream)
                if status:
                    raise RuntimeError(f"the frames kernel returned {status}")
                out.append(frame)
            else:                                                   # Fall back to the torchvision resize. `patches` computes the patches.
                out.append(Frame(resize(src, [h, w], interpolation=InterpolationMode.BICUBIC).contiguous()))
        return out

    def patchify(self, image):
        """Split a resized frame [3, h, w] into patches [patches, 768] in the layout of the image processor."""
        ip = self.processor.image_processor
        p, m = ip.patch_size, ip.merge_size
        c, h, w = image.shape
        x = image.reshape(c, h // p // m, m, p, w // p // m, m, p)
        return x.permute(1, 4, 2, 5, 3, 6, 0).reshape((h // p) * (w // p), p * p * c)

    def share(self, keys, values):
        """Assign the rows of `values`, the patches of the frames in `keys`, to those frames."""
        side, at = self.processor.image_processor.patch_size, 0
        for key in keys:
            f = self.frames[key]
            n = (f.image.shape[-2] // side) * (f.image.shape[-1] // side)
            if f.values is None:
                f.values = values[at:at + n]
            at += n
        if at != values.shape[0]:
            raise RuntimeError(f"the processor made {values.shape[0]} patches for frames of {at}")

    def patches(self, keys):
        """Compute the patches of frames that have none.

        These are frames that the resize kernel did not process and frames that the engine no longer holds. The
        patches use the patch layout of the image processor and the normalization of the package.
        """
        from alpamayo2_edge.helper import _normalize_patches
        need = list(dict.fromkeys(k for k in keys if self.frames[k].values is None))
        if need:
            self.share(need, _normalize_patches(torch.cat([self.patchify(self.frames[k].image) for k in need]), self.processor.image_processor))

    def __call__(self, inputs: dict, session: str = ""):
        from alpamayo2_edge.sample import CAMERA_FRAME_COUNTS, canonical_frame_order
        missing = [n for n in INPUTS if n not in inputs]
        if missing:
            raise ValueError(f"missing inputs: {', '.join(missing)}")
        cameras = torch.tensor(np.asarray(inputs["camera_ids"]).tolist(), dtype=torch.int64).reshape(-1)
        times = torch.tensor(np.asarray(inputs["timestamps_us"]).tolist(), dtype=torch.int64).reshape(-1)
        images = list(inputs["images"])
        counts = collections.Counter(cameras.tolist())
        if len(images) != len(cameras) or len(times) != len(cameras) or dict(counts) != CAMERA_FRAME_COUNTS:
            raise ValueError(f"expected frames per camera {dict(sorted(CAMERA_FRAME_COUNTS.items()))}, got {dict(sorted(counts.items()))}")
        # Validate the rest of the request before any GPU work starts.
        xyz = torch.tensor(np.asarray(inputs["ego_history_xyz"], dtype=np.float32)).reshape(1, 1, 20, 3)
        rot = torch.tensor(np.asarray(inputs["ego_history_rot"], dtype=np.float32)).reshape(1, 1, 20, 3, 3)
        if not (torch.isfinite(xyz).all() and torch.isfinite(rot).all()):
            raise ValueError("ego history must be finite")
        nav = inputs["navigation"]
        if not isinstance(nav, str) or not nav.strip():
            raise ValueError("navigation must be a nonempty text")
        order = canonical_frame_order(cameras, times).tolist()      # Prompt order: by camera, then by capture time.
        keys, fresh, pending_seen = [], {}, []
        for i in order:
            key, raw, seen_entry = self.locate(session, int(cameras[i]), int(times[i]), images[i])
            keys.append(key)
            if raw is not None:
                fresh[key] = (int(cameras[i]), raw)
            if seen_entry is not None:
                pending_seen.append(seen_entry)
        try:
            ids = self.prepare(cameras[order], times[order], keys, fresh, nav, xyz, rot, pending_seen)
        except BaseException:
            # Uploads from the staging buffer may still be running. Wait for them before the next request reuses it.
            torch.cuda.current_stream().synchronize()
            raise
        return ids, [engine_key(k) for k in keys], xyz[0], rot[0], len(fresh)

    def prepare(self, cameras, times, keys: list, fresh: dict, nav: str, xyz, rot, pending_seen: list | None = None):
        """Build the new frames, pass them to the engine, and return the input IDs of the prompt.

        Args:
            cameras: Camera IDs of the 22 frames in prompt order.
            times: Capture times of the 22 frames in prompt order.
            keys: Frame keys in prompt order.
            fresh: Maps frame key to (camera, data) for each new frame.
            nav: Navigation instruction.
            xyz: Ego history positions [1, 1, 20, 3].
            rot: Ego history rotations [1, 1, 20, 3, 3].
            pending_seen: Optional list of `(where, key)` mappings to commit once new frames are stored.
        """
        from alpamayo2_edge.chat_template import build_conversation, relative_time_labels
        from alpamayo2_edge.helper import _tokenize_messages
        from alpamayo2_edge.models.utils import fuse_traj_tokens
        from alpamayo2_edge.sample import CAMERA_PIXEL_BOUNDS
        for key, frame in zip(fresh, self.build_on_gpu(fresh)):
            self.frames[key] = frame
            self.frames.move_to_end(key)
        for key in keys:
            if key in self.frames:
                self.frames.move_to_end(key)
        while len(self.frames) > self.capacity:
            self.frames.popitem(last=False)
        for where, key in (pending_seen or ()):
            self.seen[where] = key
            self.seen.move_to_end(where)
        while len(self.seen) > 4 * self.capacity:
            self.seen.popitem(last=False)
        frames = [self.frames[k].image for k in keys]
        layout = (tuple(cameras.tolist()), tuple(relative_time_labels(times)), nav, tuple(tuple(f.shape[-2:]) for f in frames))
        if layout in self.layouts:                                  # The prompt of this layout is cached.
            self.layouts.move_to_end(layout)
        else:                                                       # Tokenize the full prompt with the package.
            data = {"image_frames": [f.cpu().unsqueeze(0) for f in frames], "camera_indices": cameras, "absolute_timestamps": times,
                    "nav_text": [nav], "camera_pixel_bounds": dict(CAMERA_PIXEL_BOUNDS)}
            messages = build_conversation(data, num_tokens_per_history_traj=self.config.tokens_per_history_traj,
                                          include_camera_ids=self.config.include_camera_ids, system_prompt=getattr(self.config, "system_prompt", None))
            tokenized = _tokenize_messages(messages, self.processor, include_closed_thinking=True)
            self.layouts[layout] = tokenized["input_ids"].clone()
            while len(self.layouts) > 256:
                self.layouts.popitem(last=False)
        histories = {"ego_history_xyz": xyz, "ego_history_rot": rot}
        ids = fuse_traj_tokens(self.history, self.future, self.layouts[layout].clone(), histories, self.config.traj_ids)
        # Pass the frames that the engine does not hold: new frames and frames that it has evicted. A frame that is
        # passed can evict a frame of this request that a failed request left without an embedding, so check again
        # until the engine holds every frame. A frame that was passed in this call is the last to be evicted.
        for _ in range(len(keys) + 1):
            wanted = [k for k in dict.fromkeys(keys) if not self.engine.has_frame(engine_key(k))]
            if not wanted:
                if fresh:                                           # The uploads from the staging buffer are complete.
                    torch.cuda.current_stream().synchronize()
                break
            self.patches(wanted)
            torch.cuda.current_stream().synchronize()               # The engine runs on its own CUDA stream.
            for k in wanted:
                f = self.frames[k]
                self.engine.put_frame(engine_key(k), self.cameras.index(k[-1]), device_pointer=f.values.data_ptr())
                f.values = None
        else:
            raise RuntimeError("the engine does not keep the frames of this request")
        return ids.reshape(-1).numpy().astype(np.int64)
