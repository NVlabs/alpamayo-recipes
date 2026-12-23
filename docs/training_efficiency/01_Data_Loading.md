# 01 Data Loading

## Summary

Techniques are added continuously along the following data-processing pipeline:

**Data initialization → Video decode → Image preprocessing → Worker resource management**

1. Data initialization: reduce metadata loading and processing overhead
2. Video decode: Preallocate per-frame output memory to fold decode into a single copy
3. Video decode: Multi-camera lazy loading (lazy initialization)
4. Video decode: Camera decode thread concurrency (`camera_decode_max_concurrency`)
5. Image preprocessing: remove unused raw frames to reduce memory usage and transfers
6. Image preprocessing: Transfer uint8 patches and normalize on the GPU
7. Worker resource management: assign separate physical cores to workers and the trainer

---

## 1. Data initialization: reduce metadata loading and processing overhead

**Idea**:

![Data initialization: reduce metadata loading and processing overhead](assets/01_initialize_the_dataset_from_columnar_metadata_and_skip_phase.png)

Before training, datasets read metadata, filter samples and build indexes. Materializing millions of rows as Python objects or repeatedly filtering and joining unnecessary fields can take minutes, and the cost returns after every restart.

Keep metadata in a columnar representation such as Arrow, reading and converting only what is needed. Skip event-anchor filtering or URL grouping only for datasets explicitly known to have no anchors or unique URLs per row. Forward fields already present in each row rather than recovering them from another table.

**Implementation**: (ordered by when each change was added in the cumulative benchmark; framework wrappers omitted, rather than runtime call order)

```python
import numpy as np
import pandas as pd

# 1. Build boundaries directly for unique-per-row URLs, avoiding grouping
# The dataset contract guarantees uniqueness; otherwise keep contiguous grouping and validation.
def unique_url_boundaries(row_count):
    return np.arange(row_count + 1, dtype=np.int64)

# 2. Skip filtering for datasets without event anchors
# An event anchor positions a sampling window; valid sampling ranges are still required.
def needs_event_filter(event_t0s_mode):
    if event_t0s_mode not in {"standard", "all_null"}:
        raise ValueError(event_t0s_mode)
    return event_t0s_mode == "standard"

# 3. Forward session_id directly instead of reading a clip → session mapping table
def sample_fields_from_row(row):
    return {"session_id": row["session_id"]}

# 4. When filtering is needed, use a list comprehension without a temporary NumPy array
# Call only when needs_event_filter(...) returns True.
def filter_events(events, safe_start, safe_end):
    if events is None or events is pd.NA:
        return None
    return [t for t in events if safe_start <= t < safe_end]

# 5. Read metadata into Arrow-backed columns to reduce Python-object materialization
# At runtime, reading happens before the indexing and filtering above.
def read_metadata(metadata_path):
    return pd.read_parquet(metadata_path, dtype_backend="pyarrow")
```

Retain existing valid sampling ranges, empty-list removal, sample counts and dtype handling. Dataset contracts must guarantee `all_null` and URL uniqueness; missing or invalid `session_id` values must still raise an error.

**Experimental data**: (internal reference data)

32B full-model SFT (S1) mixture, single-process wall time for child-dataset initialization on a CPU node.

| Cumulative change | Total child-dataset initialization time |
|---|---:|
| Baseline | 216.2 s |
| + URL contiguity fix and unique-per-row index (# 1) | 199.0 s |
| + `all_null` for no-event datasets (# 2) | 125.4 s |
| + Drop the clip-to-session mapping (# 3) | 94.3 s |
| + Direct event filtering (# 4) | 85.9 s |
| + Arrow-backed metadata reads (# 5) | 42.3 s (about 5.1× faster) |

Notes:

- Each row reports total time after adding that change to the previous row. The 216.2 → 42.3 s reduction is cumulative, rather than Arrow conversion alone.

**Use when**: dataset initialization is slow at training startup or resume, with most of the cost in metadata reads, filtering or index construction.

---

## 2. Video decode: Preallocate per-frame output memory to fold decode into a single copy

**Idea**:

![Before: each decoded frame is first stored in a list (4 orange blocks), then torch.stack copies them all at once into the output tensor (4 blue blocks) — peak memory is two full copies. After: decode writes each frame directly with .copy_() into its slot in the output buffer that was allocated at the first frame, so at any moment there's only "one output block plus one frame in flight," with no second full copy.](assets/01_preallocate_the_decode_output.png)

As soon as the first frame is decoded, allocate the final `[N, H, W, 3]` contiguous buffer right away; every subsequent decoded frame is `.copy_()`'d directly into its slot in that buffer, eliminating the "scatter first, stack at the end" two-step.

**Gain**: (internal benchmark, for reference) measured standalone: loader throughput **+33.9%**, stall burden **−82.7%**, per-sample load time −20~30%.

**Implementation**:

Before:
```python
collected: dict[int, torch.Tensor] = {}
# in the decode loop, each decoded frame is stored in the dict
collected[cur_frame_idx] = torch.as_tensor(frame.to_ndarray(format="rgb24"))
...
# after decoding finishes, pull them out in order and stack into one big tensor
collected = [collected[i] for i in unique_frame_idxs]
tensors = torch.stack(collected)
```

After:
```python
output_slots = {frame_idx: i for i, frame_idx in enumerate(unique_frame_idxs)}
tensors: torch.Tensor | None = None

# in the decode loop
frame_tensor = torch.as_tensor(frame.to_ndarray(format="rgb24"))
if tensors is None:
    # the frame's shape is only known once the first frame is decoded; allocate the
    # final-size buffer once, right here
    tensors = frame_tensor.new_empty((len(unique_frame_idxs), *frame_tensor.shape))
if tuple(frame_tensor.shape) != tuple(tensors.shape[1:]):
    raise ValueError("Decoded frame shape does not match the output buffer")
tensors[output_slots[cur_frame_idx]].copy_(frame_tensor)  # copy in-place straight into its final slot
```

The example checks frame shape explicitly so that `copy_()` broadcasting cannot hide a mismatch. During validation, temporarily making `torch.stack` raise can confirm that the decode path no longer calls it.

**Use when**: not limited to video decoding — apply this whenever you see a loop that keeps **pushing tensors into a list/dict and then calls `stack`/`cat` once at the end**: know the final size ahead of time → allocate the buffer once → write directly into the right slot inside the loop, eliminating that final redundant full copy.

---

## 3. Video decode: Multi-camera lazy loading (lazy initialization)

**Idea**:

![Before: all 6 cameras are opened and indexed during clip admission, and cam5/cam6 (orange) are the unselected ones doing wasted work. After: all 6 cameras are only opened/indexed at first real decode — cam1-4 (blue, selected) do this work at first decode, and cam5/cam6 (gray, unselected) are never opened or decoded. Single-node CPU test: per-sample load time 1.640→1.475s (−10.1%); 90 of 204 container reads eliminated (−44%).](assets/01_open_only_the_selected_cameras.png)

This optimization is useful for any dataset that loads a varying subset of the configured cameras/sensors per sample rather than all of them — for example, a strategy like `camera_subsample_weights`, which draws each sample a weighted "camera subset plan" ahead of time (e.g. all 6 / only the first 3) as a form of data augmentation. As an example, when a sample loads an average of only about 4.1 of 6 configured cameras, the clip-admission stage would previously **eagerly open all 6 cameras' MP4 files** and build their keyframe indexes, regardless of whether a given camera would end up being used. After the change, a `DeferredVideoReader` is introduced that only records the camera's path (the `video_path` string); actually opening the file and constructing the concrete reader (`SeekVideoReader`, etc.) is **deferred until the first time that camera is actually decoded** — an unselected camera is never opened.

**Gain**: (internal benchmark, for reference) `mean_load_s_per_sample` 1.640→**1.475** (−10.1%); full-SFT A/B: whole-step wall **−5.7%**, severe stalls **−30%**; 90 of 204 camera payload reads eliminated (**−44%**).

**Implementation**:

Before:
```python
# during clip admission, eagerly open all 6 cameras
owned_handles = []
for camera_name in self._camera_names_in_order():
    reader, handle = self._build_camera_reader(camera_name)  # opens(video_path, "rb") immediately
    clip[camera_name] = reader
    owned_handles.append(handle)
```

After:
```python
class DeferredVideoReader(VideoReader):
    """Path-backed reader that opens its concrete reader on first decode."""

    def __init__(self, video_path, timestamps, reader_cls, thread_count):
        super().__init__(io.BytesIO(), timestamps, thread_count)
        self._video_path = video_path      # records only the path, doesn't open the file
        self._reader_cls = reader_cls
        self._thread_count = thread_count
        self._video_handle = None
        self._closed = False
        self._reader: VideoReader | None = None

    @property
    def initialized(self) -> bool:
        return self._reader is not None

    def _get_reader(self) -> VideoReader:
        """Lazy-load core: only opens the file and constructs the reader on the first call, then reuses the cached one."""
        if self._closed:
            raise ValueError("Video reader is closed")
        reader = self._reader
        if reader is None:
            video_handle = open(self._video_path, "rb")
            try:
                reader = self._reader_cls(
                    video_handle, self.timestamps, thread_count=self._thread_count
                )
            except BaseException:
                video_handle.close()
                raise
            self._video_handle = video_handle
            self._reader = reader
        return reader

    # neither public decode entry point touches the file directly; both go through
    # _get_reader() to trigger or reuse the lazy load
    def decode_images_from_timestamps(self, requested_timestamps):
        return self._get_reader().decode_images_from_timestamps(requested_timestamps)

    def decode_images_from_frame_indices(self, frame_indices):
        return self._get_reader().decode_images_from_frame_indices(frame_indices)

    def close(self):
        self._closed = True
        reader, self._reader = self._reader, None
        handle, self._video_handle = self._video_handle, None
        try:
            if reader is not None:
                reader.close()
        finally:
            if handle is not None:
                handle.close()
```

The admission stage now just puts 6 `DeferredVideoReader`s (holding no file handles) into the clip dict; nobody has actually opened a file yet. The real `SeekVideoReader` is only lazily constructed and its MP4 opened the first time `decode_images_from_frame_indices` is called.

**Use when**: anytime the cost of "initializing/preparing a resource" scales with **the full set declared in config** (e.g. 6 cameras configured here), rather than with **the subset actually used** (a sample uses 4.1 on average) — consider deferring initialization to the moment you're actually sure you need the resource. In other words, lazy loading only pays off when "declared scale > actually-used scale"; if every resource is eventually used, lazy loading does not reduce total initialization work; measure any startup-latency benefit.

---

## 4. Video decode: Camera decode thread concurrency (`camera_decode_max_concurrency`)

**Idea**:

![Before (cap=1): the worker thread decodes cam1-6 sequentially, and the six camera-decodes' wall time string together into one line. After (cap=2): the worker thread decodes cam1/3/5 while a reused helper thread concurrently decodes cam2/4/6 — the two camera decodes can overlap, reducing sample latency; actual gains depend on load and resource contention. S2 6-worker scenario: severe steps 18.27%→10.00%, mean 1.784→1.530s/step; S1 same-node pairing: severe burden −33%~−45%, clean-path cost +1.6%.](assets/01_bounded_decode_overlap_for_latency_tails.png)

The worker decoder is strictly single-threaded and serial (`video_decode_thread_count=1`, because 80 worker processes per node can't each run their own FFmpeg thread pool). A 6-camera, 4-frame sample actually needs to decode **30-50 frames** of 1080p HEVC (video is GOP-compressed, so reaching a target frame means decoding sequentially through the frames ahead of it in its GOP — more than "6×4" worth). A **"heavy" sample** — one with a noticeably higher frame count — can drag down the whole batch once it gets stuck: with ordered delivery, a heavy sample can block later results. If prefetch cannot absorb that delay, its rank lacks the next batch and other ranks subsequently wait at synchronization points, producing a severe stall.

The change gives each worker process a **reused helper thread** (`os.register_at_fork` resets the thread pool and lock in the child; it's process-private, built once, and reused repeatedly rather than being torn down and recreated each time): the cameras to decode are split into pairs (`camera_decode_max_concurrency=2`); within each pair, the main thread decodes the first camera while the helper thread concurrently decodes the second, with results landing strictly in input order; the next pair then proceeds the same way — it's not that all the selected cameras get thrown at 2 threads at once. Configuration validation permits only a concurrency value of 1 or 2; raising the cap to 4 was tested and found to be a regression (+12%, the SMT hardware-thread budget gets overrun).

**Gain**: (internal benchmark, for reference) tested across three scenario groups

- **S1, same-node paired A/B**: stall gap (extra time per step from stalling) **−0.050s/step**; severe burden **−33%~−45%**; side-effect check — even on the "clean path" that never hits a heavy sample, the cost is only **+1.6%** (within the ±2% node-noise range, essentially no added overhead)
- **S2, 6-worker (small worker pool, a single heavy sample more easily drags down the whole run)**: stacked with "lazy loading + bounded decode concurrency," severe steps **18.27%→10.00%** (the combined effect of "prefetch4 + lazy init + decode concurrency" together)
- **S2, 10-worker (large enough worker pool + the bottleneck is elsewhere)**: severe steps 16.5%→16.5%, no meaningful gain. This experiment was limited primarily by allocator churn around the 32MB mmap threshold rather than camera-decoding tails.

**Implementation**:

Before:
```python
# cameras decoded strictly serially
image_data = {}
for camera_name in cameras_to_load:
    video_cache: VideoReader = clip.cached_data[camera_name]
    images, timestamps = video_cache.decode_images_from_timestamps(t0s)
    image_data[camera_name] = ImageSample(images=images, timestamps=timestamps)
```

After:
```python
import os
import threading
from concurrent.futures import ThreadPoolExecutor


class _CameraDecodeHelper:
    # Reuse one helper thread per worker; discard inherited thread and lock state after fork.
    def __init__(self):
        self.reset_after_fork()

    def reset_after_fork(self):
        self._lock = threading.Lock()
        self._executor = None

    def get(self):
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1)
            return self._executor


_CAMERA_DECODE_HELPER = _CameraDecodeHelper()
os.register_at_fork(after_in_child=_CAMERA_DECODE_HELPER.reset_after_fork)


def _decode_camera(reader, t0s):
    images, timestamps = reader.decode_images_from_timestamps(t0s)
    return ImageSample(images=images, timestamps=timestamps)


def _decode_camera_pair(first_reader, second_reader, t0s):
    future = _CAMERA_DECODE_HELPER.get().submit(_decode_camera, second_reader, t0s)
    first_sample = _decode_camera(first_reader, t0s)
    return first_sample, future.result()


image_data = {}
group_size = camera_decode_max_concurrency  # 1 or 2
for start in range(0, len(camera_order), group_size):
    names = camera_order[start : start + group_size]
    readers = [clip.cached_data[name] for name in names]
    if len(readers) == 2:
        samples = _decode_camera_pair(readers[0], readers[1], t0s)
    else:
        samples = (_decode_camera(readers[0], t0s),)
    image_data.update(zip(names, samples))
```

`camera_decode_max_concurrency` is an explicit switch validated by pydantic config: it must be 1 or 2, and `=2` forces `video_cache_type="seek"` and `video_decode_thread_count=1` — if the config doesn't satisfy that, it errors out directly rather than silently taking effect as incorrect behavior.

---

## 5. Image preprocessing: remove unused raw frames to reduce memory usage and transfers

**Idea**:

![Delete unused payloads before they travel through the pipeline](assets/01_delete_dead_payloads_before_they_ride_the_pipeline.png)

In this SFT training path, the packer has already converted raw image frames into `pixel_values` and other tensors consumed by the model. Training no longer reads `image_frames`. Retaining them in the sample keeps both the raw frames and the processed inputs, so unused data still passes through worker-to-trainer IPC, prefetch buffers, pinning and H2D copies.

Larger batches, more workers and deeper prefetch queues increase the raw frames held in memory. This can push the node to its memory limit, triggering memory reclaim and long data waits. Remove unused raw frames after packing and retain only the inputs training needs. Evaluation and rollout paths that still consume raw frames must keep them.

**Implementation**:

```python
def process_sample(sample, *, drop_raw_image_frames_after_pack=False,
                   forwards_raw_frames=True):
    # Configuration selects the switch; the consumer declares its needs after a code audit.
    # Retain frames by default; reject deletion when downstream code needs them.
    if drop_raw_image_frames_after_pack and forwards_raw_frames:
        raise ValueError("Downstream code still needs image_frames")

    sample = pack_for_sft(sample)  # First generate pixel_values and other model inputs.
    if drop_raw_image_frames_after_pack:
        sample.pop("image_frames")  # No default: a missing field raises KeyError.
    return sample

# SFT training: enable deletion after confirming that only packed tensors are consumed.
train_sample = process_sample(
    train_raw_sample,
    drop_raw_image_frames_after_pack=True,
    forwards_raw_frames=False,
)

# Evaluation / rollout: raw frames are still needed; retain them by default.
eval_sample = process_sample(eval_raw_sample)
```

**Experimental data**: (internal reference data)

2B full-model SFT (S1), 4 nodes, per-GPU batch 8, 1,000 steps.

| Metric | Baseline | Raw frames removed |
|---|---:|---:|
| Time per step | 6.314 s | 3.151 s (−50.1%) |
| Longest data wait | 561 s | 1.03 s |
| Severe-stall count | 9 | 0 |

Notes:

- About 97 MB of raw frames per sample were unused after packing. The saving comes from less residency and transfer, rather than faster decoding.

**Use when**: batches retain large payloads that no downstream consumer needs, especially when increasing batch size or prefetch depth substantially raises host-memory usage and data waits.

---

## 6. Image preprocessing: Transfer uint8 patches and normalize on the GPU

**Idea**:

![Transfer uint8 patches and normalize on the GPU](assets/01_ship_uint8_patches_and_normalize_at_the_consumer.png)

The worker resizes images and arranges patches on the CPU, then emits uint8 data. Conversion to floating point and normalization happen on the GPU after inter-process communication (IPC), pinning and H2D transfer. Each patch element therefore uses 1 byte in transit instead of 4 bytes for float32, reducing the payload by about 75%.

**Implementation**: (schematic)

```python
# Worker: uint8 resize + patchify, without rescale / normalize.
patches_u8 = make_uint8_patches(frames)

# Trainer: transfer, then normalize using this model's processor contract.
assert patches_u8.dtype == torch.uint8
pixels = patches_u8.to(device, non_blocking=True).to(torch.float32)
pixels = (pixels - 127.5) / 127.5
```

The formula belongs to this model's processor. Other models need their own mean, standard deviation and operation order. Every consumer must normalize exactly once. Compare the old and new paths **at the input actually read by the model**, rather than comparing the dtype in transit.

**Experimental data**: (internal reference data)

2B S2, per-GPU batch 4, 4 nodes, 1,000 steps, same-window comparison. Timing is mean end-to-end wall clock.

| Metric | Float32 patches | Uint8 patches |
|---|---:|---:|
| `pixel_values` per sample | 35.4 MB | 8.8 MB (about −75%) |
| Time per step | 0.870 s | 0.684 s (−21.4%) |

Notes:

- Model inputs matched the old path bit for bit on 8 real samples. CPU/GPU normalization also covered all 256 uint8 values; see [chapter 06, item 3](06_Optimization_Validation.md).

**Use when**: workers convert image patches to floating point and normalize them on the CPU, increasing IPC traffic, pinned-memory usage or H2D copy costs, and these operations can move to the GPU before the model reads the data while preserving the model inputs.

---

## 7. Worker resource management: assign separate physical cores to workers and the trainer

**Idea**:

![Worker resource management: assign separate physical cores to workers and the trainer](assets/01_partition_cpus_so_workers_never_share_the_trainer_s_cores.png)

Workers supply data but can also compete with the trainer thread that launches GPU kernels. With SMT, two logical CPUs may share one physical core. Lowering worker priority alone does not remove contention for shared execution resources.

Partition physical cores between trainers and workers according to the actual CPU/GPU topology. Keep SMT siblings on the same side and prefer NUMA resources local to each rank's GPU.

**Implementation**:

First assign each rank a non-overlapping set of physical cores, preferably on its GPU's NUMA node, using the job's allowed CPUs, GPU affinity and `CUDA_VISIBLE_DEVICES[LOCAL_RANK]`. Below, `rank_core_groups` is the physical-core list already assigned to this rank; each entry contains that core's SMT logical CPU IDs.

```python
# Place before the training entry point's first import of torch.
import os


def bind_trainer_and_workers(rank_core_groups, trainer_phys_cores=3):
    # 1. Respect the job's allowed CPUs while preserving physical-core SMT groups.
    allowed = os.sched_getaffinity(0)
    groups = [set(core) & allowed for core in rank_core_groups]
    groups = [core for core in groups if core]

    # 2. Keep at least one physical core for both the trainer and workers.
    if not 1 <= trainer_phys_cores < len(groups):
        raise ValueError("Insufficient CPU cores for both trainer and workers")

    trainer_cpus = set().union(*groups[:trainer_phys_cores])
    worker_cpus = set().union(*groups[trainer_phys_cores:])
    if trainer_cpus & worker_cpus:
        raise ValueError("Trainer and worker CPU groups must not overlap")

    # 3. Bind the trainer now; bind later forked workers to the other group.
    os.sched_setaffinity(0, trainer_cpus)
    os.register_at_fork(
        after_in_child=lambda: os.sched_setaffinity(0, worker_cpus)
    )
    print(f"[cpu_partition] trainer={sorted(trainer_cpus)} "
          f"workers={sorted(worker_cpus)}")


# 4. Enable in the SFT entry point; the launcher must compute rank_core_groups first.
bind_trainer_and_workers(rank_core_groups, trainer_phys_cores=3)
# Import torch and construct the DataLoader afterwards.
```

The source implementation defaults on for SFT and off for RL, with configuration overrides. The example's 3 cores are not a fixed requirement; choose through measurement. `register_at_fork` affects all later forked children, so check other child-process roles. Spawned workers need affinity set separately during worker initialization.

**Experimental data**: (internal reference data)

2B S2, 16 nodes, 10 workers/rank, uint8 preprocessing in both arms. The metric is the forward median from per-rank timing.

| Metric | No partition | CPU partition |
|---|---:|---:|
| Forward median | 0.668 s | 0.589 s (about −12%) |

Notes:

- The figure uses the hybrid-preprocessing baseline (per-frame conversion and resizing, followed by batched processing) of 0.760 s, falling to 0.589 s (about −23%), combining CPU partitioning with the preprocessing optimization of resizing uint8 frames before converting them to floating point. The table holds uint8 preprocessing fixed: its 0.668 → 0.589 s reduction of about 12% better isolates CPU partitioning. The figure's severe-stall data comes from a separate set of step experiments.
- The example node has 96 physical cores and 192 SMT threads, with 3 physical trainer cores reserved per rank. This is an experimental choice, not a universal recommendation. Reserving too many trainer cores can starve workers; compare data waits and end-to-end time in the actual configuration.
- **Check forward time when tuning worker count.** In a separate S2 experiment, increasing workers per rank from 4 to 10 cut the severe-stall rate from 35.0% to 0.1%, while median forward time rose from 0.42 s to 0.76 s. Choose a configuration by whole-step wall clock, then use arrival and forward timings to explain the result.

**Use when**: increasing worker count lengthens forward/backward without changing GPU work, profiling shows host-launch gaps, and node topology permits separate CPU resources.
