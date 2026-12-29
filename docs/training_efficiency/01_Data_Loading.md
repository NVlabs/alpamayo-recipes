# 01 Data Loading

## Summary

Techniques are added continuously along the following data-processing pipeline:

**Data initialization → Video decode → Image preprocessing → Dataloader resource management and memory optimization**

1. Data initialization: reduce metadata loading and processing overhead
2. Video decode: select cameras first and open their videos on demand
3. Video decode: decode selected cameras concurrently in groups (`camera_decode_max_concurrency`)
4. Video decode: select frames per camera before decoding to reduce unnecessary work
5. Video decode: use the MP4 index to find keyframes and reduce disk reads
6. Video decode: decode from keyframes and reuse cached readers
7. Video decode: preallocate the output tensor to avoid a full-batch copy
8. Video decode: decode video with NVDEC and keep frames on the GPU
9. Image preprocessing: remove unused raw frames to reduce memory usage and transfers
10. Image preprocessing: resize uint8 frames before converting to float
11. Image preprocessing: Transfer uint8 patches and normalize on the GPU
12. Image preprocessing: move rectification and resize to the GPU
13. Dataloader resource management: remove repeated work per sample
14. Dataloader resource management: assign separate physical cores to workers and the trainer
15. Dataloader resource management: tune worker count and prefetch depth
16. Dataloader memory optimization: filter side tables and keep them columnar
17. Dataloader memory optimization: keep only the metadata each DP rank needs to reduce host memory use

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

### Sampler initialization: compute sampling boundaries in batches

Dataset initialization reads metadata and filters the available samples. Sampler initialization organizes sample indices by URL, clip, and sample to prepare each worker’s sampling order. The old path repeatedly looked up boundaries during shuffling and repeated validation when building traversal segments recursively. The revised path validates the hierarchy once when constructing the sampler, computes boundary indices in batches, and reuses them. When a level matches the top-level boundaries, it reuses the shuffled top-level boundaries. With dataset caching disabled at a level, traversal keeps one active child segment at a time there.

**Implementation** (simplified example)

```python
import numpy as np

# At sampler construction, find all URL boundary positions in the clip boundary array.
start_indices = np.searchsorted(clip_bounds, url_bounds, side="left")
end_indices = np.searchsorted(clip_bounds, url_bounds, side="right")

# After shuffling URLs, retrieve the matching clip boundaries by index.
url_id = shuffled_url_order[0]
clip_boundaries = clip_bounds[start_indices[url_id] + 1 : end_indices[url_id + 1]]
```

**Experimental data** (internal reference data) On the full S1 data mixture, `get_worker_samplers()` time to build samplers for 10 workers fell from **230.2 s to 5.2 s**.

---

**Video decoding flow**  Select the cameras and how to decode them in parallel, then select each camera’s frames, locate the preceding keyframe, decode forward, and write the requested frames directly into the output tensor.

---

## 2. Video decode: select cameras first and open their videos on demand

**Idea**:

Video decoding starts by choosing the camera views needed for the current sample.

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

## 3. Video decode: decode selected cameras concurrently in groups (`camera_decode_max_concurrency`)

**Idea**:

Once the cameras are selected, the worker decides whether to decode them serially or in concurrent groups.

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

## 4. Video decode: select frames per camera before decoding to reduce unnecessary work

**Idea**

Once cameras are grouped, the dataset determines which frames each camera needs before decoding. The six-camera Alpamayo 2 Edge SFT configuration uses different amounts of temporal context for different views. The front wide and front telephoto cameras each contribute five frames, and the other four cameras contribute three each. Every camera includes the current frame, for a total of 22 frames. Each camera selects its frames from the same set of candidate timestamps. The original pipeline requested the full set from every camera and dropped extra frames after decoding. The dataset now passes each camera’s selected timestamps to its reader before decoding, preserving the frames the model receives.

![The original pipeline requests 36 frames per sample and drops 14. Per-camera timestamps reduce the request to 22 frames. Both paths deliver 22 frames to the model.](assets/01_decode_only_the_frames_each_camera_keeps_open.png)

The decrease from 36 to 22 counts frames requested by the dataset. The decoder still processes intermediate frames required by the target frames.

**Implementation** (experimental path)

Before:
```python
# Dataset: all cameras use the full set of candidate timestamps, t0s.
if len(readers) == 2:
    samples = _decode_camera_pair(readers[0], readers[1], t0s)
else:
    samples = (_decode_camera(readers[0], t0s),)
image_data.update(zip(camera_names, samples, strict=True))

# Image processor (process_images): select each camera's frames after decoding.
selected = config.frame_indices_by_camera.get(camera)
if selected is not None:
    images[index] = images[index][selected]
    timestamps[index] = timestamps[index][selected]
    camera_indices[index] = camera_indices[index][selected]
```

After:
```python
# Dataset: use frame_indices_by_camera to select timestamps before decoding.
# This option covers current and past frames. Unlisted cameras keep all timestamps.
camera_t0s = [self.camera_t0s(camera_name, t0s) for camera_name in camera_names]
# Pass each camera its own timestamps instead of the shared t0s.
if len(readers) == 2:
    samples = _decode_camera_pair(readers[0], readers[1], camera_t0s[0], camera_t0s[1])
else:
    samples = (_decode_camera(readers[0], camera_t0s[0]),)
image_data.update(zip(camera_names, samples, strict=True))
# process_images drops the old selection block and processes the selected frames directly.
```

**Experiment data** (internal data, for reference)

Full training ran for 600 steps on four nodes with 10 workers per rank. Mean `wall clock` covers steps 21–600.

| Metric | Select after decoding | Select per camera before decoding |
|---|---:|---:|
| Single-process sample read | 1,557 ms | 956 ms |
| Mean `wall clock` | 1.457 s/step | 1.214 s/step |

**When to use** The training pipeline drops frames on a per-camera basis after decoding. Compare the number of frames requested per sample with the number the model uses, then verify the gain with the [Chapter 05 dataloader harness](05_Efficiency_Measurement.md) and a full training A/B test.

---

## 5. Video decode: use the MP4 index to find keyframes and reduce disk reads

**Idea**

Once the dataset selects the target frames, each camera reader finds the nearest preceding keyframe in its own video. The old reader scanned every compressed packet at open time to build a keyframe table. The revised reader converts the target frame number to a stream timestamp, seeks through the MP4 index, and checks the packet it lands on. It typically reads only the index and the data needed to decode the requested frames, falling back to a packet scan if the index is unreliable. For path-backed readers, the file closes after decoding and reopens on the next request.

![The reader switches from a full packet scan to reading the MP4 index and the groups of pictures it decodes.](assets/01_look_up_key_frames_in_the_container_index_and_release_the_fi.png)

**Implementation** (sketch)

Before:
```python
# At initialization, scan all packets to collect keyframe timestamps.
key_pts = []
for pkt in self.container.demux(self.stream):
    if pkt.is_keyframe and pkt.pts is not None:
        key_pts.append(pkt.pts)
key_pts.sort()
# The cached reader keeps the video file open between decodes.
```

After:
```python
# 1. For constant-frame-rate videos, convert the target frame number to stream PTS.
target_pts = self.start_time_pts + self.pts_per_frame * frame_idx

# 2. Inside _key_pts_before, use the MP4 index to seek backward to a keyframe.
self.container.seek(int(target_pts), any_frame=False, backward=True, stream=self.stream)

# 3. Check the first packet with a PTS. Return its PTS only if it is a keyframe.
packet = next(p for p in self.container.demux(self.stream) if p.pts is not None)
if packet.is_keyframe:
    return int(packet.pts)
# Fall back to a full packet scan if the index fails or points to a non-keyframe.
```

```python
# After decoding, close the file handle in finally for path-backed readers.
if self._path is not None:
    self._release_container()
```

**Experiment data** (internal data, for reference)

- For a four-frame request, the old reader scanned the whole 20–40 MB MP4 file. With the index, the read volume was estimated at 1–2 MB.
- Across four test videos, decoding from the file and decoding from MP4 bytes loaded into memory produced identical pixels for the same frame indices.
- End-to-end step time in a four-node 2B stage-2 run fell from 1.083 to 0.820 s/step with the four worker changes described in Section 13.

**When to use** A reader scans the full file to fetch a few frames, or forward time grows on one node while other ranks wait. Use the [Chapter 05 dataloader harness](05_Efficiency_Measurement.md) to check read and decode time, then check the slow node for open video files.

---

## 6. Video decode: decode from keyframes and reuse cached readers

**Idea**

The previous section locates the decoding start point. This section covers decoding from that keyframe and reusing the reader when multiple samples draw from the same video. The original flow reopened the file for each sample (green) and decoded from the start, discarding frames before the requested window (orange). The revised reader starts decoding at the nearest preceding keyframe, skipping most of that prefix. When the same worker samples the video again, a cache hit reuses the open reader and avoids reopening the file.

![Three samples from one clip. Green shows opening the video file, orange shows discarded prefix frames, and blue shows frames used by training.](assets/01_seek_to_key_frames_and_cache_open_clips_the_reader_substrate.png)

The diagram shows on-demand decoding with `SeekVideoReader`. For frequent sampling from the same clip, compare it with `FullVideoReader`, which decodes the clip once and serves later frames from memory. Section 5 covers releasing the file handle after a path-backed decode.

**Implementation**:

Before:
```python
# Create a reader from the camera video bytes for each sample, then fetch the frame indices.
reader = decord.VideoReader(io.BytesIO(data[f"{camera_name}.mp4"]))
_image_frames = reader.get_batch(_frame_indices)
```

After:
```python
# On a cache miss, the dataset creates a seek or full reader according to video_cache_type.
# On a hit, reuse the existing reader. Both expose the same frame request API.
video_cache = clip.cached_data[camera_name]
images, timestamps = video_cache.decode_images_from_timestamps(t0s)
```

Configuration:
```yaml
# Test 1: Hold sampling and cache limits fixed. Switch between seek and full.
# Test 2: Hold seek, sampling, and CPU affinity fixed. Change the two cache limits.
# These are example settings. The source summary does not give the measured cache sizes.
video_cache_type: seek      # For constant-frame-rate video, decode forward from a prior keyframe.
max_url_cache_size: 4       # Cache up to four URLs.
max_clip_cache_per_url: 2   # Cache up to two clips per URL and close readers on eviction.
```

**Experiment data** (internal data, for reference)

On 1080p videos, `seek` was faster below about 10 samples per clip. With more requests, `full` was faster because it reused the decoded clip. About 10 samples was the crossover in this experiment.

**When to use** Training samples use a few windows per long clip, or profiling shows substantial time in repeated clip reads and decoding. Start with the dataloader harness in [Chapter 05, Section 8](05_Efficiency_Measurement.md), then compare `arrival` p95 as described in Chapter 05, Section 1.

---

## 7. Video decode: preallocate the output tensor to avoid a full-batch copy

**Idea**:

Once decoding starts at the keyframe, the reader assembles the requested frames into one output tensor.

![Before: each decoded frame is first stored in a list (4 orange blocks), then torch.stack copies them all at once into the output tensor (4 blue blocks) — peak memory is two full copies. After: decode writes each frame directly with .copy_() into its slot in the output buffer that was allocated at the first frame, so at any moment there's only "one output block plus one frame in flight," with no second full copy.](assets/01_preallocate_the_decode_output.png)

As soon as the first frame is decoded, allocate the final `[N, H, W, 3]` contiguous buffer right away; every subsequent decoded frame is `.copy_()`'d directly into its slot in that buffer, eliminating the "scatter first, stack at the end" two-step.

**Experiment data** (internal data, for reference)

The diagram shows how the decode loop avoids keeping an extra full copy of the requested frames. In a paired A/B on the same four nodes (2B S1, 1,000-step budget), severe-stall burden fell **36%** and stall-free step time was essentially unchanged (**+0.2 ms**). In a single-node CPU test, dataloader throughput rose **33.9%** and sample load time fell **20–30%**. See [Chapter 06, Section 2](06_Optimization_Validation.md) for a separate full-training comparison.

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

The example checks frame shape explicitly so that `copy_()` broadcasting cannot hide a mismatch. A regression test can make `torch.stack` raise to verify that normal frame requests skip the final stack. Unsorted or duplicate frame requests still reindex the output to match the request.

**Use when**: not limited to video decoding — apply this whenever you see a loop that keeps **pushing tensors into a list/dict and then calls `stack`/`cat` once at the end**: know the final size ahead of time → allocate the buffer once → write directly into the right slot inside the loop, eliminating that final redundant full copy.

---

## 8. Video decode: decode video with NVDEC and keep frames on the GPU

**Idea**

In the original pipeline, CPU workers decode, resize, and patchify the video frames, then copy the patches to the GPU. The experimental path passes the video path and requested frame indices instead. NVDEC decodes a contiguous range in GPU memory and selects the requested frames. Color conversion, resize, and patchify then run on the GPU. This reduces CPU preprocessing work and avoids a host-to-GPU copy of the prepared image patches.

![Experimental CPU and NVDEC paths, with 291 ms versus 58 ms per file for the five-frame request.](assets/01_hardware_video_decode_with_gpu_resident_output_draft.png)

**Implementation** (sketch)

Before:
```python
# CPU worker: decode, resize, and pack uint8 patches (see Section 11).
frames = cpu_reader.decode_images_from_frame_indices(frame_indices)
patches_u8 = make_uint8_patches(frames)

# Trainer: copy the image patches from host memory to the GPU.
patches = patches_u8.to(device, non_blocking=True)
```

After (experimental path):
```python
# Intended to run in the trainer process, using a video path and frame indices.
reader = NvDecVideoReader(video_path, gpu_id=gpu_id)

# The reader checks the keyframe layout, decodes a contiguous range, and converts NV12 to RGB on the GPU using limited-range BT.601.
frames = reader.decode_images_from_frame_indices(frame_indices)

# Resize and patchify use GPU-resident frames and leave the resulting patches on the GPU.
patches, grid = resize_and_patchify(frames, min_pixels=min_pixels, max_pixels=max_pixels)
```

**Experiment data** (internal data, for reference)

In a single-H100 microbenchmark requesting five frames per video file, decode time per file was **291 ms** with the CPU reader and **58 ms** with NVDEC. GPU resize and patchify together took **0.6 ms per camera**.

**When to use** Use the [dataloader harness in Chapter 05, Section 8](05_Efficiency_Measurement.md) to measure data loading on its own. Try NVDEC if CPU video decode limits throughput and GPU decoder capacity and memory are available. Reuse the camera and frame selection rules in Sections 2 and 4 and the uint8 patch format in Section 11. Before adopting it, compare decoded frames, measure gains in a full-training A/B, and verify CPU fallback for unsupported videos.

---

## 9. Image preprocessing: remove unused raw frames to reduce memory usage and transfers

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

## 10. Image preprocessing: resize uint8 frames before converting to float

**Idea**

The decoder produces uint8 frames. The old path converted full-resolution frames to float32 before resizing, making the resize input four times larger. To avoid allocating one large temporary float32 tensor for multiple frames, an earlier approach converted and resized one frame at a time and kept the remaining operations batched.

The uint8 path resizes first, then converts and normalizes the smaller frames. It replaced the per-frame approach by eliminating full-resolution float32 temporaries and reducing the amount of data passed to resize.

![The uint8 path resizes before conversion to float and matches the inference processor for the tested inputs.](assets/01_resize_as_uint8_before_converting_to_float.png)

**Implementation** (sketch)

Before:
```python
# Convert full-resolution frames to float32 and divide by 255 before resizing.
result = image_processor(images=frames.float() / 255.0, return_tensors="pt", do_rescale=False)
```

After:
```python
# Pass uint8 frames directly. The processor resizes first, then rescales and normalizes.
result = image_processor(images=frames, return_tensors="pt", do_rescale=True)
```

**Experiment data** (internal data, for reference)

| Metric | Float resize | uint8 resize |
|---|---:|---:|
| Largest pixel difference from inference (images / video) | 0.202 / 0.254 | 0.000 / 0.000 |
| Resize time per frame on test fixtures | Baseline | About one quarter of baseline (about 75% lower) |
| Trainer iteration time, 2B stage 2 | 1.212 s/step | 1.108–1.151 s/step (5.0–8.6% lower) |

The per-frame resize test times only resizing one 1080p image to 320 × 576, comparing float32 and uint8 inputs. Decode, normalization, and model compute are outside this timing window.

The numerical check resized the same 1080p inputs to 320 × 576 and compared normalized pixel values from training and inference. The table reports the largest absolute difference. Zero means the outputs matched exactly for the tested inputs. The two training paths can round interpolation results differently. See [Chapter 06, Section 3](06_Optimization_Validation.md) for model quality validation. The training comparison used 16 nodes.

**When to use** Large float buffers or resize dominate worker preprocessing in a dataloader profile. Compare both output quality and whole-step time.

---

## 11. Image preprocessing: Transfer uint8 patches and normalize on the GPU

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

## 12. Image preprocessing: move rectification and resize to the GPU

**Idea**

In this cross-project example, CPU workers still decode video. After decoding, PyTorch GPU operations handle image preparation: `torch.index_select` remaps pixels using the camera calibration, and `torch.nn.functional.interpolate` resizes the image. This moves per-pixel preprocessing off the CPU workers. Section 8 uses NVDEC to move video decoding itself to the GPU’s hardware decoder.

The two techniques can run in one GPU pipeline: **GPU decode → rectification → resize → patchify**. Apply rectification to the full-resolution RGB frames from NVDEC before resizing and packing. Training gains from the combined path have not been measured.

![The left shows rectification and resize moving from CPU workers to GPU. The right compares total training throughput on eight H100 GPUs.](assets/01_rectify_and_resize_on_the_gpu_cross_team_example.png)

The left shows where image preparation runs. The right compares CPU and GPU image preparation. Prefetching the next batch, shown in the flow, was added later.

**Implementation** (sketch)

```python
# frames are [N, 3, H, W] uint8 images on the GPU; pixel_map.indices is on the same device.
target_height, target_width = pixel_map.indices.shape
indices = rearrange(pixel_map.indices, "h w -> (h w)")
packed = rearrange(frames, "n ch h w -> n (h w) ch")
# Gather source pixels using the map computed from camera calibration.
rectified = torch.index_select(packed, 1, indices.clamp_min(0))
# Fill invalid positions with black, then resize with the CPU path’s settings.
rectified.masked_fill_(rearrange(indices < 0, "p -> 1 p 1"), 0)
rectified = rearrange(rectified, "n (h w) ch -> n ch h w", h=target_height, w=target_width)
resized = F.interpolate(
    rectified.to(torch.float32), size=output_size, mode="bilinear",
    align_corners=False, antialias=True,
)
return resized.round().to(torch.uint8).to(torch.float32).div_(BYTE_VALUE_MAX)
```

**Experiment data** (internal data, for reference)

| Metric | CPU preprocessing | GPU preprocessing |
|---|---:|---:|
| Training throughput, all eight H100 GPUs | 5.45 examples/s | 19.71 examples/s |
| Peak memory per GPU | 40.26 GB | 43.34 GB |

Both runs used CPU video decoding. The source timed 300 steps after 30 warmup steps, including pauses and the final checkpoint save. Across 270 images, fewer than 0.003% of pixels differed from the CPU path, each by at most one level. The benchmark compares the CPU and GPU preprocessing paths. Prefetch was a follow-up.

**When to use** Isolate data loading with the [Chapter 05 dataloader harness](05_Efficiency_Measurement.md). Try moving rectification and resize to the GPU when a worker CPU profile shows they dominate preprocessing and the GPU has compute and memory headroom. Keep the model and workload fixed, check the preprocessing outputs, then compare full-training throughput and peak memory per GPU.

---

## 13. Dataloader resource management: remove repeated work per sample

**Idea**

Section 5 reduces disk reads using the MP4 index, and Section 7 saves a copy of the decoded frames. This example shows how to reduce more per-sample work: profile one worker, find the costly operations, and change them one at a time.

- **Camera calibration**: compute derived parameters on first use and reuse them for later samples from the same rig.
- **Frame ordering**: Section 7 writes the decoded frames from one video into the output tensor. Here, the worker gathers frames from multiple cameras directly in the order the model expects, saving permutations and copies.
- **Vehicle poses**: read Arrow columns and avoid building a Python dictionary for every row.
- **Video reads**: use the MP4 index to find keyframes and close files promptly, as described in Section 5.

For each change, use the same fixed samples to check that every output field matches bit for bit. Once all four changes pass, run them together in a full training A/B. The table reports their combined effect.

![Four worker changes reduce preprocessing time, with a byte-identity check before the full training comparison.](assets/01_trim_per_sample_worker_work_behind_a_byte_identity_gate.png)

**Before** is the baseline before the four changes. Per-sample time comes from a single-process test, and step time comes from a separate four-node training run.

**Implementation** (four independent source excerpts)

```python
# 1. Camera calibration: look up intrinsics and compute fitted parameters on a cache miss.
if self._max_ray_distortion is None and not self._load_derived():
    self._update_calibrated_camera()
    self._fw_poly, self._bw_poly
    _DERIVED_CACHE[self._derived_key] = {n: getattr(self, n) for n in _DERIVED_FIELDS}
    while len(_DERIVED_CACHE) > _DERIVED_CACHE_MAX_ENTRIES:
        _DERIVED_CACHE.popitem(last=False)

# 2. Frame ordering: sort the indices first, then gather frames once in their final order.
if frame_order == "camera_major":
    image_orders = image_orders[torch.argsort(camera_indices[image_orders], stable=True)]
images = _gather_frames(images, image_orders)

# 3. Vehicle poses: read selected Parquet columns and extract NumPy arrays column by column.
ego_data = pq.read_table(
    io.BytesIO(sample["egomotion_estimate.parquet"]), columns=["key", "egomotion_estimate"]
)
parsed = {"coordinate_frame": "rig"}
parsed["timestamp"] = _field(ego_data, "key.timestamp_micros", np.int64)
for axis in "xyz":
    parsed[axis] = _field(ego_data, f"egomotion_estimate.location.{axis}", np.float64)

# 4. Video reads: use the index lookup from Section 5, with a packet scan as fallback.
prev_key_pts = [
    self._key_pts_before(int(pts), restart_on_rebuild=True)
    for pts in target_pts_after_first_key_frame
]
# In the decode finally block, close path-backed files.
if self._path is not None:
    self._release_container()
```

**Experiment data** (internal data, for reference)

With all four changes, per-sample time fell from **1.13–1.46 s to 0.73–0.82 s** in a single-process test of 24 samples. Mean training `wall clock` fell from **1.083 to 0.820 s/step** in a four-node 2B stage-2 run. A separate check found bit-identical results for all 26 output fields across six fixed samples.

**When to use** Start with [Chapter 05, Section 1](05_Efficiency_Measurement.md) if `arrival` p95 is high or training frequently waits for data. Use the [dataloader harness in Chapter 05, Section 8](05_Efficiency_Measurement.md) to measure data loading separately. If a worker profile shows repeated CPU work in calibration, frame reordering, or metadata parsing, optimize one operation at a time and confirm the gain with mean `wall clock` in full training as described in [Chapter 05, Section 2](05_Efficiency_Measurement.md).

---

## 14. Dataloader resource management: assign separate physical cores to workers and the trainer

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

---

## 15. Dataloader resource management: tune worker count and prefetch depth

**Idea**

When training frequently waits for batches, tune two settings. Increase `num_workers` to prepare data in more processes when overall supply cannot keep up. Increase `prefetch_factor` to queue more batches per worker when data usually arrives on time but occasional slow samples cause stalls. Too many workers increase CPU and memory bandwidth contention, and deeper prefetch uses more host memory. Change one setting at a time and check whether overall step time falls.

![In this worker sweep, 10 workers gave the lowest mean, while 16 workers with prefetch 4 had fewer stalls but a longer mean step.](assets/01_pick_worker_and_prefetch_counts_from_a_measured_frontier.png)

The blue dot is the `clean-step median`, the median step time when every rank waits at most 100 ms for its batch. The orange dot is the mean across all steps. A smaller gap suggests the tail has less impact on the mean. Check `arrival` p95 and the all-step mean to see whether data waits fell and training got faster.

**Implementation** (sketch)

```yaml
# Example training settings. Verify the resolved values in the startup log.
train_policy:
  dataloader_num_workers: 10
  dataloader_prefetch_factor: 8
```

**Experiment data** (internal data, for reference)

| Workers per rank | Mean s/step | Severe stalls |
|---|---:|---:|
| 4 | 2.449 | 34.9% |
| 10 | 1.416 | 0.10% |
| 16, prefetch 4 | 2.090 | 0.00% |

In the 16-node, 1,000-step 2B stage-2 comparison, 10 workers gave the lowest mean step time. Four workers ran forward faster but waited more for data. The 16-worker run also used prefetch 4.

**When to use** When data waits have a long tail, check `arrival` p95 and severe stalls as in [Chapter 05, Section 1](05_Efficiency_Measurement.md). Use mean `wall clock` from [Section 2](05_Efficiency_Measurement.md) to compare full steps. Also record pinned host memory when tuning prefetch.

---

## 16. Dataloader memory optimization: filter side tables and keep them columnar

**Idea**

When a dataloader worker builds a training sample, it reads the video and uses its filename to look up action labels and start and end times in a side table. Filter the rows by dataset split during data preparation. At initialization, load only the columns the decoder uses and keep them Arrow-backed. During sampling, the worker looks up the filename in the loaded table and adds the labels to the sample. This reduces host memory used by the side table.

![One full pandas table takes 12.714 GiB. The three filtered Arrow side tables together take 0.852 GiB.](assets/01_keep_worker_metadata_columnar_and_read_only_the_columns_you_.png)

Before the change, workers inherited the full table. After the change, data preparation filters rows by split, and initialization loads only the required columns. During sampling, each worker looks up the filename in the smaller table already in memory.

**Implementation** (sketch)

Before:
```python
# Load the full label table at initialization and index it by filename.
self.meta_action_db = pd.read_parquet(self.config.meta_action_cfg.path)
self.meta_action_db.set_index("filename", inplace=True)
```

After:
```python
# During data preparation, keep label rows for the clips in this split’s metadata (filtered).
filtered_keys = set(filtered["key"].unique())
filtered_meta_action = enriched[enriched["filename"].isin(filtered_keys)].reset_index(drop=True)
filtered_meta_action = filtered_meta_action[META_ACTION_COLUMNS]
filtered_meta_action.to_parquet(filtered_meta_action_path, engine="pyarrow", index=False)

# At initialization, load only the needed columns from the filtered table with Arrow dtypes.
columns = ["filename", "meta_action_text", "clip_start_micros", "clip_end_micros"]
meta_action_db = pd.read_parquet(config.path, columns=columns, dtype_backend="pyarrow")
meta_action_db.set_index("filename", inplace=True)

# During sampling, use the current clip’s filename to look up the loaded table.
meta_action_row = meta_action_db.loc[data["clip_key"]]
```

**Experiment data** (internal data, for reference)

| Measurement | Before | After |
|---|---:|---:|
| Job peak resident memory, 4 workers | 881.1 GiB | 413.9 GiB |

The figure compares table sizes. The table shows the separate one-node job memory measurement.

**When to use** Host memory rises after workers start and grows with worker count, and a memory profile points to pandas label tables or Python metadata objects. Use the [Chapter 05 dataloader harness](05_Efficiency_Measurement.md) to isolate data loading and compare peak host memory before and after the change.

---

## 17. Dataloader memory optimization: keep only the metadata each DP rank needs to reduce host memory use

**Idea**

Each data-parallel rank loads the full metadata table, keeps only the rows it can sample from, and then forks its dataloader workers. The workers inherit the smaller table.

![Each rank still reads the full table once, then forks workers after keeping only the reachable row span.](assets/01_shard_metadata_by_data_parallel_rank_before_the_workers_fork.png)

On the left, workers inherit the full metadata table, including rows their rank will never sample (orange). On the right, the rank discards those rows before starting its workers, so they inherit only the rows they can use (blue). Each rank still reads the full table initially. The change reduces host memory during training.

**Implementation** (sketch)

```python
# 1. Derive the DP rank and size from the global GPU rank and pass them into rank_shard.
parallel_dims = ParallelDims.from_config(config.policy.parallelism)
dp_rank = int(parallel_dims.full_rank_info[global_rank]["dp"])
dp_size = int(parallel_dims.full_world_size_info["dp"])

# 2. Use the sampler split, including drop_last, to find this rank’s sample IDs.
#    Map those IDs to the smallest contiguous clip-row range that covers them.
(
    row_start, row_end,
    physical_sample_start, physical_sample_end,
    logical_sample_start, logical_sample_end,
) = _rank_shard_sample_window(self.clip_start_index_map, self.config.rank_shard)

# 3. Before fork, compact the table with take and rebase the local sample offsets to zero.
if self.config.rank_shard.world_size > 1:
    local_rows = np.arange(row_start, row_end, dtype=np.intp)
    self.metadb = _promote_arrow_string_columns_to_large_string(self.metadb)
    self.metadb = self.metadb.take(local_rows).reset_index(drop=True)
    self.clip_start_index_map = (
        self.clip_start_index_map[row_start : row_end + 1] - physical_sample_start
    )
```

**Experiment data** (internal data, for reference)

The baseline started workers with the full metadata table. The treatment compacted metadata by DP rank before starting workers. Memory was measured at step 9,500 in both runs. Per node, **total dataloader-worker PSS fell by 73.5 GiB** and **job cgroup memory fell by 64.1 GiB**. PSS (proportional set size) counts private memory in full and divides shared memory among the processes that share it.

**When to use** Each DP rank samples only part of the table, but its workers still retain many unused rows and host memory stays high during training. Use [Chapter 05, Section 8](05_Efficiency_Measurement.md) to isolate data loading, then compare steady-state worker PSS and cgroup memory per node with the same DP configuration and worker count.
