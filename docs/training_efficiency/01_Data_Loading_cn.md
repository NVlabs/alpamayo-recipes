# 01 数据加载

## Summary

优化项持续更新，按以下数据处理链路整理：

**数据初始化 → 视频解码 → 图像预处理 → Dataloader 资源管理与内存优化**

1. 数据初始化：减少元数据加载与处理开销
2. 视频解码：先选相机，按需打开视频
3. 视频解码：将选中的相机分组并发解码（`camera_decode_max_concurrency`）
4. 视频解码：在解码前按各相机配置选帧，减少多余解码
5. 视频解码：利用 MP4 自带的索引找关键帧，减少读盘开销
6. 视频解码：从关键帧开始解码，复用缓存中的读取器
7. 视频解码：提前分配输出张量，减少整批拷贝
8. 视频解码：用 NVDEC 解码，帧留在 GPU
9. 图像预处理：删除无用原始帧，减少内存占用与传输开销
10. 图像预处理：先用 uint8 缩放，再转浮点
11. 图像预处理：传输 uint8 patch，在 GPU 上归一化
12. 图像预处理：在 GPU 上做图像校正和 resize
13. Dataloader 资源管理：减少每个样本的重复工作
14. Dataloader 资源管理：为 worker 与 trainer 划分独立物理核
15. Dataloader 资源管理：实测 worker 数和预取深度
16. Dataloader 内存优化：筛选辅助表并保留列式格式
17. Dataloader 内存优化：各 DP rank 只保留所需元数据，减少主机内存占用

---

## 1. 数据初始化：减少元数据加载与处理开销

**思路**:

![数据初始化：减少元数据加载与处理开销](assets/01_initialize_the_dataset_from_columnar_metadata_and_skip_phase.png)

训练开始前，dataset 要读取元数据、过滤样本并构建索引。如果把数百万行都转为 Python 对象，或对不需要的字段反复过滤、关联，初始化就可能花费几分钟；任务重启后还会再付一次。

让元数据保持 Arrow 等列式格式，按需读取和转换；对于明确没有 event anchor、每行 URL 都唯一的数据集，跳过对应的过滤和分组；行中已有的字段直接传递，不再查侧表补回。

**实现**:（按累计测速中加入改动的顺序列出，省略框架封装；不是初始化时的调用顺序）

```python
import numpy as np
import pandas as pd

# 1. URL 每行唯一时，直接构造边界，省去分组
# 唯一性由数据集契约保证；其他情况保留原有连续分组与校验
def unique_url_boundaries(row_count):
    return np.arange(row_count + 1, dtype=np.int64)

# 2. 无 event anchor 的数据集跳过过滤
# event anchor 是用于定位采样窗口的事件时间戳；合法采样范围仍需保留
def needs_event_filter(event_t0s_mode):
    if event_t0s_mode not in {"standard", "all_null"}:
        raise ValueError(event_t0s_mode)
    return event_t0s_mode == "standard"

# 3. 直接传递 session_id，不再读取 clip → session 映射表
def sample_fields_from_row(row):
    return {"session_id": row["session_id"]}

# 4. 需要过滤时，直接用列表推导，省去临时 NumPy 数组
# 仅在 needs_event_filter(...) 为 True 时调用
def filter_events(events, safe_start, safe_end):
    if events is None or events is pd.NA:
        return None
    return [t for t in events if safe_start <= t < safe_end]

# 5. 读取元数据时保持 Arrow-backed 列，减少 Python 对象物化
# 实际初始化中，这一步先于上述索引和过滤
def read_metadata(metadata_path):
    return pd.read_parquet(metadata_path, dtype_backend="pyarrow")
```

保留原有的合法采样范围、空列表剔除、样本计数及 dtype 处理；`all_null` 和 URL 唯一性需由数据集契约保证，`session_id` 缺失或无效时仍需报错。

**实验数据**:（内部数据供参考）

32B 全量 SFT（S1）数据混合，在 CPU 节点上测量单进程的子数据集初始化总时间：

| 累计加入的改动 | 子数据集初始化总耗时 |
|---|---:|
| 基线 | 216.2 s |
| + URL 连续性修复与每行唯一 URL 的快速索引（# 1） | 199.0 s |
| + 无事件数据集使用 `all_null`（# 2） | 125.4 s |
| + 删除 clip-to-session 映射表（# 3） | 94.3 s |
| + 直接过滤事件时间戳（# 4） | 85.9 s |
| + Arrow-backed 元数据读取（# 5） | 42.3 s（约 5.1 倍加速） |

说明:

- 每行是在上一行基础上继续加入改动后的总耗时；216.2 → 42.3 s 是整组改动的累计收益，不是单项 Arrow 转换的收益。

**适用场景**:训练启动或恢复时，数据集初始化耗时较长，且主要开销来自元数据读取、过滤或索引构建。

### 延伸：批量计算采样边界，缩短 sampler 初始化

Dataset 初始化负责读元数据、筛出可用样本。Sampler 初始化则按 URL → 视频片段 → 样本组织索引，给每个 worker 准备取样顺序。旧流程在打乱顺序时反复逐段查找边界，并在递归创建采样段时重复校验。改后在构造 sampler 时校验一次、批量查好边界，之后直接复用索引。某层边界与顶层相同时，直接复用打乱后的顶层边界。数据缓存关闭时，该层一次只保留一个活跃子段。

**实现**（简化示例）

```python
import numpy as np

# 构造 sampler 时，批量查找 URL 边界在下层边界数组中的位置。
start_indices = np.searchsorted(clip_bounds, url_bounds, side="left")
end_indices = np.searchsorted(clip_bounds, url_bounds, side="right")

# 打乱 URL 顺序后，直接取出对应片段的边界，省去逐段查找。
url_id = shuffled_url_order[0]
clip_boundaries = clip_bounds[start_indices[url_id] + 1 : end_indices[url_id + 1]]
```

**实验数据**（内部数据供参考） 在完整 S1 数据混合上，为 10 个 worker 构建 sampler 的 `get_worker_samplers()` 耗时从 **230.2 s 降到 5.2 s**。

---

**视频解码流程**　先确定要读取的相机和并发方式，再为每个相机选帧，查找目标帧之前的关键帧，从那里开始解码，并把所需帧直接写入输出张量。

---

## 2. 视频解码：先选相机，按需打开视频

**思路**:

视频解码的第一步是确定当前样本需要哪些相机视角。

![改动前:6个相机在clip admission阶段全部open+index,其中cam5/cam6(橙色)是没被选中的,做的是白工。改动后:6个相机只在第一次真正decode时才open+index,cam1-4(蓝色,被选中)在首次decode时才做这些工作,cam5/cam6(灰色,未选中)永远不会被打开或解码。单节点CPU测:单样本加载 1.640→1.475s(−10.1%);204次容器读取消除90次(−44%)。](assets/01_open_only_the_selected_cameras.png)

这项优化适用于任何"每个sample只按需加载配置里声明的相机/传感器子集,而不是全部都用"的数据集——比如通过`camera_subsample_weights`这类策略,给每个sample按权重预先抽签分配一个"相机子集方案"(全部6个/只用前3个等),这是一种数据增强手段。举例来说,当平均每个sample只加载6个配置相机里的约4.1个时,改动前clip admission阶段会**提前打开全部6个相机的MP4文件**并建好keyframe索引,不管这个相机后面用不用得到。改动后引入 `DeferredVideoReader`,只记录相机路径(`video_path`字符串),把真正打开文件、构造具体reader(`SeekVideoReader`等)这一步**推迟到第一次真正解码这个相机时才做**——没被选中的相机永远不会被打开。

**收益**:(内部benchmark供参考) `mean_load_s_per_sample` 1.640→**1.475**(−10.1%);全SFT A/B:全步wall **−5.7%**,severe stalls **−30%**;204次相机payload读取消除90次(**−44%**)。

**实现**:

改动前:
```python
# clip admission阶段,eagerly打开全部6个相机
owned_handles = []
for camera_name in self._camera_names_in_order():
    reader, handle = self._build_camera_reader(camera_name)  # 立刻 open(video_path, "rb")
    clip[camera_name] = reader
    owned_handles.append(handle)
```

改动后:
```python
class DeferredVideoReader(VideoReader):
    """Path-backed reader that opens its concrete reader on first decode."""

    def __init__(self, video_path, timestamps, reader_cls, thread_count):
        super().__init__(io.BytesIO(), timestamps, thread_count)
        self._video_path = video_path      # 只记路径,不open文件
        self._reader_cls = reader_cls
        self._thread_count = thread_count
        self._video_handle = None
        self._closed = False
        self._reader: VideoReader | None = None

    @property
    def initialized(self) -> bool:
        return self._reader is not None

    def _get_reader(self) -> VideoReader:
        """懒加载核心:第一次调用才真正open文件+构造reader,之后直接复用缓存。"""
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

    # 两个对外解码接口都不直接碰文件,而是先经过 _get_reader() 触发/复用懒加载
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

admission阶段现在只是把6个 `DeferredVideoReader`(不含文件句柄)塞进clip字典,谁都没有真正打开文件;之后 `decode_images_from_frame_indices` 第一次被调用时才 lazy 构造出真正的 `SeekVideoReader` 并打开MP4。

**适用场景**:任何时候,只要"初始化/准备资源"这个动作的开销是**跟着配置里声明的全集走**(比如这里配了6个相机),而不是**跟着实际用到的子集走**(一个sample平均只用4.1个),就该考虑把初始化推迟到"确定真的要用这个资源了"那一刻——即"声明的规模 > 实际用到的规模"时,懒加载才有意义;如果最终总要使用全部资源，就不会减少初始化总工作量，是否改善启动延迟需实测。

---

## 3. 视频解码：将选中的相机分组并发解码（`camera_decode_max_concurrency`）

**思路**:

选定相机后，worker 再决定串行处理这些相机，还是分组并发解码。

![改动前(cap=1):worker线程顺序解码cam1-6,6个camera-decode的wall time串成一条线。改动后(cap=2):worker线程解cam1/3/5,复用的helper线程并发解cam2/4/6,两路相机解码可重叠,减少样本等待时间,实际收益取决于负载与资源争用。S2 6-worker场景:severe steps 18.27%→10.00%,mean 1.784→1.530s/step;S1同节点配对:severe负担−33%~−45%,干净路径代价+1.6%。](assets/01_bounded_decode_overlap_for_latency_tails.png)

worker解码器严格单线程串行(`video_decode_thread_count=1`,因为80个worker进程/node不能各配一个FFmpeg线程池)。六相机、4帧的sample实际要解**30-50帧**HEVC 1080p(视频按GOP压缩,解码到目标帧前要先顺序解码完GOP内前面的帧,所以帧数比"6×4"更多),帧数明显偏多的**"重样本"**一旦卡住,长尾延迟会拖垮整批——默认有序交付时,重样本可能阻挡后续结果交付;如果预取队列无法吸收这段延迟,对应rank就会缺少下一批数据,其他rank随后也会在同步点等待,形成severe stall。

改动给每个worker进程配一个**复用的helper线程**(通过 `os.register_at_fork` 在子进程重置线程池和锁,进程私有、只建一次、之后反复复用,不是每次现开现销毁):把要解的相机两两分批(`camera_decode_max_concurrency=2`),每一批里,主线程解第1个相机的同时,helper线程并发解第2个,结果严格按输入顺序落地;下一批再依次进行,不是把选中的相机一次性全丢给2个线程。并发上限由配置校验限定为1或2,测过把上限抬到4是倒退(+12%,SMT硬件线程预算被挤爆)。

**收益**:(内部benchmark供参考) 分三组场景测试

- **S1,同node配对A/B**:stall gap(每step因stall多花的时间)**−0.050s/step**;severe负担**−33%~−45%**;副作用检查——即使完全没撞上重样本的"干净路径",代价也只**+1.6%**（落在±2%的节点噪声范围内,基本可以认为无额外开销）
- **S2,6-worker(worker池小,单点重样本更容易拖垮全局)**:叠加"懒加载+受限解码并发"后,severe steps **18.27%→10.00%**("prefetch4+懒加载+解码并发"三者一起叠加的效果)
- **S2,10-worker(worker池较大，瓶颈在内存分配)**:severe steps 16.5%→16.5%,无明显收益。原因:该组实验的主要瓶颈是 allocator/32MB mmap阈值相关的内存反复分配与释放，并非相机解码长尾。

**实现**:

改动前:
```python
# 相机严格串行解码
image_data = {}
for camera_name in cameras_to_load:
    video_cache: VideoReader = clip.cached_data[camera_name]
    images, timestamps = video_cache.decode_images_from_timestamps(t0s)
    image_data[camera_name] = ImageSample(images=images, timestamps=timestamps)
```

改动后:
```python
import os
import threading
from concurrent.futures import ThreadPoolExecutor


class _CameraDecodeHelper:
    # 每个 worker 复用一个 helper 线程；fork 后丢弃继承的线程和锁状态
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

`camera_decode_max_concurrency`是走pydantic配置校验的显式开关:必须是1或2,且`=2`时强制要求`video_cache_type="seek"`且`video_decode_thread_count=1`,配置不满足直接报错,不会静默生效成错误行为。

---

## 4. 视频解码：在解码前按各相机配置选帧，减少多余解码

**思路**

相机分组后，真正解码前还要确定每台相机需要哪些帧。在 Alpamayo 2 Edge 的六相机 SFT 配置中，不同视角保留的时间上下文不同。前向广角和前向长焦各取 5 帧，其余四个视角各取 3 帧，每个相机都包含当前帧，合计 22 帧。各相机从同一组候选时刻中取各自需要的帧。原流程让每个相机都按完整的候选时刻取帧，再由图像处理器丢掉多余帧。改后，dataset 在解码前把各相机需要的时刻传给 reader，模型收到的帧与原流程一致。

![改动前每个样本请求解码 36 帧，随后丢弃 14 帧。改动后各相机按自己的时间戳请求，两条路径都给模型 22 帧。](assets/01_decode_only_the_frames_each_camera_keeps_open.png)

图里的 36 → 22 是 dataset 请求的帧数。视频解码器仍要处理目标帧依赖的中间帧。

**实现**（实验路径）

改动前:
```python
# dataset：所有相机共用完整的候选时间戳 t0s。
if len(readers) == 2:
    samples = _decode_camera_pair(readers[0], readers[1], t0s)
else:
    samples = (_decode_camera(readers[0], t0s),)
image_data.update(zip(camera_names, samples, strict=True))

# 图像处理器的 process_images：解码后按相机索引选帧。
selected = config.frame_indices_by_camera.get(camera)
if selected is not None:
    images[index] = images[index][selected]
    timestamps[index] = timestamps[index][selected]
    camera_indices[index] = camera_indices[index][selected]
```

改动后:
```python
# dataset：先用 frame_indices_by_camera 选出各相机需要的时间戳。
# 此配置只支持当前及历史帧。未配置的相机沿用完整时间戳。
camera_t0s = [self.camera_t0s(camera_name, t0s) for camera_name in camera_names]
# 解码调用传各相机的 camera_t0s，替代共用的 t0s。
if len(readers) == 2:
    samples = _decode_camera_pair(readers[0], readers[1], camera_t0s[0], camera_t0s[1])
else:
    samples = (_decode_camera(readers[0], camera_t0s[0]),)
image_data.update(zip(camera_names, samples, strict=True))
# process_images 移除了原来的按相机选帧代码，直接处理已选帧。
```

**实验数据**（内部数据供参考）

完整训练用 4 节点、每 rank 10 个 worker，运行 600 步。平均 `wall clock` 取第 21–600 步。

| 指标 | 改动前：解码后选帧 | 改动后：解码前按相机选帧 |
|---|---:|---:|
| 单进程读取一个样本 | 1,557 ms | 956 ms |
| 平均 `wall clock` | 1.457 s/step | 1.214 s/step |

**适用场景** 训练样本在解码后还会按相机丢帧。先比较每个样本请求的帧数和模型收到的帧数，再用 [05 章的 dataloader harness](05_Efficiency_Measurement_cn.md) 和完整训练 A/B 验证收益。

---

## 5. 视频解码：利用 MP4 自带的索引找关键帧，减少读盘开销

**思路**

确定各相机要取哪些帧后，读取器先在各自的视频里找到目标之前最近的关键帧。原来为了找到这个位置，打开 MP4 时会扫完整个文件的压缩数据包，建立关键帧表。改动后，先把目标帧号换算成视频流时间戳，再用 MP4 自带的索引跳到附近的关键帧并检查数据包。这样通常只需读取索引和解码目标帧所需的数据，索引不可靠时才回退到扫包。按路径打开的视频在解码后会关闭文件，下次取帧时再打开。

![改动前扫描所有包，改动后读取 MP4 索引和目标帧所在的帧组。](assets/01_look_up_key_frames_in_the_container_index_and_release_the_fi.png)

**实现**（示意）

改动前:
```python
# 初始化时扫描所有数据包，记录关键帧时间戳。
key_pts = []
for pkt in self.container.demux(self.stream):
    if pkt.is_keyframe and pkt.pts is not None:
        key_pts.append(pkt.pts)
key_pts.sort()
# 解码之间，缓存中的读取器继续持有文件句柄。
```

改动后:
```python
# 1. 固定帧率下，目标帧号换算为视频流的显示时间戳（PTS）。
target_pts = self.start_time_pts + self.pts_per_frame * frame_idx

# 2. _key_pts_before 用 MP4 索引向更早的时间查找关键帧。
self.container.seek(int(target_pts), any_frame=False, backward=True, stream=self.stream)

# 3. 检查定位后第一个带 PTS 的包。确认是关键帧才返回其 PTS。
packet = next(p for p in self.container.demux(self.stream) if p.pts is not None)
if packet.is_keyframe:
    return int(packet.pts)
# 索引查不到或定位到非关键帧时，回退到全文件扫包。
```

```python
# 解码结束后，按路径打开的 reader 在 finally 中释放文件句柄。
if self._path is not None:
    self._release_container()
```

**实验数据**（内部数据供参考）

- 以取 4 帧为例，旧 reader 会读取整个 20–40 MB 的 MP4 文件，改用索引后读量估算为 1–2 MB。
- 在四组测试视频中，直接从文件解码与先把 MP4 字节读入内存再解码，取相同帧号得到的像素完全一致。
- 2B 阶段二、4 节点的端到端耗时从 1.083 降到 0.820 s/step，这是第 13 项中四项 worker 改动的组合结果。

**适用场景** 取少量帧却读了整个文件，或某个节点的 forward 在运行中逐渐变慢、其他 rank 在等它。先用 [05 章的 dataloader harness](05_Efficiency_Measurement_cn.md) 查读盘与解码耗时，再看慢节点是否有大量未关闭的视频文件。

---

## 6. 视频解码：从关键帧开始解码，复用缓存中的读取器

**思路**

上一节确定了解码起点。这里看怎么从该关键帧开始解码，以及同一个视频被反复取样时怎么复用读取器。原流程每取一个样本就重新打开文件（图中绿色），再从视频开头解码到目标片段，前面不需要的帧解码后丢弃（橙色）。改动后，读取器从目标片段前最近的关键帧开始解码，减少无用解码。同一个 worker 再从这个视频取样时，命中缓存就能复用已打开的读取器，省去重复打开文件的开销。

![同一 clip 连续取三个样本。绿色是打开视频文件，橙色是解码后丢弃的前缀帧，蓝色是训练所需的帧。](assets/01_seek_to_key_frames_and_cache_open_clips_the_reader_substrate.png)

图中是 `SeekVideoReader` 的按需解码。频繁从同一个 clip 取样时，也可以比较 `FullVideoReader`，整段解码一次，之后直接从内存取帧。按路径读取后释放文件句柄的做法见第 5 项。

**实现**:

改动前:
```python
# 每次取样都用这一相机的视频数据新建 reader，再按帧号取帧。
reader = decord.VideoReader(io.BytesIO(data[f"{camera_name}.mp4"]))
_image_frames = reader.get_batch(_frame_indices)
```

改动后:
```python
# 缓存未命中时，dataset 按 video_cache_type 创建 seek 或 full reader。
# 命中时复用已有 reader，取帧接口相同。
video_cache = clip.cached_data[camera_name]
images, timestamps = video_cache.decode_images_from_timestamps(t0s)
```

对应配置:
```yaml
# 对照 1：固定采样和缓存容量，只切换 seek / full。
# 对照 2：固定 seek、采样和 CPU 绑核，只调整两项缓存容量。
# 下列数字是配置示例，原实验的缓存容量未在汇总中给出。
video_cache_type: seek      # 固定帧率视频，从目标之前的关键帧向后解码
max_url_cache_size: 4       # 最多缓存 4 个 URL
max_clip_cache_per_url: 2   # 每个 URL 最多缓存 2 个 clip，淘汰时关闭相关 reader
```

**实验数据**（内部数据供参考）

在 1080p 视频实验中，每个 clip 取少于约 10 个样本时，`seek` 更快。取样更多时，`full` 整段解码后复用更快。约 10 个样本是这组实验的交叉点。

**适用场景** 每个长 clip 只抽取少量窗口，或 profile 显示重复读取和解码占用较多时间。可先用 [05 章第 8 项](05_Efficiency_Measurement_cn.md) 单独测试 dataloader，再对比 `arrival` p95（同章第 1 项）。

---

## 7. 视频解码：提前分配输出张量，减少整批拷贝

**思路**:

从关键帧开始解码后，还要把陆续解出的目标帧整理成一个输出张量。

![改动前:每帧解码结果先存进列表(4个橙色block),再用torch.stack整体拷贝成输出tensor(4个蓝色block)——峰值内存是两份全量拷贝。改动后:decode直接把每一帧.copy_()写进第一帧解码时就分配好的输出buffer对应槽位,同一时刻只有"一个输出block+一帧在途",没有第二份全量拷贝。](assets/01_preallocate_the_decode_output.png)

第一帧解码出来时就直接申请好最终的`[N, H, W, 3]`连续buffer,后续每帧解码完直接`.copy_()`写进它在buffer里该在的位置,不再需要"先分散存、最后再stack"这两步。

**实验数据**（内部数据供参考）

图示的是解码循环如何省掉一份整批帧的临时拷贝。同一批节点上的 4 节点 A/B（2B S1，1,000 步预算）中，严重停顿的耗时负担下降 **36%**，无停顿 step 的耗时基本持平（**+0.2 ms**）。单节点 CPU 测试中，dataloader 吞吐提高 **33.9%**，单样本加载耗时下降 **20–30%**。另一组完整训练对照见 [06 章第 2 项](06_Optimization_Validation_cn.md)。

**实现**:

改动前:
```python
collected: dict[int, torch.Tensor] = {}
# 解码循环里,每解出一帧就存进字典
collected[cur_frame_idx] = torch.as_tensor(frame.to_ndarray(format="rgb24"))
...
# 全部解码完后,按顺序取出、再 stack 成一个大tensor
collected = [collected[i] for i in unique_frame_idxs]
tensors = torch.stack(collected)
```

改动后:
```python
output_slots = {frame_idx: i for i, frame_idx in enumerate(unique_frame_idxs)}
tensors: torch.Tensor | None = None

# 解码循环里
frame_tensor = torch.as_tensor(frame.to_ndarray(format="rgb24"))
if tensors is None:
    # 第一帧解码出来时,才知道frame的shape,这时候一次性申请好最终大小的buffer
    tensors = frame_tensor.new_empty((len(unique_frame_idxs), *frame_tensor.shape))
if tuple(frame_tensor.shape) != tuple(tensors.shape[1:]):
    raise ValueError("解码帧尺寸与输出 buffer 不一致")
tensors[output_slots[cur_frame_idx]].copy_(frame_tensor)  # 直接原地拷进最终位置
```

示例显式检查帧尺寸，避免 `copy_()` 的广播行为掩盖尺寸不一致；可让 `torch.stack` 在回归测试中抛错，验证正常取帧路径已省掉末尾的堆叠。调用方传入乱序或重复帧号时，仍需按请求重新索引输出。

**适用场景**:不局限于视频解码——任何时候看到一个循环在**不断往列表/字典里塞tensor,最后再统一调一次`stack`/`cat`**,都可以套用这个思路:提前知道最终大小 → 一次性分配好buffer → 循环里直接写进对应位置,省掉最后那次多余的整体拷贝。

---

## 8. 视频解码：用 NVDEC 解码，帧留在 GPU

**思路**

原流程由 CPU worker 解码视频、缩放图像并打包 patch，再把 patch 拷到 GPU。实验方案改为传视频路径和所需帧号，由 GPU 的硬件解码器 NVDEC 解码连续帧区间，再选出所需帧。解码后的帧留在 GPU，随后在 GPU 上做颜色转换、resize 和 patchify。这样可以减轻 CPU 解码和预处理开销，也省去把已处理的图像 patch 从主机拷到 GPU。

![实验中的 CPU 和 NVDEC 路径，两种方式的五帧请求分别用时 291 和 58 ms 每文件。](assets/01_hardware_video_decode_with_gpu_resident_output_draft.png)

**实现**（示意）

改动前:
```python
# CPU worker：解码、resize、打包 uint8 patch（见第 11 项）。
frames = cpu_reader.decode_images_from_frame_indices(frame_indices)
patches_u8 = make_uint8_patches(frames)

# trainer：把图像 patch 从主机拷到 GPU。
patches = patches_u8.to(device, non_blocking=True)
```

改动后（实验路径）:
```python
# 计划在 trainer 进程运行。输入是视频路径和帧号。
reader = NvDecVideoReader(video_path, gpu_id=gpu_id)

# reader 检查首关键帧布局，解码连续区间再选帧，并在 GPU 上用 limited-range BT.601 将 NV12 转为 RGB。
frames = reader.decode_images_from_frame_indices(frame_indices)

# resize 和 patchify 直接读取 GPU 上的帧，输出也留在 GPU。
patches, grid = resize_and_patchify(frames, min_pixels=min_pixels, max_pixels=max_pixels)
```

**实验数据**（内部数据供参考）

单张 H100 的微基准中，每个视频文件请求 5 帧，CPU reader 和 NVDEC 的单文件解码耗时分别为 **291 ms 和 58 ms**。解码后的 resize 和 patchify 在 GPU 上合计耗时 **0.6 ms/相机**。

**适用场景** 用 [05 章第 8 项](05_Efficiency_Measurement_cn.md) 单测数据加载。如果 CPU 视频解码拖慢供给，且 GPU 解码器和显存有余量，可以试 NVDEC。可以沿用第 2、4 项的选相机和选帧规则，以及第 11 项的 uint8 patch 格式。接入训练前，仍需核对解码结果，用完整训练 A/B 测收益，并验证不支持的视频怎么回退到 CPU。

---

## 9. 图像预处理：删除无用原始帧，减少内存占用与传输开销

**思路**:

![提前删除不再使用的数据，减少整条管线的内存与传输开销](assets/01_delete_dead_payloads_before_they_ride_the_pipeline.png)

在这条 SFT 训练路径中，packer 已将原始图像帧转换为模型使用的 `pixel_values` 等张量，后续训练不再读取 `image_frames`。如果仍把原始帧留在 sample 中，就会同时保留“原始帧”和“处理后的输入”，让无用数据继续参与 worker 到 trainer 的进程间传输、预取缓存、pinning 和 H2D 拷贝。

随着 batch、worker 数和预取深度增大，队列中驻留的原始帧也会累积，可能触及节点内存上限，引发内存回收和长时间的数据等待。优化是在完成打包后删除不再使用的原始帧，只保留训练需要的输入；评测和 rollout 等仍读取原始帧的路径则继续保留。

**实现**:

```python
def process_sample(sample, *, drop_raw_image_frames_after_pack=False,
                   forwards_raw_frames=True):
    # 开关由配置决定；消费路径在核对下游代码后声明是否继续使用原始帧
    # 默认保留；需要原始帧的路径禁止开启删除
    if drop_raw_image_frames_after_pack and forwards_raw_frames:
        raise ValueError("下游仍需要 image_frames，不能删除")

    sample = pack_for_sft(sample)  # 先生成模型使用的 pixel_values 等输入
    if drop_raw_image_frames_after_pack:
        sample.pop("image_frames")  # 不用默认值：字段缺失时抛 KeyError
    return sample

# SFT 训练：确认只使用打包后的张量后，开启删除
train_sample = process_sample(
    train_raw_sample,
    drop_raw_image_frames_after_pack=True,
    forwards_raw_frames=False,
)

# 评测 / rollout：仍需原始帧，保持默认保留
eval_sample = process_sample(eval_raw_sample)
```

**实验数据**:（内部数据供参考）

2B 全量 SFT（S1），4 节点，每 GPU batch 8，1,000 步。

| 指标 | 基线 | 删除原始帧后 |
|---|---:|---:|
| 每步耗时 | 6.314 s | 3.151 s（−50.1%） |
| 最长数据等待 | 561 s | 1.03 s |
| severe stall 次数 | 9 | 0 |

说明:

- 该样本约有 97 MB 的原始帧在打包后已无用途。收益来自减少驻留和搬运，并非加速了解码。

**适用场景**:batch 中仍保留后续不再使用的大块数据，尤其是增大 batch 或预取深度后，节点内存占用明显上升、数据等待变长时。

---

## 10. 图像预处理：先用 uint8 缩放，再转浮点

**思路**

视频解码后得到的是 uint8 图像。原来先把原图转成 float32 再做 resize，输入大小变成 4 倍。为了避免一次为多帧原图分配一块大的 float32 临时张量，早期方案逐帧转换和 resize，缩放后的操作仍批量处理。

后来改为先用 uint8 做 resize，再转换并归一化缩小后的图像。这样省掉了原分辨率的 float32 临时张量，送入 resize 的数据也更少，因此替代了早期的逐帧方案。

![uint8 路径先缩放再转浮点，测试输入的结果与推理处理器一致。](assets/01_resize_as_uint8_before_converting_to_float.png)

**实现**（示意）

改动前:
```python
# 先把原分辨率帧转成 float32 并除以 255，处理器再做 resize。
result = image_processor(images=frames.float() / 255.0, return_tensors="pt", do_rescale=False)
```

改动后:
```python
# 直接传 uint8 帧，处理器先 resize，再做数值缩放和归一化。
result = image_processor(images=frames, return_tensors="pt", do_rescale=True)
```

**实验数据**（内部数据供参考）

| 指标 | float resize | uint8 resize |
|---|---:|---:|
| 与推理端的最大像素差（图像 / 视频） | 0.202 / 0.254 | 0.000 / 0.000 |
| 测试样例的单帧 resize 耗时 | 基线 | 约为基线的 1/4（减少约 75%） |
| 2B trainer iteration time | 1.212 s/step | 1.108–1.151 s/step（减少 5.0–8.6%） |

- 单帧 resize 只计把一张 1080p 图缩到 320 × 576 的时间，分别测 float32 和 uint8 输入。解码、归一化和模型计算都在这个计时范围之外。
- 数值测试把同一份 1080p 输入缩放到 320 × 576，再逐个比较训练端和推理端归一化后的像素值。表里写的是最大差值，0 表示测试样例的输出完全一致。两种训练路径的插值舍入可能不同，模型质量验证见 [06 章第 3 项](06_Optimization_Validation_cn.md)。训练对照为 2B 阶段二、16 节点。

**适用场景** dataloader profile 显示 resize 或大块 float 缓冲区占比较高时，比较模型质量和整步耗时。

---

## 11. 图像预处理：传输 uint8 patch，在 GPU 上归一化

**思路**:

![传输 uint8 patch，在 GPU 上归一化](assets/01_ship_uint8_patches_and_normalize_at_the_consumer.png)

worker 在 CPU 上完成 resize 和 patch 排列后，直接输出 uint8 数据；经过进程间传输（IPC）、pinning 和 H2D 拷贝到达 GPU 后，再转为浮点并归一化。这样，同样的 patch 在传输时每个元素只占 1 字节，而不是 float32 的 4 字节，数据量减少约 75%。

**实现**:（示意）

```python
# worker：uint8 resize + patchify；不做 rescale / normalize
patches_u8 = make_uint8_patches(frames)

# trainer：先搬运，再按该模型的处理器约定归一化
assert patches_u8.dtype == torch.uint8
pixels = patches_u8.to(device, non_blocking=True).to(torch.float32)
pixels = (pixels - 127.5) / 127.5
```

这里的归一化公式来自该模型处理器，其他模型需使用自己的 mean / std 和计算顺序。所有消费路径都必须执行一次归一化；应在**模型实际读取的输入处**与旧路径比较，而不是比较传输中的 dtype。

**实验数据**:（内部数据供参考）

2B S2，每 GPU batch 4，4 节点，1,000 步，同窗口对照；耗时为端到端 `wall clock` 均值。

| 指标 | float32 patch | uint8 patch |
|---|---:|---:|
| 每样本 `pixel_values` | 35.4 MB | 8.8 MB（约 −75%） |
| 每步耗时 | 0.870 s | 0.684 s（−21.4%） |

说明:

- 8 个真实样本的模型输入与旧路径逐位相等；CPU/GPU 归一化还覆盖了全部 256 个 uint8 值，详见 [06 章第 3 项](06_Optimization_Validation_cn.md)。

**适用场景**:worker 在 CPU 上将图像 patch 转为浮点并归一化，导致进程间传输、pinned 内存占用或 H2D 拷贝开销较大；且这些操作可以移到 GPU，在模型读取前完成，并保持输入结果一致。

---

## 12. 图像预处理：在 GPU 上做图像校正和 resize

**思路**

CPU worker 解码后，把图像交给 PyTorch 的 GPU 算子：用 `torch.index_select` 按相机标定映射校正像素，再用 `torch.nn.functional.interpolate` 做 resize。这样把逐像素预处理移出 CPU worker。第 8 项的 NVDEC 则把视频解码本身交给 GPU 的硬件解码器。两项可以组合成一条 GPU 路径：**GPU 解码 → 校正 → resize → patchify**。在 NVDEC 输出原分辨率 RGB 帧后接入校正，再缩放和打包。

![左侧对比校正和 resize 从 CPU worker 移到 GPU，右侧是 8 张 H100 的训练总吞吐对照。](assets/01_rectify_and_resize_on_the_gpu_cross_team_example.png)

图左展示预处理的位置变化，图右比较 CPU 和 GPU 预处理的训练吞吐。图中画出的下一批图像预取是后续改动。

**实现**（示意）

```python
# frames 是 GPU 上的 [N, 3, H, W] uint8 图像；pixel_map.indices 和图像在同一设备。
target_height, target_width = pixel_map.indices.shape
indices = rearrange(pixel_map.indices, "h w -> (h w)")
packed = rearrange(frames, "n ch h w -> n (h w) ch")
# 根据相机标定预先算出的像素映射，从原图取出对应像素。
rectified = torch.index_select(packed, 1, indices.clamp_min(0))
# 将无效位置填黑，再按 CPU 路径的设置做 resize。
rectified.masked_fill_(rearrange(indices < 0, "p -> 1 p 1"), 0)
rectified = rearrange(rectified, "n (h w) ch -> n ch h w", h=target_height, w=target_width)
resized = F.interpolate(
    rectified.to(torch.float32), size=output_size, mode="bilinear",
    align_corners=False, antialias=True,
)
return resized.round().to(torch.uint8).to(torch.float32).div_(BYTE_VALUE_MAX)
```

**实验数据**（内部数据供参考）

| 指标 | CPU 预处理 | GPU 预处理 |
|---|---:|---:|
| 8 张 H100 的训练总吞吐 | 5.45 examples/s | 19.71 examples/s |
| 每 GPU 峰值显存 | 40.26 GB | 43.34 GB |

两组都由 CPU 解码。30 步 warmup 后统计 300 步，耗时含暂停与最终 checkpoint 保存。270 张图像中，少于 0.003% 的像素与 CPU 路径不同，差异最多 1 个等级。这组数据比较的是 CPU 和 GPU 预处理的差异。

**适用场景** 用 [05 章第 8 项](05_Efficiency_Measurement_cn.md) 单独测数据加载。如果 worker 的 CPU profile 显示镜头校正和 resize 占主要耗时，且 GPU 有计算和显存余量，可以试把这两步移到 GPU。保持模型和负载一致，核对预处理输出，再比较完整训练吞吐和每卡峰值显存。

---

## 13. Dataloader 资源管理：减少每个样本的重复工作

**思路**

第 5 项已经介绍了用 MP4 索引减少读盘，第 7 项介绍了如何少拷贝一次解码输出。这里用一组 worker 优化说明怎样继续减少逐样本开销：先 profile 单个 worker，找出耗时最多的操作，再逐项修改。

- **相机标定**：同一套相机的标定参数按需计算一次，后续样本复用。
- **帧排列**：第 7 项把单路视频的解码帧直接写到输出张量；这里进一步按模型需要的顺序收集多路相机的帧，减少重排和拷贝。
- **车辆位姿**：按 Arrow 列读取数据，减少逐行创建 Python 字典。
- **视频读取**：用 MP4 索引查关键帧并及时关文件，见第 5 项。

每改一项，都用同一批固定样本核对改动前后的所有输出字段，确认逐位一致。四项通过后，再一起跑完整训练 A/B。下表是四项合起来的收益。

![四项 worker 改动减少每样本 CPU 开销，逐位一致检查通过后再测完整训练。](assets/01_trim_per_sample_worker_work_behind_a_byte_identity_gate.png)

图中的 **Before** 是加入这四项优化前的基线。单样本耗时来自单进程测试，step 耗时来自 4 节点完整训练，两者是分开测的。

**实现**（四处源码片段，各自独立）

```python
# 1. 相机标定：用相机内参查缓存，未命中才计算并保存拟合结果。
if self._max_ray_distortion is None and not self._load_derived():
    self._update_calibrated_camera()
    self._fw_poly, self._bw_poly
    _DERIVED_CACHE[self._derived_key] = {n: getattr(self, n) for n in _DERIVED_FIELDS}
    while len(_DERIVED_CACHE) > _DERIVED_CACHE_MAX_ENTRIES:
        _DERIVED_CACHE.popitem(last=False)

# 2. 帧排列：先排索引，再按最终顺序一次收集帧。
if frame_order == "camera_major":
    image_orders = image_orders[torch.argsort(camera_indices[image_orders], stable=True)]
images = _gather_frames(images, image_orders)

# 3. 车辆位姿：从 Parquet 读取需要的列，再按列提取 NumPy 数组。
ego_data = pq.read_table(
    io.BytesIO(sample["egomotion_estimate.parquet"]), columns=["key", "egomotion_estimate"]
)
parsed = {"coordinate_frame": "rig"}
parsed["timestamp"] = _field(ego_data, "key.timestamp_micros", np.int64)
for axis in "xyz":
    parsed[axis] = _field(ego_data, f"egomotion_estimate.location.{axis}", np.float64)

# 4. 视频读取：按第 5 项用索引查关键帧，索引失效时回退到扫包。
prev_key_pts = [
    self._key_pts_before(int(pts), restart_on_rebuild=True)
    for pts in target_pts_after_first_key_frame
]
# 解码结束时，在 finally 中关闭按路径打开的文件。
if self._path is not None:
    self._release_container()
```

**实验数据**（内部数据供参考）

四项改动合起来，单进程测试的每样本耗时从 **1.13–1.46 s 降到 0.73–0.82 s**（24 个样本）。2B 阶段二、4 节点的完整训练中，平均 `wall clock` 从 **1.083 降到 0.820 s/step**。另用 6 个固定样本验证，每个样本的 26 个输出字段均逐位一致。

**适用场景** 按 [05 章第 1 项](05_Efficiency_Measurement_cn.md) 观察到 `arrival` p95 偏高或频繁出现数据等待，再用 [05 章第 8 项的 dataloader harness](05_Efficiency_Measurement_cn.md) 单独测数据加载。若 worker profile 显示标定、帧重排或元数据解析反复占用 CPU，再逐项优化，并按 [05 章第 2 项](05_Efficiency_Measurement_cn.md) 比较完整训练的平均 `wall clock`，确认收益。

---

## 14. Dataloader 资源管理：为 worker 与 trainer 划分独立物理核

**思路**:

![worker 资源管理：为 worker 与 trainer 划分独立物理核](assets/01_partition_cpus_so_workers_never_share_the_trainer_s_cores.png)

worker 不仅负责喂数据，也可能和 trainer 发射 GPU kernel 的线程争抢 CPU 资源。特别是在 SMT 下，两个逻辑 CPU 可能属于同一个物理核；只降低 worker 优先级，并不能消除共享执行资源的影响。

按实际 CPU / GPU 拓扑为 trainer 和 worker 划分物理核，同一物理核的 SMT 线程放在同一侧，并尽量让每个 rank 使用靠近其 GPU 的 NUMA 资源。

**实现**:

先根据作业允许的 CPU、GPU 亲和性和 `CUDA_VISIBLE_DEVICES[LOCAL_RANK]`，为各 rank 分配不重叠、尽量位于对应 GPU 的 NUMA 节点内的物理核。下面的 `rank_core_groups` 是已分配给当前 rank 的物理核列表，每项包含同一物理核的 SMT 逻辑 CPU 编号。

```python
# 放在训练入口第一次 import torch 之前
import os


def bind_trainer_and_workers(rank_core_groups, trainer_phys_cores=3):
    # 1. 只使用作业允许的 CPU，保留物理核的 SMT 分组
    allowed = os.sched_getaffinity(0)
    groups = [set(core) & allowed for core in rank_core_groups]
    groups = [core for core in groups if core]

    # 2. trainer 至少一个物理核，同时给 worker 至少留一个
    if not 1 <= trainer_phys_cores < len(groups):
        raise ValueError("CPU 不足：trainer 和 worker 都需要物理核")

    trainer_cpus = set().union(*groups[:trainer_phys_cores])
    worker_cpus = set().union(*groups[trainer_phys_cores:])
    if trainer_cpus & worker_cpus:
        raise ValueError("trainer 与 worker 的 CPU 分组不能重叠")

    # 3. 立即绑定当前 trainer；后续 fork 的 worker 改绑到另一组
    os.sched_setaffinity(0, trainer_cpus)
    os.register_at_fork(
        after_in_child=lambda: os.sched_setaffinity(0, worker_cpus)
    )
    print(f"[cpu_partition] trainer={sorted(trainer_cpus)} "
          f"workers={sorted(worker_cpus)}")


# 4. SFT 入口启用；rank_core_groups 需由启动器按节点拓扑预先计算
bind_trainer_and_workers(rank_core_groups, trainer_phys_cores=3)
# 此后再 import torch，并创建 DataLoader
```

源实现对 SFT 默认开启、对 RL 默认关闭，并允许配置覆盖。示例中的 3 核不是固定要求；应按实测设置。`register_at_fork` 影响该进程后续所有 fork 子进程，因此需检查其他子进程用途；spawn worker 则需在 worker 初始化时单独设置 affinity。

**实验数据**:（内部数据供参考）

2B S2，16 节点，10 worker/rank，两组均使用 uint8 预处理；指标为 per-rank timing 的 forward 中位数。

| 指标 | 未分区 | CPU 分区后 |
|---|---:|---:|
| forward 中位数 | 0.668 s | 0.589 s（约 −12%） |

说明:

-  表中 0.668 → 0.589 s 的约 12% 降幅说明 CPU 分区的单项收益。图中以 hybrid（转换与 resize 逐帧执行，后续处理合批执行）预处理的 0.760 s 为基线，降至 0.589 s，约降低 23%，除 CPU 分区外，还包含“先用 uint8 做 resize，再转浮点”的预处理优化。
- 样例节点有 96 个物理核、192 个 SMT 线程，每 rank 的 trainer 预留 3 个物理核；这是实验选择，不是通用推荐值。给 trainer 留核过多也会挤压 worker 资源，应在实际配置下比较数据等待和端到端耗时。
- **调整 worker 数量时也看 forward。** 另一组 S2 实验把每 rank 的 worker 从 4 加到 10，严重停顿比例从 35.0% 降到 0.1%，forward 中位数却从 0.42 s 增到 0.76 s。选配置时用整步 `wall clock` 判断收益，再用 `arrival` 和 forward 耗时解释收益来自哪里。

**适用场景**:增加 worker 后 forward/backward 变长，但 GPU 工作量没变；profile 显示 host launch 间隙，并且节点拓扑允许划分独立 CPU 资源。

---

## 15. Dataloader 资源管理：实测 worker 数和预取深度

**思路**

训练经常等 batch 时，可以调两个参数。增加 `num_workers`，让更多进程同时准备数据，适合整体供给跟不上训练的情况。增大 `prefetch_factor`，让每个 worker 多提前准备几个 batch，适合平时供给够用、偶尔有慢样本的情况。worker 过多会加剧 CPU 和内存带宽争用，预取过深会增加主机内存占用。每次只调一个参数，看整步耗时有没有下降。

![这组配置中 10 worker 的均值最低，16 worker 加 prefetch 4 的严重停顿更少，但均值更高。](assets/01_pick_worker_and_prefetch_counts_from_a_measured_frontier.png)

蓝点是 `clean-step median`：只保留所有 rank 等待 batch 都不超过 100 ms 的 step，再取耗时中位数。橙点是全步均值。两点的差距较小，提示长尾对均值的影响较小。是否少等数据、训练是否更快，还要结合 `arrival` p95 和全步均值判断。

**实现**（示意）

```yaml
# 训练配置示例，实际生效值看启动日志。
train_policy:
  dataloader_num_workers: 10
  dataloader_prefetch_factor: 8
```

**实验数据**（内部数据供参考）

| 每 rank worker 数 | 平均 s/step | 严重停顿比例 |
|---|---:|---:|
| 4 | 2.449 | 34.9% |
| 10 | 1.416 | 0.10% |
| 16，prefetch 4 | 2.090 | 0.00% |

2B 阶段二、16 节点、1,000 步的对照中，10 worker 的整步均值最低。4 worker 前向虽快，但等数据更多；16 worker 那组还用了 prefetch 4。

**适用场景** 数据等待出现长尾时，用 [05 章第 1 项](05_Efficiency_Measurement_cn.md) 看 `arrival` p95 和严重停顿，再用 [第 2 项](05_Efficiency_Measurement_cn.md) 的平均 `wall clock` 判断整步有没有提速。调整预取时同时记录主机 pinned 内存。

---

## 16. Dataloader 内存优化：筛选辅助表并保留列式格式

**思路**

dataloader worker 组装训练样本时，除了读取视频，还会按文件名从辅助表查动作标签和起止时间。准备数据时先按当前数据划分筛行。初始化时只读取所需的列，并保留 Arrow 格式。取样时，worker 再按文件名查已加载的表，把标签补到样本里。这样可以减少辅助表占用的主机内存。

![一张完整 pandas 表为 12.714 GiB，三张过滤后的 Arrow 辅助表合计为 0.852 GiB。](assets/01_keep_worker_metadata_columnar_and_read_only_the_columns_you_.png)

改动前，worker 启动时继承整张表。改动后，行在准备数据时就筛好，初始化时只读需要的列。取样时，worker 按文件名查已加载的小表。

**实现**（示意）

改动前:
```python
# 初始化时读取完整标签表，用文件名建索引。
self.meta_action_db = pd.read_parquet(self.config.meta_action_cfg.path)
self.meta_action_db.set_index("filename", inplace=True)
```

改动后:
```python
# 准备数据时，按当前数据划分的元数据 filtered 筛选标签行。
filtered_keys = set(filtered["key"].unique())
filtered_meta_action = enriched[enriched["filename"].isin(filtered_keys)].reset_index(drop=True)
filtered_meta_action = filtered_meta_action[META_ACTION_COLUMNS]
filtered_meta_action.to_parquet(filtered_meta_action_path, engine="pyarrow", index=False)

# 初始化时加载筛好的表，只读需要的列，保留 Arrow 存储。
columns = ["filename", "meta_action_text", "clip_start_micros", "clip_end_micros"]
meta_action_db = pd.read_parquet(config.path, columns=columns, dtype_backend="pyarrow")
meta_action_db.set_index("filename", inplace=True)

# 组装样本时，按当前 clip 的文件名查已加载的表。
meta_action_row = meta_action_db.loc[data["clip_key"]]
```

**实验数据**（内部数据供参考）

| 指标 | 改前 | 改后 |
|---|---:|---:|
| 作业常驻内存峰值，4 worker | 881.1 GiB | 413.9 GiB |

图里比较表本身的大小，表格记录的是单节点训练作业的内存峰值。

**适用场景** worker 启动后主机内存明显上涨，增加 worker 时涨得更多，且内存分析指向 pandas 标签表或 Python 元数据对象。可用 [05 章第 8 项的 dataloader harness](05_Efficiency_Measurement_cn.md) 单独跑数据加载，对比加载前后的主机内存峰值。

---

## 17. Dataloader 内存优化：各 DP rank 只保留所需元数据，减少主机内存占用

**思路**

每个数据并行 rank 先读入整张元数据表，只保留自己会用到的那一段，再 fork 启动 dataloader worker。这样 worker 继承的就是缩小后的表。

![各 rank 仍先读整表，再只保留可采样的行范围，最后 fork worker。](assets/01_shard_metadata_by_data_parallel_rank_before_the_workers_fork.png)

图的左边是 worker 继承完整元数据表，连当前 rank 用不到的行（橙色）也一起保留。右边是先去掉这些行，再启动 worker，让它们只继承当前 rank 会用到的部分（蓝色）。各 rank 仍先读完整表，省下来的是训练期间的主机内存。

**实现**（示意）

```python
# 1. 从 GPU 的全局 rank 得到 DP rank 和 DP 总数，写入训练 dataset 的 rank_shard 配置。
parallel_dims = ParallelDims.from_config(config.policy.parallelism)
dp_rank = int(parallel_dims.full_rank_info[global_rank]["dp"])
dp_size = int(parallel_dims.full_world_size_info["dp"])

# 2. 按 sampler 的分片规则（含 drop_last）确定样本编号范围，
#    再用 clip_start_index_map 找到覆盖这些样本的最小连续 clip 行范围。
(
    row_start, row_end,
    physical_sample_start, physical_sample_end,
    logical_sample_start, logical_sample_end,
) = _rank_shard_sample_window(self.clip_start_index_map, self.config.rank_shard)

# 3. fork 前用 take 实际收紧表，并把保留行的样本偏移从零开始编号。
if self.config.rank_shard.world_size > 1:
    local_rows = np.arange(row_start, row_end, dtype=np.intp)
    self.metadb = _promote_arrow_string_columns_to_large_string(self.metadb)
    self.metadb = self.metadb.take(local_rows).reset_index(drop=True)
    self.clip_start_index_map = (
        self.clip_start_index_map[row_start : row_end + 1] - physical_sample_start
    )
```

**实验数据**（内部数据供参考）

基线组保留整张元数据表后再启动 worker，优化组先按 DP rank 缩小元数据再启动 worker。两组均在第 9,500 步读取内存。优化后，每个节点所有 dataloader worker 的 **PSS 合计减少 73.5 GiB**，作业的 **cgroup 内存减少 64.1 GiB**。PSS 把进程独占内存全算给它，共享内存按进程数分摊。

**适用场景** 每个 DP rank 只会采样整张表的一部分，但 worker 启动后仍保留大量无关行，导致训练期间主机内存偏高。按 [05 章第 8 项](05_Efficiency_Measurement_cn.md) 拆开看数据加载，再在相同的 DP 配置和 worker 数下比较稳态的 worker PSS 和每节点 cgroup 内存。
