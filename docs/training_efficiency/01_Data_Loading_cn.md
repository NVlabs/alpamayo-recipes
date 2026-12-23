# 01 数据加载

## Summary

优化项持续更新，按以下数据处理链路整理：

**数据初始化 → 视频解码 → 图像预处理 → worker 资源管理**

1. 数据初始化：减少元数据加载与处理开销
2. 视频解码：预先分配每帧数据内存占用，实现一次解码内存搬运
3. 视频解码：多相机按需加载(lazy initialization)
4. 视频解码：相机解码线程并发 `camera_decode_max_concurrency`
5. 图像预处理：删除无用原始帧，减少内存占用与传输开销
6. 图像预处理：传输 uint8 patch，在 GPU 上归一化
7. worker 资源管理：为 worker 与 trainer 划分独立物理核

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

---

## 2. 视频解码：预先分配每帧数据内存占用，实现一次解码内存搬运

**思路**:

![改动前:每帧解码结果先存进列表(4个橙色block),再用torch.stack整体拷贝成输出tensor(4个蓝色block)——峰值内存是两份全量拷贝。改动后:decode直接把每一帧.copy_()写进第一帧解码时就分配好的输出buffer对应槽位,同一时刻只有"一个输出block+一帧在途",没有第二份全量拷贝。](assets/01_preallocate_the_decode_output.png)

第一帧解码出来时就直接申请好最终的`[N, H, W, 3]`连续buffer,后续每帧解码完直接`.copy_()`写进它在buffer里该在的位置,不再需要"先分散存、最后再stack"这两步。

**收益**:(内部benchmark供参考) 独立测:loader吞吐 **+33.9%**,stall负担 **−82.7%**,单样本加载 −20~30%。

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

示例显式检查帧尺寸，避免 `copy_()` 的广播行为掩盖尺寸不一致；验证时可临时让 `torch.stack` 抛错，确认解码路径不再调用它。

**适用场景**:不局限于视频解码——任何时候看到一个循环在**不断往列表/字典里塞tensor,最后再统一调一次`stack`/`cat`**,都可以套用这个思路:提前知道最终大小 → 一次性分配好buffer → 循环里直接写进对应位置,省掉最后那次多余的整体拷贝。

---

## 3. 视频解码：多相机按需加载(lazy initialization)

**思路**:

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

## 4. 视频解码：相机解码线程并发 `camera_decode_max_concurrency`

**思路**:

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

## 5. 图像预处理：删除无用原始帧，减少内存占用与传输开销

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

## 6. 图像预处理：传输 uint8 patch，在 GPU 上归一化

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

## 7. worker 资源管理：为 worker 与 trainer 划分独立物理核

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
