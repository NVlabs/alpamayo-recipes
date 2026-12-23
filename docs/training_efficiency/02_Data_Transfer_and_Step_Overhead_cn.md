# 02 数据传输与训练步开销

## Summary

优化项持续更新：

1. 训练步开销：warmup 后冻结 Python GC，减少回收暂停
2. 数据传输：pinned memory 与异步 H2D，减少 CPU 等待
3. 数据传输：H2D 与 collate 重叠，减少串行等待
4. 训练步开销：打包 optimizer 后的 loss 等日志指标，减少同步开销

---

## 1. 训练步开销：warmup 后冻结 Python GC，减少回收暂停

**思路**:

![三个 rank 上的 训练 step 时间线对比。改动前：rank A 的一个 训练 step 里发生一次橙色的全量 GC，rank B、C 等同样长的橙色时间在等它；改动后：三个 rank 都只做 forward、backward、optimizer 和一次很薄的年轻代回收，训练 step 缩短了那次 GC 的时间。](assets/02_freezing_the_python_garbage_collector_after_warmup.png)

- **Python GC 是什么**：Python 的垃圾回收器（GC）负责回收不再使用、引用计数又清不掉的对象（比如循环引用）。它是分代的：新对象放在年轻代，被频繁而廉价地检查；活得久的对象晋升到老年代，只有“全量回收”才会检查，而全量回收要遍历进程里所有被跟踪的对象。训练里真正需要回收的，是每个训练 step 产生的短命 Python 对象（batch 的封装、临时的字典和列表等）；warmup 之后进程里还有数百万个长期存活的对象（模型与 optimizer 的封装、编译后的图、数据集元数据），它们不需要被回收。
- **优化前**：一次全量回收要扫描这数百万个长期对象，是发射 kernel 的那条线程的一次 stop-the-world 暂停。同步数据并行中，一个 rank 暂停，它的 forward 变长，其余 rank 就在梯度 collective 里等它，表现为训练 step 时间出现尖峰（这种由全量回收引起的周期性慢 step，下文称为**回收风暴**，collection storm）、均值被推到中位数之上，副本数越多越明显。
- **优化后**：warmup 之后（进程内第 5 个训练 step，每个进程只做一次）做一次全量回收，然后调用 `gc.freeze()`，把所有存活对象移进“永久代”，之后的回收都不再检查它们。此后每个训练 step 用 `gc.collect(1)` 回收较新代中的短命对象；全量回收不再需要扫描那数百万个对象。
- **注明（恢复训练）**：GC 冻结属于进程初始化，每次启动新进程都需要在 warmup 后重新执行。用不写入 checkpoint 的进程内计数器 `steps_in_process` 记录本次进程已完成的步数；全局 step 仍从 checkpoint 继续递增，训练进度不重置，也不重跑已完成的步。

**实现**:（示意）

```python
# 每个 rank 的 trainer 初始化时执行；不从 checkpoint 恢复此计数器
self._steps_in_process = 0

# 以下逻辑放在每个训练 step 完成之后
self._steps_in_process += 1
if self._steps_in_process == 5:
    gc.collect()         # 先做一次全量回收
    gc.freeze()          # 之后这些对象不再被回收器检查
    log("[GC] Froze GC at in-process step 5 (global step %d)" % global_step)
gc.collect(1)            # 每个训练 step 回收较新代对象
```

**实验数据**:(内部数据供参考)

32B，32 节点（256 GPU），TP4 / 数据并行 shard 4，micro-batch 2；同配置对照各运行 200 步，统计 step 50–190（141 步）。口径为 trainer 的 `iteration time`，不是端到端真实 `wall clock`。

| 指标 | 基线 | 冻结后 | 变化 |
|---|---:|---:|---:|
| `iteration time` 均值 (ms) | 5158.6 | 4838.4 | −6.21% |
| `iteration time` p95 (ms) | 7270 | 5151 | −29.1% |

说明:

- step 数选择：warmup 期间初始化会产生临时 Python 对象，因此应等初始化趋于稳定后，先用 `gc.collect()` 清理垃圾，再调用 `gc.freeze()`。冻结后引用计数仍然生效，但这些对象不再参与循环垃圾回收扫描；过早冻结可能让后来不再使用的循环引用对象持续占用内存。第 5 步只是本实现选择的时机，可按实际 warmup 情况确定。

**适用场景**:高副本数的长时间 Python 训练，尤其是需要从 checkpoint 恢复的任务。出现“一个 rank 的 forward 变长、所有 rank 的 backward 一起变长”的现象时，可检查是否有 GC 暂停；恢复后应检查冻结日志，确认每个新进程都执行了冻结。

---

## 2. 数据传输：pinned memory 与异步 H2D，减少 CPU 等待

**思路**:

![两行的 batch 流向示意（dataloader → trainer 的拷贝调用 → copy engine）。改动前：橙色的 staging 拷贝阻塞发射 kernel 的线程，32 节点上 batch 到达时间的最大值为 987 ms；改动后：dataloader 交出已在 page-locked 内存中的 batch，staging 步骤消失，copy engine 直接读取，到达时间最大值为 17 ms，训练 step 时间不变。](assets/02_pinned_memory_and_asynchronous_host_to_device_copies.png)

batch 需要从 CPU 内存拷到 GPU 显存。普通的可换页（pageable）内存通常需要先经过一个 pinned（page-locked）临时缓冲区，这一步可能让 trainer 的 CPU 线程等待。开启 dataloader 的 `pin_memory=True` 后，batch 会提前放入 pinned 内存；再配合 `non_blocking=True`，trainer 就可以发起拷贝后继续做其他工作，而不用等整个拷贝完成。GPU 使用这份数据前仍需等待拷贝完成，是否能与 GPU 计算重叠还取决于 stream 和数据依赖。

这项改动主要减少 batch 到达的偶发长等待。在下面的实验中，到达时间长尾显著缩短，但 trainer 的 `iteration time` 基本不变，因此不能据此声称整体训练提速。

**实现**:（示意）

```python
import inspect
from functools import wraps
from torch.utils.data import DataLoader

# 能直接配置 dataloader 时，直接传 pin_memory=True
loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                    pin_memory=True)

# 若启动路径没有暴露开关，在创建 loader 前修改默认值；显式传参仍优先
_orig_init = DataLoader.__init__
_loader_init_signature = inspect.signature(_orig_init)


@wraps(_orig_init)
def _init(self, *args, **kwargs):
    bound = _loader_init_signature.bind_partial(self, *args, **kwargs)
    if "pin_memory" not in bound.arguments:
        kwargs["pin_memory"] = True
    _orig_init(self, *args, **kwargs)


DataLoader.__init__ = _init

# trainer 侧异步拷贝；此处示例为纯张量字典，嵌套 batch 用框架的递归搬运函数
batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
```

**实验数据**:(内部数据供参考)

单开关 A/B（32B，tensor parallel 4，数据并行 shard 4，micro-batch 2，4 个相机，200 步，统计 step 50–190，关闭 compile；两组配置只差实验名和这一个开关）：

| 指标 | 2 节点，基线 | 2 节点，pinned | 32 节点，基线 | 32 节点，pinned |
|---|---:|---:|---:|---:|
| batch 到达时间 均值 (ms) | 134.4 | 5.5 (−95.91%) | 121.3 | 3.9 (−96.78%) |
| batch 到达时间 每步最大值的 p95 (ms) | 228 | 10 (−95.61%) | 808 | 13 (−98.39%) |

括号内为相对基线的变化，按 `(pinned / 基线 − 1) × 100%` 计算。

说明:

- pinning 明显缩短了 batch 到达时间的长尾，对端到端 `wall clock` 的影响：当传输等待无法被其他工作掩盖，导致 GPU 等数据或其他 rank 等待同步时，pinning 才可能缩短整体训练时间；若数据已提前就绪，收益主要是减少到达时间波动。应在实际训练规模下验证。
- dataloader 已经 pin 时，trainer 端无需重复 pinning，实测没有额外收益。

**适用场景**:CPU 到 GPU 的数据传输偶尔出现长等待，尤其是多 rank 训练。pinning 可减少这类等待；当它们拖慢实际训练时，才可能带来整体提速。

---

## 3. 数据传输：H2D 与 collate 重叠，减少串行等待

**思路**:

![两条 训练 step 时间线。改动前：collate、H2D 拷贝、forward 和 backward 在 trainer 线程上依次执行；改动后：拷贝在 copy engine 上与 CPU 的 collate 同时进行，不依赖拷贝结果的 CPU collate 工作与拷贝重叠，缩短准备时间。](assets/02_overlapping_the_host_to_device_copy_with_collate.png)

两种顺序都必须先从 dataloader 拿到 raw batch。原来，trainer 先完成 collate（padding、构造 mask、收集 sequence packing 信息），再发起 H2D 拷贝，因此准备过程是串行的：collate → 拷贝 → forward。

改动后，先对 raw batch 中可以提前传输的张量发起异步 H2D 拷贝，再让 CPU 做不依赖拷贝结果的 collate 工作。这样，copy engine 搬数据时，CPU 也在做事；依赖这些数据的操作仍要等拷贝完成。对于可重叠的部分，理想耗时从“两段时间相加”变成“取两者较大值”，只有拷贝被完全盖住时才不增加等待。源张量使用 pinned 内存，并配合 `non_blocking=True`，有助于实现这种重叠；collate 后再次搬运时，只有已在目标设备上的张量是 no-op，新生成的 CPU 张量仍需传输。

**实现**:（示意）

```python
# 之前：collate 在先，拷贝在后，两者串行
batch = collate(raw_batch)               # CPU：padding、mask、packing 信息
batch = to_device(batch)                 # collate 之后才开始拷贝

# 之后：先发起 raw batch 的异步拷贝（源在 pinned 内存里）
raw_batch = to_device(raw_batch, non_blocking=True)
batch = collate(raw_batch)               # 不依赖拷贝结果的 CPU 工作可与拷贝重叠
batch = to_device(batch)                 # 对已在设备上的张量是 no-op
```

提前拷贝前，要确认 collate 支持 GPU 张量，并让依赖数据的操作等拷贝完成后再执行。

**实验数据**:(内部数据供参考)

32B，tensor parallel 4，数据并行 shard 4，micro-batch 2，3 个节点规模，每个规模 5 个消融变体，统计 step 50–190 的中位数；口径：trainer 的 `iteration time` 中位数。

| 节点数 | 基线 `iteration time` (ms) | collate 前拷贝 (ms) | 变化 | MFU 变化 |
|---:|---:|---:|---:|---:|
| 2 | 3328 | 3233 | −2.9% | +2.4% |
| 8 | 3644 | 3576 | −1.9% | +1.4% |
| 16 | 3778 | 3620 | −4.2% | +4.6% |

说明:

- collate 现在接收的是已经在设备上的张量：如果在别的 trainer 里改这个顺序，要先检查 collate 里有没有必须使用 host 张量的操作。
- 重叠的前提是拷贝相对于 host 是异步的。如果源在可换页内存里，调用会因 staging 拷贝而阻塞，收益只剩 staging 没有占掉的那一部分。

**适用场景**:trainer 在收到 batch 之后在 host 上做 collate、再拷贝，并且 collate 的耗时在 训练 step 之间的间隙里占可观的比例。收益取决于有多少独立的 CPU 工作可以与拷贝重叠。

---

## 4. 训练步开销：打包 optimizer 后的 loss 等日志指标，减少同步开销

**思路**:

![Optimizer 后的 loss 等指标通信：打包日志指标，减少同步开销](assets/02_one_collective_per_step_for_everything_the_step_reports.png)

optimizer 完成参数更新后，trainer 会汇总各 rank 已算好的 loss、token 数和耗时，用于记录训练整体的均值、总和或最大值。这一步服务于日志和监控，不参与反向传播。

原来，每类指标单独通信、单独从 GPU 拷回 CPU，产生多次通信启动和同步等待。优化后，每个 rank 把自己的指标打包成一个张量，通过一次 `all-gather` 收集组内所有 rank 的指标，再各自一次拷回 CPU 统计，减少重复通信和等待。

**实现**:（示意）

```python
import torch
import torch.distributed as dist


def all_gather_metric_rows(local_row, group):
    # 本例用 all-gather，让组内每个 rank 都拿到完整指标表
    # 各 rank 的列顺序、长度、dtype 和设备类型保持一致
    row = local_row.detach().to(dtype=torch.float64).contiguous()
    gathered = [torch.empty_like(row) for _ in range(dist.get_world_size(group))]
    dist.all_gather(gathered, row, group=group)
    return torch.stack(gathered).cpu()  # 一次搬回 CPU，后续统计在 host 完成


# 各字段先转 float64，再打包；绝对值不超过 2**53 的整数可保证精确表示
# 超出该范围的计数需另行保留整型
local_row = torch.cat((
    loss.detach().reshape(-1).to(dtype=torch.float64),
    torch.tensor([supervised_token_count], device=loss.device, dtype=torch.float64),
))
# 这里只合并同一通信组的指标；TP 等其他 mesh 维度的统计需单独处理
rows = all_gather_metric_rows(local_row, dp_group)
# 各列沿用原来的 mean / max / sum 规则和参与统计的 rank 范围
# 若原来按样本数或 token 数加权，仍需保留对应权重
```

**实验数据**:（内部数据供参考）

2B co-training，16 节点 × 8 GPU，500 步，同窗口对照；`sync tail` 指 step 间隙扣除数据等待后的部分。

| 指标 | 基线 | 合并后 |
|---|---:|---:|
| `sync tail` | 34 ms | 19 ms（−44.1%） |
| 端到端 `wall clock` 均值 | 1.470 s/step | 1.438 s/step（−2.2%） |

说明:

- 仅合并日志指标的原实验在 4 节点上未显示明确收益。rank 较少、指标汇总频率较低，或已有通信合并时，优化空间可能有限；应确认指标通信确实造成了 step 收尾等待开销。
- `all-gather` 是本例的实现选择。若只有 rank 0 记录日志，明细可用 `gather` 收集到 rank 0；仅需汇总值时，可按统计要求使用 `reduce`，无需让每个 rank 都拿到完整指标表。

**适用场景**:每步日志与监控的多次小 collective 造成参数更新后的同步等待，且等待随 rank 数增长。可按 [05 章](05_Efficiency_Measurement_cn.md) 定位：先比较同一窗口的 `wall clock` 与 `iteration time` 差值（第 2 项），结合 `arrival`、forward/backward 区分数据等待与计算开销（第 1、3 项），再用 profiler 确认 step 收尾的指标通信与 GPU→CPU 同步耗时（第 10 项）。

#### 延伸优化：将 stop-signal 一起打包

原实验使用 Cosmos-RL 的 `AlpamayoSFTTrainer`，每步结束时单独汇总各 rank 是否收到调度器的停止信号，以便协调保存 checkpoint 并退出。把停止标志也加入上面的日志指标包，就能复用同一次 `all-gather`，省掉独立通信。
在 2B co-training 的 500 步对照中，两侧均已合并日志指标通信；追加停止标志后，16 节点的端到端 `wall clock` 均值由 1.434 降至 1.408 s/step（−1.8%，统计 step 20–500），4 节点由 1.624 降至 1.609 s/step（−0.9%），内部数据供参考。

```python
# 将停止标志追加到指标行，替换上面的 gather 调用
stop_flag = local_row.new_tensor([float(local_stop_received)])
rows = all_gather_metric_rows(torch.cat((local_row, stop_flag)), dp_group)
cached_stop_flags = rows[:, -1].bool().tolist()


# 信号可能晚一个 step 检查才被发现，需为退出和 checkpoint 保存预留时间
def stop_requested(cached_flags, covers_world, original_check):
    # 信号处理器可用时接入；首次缓存为 None，覆盖范围与缓存状态须各 rank 一致
    if not covers_world or cached_flags is None:
        return any(original_check())  # 未覆盖全部 rank 时，保留原全局检查
    return any(cached_flags)           # 直接读取已收集的停止标志
```
