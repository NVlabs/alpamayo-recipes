## Summary
优化项持续更新: 覆盖 host 到 GPU 的数据传输(pinned memory、异步拷贝、与 collate 重叠)、训练 step 收尾(optimizer 更新之后)的同步(指标合并上报、控制流检查)，以及贯穿整个训练过程的 Python 运行时干扰(GC 冻结)。

1. Python GC 在 warmup 后冻结: 避免全量回收拖慢单个 rank,并保证 resume 后同样生效
2. pinned memory 与异步 H2D 拷贝: 让拷贝立即返回,压低 batch 到达的长尾
3. H2D 拷贝与 collate 重叠: 先发起 raw batch 的异步拷贝,再做 CPU 侧 collate

---

## 1. Python GC 在 warmup 后冻结: 避免全量回收拖慢单个 rank,并保证 resume 后同样生效

**思路**:

![三个 rank 上的 训练 step 时间线对比。改动前：rank A 的一个 训练 step 里发生一次橙色的全量 GC，rank B、C 等同样长的橙色时间在等它；改动后：三个 rank 都只做 forward、backward、optimizer 和一次很薄的年轻代回收，训练 step 缩短了那次 GC 的时间。](assets/02_freezing_the_python_garbage_collector_after_warmup.png)

- **Python GC 是什么**：Python 的垃圾回收器（GC）负责回收不再使用、引用计数又清不掉的对象（比如循环引用）。它是分代的：新对象放在年轻代，被频繁而廉价地检查；活得久的对象晋升到老年代，只有“全量回收”才会检查，而全量回收要遍历进程里所有被跟踪的对象。训练里真正需要回收的，是每个训练 step 产生的短命 Python 对象（batch 的封装、临时的字典和列表等）；warmup 之后进程里还有数百万个长期存活的对象（模型与 optimizer 的封装、编译后的图、数据集元数据），它们不需要被回收。
- **优化前**：一次全量回收要扫描这数百万个长期对象，是发射 kernel 的那条线程的一次 stop-the-world 暂停。同步数据并行中，一个 rank 暂停，它的 forward 变长，其余 rank 就在梯度 collective 里等它，表现为训练 step 时间出现尖峰（这种由全量回收引起的周期性慢 step，下文称为**回收风暴**，collection storm）、均值被推到中位数之上，副本数越多越明显。
- **优化后**：warmup 之后（进程内第 5 个训练 step，每个进程只做一次）做一次全量回收，然后调用 `gc.freeze()`，把所有存活对象移进“永久代”，之后的回收都不再检查它们。此后每个训练 step 只回收**年轻代**（新产生的对象，即 `gc.collect(1)`，开销很小），清掉新产生的短命垃圾；全量回收不再需要扫描那数百万个对象。
- **注明（resume 问题与修复）**：全局 step 随 checkpoint 恢复并继续递增，但 GC 冻结是每个新进程都要执行的初始化逻辑。若仍用全局 `step == 5` 触发，从第 9,500 步恢复后就不会再触发。改用进程内计数器 `steps_in_process`，每个 rank 启动时置 0、不从 checkpoint 恢复，每完成一步先递增再判断是否等于 5。例如恢复后，全局 step 为 9,501–9,505，进程内计数为 1–5，在完成第 5 步时冻结；训练进度不重置，也不重跑已完成的步。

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
gc.collect(1)            # 每个训练 step 只回收年轻代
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

## 2. pinned memory 与异步 H2D 拷贝: 让拷贝立即返回,压低 batch 到达的长尾

**思路**:

![两行的 batch 流向示意（dataloader → trainer 的拷贝调用 → copy engine）。改动前：橙色的 staging 拷贝阻塞发射 kernel 的线程，32 节点上 batch 到达时间的最大值为 987 ms；改动后：dataloader 交出已在 page-locked 内存中的 batch，staging 步骤消失，copy engine 直接读取，到达时间最大值为 17 ms，训练 step 时间不变。](assets/02_pinned_memory_and_asynchronous_host_to_device_copies.png)

batch 需要从 CPU 内存拷到 GPU 显存。普通的可换页（pageable）内存通常需要先经过一个 pinned（page-locked）临时缓冲区，这一步可能让 trainer 的 CPU 线程等待。开启 dataloader 的 `pin_memory=True` 后，batch 会提前放入 pinned 内存；再配合 `non_blocking=True`，trainer 就可以发起拷贝后继续做其他工作，而不用等整个拷贝完成。GPU 使用这份数据前仍需等待拷贝完成，是否能与 GPU 计算重叠还取决于 stream 和数据依赖。

这项改动主要减少 batch 到达的偶发长等待。在下面的实验中，到达时间长尾显著缩短，但 trainer 的 `iteration time` 基本不变，因此不能据此声称整体训练提速。

**实现**:（示意）

```python
# 能直接配置 dataloader 时，直接传 pin_memory=True 即可
loader = DataLoader(dataset, ..., pin_memory=True)

# 内部的 dataloader 在启动路径深处构造、没有暴露开关，所以改的是默认值：
# 在任何 worker 启动之前，让 DataLoader 的 pin_memory 默认为 True
# （某个 loader 显式传了 pin_memory=False 仍然优先）
_orig_init = DataLoader.__init__
def _init(self, *args, **kwargs):
    kwargs.setdefault("pin_memory", True)
    _orig_init(self, *args, **kwargs)
DataLoader.__init__ = _init

# trainer 侧的拷贝用异步方式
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

## 3. H2D 拷贝与 collate 重叠: 先发起 raw batch 的异步拷贝,再做 CPU 侧 collate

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
