# 04 分布式训练与显存优化

## Summary
优化项持续更新: 围绕多 GPU 分布式训练的并行方法与配置选择、显存需求估算，以及计算与通信重叠的优化。
1. 分布式训练并行方法与配置选择
2. 估算显存需求，确定 FSDP 分片规模
3. DeepSpeed ZeRO-2 的 overlap_comm 修复

---

## 1. 分布式训练并行方法与配置选择

**思路**:

TP、FSDP、DDP 是分布式训练的并行方法；并行配置则指定这些方法如何组合、各用多少路，例如 TP4 × FSDP4。TP 拆分同一层的计算，多块 GPU 协作处理同一批样本；FSDP 让不同 GPU 处理不同样本，同时分片保存参数、梯度和优化器状态；DDP 则在每块 GPU 上保存完整模型和优化器状态，处理不同样本。这些方式可以组合，FSDP 分片组也可以整体复制多份。

选择目标是：**显存放得下，在相同 global batch 和训练步数下消耗更少的 GPU-hour**。GPU-hour = GPU 数量 × 运行小时数，例如 16 块 GPU 运行 2 小时就是 32 GPU-hour。不同配置每步处理的样本数可能不同，因此不能只比较 step 时间。

**我们提出的方法**:

先根据显存瓶颈筛选候选，再用实测决定组合。下表是测试起点，不是固定配比：

| 场景 | 优先测试的配置 | 检查重点 |
|---|---|---|
| 全量训练，参数、梯度和优化器状态占用大 | TP1 + FSDP，从节点内分片开始；放不下时测试更大的分片组 | 为激活和通信 buffer 留出显存，比较增加分片后的通信代价 |
| 单层计算或激活成为瓶颈 | 在 FSDP 基础上比较 TP2、TP4 等组合 | TP 是否真正拆分了占用显存或计算量大的部分，收益是否抵消层内通信 |
| 冻结大部分 backbone，只训练小 head | 显存允许时先测试不分片，再按需分片冻结权重 | 分片是否确实必要，是否引入额外通信 |
| 多种配置都放得下 | 比较不同 TP / FSDP 组合，并调整每卡 batch | 每 GPU 吞吐与目标规模下的 GPU-hour |

1. 估算显存需求（见第 2 项），筛掉明显放不下的配置。例如固定 16 卡，可比较 TP1 × FSDP16、TP2 × FSDP8、TP4 × FSDP4。
2. 在相同样本和输入长度下测量峰值显存及每 GPU 吞吐：`样本数 ÷ step 时间 ÷ GPU 数`。先做小规模筛选，避免只凭更短的 step 时间选配置。
3. 在目标节点规模下，通过调整数据并行规模或梯度累积保持 global batch 不变，再比较 GPU-hour，并验证数值与训练质量。增加 batch 时也要确认 dataloader 能持续供给。

**实验数据**:(内部数据供参考)

![同样 16 块 GPU 上的两种并行配置：TP4 × FSDP4 每步处理 8 个样本，TP1 × FSDP16 每步处理 32 个样本。后者 step 更长，但每 GPU 吞吐更高。](assets/04_choose_the_parallel_layout_from_measured_per_gpu_throughput_.png)

32B S1，16 块 GPU（两个节点），fp32 master 权重，200 步，每 GPU mini-batch 为 2，无梯度累积。耗时为 trainer 的 `iteration time`，不是真实端到端 `wall clock`。

| 组合 | 每步样本数 | `iteration time` | 峰值已分配显存 | 每 GPU 吞吐 |
|---|---:|---:|---:|---:|
| TP4 × FSDP4 | 8 | 2.96 s | 77.2 GiB | 基线 |
| TP1 × FSDP16 | 32 | 7.97 s | 73.7 GiB | 约 1.49 倍 |

TP1 × FSDP16 用约 2.7 倍的时间处理 4 倍样本，说明它在这组测试中更高效。这个结果用于筛选候选配置；两组的每步样本数不同，最终训练成本仍需在相同 global batch 下、比较其 GPU hour的收益。

**适用场景**:更换模型、输入长度或冻结策略后，需要重新选择 TP、FSDP 分片大小和数据并行规模时。

---

## 2. 估算显存需求，确定 FSDP 分片规模

**思路**:

![FSDP8 与 FSDP16 的每 GPU 状态显存估算及训练峰值示意。](assets/04_compute_the_trainable_state_floor_before_choosing_the_shard_.png)

本项解决“需要多少路 FSDP 分片才能放下”。分片规模指一个 FSDP 分片组中的 GPU rank 数量，例如 FSDP4 表示由组内 4 个 rank 分片保存参数、梯度和优化器状态，通常每个 rank 对应一块 GPU。**先估算模型状态占用，再预留运行空间，减少第 1 项配置筛选中的 OOM 盲试。**

**实现**:（示意）

```python
# 本例：bf16 工作权重 2 B + fp32 master 4 B + fp32 梯度 4 B + Adam 两个 fp32 矩 8 B
bytes_per_param = 18
state_gib = n_trainable * bytes_per_param / shard_size / 2**30
# 若有冻结参数，另加其权重占用；上述估算不含激活、临时参数和通信空间
if state_gib >= gpu_capacity_gib:
    # 状态本身已放不下，需测试更大的分片组；仍要预留运行空间并实测
    shard_size *= 2
```

**实验数据**:(内部数据供参考)

**理论估算**

以 32B 模型（33.4B 可训练参数）为例，按上述精度配置和理想均匀分片计算：

| 模型状态 | 字节/参数 | FSDP8 每 GPU | FSDP16 每 GPU |
|---|---:|---:|---:|
| bf16 工作权重 | 2 | 7.8 GiB | 3.9 GiB |
| fp32 master 权重 | 4 | 15.6 GiB | 7.8 GiB |
| fp32 梯度 | 4 | 15.6 GiB | 7.8 GiB |
| Adam 两个 fp32 矩 | 8 | 31.1 GiB | 15.6 GiB |
| 合计（按未舍入值计算） | 18 | 约 70.0 GiB | 约 35.0 GiB |

这是**模型状态占用，不是训练峰值**，还需预留激活、临时收集的参数、通信 buffer 和 CUDA context 等运行空间。表中按 `1 GiB = 2**30` 字节换算。

**实测验证**

以下两组均使用 fp32 master 权重：

| 32B 配置 | 运行结果 |
|---|---|
| FSDP8，fp32 master | 三次运行均在第一次 optimizer step 时 OOM |
| FSDP16，fp32 master，并叠加前向显存优化 | 可运行，实测峰值 61.6–62.4 GiB |

说明:

- FSDP16 的理论状态约 35 GiB，实测峰值还包含激活和其他运行开销，因此高于状态估算；实际峰值受 batch、序列长度、checkpointing 和实现方式影响。FSDP16 实验还叠加了前向显存优化，不能把结果仅归因于分片数变化。
- 能放下不等于最省 GPU-hour，最终按第 1 项比较可行配置。

**适用场景**:选择 FSDP 分片规模，或调整模型、batch、序列长度和精度配置前，先判断显存是否可行。

---

## 3. DeepSpeed ZeRO-2 的 overlap_comm 修复: 升级到 0.19.1 并去掉 comms_logger

**思路**:

DeepSpeed ZeRO-2 的 `overlap_comm` 用于让梯度通信与反向计算同时进行，减少通信等待。Alpamayo-1.5 SFT recipe 已开启该选项，但 profile 显示两者几乎没有重叠。

修复分为两步：**升级 DeepSpeed，修复通信缓冲区被提前回收的问题；移除 `comms_logger`，减少通信日志开销。** 该 recipe 升级到包含上游 [PR #7965](https://github.com/deepspeedai/DeepSpeed/pull/7965) 修复的 0.19.1 后完成验证；单独移除日志并不能恢复通信重叠。

**实现**:具体改动见开源 [recipe PR #24](https://github.com/NVlabs/alpamayo-recipes/pull/24)。

**实验数据**:(PR 数据供参考)

Alpamayo-1.5 SFT，运行 20 步 benchmark，统计 step 5–15 的平均耗时：

| 指标 | 修复前 | 修复后 | 变化 |
|---|---:|---:|---:|
| 平均 step 时间 | 13.878 s | 11.703 s | −15.67%（1.19 倍加速） |

Nsight Systems 确认修复后 NCCL AllReduce 与反向计算发生重叠，报告的重叠比例约为 54.2%。在 0.18.2 上单独移除 `comms_logger` 的测试中，all-reduce 总耗时从 21.11 s 降至 15.64 s，表明日志本身也有开销。

说明:

- 数据来自短 benchmark，计时口径未明确为端到端 `wall clock`。

**适用场景**:DeepSpeed ZeRO-2 已开启 `overlap_comm`，但仍有明显通信等待。用 profiler 检查计算与通信是否重叠，再排查版本修复和通信日志开销。
