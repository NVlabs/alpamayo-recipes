# 04 分布式训练并行配置与优化

## Summary

1. 分布式训练并行方法与配置选择
2. 估算显存需求，确定 FSDP 分片规模
3. 检查梯度通信是否与反向重叠：以 DeepSpeed ZeRO-2 为例
4. TP 训练正确性：同步复制参数的梯度
5. FSDP `dp_shard=1` 时减少 wrapper 开销

**在选并行配置时**，先按第 2 项估算每卡状态显存，筛出能放下的配置，再按第 1 项固定 global batch，比每 GPU 吞吐和 GPU-hour。计时与成本口径见 [05 章第 2、4 项](05_Efficiency_Measurement_cn.md)。

**已有配置需要排查时**，先用 [05 章第 1、3、10 项](05_Efficiency_Measurement_cn.md) 分清数据等待、计算和通信。反向算完还在等梯度通信，看第 3 项的 ZeRO-2 案例。TP 组内的权重副本逐渐不同，看第 4 项。FSDP 分片组只有一个 rank，且参数管理在 profile 中占时，看第 5 项的实验。遇到 OOM 时，先用第 2 项确认状态能否放下，再按 [05 章的显存排查](05_Efficiency_Measurement_cn.md#11-gpu-%E6%98%BE%E5%AD%98%E6%8E%92%E6%9F%A5%E5%8C%BA%E5%88%86-allocatedreserved-%E5%92%8C%E8%AE%BE%E5%A4%87%E6%80%BB%E7%94%A8%E9%87%8F)检查显存分配。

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

**适用场景**：更换模型、输入长度或冻结策略后，或已有多种配置能跑但训练成本偏高时。先按第 2 项筛选，再固定 global batch，按 [05 章第 2、4 项](05_Efficiency_Measurement_cn.md) 用稳态 `wall clock` 均值比较 GPU-hour。

---

## 2. 估算显存需求，确定 FSDP 分片规模

**思路**:

![FSDP8 与 FSDP16 的每 GPU 状态显存估算及训练峰值示意。](assets/04_trainable_state_floor_corrected.png)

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

**适用场景**：选择 FSDP 分片规模，或遇到首次 optimizer step OOM 时。先估算每卡状态显存，再跑实际训练步，按 [05 章第 10 项](05_Efficiency_Measurement_cn.md) 查看显存峰值。状态估算能放下、实跑仍 OOM 时，按 [05 章的显存排查](05_Efficiency_Measurement_cn.md#11-gpu-%E6%98%BE%E5%AD%98%E6%8E%92%E6%9F%A5%E5%8C%BA%E5%88%86-allocatedreserved-%E5%92%8C%E8%AE%BE%E5%A4%87%E6%80%BB%E7%94%A8%E9%87%8F)定位失败的显存申请。

---

## 3. 检查梯度通信是否与反向重叠：以 DeepSpeed ZeRO-2 为例

**思路**:

反向传播会逐层算出梯度。梯度 ready 后如果能边通信、边计算其他层的梯度，就能缩短反向结束后还要等通信的时间。

这里的 Alpamayo-1.5 SFT recipe 用的是 **DeepSpeed ZeRO-2**，即在 DP 组内分片梯度和优化器状态，各 rank 仍保留模型权重。这个 recipe 已经开启 `overlap_comm`，但 Nsight Systems 时间线上 NCCL AllReduce 与反向计算几乎没有重叠。用 FSDP 时也可以用同样的时间线排查通信等待，再查 FSDP 自己的配置和实现。

**排查与处理**

1. 按 [05 章第 3、10 项](05_Efficiency_Measurement_cn.md) 定位反向和梯度通信的耗时，再看 GPU 时间线上梯度通信 kernel 和反向计算是否同时运行。
2. 若 ZeRO-2 已开启 `overlap_comm` 仍无重叠，查当前 DeepSpeed 版本和通信日志。在这个案例里，recipe 升级了 DeepSpeed，纳入上游[通信缓冲区生命周期修复](https://github.com/deepspeedai/DeepSpeed/pull/7965)，也移除了 `comms_logger`。具体配置见 [Alpamayo-1.5 SFT recipe PR #24](https://github.com/NVlabs/alpamayo-recipes/pull/24)。
3. 改后固定模型、数据和并行配置，用 profiler 确认重叠是否恢复，再测 step 耗时，并检查 loss 和梯度。

**实验数据**:(PR 数据供参考)

Alpamayo-1.5 SFT，运行 20 步 benchmark，统计 step 5–15 的平均耗时：

| 指标 | 修复前 | 修复后 | 变化 |
|---|---:|---:|---:|
| 平均 step 时间 | 13.878 s | 11.703 s | −15.67%（1.19 倍加速） |

修复后报告的 AllReduce 与反向计算重叠比例约为 54.2%。单独移除 `comms_logger` 的对照里，AllReduce 总耗时从 21.11 s 降至 15.64 s，重叠比例仍为 0%。[实验记录](https://github.com/NVlabs/alpamayo-recipes/pull/24)

说明:

- 数据来自短 benchmark，计时口径未明确为端到端 `wall clock`。

**适用场景**：数据到达正常，而 [05 章第 3 项](05_Efficiency_Measurement_cn.md) 的分解指向反向耗时偏高，且 profiler 显示梯度通信有明显的尾部等待。

---

## 4. TP 训练正确性：同步复制参数的梯度

**思路**:

![TP 训练正确性：同步复制参数的梯度](assets/04_sync_the_gradients_the_device_mesh_leaves_unsynced.png)

TP 会把部分参数切给不同 rank，但像某层的 norm 权重，每个 rank 都可能各保留一份。如果这些副本用不同的梯度更新，权重就会越训越不一样。这一项通过同步副本梯度来保证 TP 下的训练更新正确，并测量补同步带来的每步耗时变化。

图中灰条表示已经切分的参数，继续走原有的 TP 通信。下方的方块表示同一参数在四个 rank 上的副本。左图的橙色副本缺少跨 TP rank 的梯度同步；右图的蓝线表示先把四份梯度取平均，再用同一份梯度更新四个副本。

图底标出了新增同步的位置，放在 **DP 归约之后、梯度裁剪之前**。

**实现**:（示意）

```python
import torch.distributed as dist


# TP > 1 时，在 DP 归约之后、梯度裁剪和 optimizer.step() 之前调用
def sync_tp_replicated_grads(model_parts, tp_mesh):
    group = tp_mesh.get_group()
    # 同组各 rank 必须按相同顺序归约同一组梯度，张量形状也要一致
    for part in model_parts:
        if part is None:
            continue
        for param in part.parameters():
            grad = param.grad
            if grad is None:
                continue
            mesh = getattr(grad, "device_mesh", None)
            dims = getattr(mesh, "mesh_dim_names", None) or ()
            # 在本实验的布局里，复制参数的梯度 mesh 中缺少 tp 维度
            if "tp" in dims:
                continue
            local_grad = grad.to_local() if hasattr(grad, "to_local") else grad
            # 每个参数单独取平均。AVG 对应本例的 loss 缩放，迁移时先查已有归约
            dist.all_reduce(local_grad, op=dist.ReduceOp.AVG, group=group)
```

**实验数据**:（内部数据供参考）

| 指标 | 副本梯度未做 TP 同步 | 副本梯度做 TP 同步 |
|---|---:|---:|
| 权重副本范数差（最大相对值） | 2.3e-4 → 1.6e-3，持续增长 | 30 次检查均显示 0.000 |
| 每步耗时（trainer 后段中位数） | 3.150 s | 3.160 s（+0.3%） |

32B，8 节点，TP4 × FSDP4 × 4 副本，1,500 步。

- **权重副本范数差**衡量副本是否逐渐偏离。对同一个复制参数，先取各 TP rank 上本地权重的 L2 范数，再算 `(最大范数 − 最小范数) ÷ 平均范数`（分母下限为 `1e-12`）。表中记录所有复制参数里最大的这个比值。显示为 `0.000` 表示监控值在日志精度下为零，确认权重是否逐元素一致还需要直接比较权重。
- **每步耗时**取 trainer 在训练后段记录的 `iteration time` 中位数。原文未注明具体窗口。表中的 +0.3% 是这个计时指标在修复前后的相对变化。

图左来自生产任务，直接比较权重的相对 L2 差。表中来自 1,500 步复测，比较的是权重副本的范数。

**适用场景**：TP 大于 1，且组内有复制参数。若范数差持续增长，先检查梯度归约是否覆盖这些副本，再从一致的权重出发复测实际的权重差和梯度差。若要量通信开销，按 [05 章第 10 项](05_Efficiency_Measurement_cn.md) 用 profiler 查看裁剪前的 all-reduce。

---

## 5. FSDP `dp_shard=1` 时减少 wrapper 开销

**思路**:

![FSDP dp_shard=1 时，复用权重副本的前后对比。](assets/04_keep_gathered_parameters_resident_when_the_shard_group_is_on.png)

本例用 TP1、`dp_shard=1`，每张卡都保存完整权重。各卡像 DDP 一样处理不同数据，更新前同步梯度。

图上方是逐单元包装的做法，每步触发 58 对 FSDP hook。即使权重都在本地，wrapper 仍会在 forward 前准备权重副本，算完释放，再为 backward 准备一份。

1. **先合并包装单元。** 合并后每步触发的 hook 从 58 对降到 14 对，forward 准备的副本也保留给 backward。融合层每组试过 2、4、7 层。7 层一组的 forward/backward 更快，但等数据更久，4 层一组的平均每步耗时最低。
2. **再改释放逻辑。** backward 结束后也保留副本，让它跨 step 复用。下一步只用最新权重刷新可训练参数的副本，冻结参数的副本直接用。

**实现示例**

**调整 FSDP 包装方式。** 以下以融合层为例，把每 4 层作为一个包装单元，并在 forward 后保留权重供 backward 使用。

```python
from torch.distributed.fsdp import fully_shard

# 仅示意 dp_shard=1 的融合层分支。fsdp_config 沿用原 mesh 和混合精度配置。
# 视觉侧的 24 个 block 合成一组，6 个叶子模块仍各自包装。
for start in range(0, len(fused_units), 4):
    unit = fused_units[start : start + 4]
    fully_shard(unit, **fsdp_config, reshard_after_forward=False)
```

**修改 FSDP2 的释放和刷新逻辑。** 释放函数保留副本的底层存储。下一次 `unshard` 时，有副本就刷新可训练参数。

```python
import torch

# 这里只展示刷新分支。完整实现将 free_unsharded_param 替换为保留存储的空操作。
# fsdp_reshard_after_forward: always 保留分组，同时恢复原来的重新分片。
# orig_unshard 是包装前保存的 FSDP2 方法。
# resident_copy_exists 检查副本是否存在，_unsharded_local 取副本的本地张量。
def unshard_with_resident_copies(group, orig_unshard, async_op=False):
    if (
        group.is_unsharded
        or group._all_gather_result is not None
        or not all(resident_copy_exists(p) for p in group.fsdp_params)
    ):
        # 第一次准备参数或旧副本已清理时，由 FSDP2 原路径重建。
        return orig_unshard(async_op)

    dst, src = [], []
    for param in group.fsdp_params:
        if param.sharded_param.requires_grad:
            dst.append(_unsharded_local(param).data.view(-1))
            src.append(param._sharded_param_data)

    if dst:
        with torch.no_grad():
            torch._foreach_copy_(dst, src)  # 刷新可训练副本，冻结副本直接复用
    group._to_unsharded()

# load_state_dict pre-hook 在加载前清理旧副本，含共享权重的单元。
# 如果代码绕过 load_state_dict 直接写入原权重，写完后调用 free_resident_copies(model)。
```

**实验数据**（内部数据，Alpamayo3 融合 forward 路径，依赖 PyTorch 2.8 的 FSDP2 内部接口）

| 对照改动 | 耗时指标 | 耗时变化 | 设备显存峰值 |
|---|---|---:|---:|
| 合并包装单元，关闭 forward 后重分片 | 端到端 `wall clock` 均值 | 1.123 → 1.104 s/step（−1.7%） | 52.9 → 61.4 GiB |
| 在上述布局上跨 step 保留副本 | 逐 rank 遥测的 `fwd_bwd_time_s` 中位数 | 0.732 → 0.692 s（−5.5%） | 61.4 → 59.2 GiB |

2B S2，TP1、`dp_shard=1`，每 GPU batch 4，4 节点，1,000 步，compile bundle + FA3。表中每行各自是一组同窗口对照。

- **先合并包装单元**：用 step 21–1,000 的日志时间戳计算端到端均值。该轮仍有多秒的数据等待，缩短参数准备只带来 **1.7%** 的整步收益，峰值显存增加 **8.5 GiB**。
- **再跨步复用副本**：两边都使用已分组的布局和更新后的 dataloader。每步取最后收到 batch 的 rank 在 batch 到达后的 `fwd_bwd_time_s`，再取中位数。这个指标下降 **5.5%**，峰值显存比该组对照低 **2.2 GiB**。端到端收益需用 `wall clock` 单独衡量。

**适用场景**：`dp_shard=1`，例如冻结大 backbone、只训练小 head，且每步计算较短。按 [05 章第 1、10 项](05_Efficiency_Measurement_cn.md) 先看 `arrival`，再查 CPU trace 中 FSDP hook、权重拷贝和副本重建是否占时。在确认有显存余量后，按 [05 章第 2 项](05_Efficiency_Measurement_cn.md) 对比全步 `wall clock` 均值，同时记录设备显存峰值和 `arrival`。如果局部耗时下降但数据等待上升，先看整体一步到底省了多少。

### 延伸：`dp_shard > 1` 时预取下一层参数

权重分散在多个 rank 上时，按前向执行顺序，在当前 FSDP 单元计算期间提前发起下一单元的参数 `all-gather`。下一单元开始时，只需等待尚未完成的通信。上面的参数常驻针对 `dp_shard=1`，通过复用本地副本省掉重复准备；参数预取则把跨 rank 通信提前，用当前层的计算覆盖部分等待时间。生产规模的收益仍待验证。
