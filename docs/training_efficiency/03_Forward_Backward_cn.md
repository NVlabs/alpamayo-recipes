# 03 前向反向

## Summary

优化项持续更新:

1. 只在被监督位置算 logits: 减少词表投影的显存占用
2. 用 `torch.compile` 编译 transformer block: 融合 kernel,减少 launch
3. 使用 compile bundle: 适配变长输入，支持模型编译
4. 输入长度优化：缩短固定 padding，减少无效 token 计算
5. 排查 `torch.compile` 重编译，缩短启动和重启时间
6. 变长 attention：跳过 padding 计算
7. 反向重算与显存分配：修复梯度 NaN 和 GPU OOM
8. Image encoder：复用相同 patch 网格的插值和 RoPE 数据，减少重复计算
9. 只训练 action expert 时跳过 VLM 的 `lm_head`，降低显存峰值
10. 前向计算顺序：逐层融合 backbone 和 action expert，省去整套 KV cache 交接

---

## 1. 只在被监督位置算 logits: 减少词表投影的显存占用

**思路**:

![改动前：最终 hidden state 全部经过 lm_head，得到一块 7.13 GiB 的稠密 logits（橙色），之后才只挑出约 3% 的行算 loss。改动后：先把被监督的 3,823 / 119,572 行 gather 出来（蓝色），lm_head 只投影一个很小的 [N, V] 张量；右侧是 2B 的 peak allocated 显存从 26.91 GiB 降到 13.94 GiB。](assets/03_project_logits_only_at_supervised_positions.png)

SFT 训练时，所有 token 都要经过 transformer，得到各自的隐藏表示（hidden state）。`lm_head` 再把隐藏表示转换成 **logits，即词表中每个候选 token 的原始分数**，用来预测下一个 token，并与正确答案计算 loss。

但并非每个 token 都需要计算 loss。例如在问答训练中，问题用于提供上下文，只有回答中的 token 需要计算 loss。原来的实现仍为所有位置生成完整的词表分数，最后才挑出需要计算 loss 的部分：词表有 155,776 个 token、batch 为 4、每条序列长 6,144 时，仅 bf16 logits 就占 **7.13 GiB**，还没算梯度和反向中间量。在另一个真实的 2B global step 中，119,572 个位置只有 3,823 个需要监督，约占 3%。大量分数生成后并未用于 loss，却占用了显存，限制了 batch size 和训练配置的选择。

优化如图所示：**先选出需要计算 loss 的预测位置，再通过 `lm_head` 生成词表分数**，避免为其他位置生成无用的 logits。所有 token 仍参与 transformer 的上下文计算，只减少最后的词表投影。

**实现**:

改动前（以有监督位置的 batch 为例）：
```python
mask = labels[:, 1:] != IGNORE_INDEX  # 位置 t 预测 token t+1
logits = lm_head(hidden)                              # [B, L, V],7+ GiB
loss = F.cross_entropy(logits[:, :-1][mask], labels[:, 1:][mask])
```

改动后（示意）：
```python
# 原实现通过 lm_head 的 forward pre-hook 选行，用 torch.compiler.disable 保持 eager
# TP 沿隐藏维度切分时，先在 TP 组内聚合隐藏维度再选本 rank 的行
mask = labels[:, 1:] != IGNORE_INDEX                  # 位置 t 预测 token t+1
rows = hidden[:, :-1][mask]                           # [N, H],只取被监督的行
supervised_logits = lm_head(rows)                     # [N, V]
targets = labels[:, 1:][mask]
# 示例合并写一个 loss。原实现的各个 loss 项共用这份紧凑 logits
if targets.numel():
    loss = F.cross_entropy(supervised_logits, targets)
else:
    loss = supervised_logits.sum() * 0.0  # 保留计算图，分布式 hook 仍可触发
```

**实验数据**:(内部数据供参考)

同 seed 配对。2B（FSDP8，固定 batch，1,000 步）：

| 配置 | 指标 | 改动前 | 改动后 | 变化 |
|---|---|---:|---:|---:|
| 2B | peak allocated | 26.91 GiB | 13.94 GiB | −48.2% |
| 2B | NVML 设备显存峰值 | 77.44 GiB | 31.75 GiB | −59.0% |
| 2B | 真实 tokens/s | 42.88k | 44.62k | +4.1% |
| 2B | forward / backward 中位数 | 2.173 s | 2.092 s | −3.7% |

说明:

- NVML 峰值下降约 45.7 GiB。另一次带显存拆解的复测中，约 38 GiB 来自 allocator cache 与碎片，至少 6.32 GiB 来自 head 输出本身。

**适用场景**：只有少量位置参与 loss，且下游可用紧凑 logits 的非 expert SFT。显存限制 batch size 时，可按 [05 章第 10 项](05_Efficiency_Measurement_cn.md) 看显存 trace，确认 `lm_head` 的输出是主要开销之一。

---

## 2. 用 `torch.compile` 编译 transformer block: 融合 kernel,减少 launch

**思路**:

![单个 transformer block 的 kernel 流示意。eager：12 个独立 launch 的 kernel，matmul / attention（蓝色）之间夹着小的 element-wise kernel（橙色）；compiled：同样的 matmul，小 kernel 被融合成 6 个蓝色 kernel；右侧是一节点的实测：1.580 → 1.175 s/step，峰值显存 29.5 → 26.4 GiB。](assets/03_compiling_the_transformer_blocks_fused_kernels_fewer_launche.png)

transformer 除了大矩阵乘法，还有 norm、激活、残差等许多小操作。eager 模式下，这些操作往往分别启动 GPU kernel，反复读写显存，并消耗 CPU 的 kernel 发射时间。每卡 batch 较小时，这些开销尤其明显，可能出现**设备利用率很高、MFU 却很低**的情况（MFU 见 [05 章第 5 项](05_Efficiency_Measurement_cn.md)）。

`torch.compile` 可以把多个小操作融合，减少 kernel 启动和中间张量的显存读写，也能优化反向计算。前提是相关代码能被编译器捕获；数据相关的 Python 分支、读取张量值，以及输入形状变化，都可能导致编译失败、回退或重复编译。`dynamic=True` 可帮助处理变化的输入长度，但仍需检查重编译日志。

这里按 **transformer block** 编译。原实验中，只包装各个 block 的 `forward` 方法，`iteration time` 约为包装整个 block 模块的 1.45 倍。编译通常在首次执行时发生，因此先用真实训练路径 warmup，再单独统计稳态耗时。

**实现**:（示意）

```python
# compile bundle 打开后，分别包装语言和视觉的 block 模块
vlm = model.core.vlm.model
block_groups = [vlm.language_model.layers]
if vlm.visual is not None:
    block_groups.append(vlm.visual.blocks)
for blocks in block_groups:
    for name, block in blocks.named_children():
        blocks.register_module(name, torch.compile(block, fullgraph=True, dynamic=True))
# 生产实现还安装 checkpoint hook，保持编译前后的权重键兼容

# warmup 示例用于非 PP、非 sequence packing 路径，正式训练复用同一 batch
# 各 rank 使用正式训练的 dtype、autocast 和 loss 路径
# training_loss 表示训练中已有的 loss 计算函数
model.train()
with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
    warmup_loss = training_loss(model, warmup_batch)
    warmup_loss.backward()
model.zero_grad(set_to_none=True)  # 不执行 optimizer.step()
```

编译后应检查 graph break 和重编译日志，确认目标 block 已成功编译。编译可能改变浮点运算顺序，loss 不一定与 eager 逐位一致，需要做数值一致性和模型质量验证（见 [06 章第 1 项](06_Optimization_Validation_cn.md)）。

**实验数据**:(内部数据供参考)

| 配置与计时口径 | eager | compiled | 变化 |
|---|---:|---:|---:|
| 2B co-training，1 节点（dp_shard 8），两组均用 FA3，真实 wall clock s/step | 1.580 | 1.175 | −26%（1.34 倍） |
| 2B S2 b4，Alpamayo1，16 节点，campaign 口径：均值 s/step（括号内为排除 stall 后的 forward/backward 中位数） | 2.472 (1.524) | 2.281 (1.390) | −8%（−9%） |

说明:

- 收益在 launch / 带宽受限的场景最大（小的每卡 batch、小操作多、完整反向）；当大 matmul 或集合通信主导，或 backbone 冻结时，收益缩小到几个百分点。
- 单节点对照的计时窗口不同：eager 为 step 20–500，compiled 为 step 20–50。
- 编译会增加首次运行和重新编译时的启动开销，长时间训练更容易抵消这部分成本；评估时应同时考虑启动时间和稳态每步耗时。
- 先在单节点上固定 attention kernel，对比 eager 与 compiled，并检查重编译日志，再扩展到多节点。

**适用场景**：按 [05 章第 5、10 项](05_Efficiency_Measurement_cn.md) 观察到设备利用率较高、MFU 偏低，且 profiler 显示许多短 kernel 和 launch 间隙。固定 attention 后端对比，按第 2 项量稳态 `wall clock`，另记编译启动耗时。

---

## 3. 使用 compile bundle: 适配变长输入，支持模型编译

**思路**:

![编译器眼中的前向，两行示意。改动前：变化的序列长度、每个 batch 现算的 attention mask、forward 里的 host 往返、数据相关的 selector 四处破坏编译（回退 eager，或每个新 shape 都重编译）。改动后：compile bundle 把序列 pad 到 tile 的倍数、按 block 编译并固定一个 attention 后端、把 selector 标成 eager，在 warm-up 时编译一次；32B 在 32 节点上 5.60 → 3.30 s/iter。](assets/03_making_the_compiler_work_on_variable_length_inputs.png)

视觉-语言模型每个 batch 的序列长度可能不同，forward 中还可能根据张量内容执行不同的 Python 分支，或把数据取回 CPU 处理。这些操作会让编译器难以连续优化整段计算，导致编译失败、部分代码继续用 eager 执行，或频繁重新编译。

compile bundle 就是为此配套的一组改动：**把适合编译的计算整理好，把不适合的部分留在编译区域外**。具体做法包括按 block 编译、固定 attention 后端、把序列长度补齐到合适的倍数，以及将第一项“根据 labels 选出需要计算 loss 的隐藏表示”这一步留在编译区域外，用 eager 执行。训练前再做 warmup，提前触发编译，减少正式训练中的编译等待。

**实现**:（示意）

```yaml
# 启动器在导入模型包前读取 compile_bundle，因为 patch 在导入时缓存
cosmos_rl:
  train:
    compile: true  # 编译 transformer block
  custom:
    compile_bundle: true  # 启用配套 patch 和 warmup
```

**实验数据**:(内部数据供参考)

实验配置：32B 模型，32 节点 H100，TP4 / FSDP4，fp32 master weights；耗时采用 trainer 的 `iteration time`。

| 指标 | 基线 | bundle + cuDNN attention | 变化 |
|---|---:|---:|---:|
| `iteration time` | 5.60 s | 3.30 s | 1.70 倍加速 |
| OFU（见 [05 章第 5 项](05_Efficiency_Measurement_cn.md)） | 17.3% | 24.8% | +7.5 个百分点 |

说明:

- cuDNN attention 是一种 attention 计算后端。表中收益来自 compile bundle 与 cuDNN attention 的组合，不能单独归因于 bundle。
- 在 2B 生产配方上进行了 10,000 步验证，loss 和轨迹误差指标与未适配基线的差异均在容差内。
- 前向和反向也与原始实现做了数值对比：fp32 下语言模型结果逐位一致，视觉部分的差异在浮点误差范围内。

**适用场景**：按 [05 章第 3、10 项](05_Efficiency_Measurement_cn.md) 定位到 forward 的 Python 或 launch 开销，且编译日志显示变长输入、数据相关分支等阻碍了图捕获。调整后同时比较启动耗时和稳态 `wall clock`。

---

## 4. 输入长度优化：缩短固定 padding，减少无效 token 计算

**思路**:

![输入长度优化：缩短固定 padding，减少无效 token 计算](assets/03_static_128_aligned_sequence_padding.png)

S2 expert 的原训练配置在 collate 时把样本补到 6,144 token，让各个 batch 的序列长度保持一致。固定长度设得越大，短样本需要补的 token 就越多。

先用实际训练的数据处理流程生成样本，统计 collate 补齐或截断前的 token 数。取实测最大值，向上取整到后端要求的对齐倍数。本例最长为 4,811 token，按 128 对齐后设为 4,864。

**实现**（按原实验 Cosmos-RL 路径简化）

```python
# 1. 训练前统计 collate 前的样本长度，覆盖当前数据混合中的多个 batch
# 更换数据混合、处理器、分辨率或 packing 规则后，重新统计长度并验证截断与模型质量
# 样本长度差异较大时，也应比较动态 padding 或分桶方案
observed_max_length = max(
    len(sample["tokenized_data"]["input_ids"]) for sample in processed_samples
)  # 本例为 4811
alignment = 128  # 按实际后端选择对齐粒度
fixed_length = ((observed_max_length + alignment - 1) // alignment) * alignment  # 4864

# 2. 在构造 data_packer 前，同时配置目标长度和固定 padding 开关
# 只设置 model_max_length 不会启用固定 padding
# 固定长度输入可搭配 torch.compile(dynamic=True) 或 torch.compile(dynamic=False)
cfg.cosmos_rl.policy.model_max_length = fixed_length
cfg.data.train.data_packer.pad_to_fixed_length = True

# 3. 启动器按上面的配置初始化 packer 后，trainer 处理当前 batch
# raw_batch 包含已处理、尚未 collate 的样本
# 开关打开时返回固定长度，关闭时返回当前 batch 的最长样本长度
model_max_length = cfg.cosmos_rl.policy.model_max_length
max_len = min(model_max_length, data_packer.sft_compute_max_len(raw_batch))

# 4. collate 补齐短样本，过长样本从右侧截断
# 当前 packer 会在截断涉及受监督 token 时抛出异常
batch = data_packer.sft_collate_fn(raw_batch, computed_max_len=max_len)
```

**实验数据**:（内部数据供参考）

| 配置 | 固定长度（token） | 实测最长样本（token） | 最长样本补齐量（token） | 每样本槽位变化 |
|---|---:|---:|---:|---|
| S2（仅训练 expert） | 4,864 | 4,811 | 53 | 从 6,144 降到 4,864，减少 1,280 个 |

S2 实验只报告了输入槽位的变化，未单独测量调整固定长度后的 step 耗时。

**适用场景**：已使用固定 padding，且实测最长样本明显短于设定长度。如果编译日志显示序列长度变化触发了重编译，也可试用固定长度。按 [05 章第 2 项](05_Efficiency_Measurement_cn.md) 量稳态 `wall clock`，另记启动耗时，判断减少的编译时间能否抵消额外 padding 的开销。

---

## 5. 排查 `torch.compile` 重编译，缩短启动和重启时间

**思路**:

![共享层图变体从 8 个减到 1 个，单节点启动耗时从 580 s 降到 280 s。](assets/03_compiling_a_shared_layer_once_guard_hygiene.png)

开启 `torch.compile` 后，同一个函数可能被重复编译。编译器用 guard 检查当前调用能否复用已编译的图。比如，相同结构的层调用同一个函数，但函数里的分支依赖层编号，不同层就可能触发重编译。

先读日志找出触发条件，再改对应的代码。本实验把依赖层编号的操作移出共享编译区，让无轨迹 batch 的占位输入与普通 batch 使用相同结构，并对触发 stride guard 的输入统一布局。

**排查方法**（通过现有训练启动器运行）

```bash
# 1. 用原训练配置短跑，记录重编译日志
TORCH_LOGS=recompiles python TRAIN_ENTRY.py --config CONFIG_PATH > compile.log 2>&1

# 2. 找到重编译的函数和源码位置，再读后面的 guard failure 定位原因
grep -n -A 6 'Recompiling function' compile.log

# 3. 修改后用相同配置复测，按 rank 对照同一个函数的重编译次数
# 同时检查启动耗时、稳态耗时，以及输出和梯度是否保持一致
```

参见 [PyTorch 重编译排查文档](https://docs.pytorch.org/docs/2.8/torch.compiler_troubleshooting.html#dealing-with-recompilations)。

**实验数据**:（内部数据供参考）

2B co-training，28 层共享一个编译单元。表中耗时来自同日的 500 步对照。启动耗时从首条日志计到 step 20，包含编译和前期训练。

| 指标 | 基线 | 整理后 |
|---|---:|---:|
| 每 rank 的共享层图变体 | 8 | 1 |
| 1 节点启动到 step 20 | 572 s | 280 s（−51.0%） |
| 16 节点启动到 step 20 | 1,120 s | 317 s（−71.7%） |

说明:

- 图中单节点的 580 → 280 s 来自逐项排查实验。表中的 572 → 280 s 来自另一组同配置的单节点对照。
- 收益主要在启动阶段。单节点从 step 20 到最后一条 step 日志的平均 `wall clock` 从 1.179 降到 1.167 s/step，原实验认为差异在噪声内。
- 一张图不是所有模型的目标。确有不同执行语义的输入可以保留不同图；应减少无意义变体，而非删除必要 guard。

**适用场景**：启动或恢复后的前几步明显偏慢，或稳态中偶发慢 step。启动耗时按每个 segment 单独计量，例如从首条日志到该段第 20 个训练 step。稳态按 [05 章第 2、6 项](05_Efficiency_Measurement_cn.md) 看 `wall clock` 和逐步 `iteration time`，再把慢 step 的时间戳与对应 rank 的 `recompiles` 日志对照，确认是否由 guard 失败触发重编译。

---

## 6. 变长 attention：跳过 padding 计算

**思路**:

![变长 attention 对比图：稠密路径处理补齐后的序列与 mask，变长路径只向 kernel 传有效 token 和累计序列长度。](assets/03_attention_kernels_for_variable_length_inputs.png)

假设样本 A 有 3 个 token，样本 B 有 5 个。原来的稠密 attention 把两条序列都补到 5 个位置，共处理 10 个位置。变长 attention 只接收 8 个有效位置，并用 `cu_seqlens = [0, 3, 8]` 标出边界。前 3 个位置属于 A，后 5 个属于 B，kernel 按这两个范围分别算 attention。

同一个 batch 在各层的有效位置和序列边界都相同，所以在进入编译区域前算一次，各层直接复用。这样就省去了每层的稠密 mask 构造，也能避免把按 batch 内容查找有效位置的操作编进每层。

变长 attention 的接口定义怎么传 token 和序列边界，FA2 和 FA3 是两种计算 kernel。FA2 的 CUDA 实现支持 Ampere、Ada 和 Hopper（如 A100、RTX 4090、H100）。FA3 的 CUDA 实现面向 Hopper（如 H100、H800），要求 CUDA 12.3 或更高。参见 [FlashAttention 官方硬件要求](https://github.com/Dao-AILab/flash-attention#flashattention-3-beta-release)。

**实现**（FA2 实验的语言自注意力路径，省略模型构造）

```python
# 输入布局确定后，在编译区域外每个 batch 准备一次元数据
# 原辅助函数从 tokenized_data["attention_mask"] 取有效行索引和累计序列长度
_prepare_alpax_flash_attention_metadata(tokenized_data)
indices = tokenized_data["alpax_fa_indices"]
batch_size, sequence_length = tokenized_data["attention_mask"].shape

# q 和 k 已应用位置编码，q/k/v 均已打平为 [B * L, heads, head_dim]
# 本例是等长 Q/K/V 的语言自注意力，按同一组索引取出真实 token
q, k, v = (x.index_select(0, indices) for x in (q, k, v))

# flash_varlen_fn 是编译前加载的 FA2 kernel，按累计长度切分样本
output = flash_varlen_fn(
    q, k, v,
    cu_seqlens_q=tokenized_data["cu_seq_lens_q"],
    cu_seqlens_k=tokenized_data["cu_seq_lens_k"],
    max_seqlen_q=tokenized_data["max_length_q"],
    max_seqlen_k=tokenized_data["max_length_k"],
    dropout_p=dropout,
    softmax_scale=scaling,
    causal=module.is_causal,
)

# 写回有效 token 的原位置，padding 位置保持为零
padded = output.new_zeros((batch_size * sequence_length, *output.shape[1:]))
output = padded.index_copy(0, indices, output)
output = output.view(batch_size, sequence_length, *output.shape[1:])
```

**实验数据**:（内部数据供参考）

PyTorch 2.8，两组均开启编译，使用 4 个八卡节点跑 1,000 步。输入相同，`wall clock` 取 step 21–1,000 的端到端均值，排除 requeue 间隙。

| 配置 | 稠密 mask attention | 变长 attention |
|---|---:|---:|
| 8B，FSDP8，每 GPU batch 2 | 2.379 s/step | 2.007 s/step（−15.6%） |
| 32B，FSDP16，每 GPU batch 2 | 6.482 s/step | 5.604 s/step（−13.5%） |

这组实验的稠密 mask 路径用 cuDNN SDPA，动态 padding 按 128 对齐。变长路径用 FA2，动态 padding 按 8 对齐。表中耗时反映的是整条路径切换的效果。

**适用场景**：样本长度差异大，且 [05 章第 1、3 项](05_Efficiency_Measurement_cn.md) 的逐 rank 遥测显示 `arrival` 正常、forward 耗时偏高。再按 [05 章第 10 项](05_Efficiency_Measurement_cn.md) 看 profiler，确认 attention 或 mask 构造占比较高，并核对实际运行的 kernel。模型的注意力规则能由变长接口表达时，再按 [06 章第 1 项](06_Optimization_Validation_cn.md) 验证数值一致性。

---

<a id="backward-nan-oom"></a>

## 7. 反向重算与显存分配：修复梯度 NaN 和 GPU OOM

**思路**：

一次训练任务反复重启时，前向 loss 正常，但反向梯度总在同样的 step 出现 NaN。该任务还遇到了 attention kernel 申请显存失败。这两个现象需要分别定位。

![上图对比共享权重的梯度写入与通信时序，下图对比 attention kernel 申请显存时缓存页的占用。](assets/03_non_reentrant_activation_checkpointing_and_an_allocator_that.png)

图中上半部分示意梯度写入顺序，下半部分示意显存分配。显存条的长度用于示意，实验只报告了故障时约 99% 的 reserved 占比。

- **反向梯度 NaN**：activation checkpointing 在 backward 时重算部分前向。这个案例中，token embedding 与 `lm_head` 共享权重。重入式重算使第二份梯度写入时，第一次梯度通信还在进行。改用非重入模式（`use_reentrant=False`）后，两份梯度在这次通信前就都已写入。
- **attention kernel OOM**：`allocated` 是 PyTorch 活跃张量占用，`reserved` 还包含分配器留着复用的空间。案例中 `reserved` 接近设备显存的 99%，attention kernel 直接向 CUDA 申请显存失败。如果是 batch 或序列长度变化造成的碎片，可测试 `expandable_segments`。它让分配段按需增长，减少难以复用的小块空闲显存。[PyTorch CUDA 内存管理文档](https://docs.pytorch.org/docs/2.8/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)

**补充：loss 数值稳定性。** 计算 Z-loss（约束 softmax 归一化项的附加损失）时，先沿词表维度做 `logsumexp`，再把每个 token 归约得到的一个值转成 FP32，避免为整块 logits 创建 FP32 副本。Logit cap（词表分数的软限幅）则在计算交叉熵前，用 `tanh` 把分数平滑限制在设定范围内。

**实现示例**

```python
import os

# 在新进程初始化 CUDA 前设置默认值，已有显式配置优先。
# 混合训练和推理时，先检查与 vLLM sleep mode 等内存配置的兼容性。
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# VLM 和分类模型共用此配置，避免依赖 Transformers 版本的默认行为。
GRADIENT_CHECKPOINTING_KWARGS = {"use_reentrant": False}

# 创建模型后，启用 checkpointing 时传入配置。model 指 VLM 或分类模型。
model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs=dict(GRADIENT_CHECKPOINTING_KWARGS)
)
```

**实验数据**（内部数据供参考）

两项改动一起启用后，训练通过了原先失败的窗口，梯度未再出现 NaN，loss 回到预期范围，attention kernel 也未再报 OOM。离线单测确认两种模型都启用了非重入 checkpointing。

**适用场景**：固定步重复出现非有限梯度时，按 [05 章第 7 项](05_Efficiency_Measurement_cn.md) 保留现场，检查 checkpointing 模式和共享权重。遇到 OOM 时，先按 [04 章第 2 项](04_Distributed_Training_Parallelism_and_Optimization_cn.md) 判断状态显存是否足够，再用 [05 章的显存排查步骤](05_Efficiency_Measurement_cn.md#11-gpu-%E6%98%BE%E5%AD%98%E6%8E%92%E6%9F%A5%E5%8C%BA%E5%88%86-allocatedreserved-%E5%92%8C%E8%AE%BE%E5%A4%87%E6%80%BB%E7%94%A8%E9%87%8F) 定位失败的申请。

---

## 8. Image encoder：复用相同 patch 网格的插值和 RoPE 数据，减少重复计算

**思路**

固定相机配置下，多张图像往往有相同的 patch 网格。旧流程中，image encoder 每次前向都逐图重建位置嵌入的插值索引、权重和 RoPE 表。改后，image encoder 每次前向只把网格信息拷到 CPU 一次，再按网格查缓存。插值索引和权重按网格的高和宽 `(h, w)` 缓存，RoPE 的 cos/sin 表按 `(t, h, w)` 缓存。可训练的位置嵌入权重仍在每次前向读取。判断依据是每张图的 patch 网格 `(t, h, w)`。整批网格都相同时，只组装一次可学习的位置嵌入，再广播到整批；网格不同时，按各自的网格查缓存。

![上方逐图读取网格并重建位置表，下方一次拷贝网格后复用插值索引、权重和 RoPE 表。](assets/03_grid_keyed_caches_for_vision_position_embeddings_and_rotary_.png)

**实现**

改动前:
```python
pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
hidden_states = hidden_states + pos_embeds
rotary_pos_emb = self.rot_pos_emb(grid_thw)
```

改动后:
```python
# 缓存按网格、device 和 dtype 区分。位置嵌入仍从当前参数读取。
grid_thw_cpu = grid_thw.cpu()
# 比较每张图的 (t, h, w) 与第一张图的网格。
image_shapes, uniform_thw = _analyze_grid_thw_cpu(grid_thw_cpu)
position_embeddings = _rotary_pos_embed(self, image_shapes)
# 整批同网格时组装一次并广播；混合网格时按各自网格查缓存。
hidden_states = _add_learned_pos_embed(self, hidden_states, image_shapes, uniform_thw)
```

原测试中，前向输出与参考实现一致。同网格广播会改变位置嵌入权重的梯度累加顺序。

**实验数据**（内部数据供参考）

2B 阶段一、batch 4、4 节点对照中，按逐 rank 指标统计，平均每步耗时从 **1.409 降到 1.311 s（−7.0%）**。

**适用场景** image encoder 反复处理相同的 patch 网格，且 [05 章第 10 项](05_Efficiency_Measurement_cn.md) 的 profiler 显示逐图位置计算或 GPU→CPU 同步占时。

---

## 9. 只训练 action expert 时跳过 VLM 的 `lm_head`，降低显存峰值

**思路**

在 Alpamayo 阶段二，冻结 VLM、只训练轨迹 expert（AE）时，无需生成文字。AE 只用 VLM 输出的 KV cache 和 RoPE 位置数据来预测车辆轨迹。改后直接调用 VLM backbone，跳过旧流程的 `lm_head` 词表投影，拿到 AE 所需的数据后即可释放最后一层的隐藏状态。

![冻结的 backbone 仍提供 KV cache 和 RoPE 数据，跳过词表投影后每 GPU 峰值显存从 40.56 降至 37.50 GiB。](assets/03_skip_the_frozen_language_model_head_in_stage_2.png)

图里橙色是省掉的词表投影和 logits。第 1 项是只在有监督的位置生成 logits，这里是冻结 VLM、只训练 expert 时完全跳过词表投影。

**实现**（阶段二、冻结 VLM 的路径）

改动前:
```python
# 外层 VLM 会执行 lm_head，并返回 expert 用不到的词表 logits。
with torch.no_grad():
    vlm_outputs = self.vlm(**tokenized_data, use_cache=True)
```

改动后:
```python
# 内层 backbone 保留 KV cache 和 RoPE 数据。
with torch.no_grad():
    vlm_outputs = self.vlm.model(**tokenized_data, use_cache=True)
    # 用字典赋值，同时清除 ModelOutput 的字典条目和对象属性。
    vlm_outputs["last_hidden_state"] = None
```

只训练 expert 且 VLM 冻结时自动使用这条路径。阶段一和联合训练继续调用外层 VLM。该路径要求 PP 和 CP 的并行度均为 1。

**实验数据**（内部数据供参考）

| 指标 | 改动前：运行 `lm_head`，计算词表分数 | 改动后：直接使用 VLM backbone，跳过 `lm_head` |
|---|---:|---:|
| 每 GPU 峰值设备显存（NVML） | 40.56 GiB | 37.50 GiB（−7.5%） |
| 前向和反向平均耗时 | 2.482 s | 2.463 s（−0.8%） |

32B 阶段二，单节点 FSDP8、batch 2，两组均用 eager，只调整是否跳过 `lm_head`。每 GPU 峰值设备显存降低 3.06 GiB。冻结的 backbone 仍要运行，前后向耗时仅小幅下降。

**适用场景** 只训练 AE，且冻结的 VLM 只需提供 KV cache 和位置数据。按 [05 章第 10 项](05_Efficiency_Measurement_cn.md) 采集显存 trace，确认词表 logits 的开销。改动后对比 AE 的输出、loss 和梯度。

---

## 10. 前向计算顺序：逐层融合 backbone 和 action expert，省去整套 KV cache 交接

**思路**

原来 backbone 先跑完所有层，保存每层的 KV cache。裁出 action expert 需要的上下文后，expert 再单独跑一遍。Alpamayo3 的融合路径保留两路各自的层和权重，把两段先后执行的前向改成在同一个循环里逐层一起跑。这样 expert 在当前层就能读取 backbone 的上下文 K/V，同一层的两路计算可以一起做激活重算，也支持变长序列拼接和 expert 的张量并行。

第 9 项省掉的是 `lm_head` 的词表投影，backbone 和 expert 仍通过 KV cache 交接。这里改的是两者的执行顺序。

**实现**（以冻结 backbone、只训练 expert 的路径为例，省略输入准备和 loss）

逐层融合也支持 backbone 和 expert 联合训练。

改动前:
```python
# backbone 先完整运行，裁出 expert 可见的上下文。
with torch.no_grad():
    vlm_outputs = self.vlm.model(**tokenized_data, use_cache=True)
vlm_outputs.past_key_values.crop(prefix_end)
cache_attention_mask = tokenized_data["attention_mask"][:, :prefix_end]
expert_outputs = self.expert(
    traj_data=traj_data,
    vlm_outputs=vlm_outputs,
    cache_attention_mask=cache_attention_mask,
)
```

改动后:
```python
vlm_stream, vlm_context = self._build_vlm_stream(tokenized_data, frozen=True)
expert_stream, future_traj_data = self._build_expert_stream(
    traj_data, traj_rows, tokenized_data["input_ids"], vlm_context
)
# 同一层先计算两路 Q/K/V。expert 用本层的 backbone 前缀和自己的 K/V。
outputs = run_mot_layers(
    [vlm_stream, expert_stream],
    fused_layers=self._fused_mot_layers,
    attn_impl=self._mot_attn_impl,
)
```

**实验数据**（内部数据供参考）

单节点 FSDP8 对照，耗时为原实验记录的中位数。

| 配置 | 原有路径 | 逐层融合路径 |
|---|---:|---:|
| 阶段一，开启编译 | 2.30 s | 1.82 s（1.26 倍） |
| 阶段二 | 1.39 s | 1.19 s（1.17 倍） |

阶段一对照只运行 backbone。阶段二对应上面的两路融合流程。

**适用场景** backbone 和 expert 通过 KV cache 分两段执行，且这条交接路径限制了激活重算、序列拼接或 expert 张量并行。改动后用固定输入对照两条路径的输出和梯度，再测训练耗时。
