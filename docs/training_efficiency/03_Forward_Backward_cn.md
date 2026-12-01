## Summary
优化项持续更新:
1. 只在被监督位置算 logits: 先选行再投影,省掉稠密的 `[B, L, V]` logits
2. 用 `torch.compile` 编译 transformer block: 融合 kernel,减少 launch
3. 让编译器支持变长输入(compile bundle): 用一组针对性的 patch,把图和 shape 稳定下来

---

## 1. 只在被监督位置算 logits: 先选行再投影,省掉稠密的 `[B, L, V]` logits

**思路**:

![改动前：最终 hidden state 全部经过 lm_head，得到一块 7.13 GiB 的稠密 logits（橙色），之后才只挑出约 3% 的行算 loss。改动后：先把被监督的 3,823 / 119,572 行 gather 出来（蓝色），lm_head 只投影一个很小的 [N, V] 张量；右侧是 2B 的 peak allocated 显存从 26.91 GiB 降到 13.94 GiB。](assets/03_project_logits_only_at_supervised_positions.png)

SFT 训练时，所有 token 都要经过 transformer，得到各自的隐藏表示（hidden state）。`lm_head` 再把隐藏表示转换成 **logits，即词表中每个候选 token 的原始分数**，用来预测下一个 token，并与正确答案计算 loss。

但并非每个 token 都需要计算 loss。例如在问答训练中，问题用于提供上下文，只有回答中的 token 需要计算 loss。原来的实现仍为所有位置生成完整的词表分数，最后才挑出需要计算 loss 的部分：词表有 155,776 个 token、batch 为 4、每条序列长 6,144 时，仅 bf16 logits 就占 **7.13 GiB**，还没算梯度和反向中间量。在另一个真实的 2B global step 中，119,572 个位置只有 3,823 个需要监督，约占 3%。大量分数生成后并未用于 loss，却占用了显存，限制了 batch size 和训练配置的选择。

优化如图所示：**先选出需要计算 loss 的预测位置，再通过 `lm_head` 生成词表分数**，避免为其他位置生成无用的 logits。所有 token 仍参与 transformer 的上下文计算，只减少最后的词表投影。

**实现**:

改动前：
```python
logits = lm_head(hidden)                              # [B, L, V],7+ GiB
loss = F.cross_entropy(logits[:, :-1][mask], labels[:, 1:][mask])
```

改动后（示意）：
```python
mask = labels[:, 1:] != IGNORE_INDEX                  # 位置 t 预测 token t+1
rows = hidden[:, :-1][mask]                           # [N, H],只取被监督的行
supervised_logits = lm_head(rows)                     # [N, V]
loss = F.cross_entropy(supervised_logits, labels[:, 1:][mask])
```

几个让改动保持局部的细节：
- 选行挂在 head 的 forward pre-hook 上，外层 model 调用和 sharding 边界都不变；
- 分片（sharded）的输入先转成 replicated 再做数据相关的 gather；
- 所有 loss 项（trajectory token、其它监督 token）都从同一份紧凑 logits 算；
- 选行逻辑放在 `torch.compiler.disable` 下，block 级编译照常进行，gather 和 head 保持 eager；
- 某个 loss 类别在本 batch 没有 target 时，返回一个“与计算图相连的 0”，保证分布式 hook 仍会触发。

**实验数据**:(内部数据供参考)

同 seed 配对。2B（FSDP8，固定 batch，1,000 步）：

| 配置 | 指标 | 改动前 | 改动后 | 变化 |
|---|---|---:|---:|---:|
| 2B | peak allocated | 26.91 GiB | 13.94 GiB | −48.2% |
| 2B | NVML 设备显存峰值 | 77.44 GiB | 31.75 GiB | −59.0% |
| 2B | 真实 tokens/s | 42.88k | 44.62k | +4.1% |
| 2B | forward / backward 中位数 | 2.173 s | 2.092 s | −3.7% |

说明:
- 设备显存降低的 45.7 GiB 并不只是“一个 7 GiB 张量”的功劳：拆解后，约 38 GiB 是变长稠密 logits 造成的 allocator cache 与碎片，至少 6.32 GiB 是 head 输出本身。

**适用场景**:只用部分位置的 logits 计算 loss、且不需要完整 `[B, L, V]` 输出的 SFT 训练。需要监督的位置越少，节省的投影和显存越多；本实现用于非 expert 的 SFT 路径，直接调用 head 的代码需适配紧凑输出。

---

## 2. 用 `torch.compile` 编译 transformer block: 融合 kernel,减少 launch

**思路**:

![单个 transformer block 的 kernel 流示意。eager：12 个独立 launch 的 kernel，matmul / attention（蓝色）之间夹着小的 element-wise kernel（橙色）；compiled：同样的 matmul，小 kernel 被融合成 6 个蓝色 kernel；右侧是一节点的实测：1.580 → 1.175 s/step，峰值显存 29.5 → 26.4 GiB。](assets/03_compiling_the_transformer_blocks_fused_kernels_fewer_launche.png)

transformer 除了大矩阵乘法，还有 norm、激活、残差等许多小操作。eager 模式下，这些操作往往分别启动 GPU kernel，反复读写显存，并消耗 CPU 的 kernel 发射时间。每卡 batch 较小时，这些开销尤其明显，可能出现**设备利用率很高、MFU 却很低**的情况（MFU 见 [05 章第 5 项](05_Measurement_cn.md)）。

`torch.compile` 可以把多个小操作融合，减少 kernel 启动和中间张量的显存读写，也能优化反向计算。前提是相关代码能被编译器捕获；数据相关的 Python 分支、读取张量值，以及输入形状变化，都可能导致编译失败、回退或重复编译。`dynamic=True` 可帮助处理变化的输入长度，但仍需检查重编译日志。

这里采用**按 transformer block 编译**，控制每个编译区域的范围；内部实验中，直接编译整个模型 forward 反而使 `iteration time` 变为原来的约 1.45 倍。编译通常在首次执行时发生，因此要先做 warmup，让编译开销与稳态训练计时分开。

**实现**:（示意）

```python
# 每个 transformer block 单独编译;visual 与 language 两部分都要做
for i, block in enumerate(model.layers):
    model.layers[i] = torch.compile(block, fullgraph=True, dynamic=True)

# 训练 step 1 之前跑一遍 warm-up,把 trace + codegen 的开销挪出逐 step 计时
with torch.no_grad():
    model(warmup_batch)
```

编译后应检查 graph break 和重编译日志，确认目标 block 已成功编译。编译可能改变浮点运算顺序，loss 不一定与 eager 逐位一致，需要做数值一致性和模型质量验证（见 [06 章第 2 项](06_Methodology_cn.md)）。

**实验数据**:(内部数据供参考)

| 配置与计时口径 | eager | compiled | 变化 |
|---|---:|---:|---:|
| 2B co-training，1 节点（dp_shard 8），两组均用 FA3，真实 wall clock s/step | 1.580 | 1.175 | −26%（1.34 倍） |
| 2B S2 b4，Alpamayo1，16 节点，campaign 口径：均值 s/step（括号内为无严重 stall 的 forward/backward 中位数） | 2.472 (1.524) | 2.281 (1.390) | −8%（−9%） |

说明:
- 收益在 launch / 带宽受限的场景最大（小的每卡 batch、小操作多、完整反向）；当大 matmul 或集合通信主导，或 backbone 冻结时，收益缩小到几个百分点。
- 编译会增加首次运行和重新编译时的启动开销，长时间训练更容易抵消这部分成本；评估时应同时考虑启动时间和稳态每步耗时。
- 先在单节点上固定 attention kernel，对比 eager 与 compiled，并检查重编译日志，再扩展到多节点。

**适用场景**:前向由大量小操作构成（相对 matmul）、训练步数远多于 warm-up 的代价（几千步而不是几百步）、shape 能被稳定下来。

---

## 3. 让编译器支持变长输入(compile bundle): 用一组针对性的 patch,把图和 shape 稳定下来

**思路**:

![编译器眼中的前向，两行示意。改动前：变化的序列长度、每个 batch 现算的 attention mask、forward 里的 host 往返、数据相关的 selector 四处破坏编译（回退 eager，或每个新 shape 都重编译）。改动后：compile bundle 把序列 pad 到 tile 的倍数、按 block 编译并固定一个 attention 后端、把 selector 标成 eager，在 warm-up 时编译一次；32B 在 32 节点上 5.60 → 3.30 s/iter。](assets/03_making_the_compiler_work_on_variable_length_inputs.png)

视觉-语言模型每个 batch 的序列长度可能不同，forward 中还可能根据张量内容执行不同的 Python 分支，或把数据取回 CPU 处理。这些操作会让编译器难以连续优化整段计算，导致编译失败、部分代码继续用 eager 执行，或频繁重新编译。

compile bundle 就是为此配套的一组改动：**把适合编译的计算整理好，把不适合的部分留在编译区域外**。具体做法包括按 block 编译、固定 attention 后端、把序列长度补齐到合适的倍数，以及将第一项“根据 labels 选出需要计算 loss 的隐藏表示”这一步留在编译区域外，用 eager 执行。训练前再做 warmup，提前触发编译，减少正式训练中的编译等待。

**实现**:（示意）

```python
# 两个开关必须同时打开:模块 wrap 与运行时 patch
# patch 在 import 时缓存,所以开关要在 import 模型包之前读取
cfg.train.compile = True
cfg.custom.compile_bundle = True

# 数据相关的部分显式留在编译区域之外
@torch.compiler.disable
def select_supervised_rows(hidden, labels):
    ...
```

`compile` 负责开启编译，bundle 负责配套适配，本实现需要两者同时开启。

**实验数据**:(内部数据供参考)

实验配置：32B 模型，32 节点 H100，TP4 / FSDP4，fp32 master weights；耗时采用 trainer 的 `iteration time`。

| 指标 | 基线 | bundle + cuDNN attention | 变化 |
|---|---:|---:|---:|
| `iteration time` | 5.60 s | 3.30 s | 1.70 倍加速 |
| OFU（见 [05 章第 5 项](05_Measurement_cn.md)） | 17.3% | 24.8% | +7.5 个百分点 |

说明:

- cuDNN attention 是一种 attention 计算后端。表中收益来自 compile bundle 与 cuDNN attention 的组合，不能单独归因于 bundle。
- 在 2B 生产配方上进行了 10,000 步验证，loss 和轨迹误差指标与未适配基线的差异均在容差内。
- 前向和反向也与原始实现做了数值对比：fp32 下语言模型结果逐位一致，视觉部分的差异在浮点误差范围内。

**适用场景**:前向包含大量小算子，Python 和 kernel launch 开销明显，且输入形状能被编译器有效处理。评估时应同时考虑 warmup 成本和稳态训练收益。
