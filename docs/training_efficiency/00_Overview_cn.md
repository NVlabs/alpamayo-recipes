## 优化方向


```
[01 数据加载 Data Loading] ──CPU──► [02 数据传输与训练步开销 Data Transfer and Step Overhead] ──H2D(CPU→GPU)──► [03 前向反向 Forward & Backward] ──GPU──► [04 分布式训练并行配置与优化 Distributed Training Parallelism and Optimization]
```

- **01 数据加载**:数据初始化 → 视频解码 → 图像预处理 → worker 资源管理
- **02 数据传输与训练步开销**:GC 冻结 / pinned memory / 异步 H2D / H2D 与 collate 重叠 / 指标与控制信号通信
- **03 前向反向**:前向反向 / attention kernel / 编译器
- **04 分布式训练并行配置与优化**:并行方法与配置 / FSDP 显存估算 / 通信重叠 / 梯度同步与参数管理

另外两类是基础设施:

- **05 训练效率监控**(贯穿 01-04):per-rank telemetry、CUDA-event 分解、MFU/HFU/OFU、固定参照跑的 regression bands — 回答"怎么知道哪一段慢"
- **06 优化验证**(贯穿 01-04):kernel 生效与数值检查、从微基准到完整训练的性能对照、输入一致性与模型质量验证 — 回答"怎么证明一个改动真的生效、且没有破坏正确性"




## 补充说明: 命名

**Stall**

一个训练 step 里,最慢的那个 rank(GPU)要等数据等多久。

- severe stall:某个 step 里,各个 rank 准备好数据的时间差 > 2 秒——意味着有个 rank(数据没准备好)让其它所有 rank(GPU)干等超过 2 秒,这 2 秒 GPU 完全在空转,是纯粹的浪费
- stall 负担(stall burden):衡量的是"这种严重卡顿在所有 step 里占的比例有多高",比如"9.1%(89/980 steps)"就是这个意思——980 个训练 step 里,有 89 个 step 撞上了 severe stall

**S1 / S2**

Alpamayo 训练流程里的两个训练阶段。

- S1(Stage 1):全量 SFT 训练,训练整个模型(包括 backbone)
- S2(Stage 2):专家头训练,backbone 冻结不动,只训练一个小的 expert 模块

S1/S2 计算量差别很大——S2 每步计算量小,CPU 侧的固定开销(worker 解码、内存分配等)在总 step 时间里占比更显眼,更容易暴露出数据侧瓶颈;两者的最优 worker 数/batch size 等配置也不一样,所以文档里的优化收益通常要分 S1/S2 分别报数字。

---

本目录会持续更新训练优化方法，部分内容还在做梳理,敬请期待。
