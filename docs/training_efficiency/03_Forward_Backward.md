## Summary
Techniques added continuously: covers the forward / backward chain from computing less (logits only at supervised positions, skipping a frozen LM head) → compilation (transformer blocks, variable-length inputs, static padding, guard management) → attention kernels (variable-length FA2 / FA3) → host overhead (RoPE cache) → numerical and memory stability (checkpointing, Z-loss).
1. Project logits only at supervised positions: select rows first and project after, dropping the dense `[B, L, V]` logits
2. Compile transformer blocks with `torch.compile`: fused kernels, fewer launches
3. Make the compiler work on variable-length inputs (compile bundle): a set of targeted patches that stabilize the graph and the shapes

---

## 1. Project logits only at supervised positions: select rows first and project after, dropping the dense `[B, L, V]` logits

**Idea**:

![Before: every final hidden state passes through lm_head into a wide orange dense-logits tensor (7.13 GiB) and only then about 3% of the rows are selected for the loss. After: the 3,823 of 119,572 supervised rows are gathered first (blue) and lm_head projects only a small [N, V] tensor; the right column shows 2B peak allocated memory falling from 26.91 GiB to 13.94 GiB.](assets/03_project_logits_only_at_supervised_positions.png)

During SFT, every token passes through the transformer to produce a hidden state. The `lm_head` converts that hidden state into **logits: raw scores for every token in the vocabulary**, used to predict the next token and compute loss against the target.

Not every token needs a loss. For example, in question-answer training, the question supplies context, while only the tokens in the answer contribute to the loss. The original implementation still generated vocabulary scores at every position and selected the supervised ones afterwards. With a vocabulary of 155,776 tokens, batch size 4 and sequence length 6,144, the bf16 logits alone occupy **7.13 GiB**, before gradients and backward intermediates. In a separate real 2B global step, only 3,823 of 119,572 positions were supervised, about 3%. Most scores were unused by the loss but still consumed memory, limiting batch size and training configurations.

As shown in the figure, **select the prediction positions needed for the loss before applying `lm_head`**, avoiding unused logits at other positions. Every token still participates in the transformer's context computation; only the final vocabulary projection is reduced.

**Implementation**:

Before:
```python
logits = lm_head(hidden)                              # [B, L, V], 7+ GiB
loss = F.cross_entropy(logits[:, :-1][mask], labels[:, 1:][mask])
```

After (sketch):
```python
mask = labels[:, 1:] != IGNORE_INDEX                  # position t predicts token t+1
rows = hidden[:, :-1][mask]                           # [N, H], supervised rows only
supervised_logits = lm_head(rows)                     # [N, V]
loss = F.cross_entropy(supervised_logits, labels[:, 1:][mask])
```

Details that keep the change local:
- the selection rides a forward pre-hook on the head, so the outer model call and its sharding boundary are unchanged;
- sharded inputs are converted to replicated placement for the data-dependent gather;
- every loss term (trajectory tokens, other supervised tokens) is computed from the same compact logits;
- the selector runs under `torch.compiler.disable`, so block-wise compilation continues while the gather and the head stay eager;
- when a loss category has no targets in a batch, that term returns a graph-connected zero so distributed hooks still fire.

**Experiment data**: (internal data, for reference)

Same-seed pairs. 2B (FSDP8, fixed batch, 1,000 steps):

| Setup | Metric | Before | After | Change |
|---|---|---:|---:|---:|
| 2B | peak allocated | 26.91 GiB | 13.94 GiB | −48.2% |
| 2B | peak device memory (NVML) | 77.44 GiB | 31.75 GiB | −59.0% |
| 2B | real tokens/s | 42.88k | 44.62k | +4.1% |
| 2B | median forward / backward | 2.173 s | 2.092 s | −3.7% |

Notes:
- The 45.7 GiB the device-memory peak lost is not one 7 GiB tensor: about 38 GiB was allocator cache and fragmentation left by variable-shape dense logits, and at least 6.32 GiB was the head output itself.

**When to use**: SFT training that computes loss from logits at only some positions and does not need the full `[B, L, V]` output. Fewer supervised positions mean greater projection and memory savings. This implementation targets the non-expert SFT path; direct callers of the head must handle the compact output.

---

## 2. Compile transformer blocks with `torch.compile`: fused kernels, fewer launches

**Idea**:

![Two-row schematic of one transformer block's kernel stream. Eager: twelve separately launched kernels with small element-wise kernels (orange) between the matmul and attention kernels (blue). Compiled: the same matmuls with the small kernels fused into six blue kernels. The right side shows the measured one-node pair: 1.580 → 1.175 s per step, 29.5 → 26.4 GiB peak.](assets/03_compiling_the_transformer_blocks_fused_kernels_fewer_launche.png)

Alongside large matrix multiplications, a transformer has many small operations such as normalization, activations and residual adds. In eager execution, these often launch separate GPU kernels, repeatedly read and write GPU memory, and consume CPU time issuing launches. These costs are especially visible at small per-GPU batch sizes and can produce **high device utilization but low MFU** (see [item 5 of chapter 05](05_Measurement.md)).

`torch.compile` can fuse small operations, reducing kernel launches and memory traffic for intermediate tensors, and can also optimize backward computation. The code must be capturable: data-dependent Python branches, reading tensor values and changing input shapes can cause compilation failures, fallback or recompilation. `dynamic=True` can help with variable input lengths, but recompilation logs still need checking.

Here, compilation is applied **per transformer block** to keep each compiled region manageable. In the internal experiment, compiling the entire model forward instead increased `iteration time` to about 1.45 times the baseline. Compilation normally happens on first execution, so warm up before measuring steady-state training and account for compilation time separately.

**Implementation**: (sketch)

```python
# compile each transformer block as its own unit (both vision and language)
for i, block in enumerate(model.layers):
    model.layers[i] = torch.compile(block, fullgraph=True, dynamic=True)

# warm-up before training step 1: move trace + codegen out of per-step timing
with torch.no_grad():
    model(warmup_batch)
```

After compilation, check graph-break and recompilation logs to confirm that the target blocks compiled successfully. Compilation may change floating-point operation order, so loss need not be bitwise identical to eager execution; validate numerical agreement and model quality (see [item 2 of chapter 06](06_Methodology.md)).

**Experiment data**: (internal data, for reference)

| Setting | Eager | Compiled | Change |
|---|---:|---:|---:|
| 2B co-training, 1 node (dp_shard 8), FA3 in both arms, true wall s/step | 1.580 | 1.175 | −26% (1.34×) |
| 2B S2 b4, Alpamayo1 stack, 16 nodes, campaign convention: mean s/step (stall-free forward/backward median) | 2.472 (1.524) | 2.281 (1.390) | −8% (−9%) |

Notes:
- The gain is largest where the step is launch- or bandwidth-bound (small per-GPU batch, many small operations, a full backward) and shrinks to a few percent where large multiplications or collectives dominate, or the backbone is frozen.
- Compilation adds startup overhead on the first run and whenever recompilation is needed. Longer training runs are more likely to offset this cost; evaluate startup time alongside steady-state step time.
- Compare eager and compiled execution on one node with the attention kernel held fixed, check recompilation logs, then scale to multiple nodes.

**When to use**: the forward is made of many small operations relative to its matmuls, the run is long against the warm-up cost (thousands of steps, not hundreds), and the shapes can be made stable.

---

## 3. Make the compiler work on variable-length inputs (compile bundle): a set of targeted patches that stabilize the graph and the shapes

**Idea**:

![Two-row schematic of the forward as the compiler sees it. Before: a changing sequence length, per-batch attention masks, host round-trips and a data-dependent selector break compilation (eager fallback or a recompile per shape). After: the compile bundle pads to a tile multiple, compiles the blocks block-wise on one attention backend and marks the selector eager, compiling once at warm-up; 5.60 → 3.30 s per iteration on 32B at 32 nodes.](assets/03_making_the_compiler_work_on_variable_length_inputs.png)

A vision-language model can receive different sequence lengths in each batch. Its forward may also take different Python branches based on tensor contents or move data back to the CPU. These operations make it harder to optimize the computation as a whole, causing compilation failures, parts of the code to remain eager, or frequent recompilation.

The compile bundle is a set of supporting changes: **prepare suitable computation for compilation and keep unsuitable parts outside the compiled regions**. It compiles per block, fixes the attention backend, pads sequence lengths to suitable multiples, and keeps the step that selects hidden states for loss computation according to the labels outside the compiled regions, in eager execution. A warmup before training triggers compilation ahead of steady-state execution.

**Implementation**: (sketch)

```python
# Both switches must be on: the module wrap and the runtime patches.
# The patches cache at import time, so read the bundle flag before importing the model package.
cfg.train.compile = True
cfg.custom.compile_bundle = True

# data-dependent parts stay outside the compiled region, explicitly
@torch.compiler.disable
def select_supervised_rows(hidden, labels):
    ...
```

`compile` enables compilation, while the bundle provides the supporting adaptations; this implementation needs both enabled.

**Experiment data**: (internal data, for reference)

Configuration: 32B model, 32 H100 nodes, TP4 / FSDP4, fp32 master weights; timing uses the trainer's `iteration time`.

| Metric | Baseline | Bundle + cuDNN attention | Change |
|---|---:|---:|---:|
| `iteration time` | 5.60 s | 3.30 s | 1.70× speedup |
| OFU (see [item 5 of chapter 05](05_Measurement.md)) | 17.3% | 24.8% | +7.5 percentage points |

Notes:

- cuDNN attention is an attention computation backend. The table reports the combined benefit of the compile bundle and cuDNN attention; it cannot be attributed to the bundle alone.
- A 10,000-step validation run with the 2B production recipe kept loss and trajectory-error differences within tolerance of the unpatched baseline.
- Forward and backward were also checked against the original implementation: the language model is bitwise identical at fp32, and vision differences are within floating-point noise.

**When to use**: the forward contains many small operations, Python and kernel-launch overhead is substantial, and input shapes can be handled effectively by the compiler. Evaluate warmup cost alongside steady-state training gains.
