# 03 Forward & Backward

## Summary

Techniques added continuously:

1. Project logits only at supervised positions: reduce memory used by the vocabulary projection
2. Compile transformer blocks with `torch.compile`: fused kernels, fewer launches
3. Use the compile bundle: adapt variable-length inputs for model compilation
4. Input length: reduce excessive fixed padding to avoid unnecessary token computation
5. Diagnose `torch.compile` recompiles to reduce startup and restart time
6. Use variable-length attention to skip padding
7. Backward recomputation and memory allocation: fix gradient NaNs and GPU OOMs
8. Image encoder: reuse interpolation and RoPE data for matching patch grids to avoid recomputation
9. Skip the VLM’s `lm_head` to reduce peak memory when training only the action expert
10. Forward execution order: run the backbone and action expert layer by layer to avoid the full KV-cache handoff

---

## 1. Project logits only at supervised positions: reduce memory used by the vocabulary projection

**Idea**:

![Before: every final hidden state passes through lm_head into a wide orange dense-logits tensor (7.13 GiB) and only then about 3% of the rows are selected for the loss. After: the 3,823 of 119,572 supervised rows are gathered first (blue) and lm_head projects only a small [N, V] tensor; the right column shows 2B peak allocated memory falling from 26.91 GiB to 13.94 GiB.](assets/03_project_logits_only_at_supervised_positions.png)

During SFT, every token passes through the transformer to produce a hidden state. The `lm_head` converts that hidden state into **logits: raw scores for every token in the vocabulary**, used to predict the next token and compute loss against the target.

Not every token needs a loss. For example, in question-answer training, the question supplies context, while only the tokens in the answer contribute to the loss. The original implementation still generated vocabulary scores at every position and selected the supervised ones afterwards. With a vocabulary of 155,776 tokens, batch size 4 and sequence length 6,144, the bf16 logits alone occupy **7.13 GiB**, before gradients and backward intermediates. In a separate real 2B global step, only 3,823 of 119,572 positions were supervised, about 3%. Most scores were unused by the loss but still consumed memory, limiting batch size and training configurations.

As shown in the figure, **select the prediction positions needed for the loss before applying `lm_head`**, avoiding unused logits at other positions. Every token still participates in the transformer's context computation; only the final vocabulary projection is reduced.

**Implementation**:

Before (for a batch with supervised positions):
```python
mask = labels[:, 1:] != IGNORE_INDEX  # position t predicts token t+1
logits = lm_head(hidden)                              # [B, L, V], 7+ GiB
loss = F.cross_entropy(logits[:, :-1][mask], labels[:, 1:][mask])
```

After (sketch):
```python
# The original lm_head forward pre-hook stays in eager mode via torch.compiler.disable.
# If TP shards the hidden dimension, gather it within the TP group before selecting local rows.
mask = labels[:, 1:] != IGNORE_INDEX                  # position t predicts token t+1
rows = hidden[:, :-1][mask]                           # [N, H], supervised rows only
supervised_logits = lm_head(rows)                     # [N, V]
targets = labels[:, 1:][mask]
# This sketch shows one loss. In the original code, all loss terms share these compact logits.
if targets.numel():
    loss = F.cross_entropy(supervised_logits, targets)
else:
    loss = supervised_logits.sum() * 0.0  # Keep it in the graph so distributed hooks can fire.
```

**Experiment data**: (internal data, for reference)

Same-seed pairs. 2B (FSDP8, fixed batch, 1,000 steps):

| Setup | Metric | Before | After | Change |
|---|---|---:|---:|---:|
| 2B | peak allocated | 26.91 GiB | 13.94 GiB | −48.2% |
| 2B | peak device memory (NVML) | 77.44 GiB | 31.75 GiB | −59.0% |
| 2B | real tokens/s | 42.88k | 44.62k | +4.1% |
| 2B | median forward / backward | 2.173 s | 2.092 s | −3.7% |

Notes:

- Peak NVML memory fell by about 45.7 GiB. A separate memory breakdown attributed about 38 GiB to allocator cache and fragmentation and at least 6.32 GiB to the head output.

**When to use** Non-expert SFT with few supervised positions and downstream code that can consume compact logits. If memory limits batch size, check the memory trace in [chapter 05, item 10](05_Efficiency_Measurement.md) to see whether the `lm_head` output is a major allocation.

---

## 2. Compile transformer blocks with `torch.compile`: fused kernels, fewer launches

**Idea**:

![Two-row schematic of one transformer block's kernel stream. Eager: twelve separately launched kernels with small element-wise kernels (orange) between the matmul and attention kernels (blue). Compiled: the same matmuls with the small kernels fused into six blue kernels. The right side shows the measured one-node pair: 1.580 → 1.175 s per step, 29.5 → 26.4 GiB peak.](assets/03_compiling_the_transformer_blocks_fused_kernels_fewer_launche.png)

Alongside large matrix multiplications, a transformer has many small operations such as normalization, activations and residual adds. In eager execution, these often launch separate GPU kernels, repeatedly read and write GPU memory, and consume CPU time issuing launches. These costs are especially visible at small per-GPU batch sizes and can produce **high device utilization but low MFU** (see [item 5 of chapter 05](05_Efficiency_Measurement.md)).

`torch.compile` can fuse small operations, reducing kernel launches and memory traffic for intermediate tensors, and can also optimize backward computation. The code must be capturable: data-dependent Python branches, reading tensor values and changing input shapes can cause compilation failures, fallback or recompilation. `dynamic=True` can help with variable input lengths, but recompilation logs still need checking.

Here, compilation is applied **per transformer block**. In the original experiment, wrapping each block's `forward` method gave about 1.45 times the `iteration time` of wrapping each block module. Compilation normally happens on first execution, so warm up on the actual training path before measuring steady-state time.

**Implementation**: (sketch)

```python
# With the compile bundle enabled, wrap the language and vision block modules.
vlm = model.core.vlm.model
block_groups = [vlm.language_model.layers]
if vlm.visual is not None:
    block_groups.append(vlm.visual.blocks)
for blocks in block_groups:
    for name, block in blocks.named_children():
        blocks.register_module(name, torch.compile(block, fullgraph=True, dynamic=True))
# The production code also installs hooks to keep checkpoint keys compatible.

# This warmup is for the path without PP or sequence packing. Reuse the batch in training.
# Every rank uses the actual training dtype, autocast settings and loss path.
# training_loss denotes the existing training-loss computation.
model.train()
with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
    warmup_loss = training_loss(model, warmup_batch)
    warmup_loss.backward()
model.zero_grad(set_to_none=True)  # No optimizer.step().
```

After compilation, check graph-break and recompilation logs to confirm that the target blocks compiled successfully. Compilation may change floating-point operation order, so loss need not be bitwise identical to eager execution; validate numerical agreement and model quality (see [item 1 of chapter 06](06_Optimization_Validation.md)).

**Experiment data**: (internal data, for reference)

| Configuration and timing convention | Eager | Compiled | Change |
|---|---:|---:|---:|
| 2B co-training, 1 node (dp_shard 8), FA3 in both arms, true wall s/step | 1.580 | 1.175 | −26% (1.34×) |
| 2B S2 b4, Alpamayo1 stack, 16 nodes, campaign convention: mean s/step (stall-free forward/backward median) | 2.472 (1.524) | 2.281 (1.390) | −8% (−9%) |

Notes:

- The gain is largest where the step is launch- or bandwidth-bound (small per-GPU batch, many small operations, a full backward) and shrinks to a few percent where large multiplications or collectives dominate, or the backbone is frozen.
- The one-node pair used different timing windows: eager covered steps 20–500 and compiled covered steps 20–50.
- Compilation adds startup overhead on the first run and whenever recompilation is needed. Longer training runs are more likely to offset this cost; evaluate startup time alongside steady-state step time.
- Compare eager and compiled execution on one node with the attention kernel held fixed, check recompilation logs, then scale to multiple nodes.

**When to use** Device utilization is high, MFU is low, and a profiler trace shows many short kernels and launch gaps. See [chapter 05, items 5 and 10](05_Efficiency_Measurement.md). Keep the attention backend fixed, measure steady-state wall clock as in item 2, and record compilation startup time separately.

---

## 3. Use the compile bundle: adapt variable-length inputs for model compilation

**Idea**:

![Two-row schematic of the forward as the compiler sees it. Before: a changing sequence length, per-batch attention masks, host round-trips and a data-dependent selector break compilation (eager fallback or a recompile per shape). After: the compile bundle pads to a tile multiple, compiles the blocks block-wise on one attention backend and marks the selector eager, compiling once at warm-up; 5.60 → 3.30 s per iteration on 32B at 32 nodes.](assets/03_making_the_compiler_work_on_variable_length_inputs.png)

A vision-language model can receive different sequence lengths in each batch. Its forward may also take different Python branches based on tensor contents or move data back to the CPU. These operations make it harder to optimize the computation as a whole, causing compilation failures, parts of the code to remain eager, or frequent recompilation.

The compile bundle is a set of supporting changes: **prepare suitable computation for compilation and keep unsuitable parts outside the compiled regions**. It compiles per block, fixes the attention backend, pads sequence lengths to suitable multiples, and keeps the hidden-state selection from item 1 (selecting positions for loss computation according to the labels) outside the compiled regions, in eager execution. A warmup before training triggers compilation ahead of steady-state execution.

**Implementation**: (sketch)

```yaml
# The launcher reads compile_bundle before importing the model package, since patches are cached at import.
cosmos_rl:
  train:
    compile: true  # Compile transformer blocks.
  custom:
    compile_bundle: true  # Enable the supporting patches and warmup.
```

**Experiment data**: (internal data, for reference)

Configuration: 32B model, 32 H100 nodes, TP4 / FSDP4, fp32 master weights; timing uses the trainer's `iteration time`.

| Metric | Baseline | Bundle + cuDNN attention | Change |
|---|---:|---:|---:|
| `iteration time` | 5.60 s | 3.30 s | 1.70× speedup |
| OFU (see [item 5 of chapter 05](05_Efficiency_Measurement.md)) | 17.3% | 24.8% | +7.5 percentage points |

Notes:

- cuDNN attention is an attention computation backend. The table reports the combined benefit of the compile bundle and cuDNN attention; it cannot be attributed to the bundle alone.
- A 10,000-step validation run with the 2B production recipe kept loss and trajectory-error differences within tolerance of the unpatched baseline.
- Forward and backward were also checked against the original implementation: the language model is bitwise identical at fp32, and vision differences are within floating-point noise.

**When to use** Step timings and profiling point to Python or launch overhead in the forward, and compiler logs show that variable lengths or data-dependent branches interfere with graph capture. See [chapter 05, items 3 and 10](05_Efficiency_Measurement.md). After the change, compare startup time and steady-state wall clock.

---

## 4. Input length: reduce excessive fixed padding to avoid unnecessary token computation

**Idea**:

![Input length: reduce excessive fixed padding to avoid unnecessary token computation](assets/03_static_128_aligned_sequence_padding.png)

The original S2 expert training configuration pads samples to 6,144 tokens during collation so that every batch has the same sequence length. A longer fixed length adds more padding to shorter samples.

Run samples through the training preprocessing pipeline and count their tokens before collation pads or truncates them. Round the largest observed count up to the backend's alignment multiple. Here, the maximum of 4,811 tokens rounds up to 4,864 with 128-token alignment.

**Implementation** (simplified from the original Cosmos-RL path)

```python
# 1. Before training, measure pre-collate samples across batches from the current mixture.
# Re-measure after changing the mixture, processor, resolution or packing rules;
# check truncation and model quality. Compare dynamic padding or length buckets
# when sample lengths vary widely.
observed_max_length = max(
    len(sample["tokenized_data"]["input_ids"]) for sample in processed_samples
)  # 4811 in this example
alignment = 128  # Choose the alignment for the backend in use.
fixed_length = ((observed_max_length + alignment - 1) // alignment) * alignment  # 4864

# 2. Configure both target length and fixed padding before constructing data_packer.
# Setting model_max_length alone does not enable fixed padding.
# Fixed-length inputs work with either dynamic=True or dynamic=False in torch.compile.
cfg.cosmos_rl.policy.model_max_length = fixed_length
cfg.data.train.data_packer.pad_to_fixed_length = True

# 3. After the launcher initializes the packer with these settings, the trainer handles each batch.
# raw_batch contains processed samples before collation.
# The flag selects the fixed length when enabled and the batch maximum when disabled.
model_max_length = cfg.cosmos_rl.policy.model_max_length
max_len = min(model_max_length, data_packer.sft_compute_max_len(raw_batch))

# 4. Collation pads shorter samples and truncates longer samples from the right.
# The current packer raises an error if truncation would remove supervised tokens.
batch = data_packer.sft_collate_fn(raw_batch, computed_max_len=max_len)
```

**Experimental data**: (internal reference data)

| Configuration | Fixed length (tokens) | Longest observed sample (tokens) | Padding on longest sample (tokens) | Change in slots per sample |
|---|---:|---:|---:|---|
| S2 (expert-only training) | 4,864 | 4,811 | 53 | From 6,144 to 4,864, down 1,280 |

The S2 experiment reported input slot counts. It did not measure how changing the fixed length alone affected step time.

**Use when** fixed padding is already enabled and the longest observed sample is substantially shorter than the configured length. If compiler logs show that varying sequence lengths trigger recompilation, try a fixed length. Measure steady-state wall clock as in [chapter 05, item 2](05_Efficiency_Measurement.md) and record startup time separately to see whether the saved compile time offsets the extra padding cost.

---

## 5. Diagnose `torch.compile` recompiles to reduce startup and restart time

**Idea**:

![Shared-layer graph variants fall from 8 to 1, and one-node startup falls from 580 s to 280 s.](assets/03_compiling_a_shared_layer_once_guard_hygiene.png)

With `torch.compile`, the same function can compile multiple times. Guards check whether the current call can reuse a compiled graph. For example, layers with the same structure can trigger separate compilations when a branch in their shared function depends on the layer index.

Use the logs to find what triggered each recompile, then change the relevant code. In this experiment, layer-index-dependent work moved outside the shared compiled region, batches without trajectories used a placeholder with the same structure as regular batches, and inputs that triggered stride guards were given a consistent layout.

**Diagnosis** (run through your existing training launcher)

```bash
# 1. Run a short job with the original training configuration and capture recompile logs.
TORCH_LOGS=recompiles python TRAIN_ENTRY.py --config CONFIG_PATH > compile.log 2>&1

# 2. Find the function and source location, then read the following guard failures.
grep -n -A 6 'Recompiling function' compile.log

# 3. After the change, rerun with the same configuration and compare recompiles for that function per rank.
# Check startup and steady-state times, and verify that outputs and gradients remain consistent.
```

See the [PyTorch recompilation troubleshooting guide](https://docs.pytorch.org/docs/2.8/torch.compiler_troubleshooting.html#dealing-with-recompilations).

**Experimental data**: (internal reference data)

In 2B co-training, 28 layers share a compiled unit. The table's times come from same-day paired runs of 500 steps each. Startup is measured from the first log line to step 20 and includes compilation and early training.

| Metric | Baseline | After cleanup |
|---|---:|---:|
| Shared-layer graph variants per rank | 8 | 1 |
| Startup to step 20, 1 node | 572 s | 280 s (−51.0%) |
| Startup to step 20, 16 nodes | 1,120 s | 317 s (−71.7%) |

Notes:

- The figure shows the one-node experiment that isolated the changes in sequence (580 → 280 s). The table shows a separate one-node pair with the same configuration (572 → 280 s).
- The main gain was in startup time. On one node, mean wall clock from step 20 to the last logged step went from 1.179 to 1.167 s/step, a difference the original experiment treated as noise.
- One graph is not a universal target. Inputs with genuinely different execution semantics may need separate graphs; remove unnecessary variants rather than necessary guards.

**Use when** the first steps after launch or resume are unusually slow, or steady-state training has occasional slow steps. Time startup separately for each segment, for example from its first log line to its 20th training step. For steady state, check wall clock and per-step `iteration time` as described in [chapter 05, items 2 and 6](05_Efficiency_Measurement.md). Match slow-step timestamps to the corresponding rank's `recompiles` logs to check whether a failed guard triggered recompilation.

---

## 6. Use variable-length attention to skip padding

**Idea**:

![Variable-length attention comparison. The dense path takes padded sequences and a mask. The varlen kernel takes valid tokens and cumulative sequence lengths.](assets/03_attention_kernels_for_variable_length_inputs.png)

Suppose sample A has 3 tokens and sample B has 5. The original dense attention path pads both sequences to 5 positions and processes 10 positions in total. Variable-length attention takes the 8 valid positions and uses `cu_seqlens = [0, 3, 8]` to mark the boundaries. The first 3 positions belong to A. The last 5 belong to B. The kernel computes attention separately within each range.

The valid positions and sequence boundaries stay the same across layers for a given batch. Compute them once before entering the compiled region and reuse them in every layer. This avoids building a dense mask in each layer or tracing the operations that find valid positions from the current batch.

The varlen interface specifies how to pass tokens and sequence boundaries. FA2 and FA3 are different kernels that can perform the computation. FA2 supports Ampere, Ada and Hopper on CUDA (such as A100, RTX 4090 and H100). FA3 on CUDA targets Hopper (such as H100 and H800) and requires CUDA 12.3 or later. See the [official FlashAttention hardware requirements](https://github.com/Dao-AILab/flash-attention#flashattention-3-beta-release).

**Implementation** (language self-attention in the FA2 experiment, with model setup omitted)

```python
# Once the token layout is set, prepare metadata once per batch outside compilation.
# The original helper uses tokenized_data["attention_mask"] for valid indices and offsets.
_prepare_alpax_flash_attention_metadata(tokenized_data)
indices = tokenized_data["alpax_fa_indices"]
batch_size, sequence_length = tokenized_data["attention_mask"].shape

# q and k already have position encoding. All of q/k/v are flattened to [B * L, heads, head_dim].
# This language self-attention has equal Q/K/V lengths, so use the same token indices.
q, k, v = (x.index_select(0, indices) for x in (q, k, v))

# The FA2 kernel is loaded before compilation and uses cumulative lengths as sample boundaries.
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

# Scatter valid outputs back to their original positions and leave padding at zero.
padded = output.new_zeros((batch_size * sequence_length, *output.shape[1:]))
output = padded.index_copy(0, indices, output)
output = output.view(batch_size, sequence_length, *output.shape[1:])
```

**Experimental data**: (internal reference data)

Both runs in each pair used compilation on PyTorch 2.8, four 8-GPU nodes, 1,000 steps and matching inputs. Mean end-to-end wall clock covers steps 21–1,000, excluding requeue gaps.

| Configuration | Dense-mask attention | Variable-length attention |
|---|---:|---:|
| 8B, FSDP8, per-GPU batch 2 | 2.379 s/step | 2.007 s/step (−15.6%) |
| 32B, FSDP16, per-GPU batch 2 | 6.482 s/step | 5.604 s/step (−13.5%) |

The dense-mask path used cuDNN SDPA with dynamic padding aligned to 128 tokens. The variable-length path used FA2 with dynamic padding aligned to 8 tokens. The timings reflect the combined effect of switching paths.

**Use when** sequence lengths vary widely and per-rank telemetry shows normal arrival times but high forward time. See [chapter 05, items 1 and 3](05_Efficiency_Measurement.md). Use the profiler to verify that attention or mask construction accounts for a substantial share and identify the kernel that actually ran. See [chapter 05, item 10](05_Efficiency_Measurement.md). If the varlen interface supports the model's attention rules, verify numerical agreement as in [chapter 06, item 1](06_Optimization_Validation.md).

---

<a id="backward-nan-oom"></a>

## 7. Backward recomputation and memory allocation: fix gradient NaNs and GPU OOMs

**Idea**

A training run repeatedly hit NaN gradients at the same steps despite a healthy forward loss. It also failed to allocate memory inside an attention kernel. Diagnose the two symptoms separately.

![The top row compares gradient writes and communication for a shared weight. The bottom row illustrates cached pages and the attention kernel allocation.](assets/03_non_reentrant_activation_checkpointing_and_an_allocator_that.png)

The top row illustrates the order of gradient writes, and the bottom row illustrates memory allocation. Memory bar lengths are schematic. The experiment reports only the reserved proportion at the failure, about 99%.

- **NaN gradients in backward.** Activation checkpointing recomputes part of the forward during backward. In this case, the token embedding and `lm_head` shared weights. With reentrant checkpointing, the second gradient write arrived while communication on the first contribution was still in flight. With `use_reentrant=False`, both writes completed before that communication in this run.
- **Out of memory inside attention.** `allocated` measures memory occupied by live PyTorch tensors. `reserved` includes memory the allocator holds for reuse. In this run, reserved memory approached 99% of device capacity and the attention kernel's direct CUDA allocation failed. When variable batch or sequence lengths create fragmentation, test `expandable_segments`, which lets allocator segments grow as needed. See the [PyTorch CUDA memory-management documentation](https://docs.pytorch.org/docs/2.8/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf).

**Loss stability.** Z-loss (an auxiliary penalty on the softmax normalizer) applies `logsumexp` across the vocabulary first, then casts the one result per token to FP32, avoiding an FP32 copy of the full logits tensor. Logit capping (a smooth limit on vocabulary scores) uses `tanh` to keep the scores within a set range before cross-entropy.

**Implementation example**

```python
import os

# Set the default in a fresh process before CUDA initialization. Keep explicit settings.
# For mixed training and inference, check compatibility with settings such as vLLM sleep mode.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Share this setting between the VLM and classifier so their behavior is explicit across versions.
GRADIENT_CHECKPOINTING_KWARGS = {"use_reentrant": False}

# After building the VLM or classifier, pass the setting when enabling checkpointing.
model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs=dict(GRADIENT_CHECKPOINTING_KWARGS)
)
```

**Experimental data** (internal reference data)

With both changes enabled, training passed the previously failing window. Gradients stayed finite, loss returned to the expected range, and the attention kernel ran without another OOM. Offline unit tests confirmed that both model types used non-reentrant checkpointing.

**Use when** Non-finite gradients recur at fixed steps. Capture the failure as in [chapter 05, item 7](05_Efficiency_Measurement.md), then check checkpointing mode and shared weights. For an OOM, first check state memory as in [chapter 04, item 2](04_Distributed_Training_Parallelism_and_Optimization.md). Then follow the [GPU memory diagnosis in chapter 05](05_Efficiency_Measurement.md#gpu-oom) to locate the failed allocation.

---

## 8. Image encoder: reuse interpolation and RoPE data for matching patch grids to avoid recomputation

**Idea**

Images from fixed camera setups often share the same patch grid. The image encoder used to rebuild interpolation indices, weights, and RoPE tables for every image. The cached path copies grid metadata to the CPU once per image encoder forward pass and reuses the tables by grid. The cache keys are `(h, w)` for interpolation indices and weights and `(t, h, w)` for RoPE cosine and sine tables. It still reads the current trainable position embeddings on each forward. The check compares each image’s patch grid `(t, h, w)`. When all grids match, assemble the learned position embeddings once and broadcast them across the batch. With mixed grids, look up the cached data for each grid.

![The old path rebuilds the tables per image. The cached path copies grid metadata once and reuses interpolation geometry and RoPE tables.](assets/03_grid_keyed_caches_for_vision_position_embeddings_and_rotary_.png)

**Implementation**

Before:
```python
pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
hidden_states = hidden_states + pos_embeds
rotary_pos_emb = self.rot_pos_emb(grid_thw)
```

After:
```python
# Cache keys include grid, device, and dtype. Trainable positions are still read from the current weights.
grid_thw_cpu = grid_thw.cpu()
# Compare each image’s (t, h, w) grid with the first image’s grid.
image_shapes, uniform_thw = _analyze_grid_thw_cpu(grid_thw_cpu)
position_embeddings = _rotary_pos_embed(self, image_shapes)
# Assemble and broadcast once for a uniform batch. Look up each grid separately in a mixed batch.
hidden_states = _add_learned_pos_embed(self, hidden_states, image_shapes, uniform_thw)
```

Forward outputs matched the reference in the tests. Broadcasting on a uniform grid changes the accumulation order of learned position embedding gradients.

**Experiment data** (internal data, for reference)

In a four-node 2B stage-1 comparison with batch size 4, mean step time measured by per-rank telemetry fell from **1.409 to 1.311 s (−7.0%)**.

**When to use** The image encoder sees repeated patch grids, and the [Chapter 05 profiler](05_Efficiency_Measurement.md) shows a cost from per-image position setup or GPU-to-CPU synchronization.

---

## 9. Skip the VLM’s `lm_head` to reduce peak memory when training only the action expert

**Idea**

In Alpamayo stage 2, training only the trajectory expert (AE) with a frozen VLM does not require text generation. The AE uses only the VLM’s KV cache and RoPE position metadata to predict the vehicle trajectory. Calling the VLM backbone directly skips the old `lm_head` vocabulary projection and lets the final-layer hidden states be released once the AE has the data it needs.

![The frozen backbone still supplies KV cache and rotary position metadata. Skipping vocabulary projection reduces peak device memory per GPU from 40.56 to 37.50 GiB.](assets/03_skip_the_frozen_language_model_head_in_stage_2.png)

The orange blocks show the vocabulary projection and logits that are removed. Section 1 projects only positions with supervision. In this frozen expert-only path, the entire vocabulary projection can be skipped.

**Implementation** (stage 2 with a frozen VLM)

Before:
```python
# The outer VLM calls lm_head and returns vocabulary logits the expert does not use.
with torch.no_grad():
    vlm_outputs = self.vlm(**tokenized_data, use_cache=True)
```

After:
```python
# The inner backbone keeps the KV cache and rotary metadata.
with torch.no_grad():
    vlm_outputs = self.vlm.model(**tokenized_data, use_cache=True)
    # Assign through the mapping to clear both the ModelOutput entry and attribute.
    vlm_outputs["last_hidden_state"] = None
```

This path is selected automatically when only the expert trains and the VLM is frozen. Stage 1 and joint training still call the outer VLM. The backbone-only path requires PP and CP degrees of 1.

**Experiment data** (internal data, for reference)

| Metric | Before: Run `lm_head` to compute vocabulary scores | After: Call the VLM backbone directly, skipping `lm_head` |
|---|---:|---:|
| Peak device memory per GPU (NVML) | 40.56 GiB | 37.50 GiB (−7.5%) |
| Mean forward and backward time | 2.482 s | 2.463 s (−0.8%) |

32B stage 2, single-node FSDP8, batch 2. Both runs used eager mode and differed only in whether they skipped `lm_head`. Peak device memory per GPU fell by 3.06 GiB. The frozen backbone still runs, so forward and backward time fell only slightly.

**When to use** Only the AE trains, and the frozen VLM only needs to supply KV cache and position metadata. Capture a memory trace as described in [Chapter 05, item 10](05_Efficiency_Measurement.md) to measure the cost of the vocabulary logits. After the change, compare the AE’s outputs, loss, and gradients.

---

## 10. Forward execution order: run the backbone and action expert layer by layer to avoid the full KV-cache handoff

**Idea**

The original path ran the backbone through all its layers and saved each layer’s KV cache. It cropped the cache to the context the action expert could see, then ran the expert in a second pass. The Alpamayo3 fused path keeps each stream’s own layers and weights and runs them together in one loop, layer by layer. The expert can read the backbone’s context keys and values at the same layer. This lets the two streams share an activation checkpointing unit at each depth and supports variable-length sequence packing and expert tensor parallelism.

Section 9 skips the `lm_head` vocabulary projection while keeping the KV-cache handoff. This optimization changes the execution order of the two streams.

**Implementation** (frozen backbone and expert-only training, with input preparation and loss omitted)

The fused path also supports joint training of the backbone and expert.

Before:
```python
# Run the entire backbone, then crop the cache to the context visible to the expert.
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

After:
```python
vlm_stream, vlm_context = self._build_vlm_stream(tokenized_data, frozen=True)
expert_stream, future_traj_data = self._build_expert_stream(
    traj_data, traj_rows, tokenized_data["input_ids"], vlm_context
)
# Each layer projects Q/K/V for both streams. The expert uses the backbone prefix and its own K/V.
outputs = run_mot_layers(
    [vlm_stream, expert_stream],
    fused_layers=self._fused_mot_layers,
    attn_impl=self._mot_attn_impl,
)
```

**Experiment data** (internal data, for reference)

Single-node FSDP8 comparison. Times are the medians reported in the original experiment.

| Configuration | Original path | Fused layer loop |
|---|---:|---:|
| Stage 1, compiled | 2.30 s | 1.82 s (1.26×) |
| Stage 2 | 1.39 s | 1.19 s (1.17×) |

The stage 1 comparison runs only the backbone. Stage 2 uses the two-stream flow shown above.

**When to use** Consider this when the KV-cache handoff between the backbone and expert limits activation checkpointing, sequence packing, or expert tensor parallelism. Compare outputs and gradients on fixed inputs before measuring training time.
