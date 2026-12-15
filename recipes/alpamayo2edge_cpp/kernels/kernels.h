/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 */

/* The launch function of every CUDA kernel in this directory.
 *
 * Each kernel is one source file with one launch function, launch_<folder>_<file>. A launch function enqueues the
 * kernel on `stream` (a cudaStream_t) and returns 0 on success. Nonzero return codes come from three status domains:
 * a `cudaError_t` from CUDA runtime launches and argument checks, a `CUresult` when TMA descriptor creation fails in
 * TMA-backed kernels, or `-1` for invalid arguments in `launch_frames_resize_patches`. Callers checking only for
 * success test `status == 0`. load_<folder>_<file> loads the file's kernels into the current CUDA context and returns
 * 0 or a `cudaError_t`. CUDA loads a kernel's code at its first use otherwise, and that load waits until the GPU has
 * finished all the work queued before it. Pointers are device
 * memory unless a comment says otherwise; "e4m3" is FP8 E4M3 (one byte a value), "fp16" and "fp32" IEEE half and
 * single. In the GEMMs, acc is A @ B^T in fp32 over E4M3 operands (A [M, K] activations, B [N, K] weights),
 * `grid_size` is the number of streaming multiprocessors to use and `grid_n` the output columns in the kernel's tiles.
 *
 * A megakernel is one persistent kernel that runs a whole stage. It has two functions: prepare_megakernel_<file>
 * uploads its instruction queues once per process, and launch_megakernel_<file> takes an array in host memory of the
 * device addresses of its tensors, in the order listed in its comment. The queues are dealt for the 20 SMs of DRIVE
 * AGX Thor. */
#pragma once

#ifdef __cplusplus
extern "C" {
#endif


/* ---- kernels/action ---- */

/* in_projection.cu
 * Fourier features of the 2-d state and the step's time features -> three linear layers (SiLU and RMSNorm
 * after the first two) -> LayerNorm, fp16 [rows, 512].
 * Built for: width 512, 60 features, 10 frequencies, eps 1e-05. */
int launch_action_in_projection(void* x, void* two_pi_f, void* tf, void* params, void* out, int rows, void* stream);
int load_action_in_projection(void);

/* out_projection.cu
 * h = fp16(resid + delta); x += dt * (RMSNorm(h) @ weight^T + bias), two outputs per row.
 * Built for: width 512, eps 1e-05. */
int launch_action_out_projection(void* resid, void* delta, void* w_norm, void* wout, void* bout, void* dt, void* x, int rows, void* stream);
int load_action_out_projection(void);


/* ---- kernels/common ---- */

/* discard.cu
 * Drops the whole 128-byte lines of a dead buffer from the L2 cache without writing them back; the buffer's
 * values are undefined afterwards. */
int launch_common_discard(void* x, int bytes, void* stream);
int load_common_discard(void);

/* linear.cu
 * acc * scale -> fp16; N and K are multiples of 128.
 * Built for: output tile of 128 columns (grid_n = N / 128). */
int launch_common_linear(void* A, void* B, void* C, void* in_scale, int M, int N, int K, int grid_n, int grid_size, void* stream);
int load_common_linear(void);

/* linear_bias.cu
 * acc * scale + bias -> fp16; N is a multiple of 256 and K a multiple of 128.
 * Built for: output tile of 256 columns (grid_n = N / 256). */
int launch_common_linear_bias(void* A, void* B, void* C, void* decode, void* bias, int M, int N, int K, int grid_n, int grid_size, void* stream);
int load_common_linear_bias(void);

/* quantize.cu
 * out = E4M3(x * scale), saturating, over rows of 512 fp16 values.
 * Built for: width 512. */
int launch_common_quantize(void* x, void* y, void* scale, int rows, void* stream);
int load_common_quantize(void);


/* ---- kernels/decode ---- */

/* attention.cu
 * One fp16 query row over E4M3 K and V code planes of up to 6656 cache rows, fp16 output.
 * Built for: 16 query heads, 8 KV heads, 128 channels a head, a cache of 6656 rows, a workspace of 1064960
 * fp32 values, and counters of 8 int32 values. Callers must zero both `workspace` and `counters` before their first
 * use. */
int launch_decode_attention(void* Q_in, void* K_cache, void* V_cache, void* O_out, void* cu_kv_seq_lens, void* workspace, void* counters, void* k_scale, void* v_scale, void* stream);
int load_decode_attention(void);

/* fc1.cu
 * relu(acc * in_scale)^2 * out_scale -> E4M3; N and K are multiples of 128.
 * Built for: output tile of 128 columns (grid_n = N / 128). */
int launch_decode_fc1(void* A, void* B, void* C, void* in_scale, void* out_scale, int M, int N, int K, int grid_n, int grid_size, void* stream);
int load_decode_fc1(void);

/* head.cu
 * acc * scale -> fp32; N and K are multiples of 128.
 * Built for: output tile of 128 columns (grid_n = N / 128). */
int launch_decode_head(void* A, void* B, void* C, void* in_scale, int M, int N, int K, int grid_n, int grid_size, void* stream);
int load_decode_head(void);

/* norm.cu
 * r = fp16(x + residual); out = E4M3(fp16(fp16(r * rsqrt(mean(r^2) + eps)) * weight) / out_scale); r is also
 * written out; num_rows is at least 1.
 * Built for: width 2048, eps 1e-06. */
int launch_decode_norm(void* hidden_states, void* residual, void* weight, void* residual_output, void* output, void* output_scale, int num_rows, void* stream);
int load_decode_norm(void);

/* qkv.cu
 * q | k | v head planes of acc * scale: Q as fp16 with RoPE, K as E4M3 codes with RoPE, V as fp16 plus an E4M3
 * code mirror; K and V written at cache row cache_start; N is 4096, K is a multiple of 128, and cache_start +
 * M is at most 6656.
 * Built for: output tile of 128 columns (grid_n = N / 128), 16 query heads, 8 KV heads, 128 channels a head. */
int launch_decode_qkv(void* A, void* B, void* query, void* k_codes, void* v_cache, void* v_codes, void* rope, void* in_scale, void* k_encode, void* v_encode, int M, int N, int K, int grid_n, int grid_size, int cache_start, void* stream);
int load_decode_qkv(void);


/* ---- kernels/drafter ---- */

/* context_kv.cu
 * K and V heads of 5 layers from fp16(acc * scale + bias): per-head RMSNorm and RoPE on K; K and V as E4M3
 * codes into cache planes at a cache row; N is a multiple of 2048, K is a multiple of 128, grid_size is a
 * positive multiple of 2 (20 on DRIVE AGX Thor), and start + M is at most capacity.
 * Built for: output tile of 256 columns (grid_n = N / 256), 5 layers, 8 KV heads, 128 channels a head, eps
 * 1e-05. */
int launch_drafter_context_kv(void* A, void* B, void* decode, void* bias, void* k_norm, void* rope, void* k_codes, void* v_codes, void* k_encode, void* v_encode, int capacity, int start, int M, int N, int K, int grid_n, int grid_size, void* stream);
int load_drafter_context_kv(void);

/* context_norm.cu
 * out = E4M3(fp16(fp16(x * rsqrt(mean(x^2) + eps)) * weight) * (1.0f / out_scale)), multiplying by the rounded
 * fp32 reciprocal of out_scale rather than dividing directly.
 * Built for: width 2048, eps 1e-05. */
int launch_drafter_context_norm(void* x, void* w, void* out, void* in_scale, int rows, void* stream);
int load_drafter_context_norm(void);

/* publish_context.cu
 * Fused k | v rows of 5 layers: per-head RMSNorm and RoPE on k; k and v into E4M3 cache planes.
 * Built for: 5 layers, 8 KV heads, 128 channels a head, eps 1e-05. */
int launch_drafter_publish_context(void* kv, void* k_norm, void* rope, void* k_codes, void* v_codes, void* k_encode, void* v_encode, int rows, int capacity, int start, void* stream);
int load_drafter_publish_context(void);


/* ---- kernels/frames ---- */

/* resize_patches.cu
 * A uint8 camera frame resized with torchvision's antialiased bicubic (PyTorch's arithmetic, rounded to
 * uint8), its image processor patches (16 x 16, 2 x 2 merge order) and their normalization; returns -1 for an
 * output size that is not a multiple of 32 pixels, a negative stride, or a larger downscale.
 * Built for: patches of 16 x 16 pixels, merged 2 x 2, downscales by up to 5.5. */
int launch_frames_resize_patches(void* src, int in_h, int in_w, int stride_c, int stride_y, int stride_x, void* image, int out_h, int out_w, void* patches, void* norm, void* stream);
int load_frames_resize_patches(void);


/* ---- kernels/prefill ---- */

/* attention.cu
 * Causal self-attention of up to 3328 new rows at cache rows 0..: E4M3 Q (pre-rotated with RoPE in qkv.cu) and
 * K codes, E4M3 V codes, E4M3 output; 20 persistent blocks over the work items; no score/softmax/value work on
 * the tile an item's first 128 rows cannot see; only the first `items` work items are run (16 a query tile of
 * 256 rows, the last tile first): the output of the last items / 16 query tiles. items is 1 to 208.
 * output_reciprocal is not an address: it holds the bits of an fp32 value in its low four bytes, the factor from
 * the attention's fp32 output to its E4M3 codes, as (void*)(uintptr_t)bits; the caller passes the value itself
 * and allocates nothing for it.
 * Built for: 3328 rows, a cache of 6656 rows, V code scale 0.0625, 3328 query rows with padding, 16 query
 * heads, 8 KV heads, 128 channels a head, Q and K code scale 0.03125, 208 work items. */
int launch_prefill_attention(void* Q, void* KV, void* V, void* rope_cos_sin, void* O, void* lse, void* output_reciprocal, int items, void* stream);
int load_prefill_attention(void);

/* fc1.cu
 * relu(acc * in_scale)^2 * out_scale -> E4M3, stored with the L2 evict_last priority; N is a multiple of 256
 * and K a multiple of 128.
 * Built for: output tile of 256 columns (grid_n = N / 256). */
int launch_prefill_fc1(void* A, void* B, void* C, void* in_scale, void* out_scale, int M, int N, int K, int grid_n, int grid_size, void* stream);
int load_prefill_fc1(void);

/* fc2.cu
 * acc * scale + residual -> fp16 (in-place TMA add when C == resid; copies resid -> C otherwise); M is at most
 * 3328, N a multiple of 256 and K a multiple of 128.
 * Built for: output tile of 256 columns (grid_n = N / 256). */
int launch_prefill_fc2(void* A, void* B, void* C, void* in_scale, void* resid, int M, int N, int K, int grid_n, int grid_size, void* stream);
int load_prefill_fc2(void);

/* norm.cu
 * out = E4M3(fp16(fp16(x * rsqrt(mean(x^2) + eps)) * weight) / out_scale).
 * Built for: width 2048, eps 1e-05. */
int launch_prefill_norm(void* x, void* w, void* out, void* in_scale, int rows, void* stream);
int load_prefill_norm(void);

/* norm_first.cu
 * out = E4M3(fp16(fp16(x * rsqrt(mean(x^2) + eps)) * weight) / out_scale); x loaded with an L2 evict_last
 * priority hint.
 * Built for: width 2048, eps 1e-05. */
int launch_prefill_norm_first(void* x, void* w, void* out, void* in_scale, int rows, void* stream);
int load_prefill_norm_first(void);

/* o.cu
 * acc * scale + residual -> fp16 (in-place TMA add when C == resid; copies resid -> C otherwise); M is at most
 * 3328, N a multiple of 256 and K a multiple of 128.
 * Built for: output tile of 256 columns (grid_n = N / 256). */
int launch_prefill_o(void* A, void* B, void* C, void* in_scale, void* resid, int M, int N, int K, int grid_n, int grid_size, void* stream);
int load_prefill_o(void);

/* qkv.cu
 * q | k | v head planes of acc * scale: Q and K as E4M3 codes with RoPE, V as E4M3 codes only (no fp16 plane);
 * K and V written at cache row cache_start; M is at most 3328, N is 4096, K is a multiple of 128, and
 * cache_start + M is at most 6656.
 * Built for: output tile of 256 columns (grid_n = N / 256), 16 query heads, 8 KV heads, 128 channels a head. */
int launch_prefill_qkv(void* A, void* B, void* query, void* k_codes, void* v_codes, void* rope, void* in_scale, void* q_encode, void* k_encode, void* v_encode, int M, int N, int K, int grid_n, int grid_size, int cache_start, void* stream);
int load_prefill_qkv(void);

/* taps.cu
 * out = E4M3(x * scale), saturating, over rows of 2048 fp16 values; the output rows are y_pitch bytes apart (a
 * column band of a wider tensor); x, y, and y_pitch are multiples of 16.
 * Built for: width 2048. */
int launch_prefill_taps(void* x, void* y, void* scale, int rows, int y_pitch, void* stream);
int load_prefill_taps(void);


/* ---- kernels/vision ---- */

/* attention_2x720.cu
 * Full attention within each of 2 images of 720 tokens, fp16 in and out.
 * Built for: 2 images, 720 patches an image, 720 rows an image, 16 query heads, 72 channels a head. */
int launch_vision_attention_2x720(void* Q, void* K, void* V, void* O, void* lse, void* stream);
int load_vision_attention_2x720(void);

/* attention_4x364.cu
 * Full attention within each of 4 images of 364 tokens stored 368 rows apart, fp16 in and out.
 * Built for: 4 images, 364 patches an image, 368 rows an image, 16 query heads, 72 channels a head. */
int launch_vision_attention_4x364(void* Q, void* K, void* V, void* O, void* lse, void* stream);
int load_vision_attention_4x364(void);

/* fc1.cu
 * gelu_tanh(acc * in_scale + bias) * out_scale -> E4M3; N is a multiple of 256 and K a multiple of 128.
 * Built for: output tile of 256 columns (grid_n = N / 256). */
int launch_vision_fc1(void* A, void* B, void* C, void* decode, void* bias, void* encode, int M, int N, int K, int grid_n, int grid_size, void* stream);
int load_vision_fc1(void);

/* fc2.cu
 * residual += acc * scale + bias, fp16; N is a multiple of 256 and K a multiple of 128.
 * Built for: output tile of 256 columns (grid_n = N / 256). */
int launch_vision_fc2(void* A, void* B, void* residual, void* bias, void* in_scale, int M, int N, int K, int grid_n, int grid_size, void* stream);
int load_vision_fc2(void);

/* layernorm.cu
 * out = E4M3(LayerNorm(x) / out_scale): fp32 statistics, fp32 weight and bias; x rows may be stored wider than
 * the width; drops the rows of a dead buffer (`drop`) from the L2 cache as it goes: that buffer is undefined
 * afterwards; 256 threads (8 warps) per block, one warp per row, so four blocks fit an SM.
 * Built for: width 1152, eps 1e-06, grid_size = 4 blocks an SM. */
int launch_vision_layernorm(void* x, void* weight, void* bias, void* output, void* output_scale, void* drop, int drop_stride, int num_rows, int ld_in, int grid_size, void* stream);
int load_vision_layernorm(void);

/* o.cu
 * residual += acc * scale + bias, fp16.
 * Built for: output tile of 256 columns (grid_n = N / 256). */
int launch_vision_o(void* A, void* B, void* residual, void* bias, void* in_scale, int M, int N, int K, int grid_n, int grid_size, void* stream);
int load_vision_o(void);

/* post_norm.cu
 * out = E4M3(LN2(fp16(LN1(a + b))) / out_scale): two LayerNorms in a row, fp32 statistics, fp32 weights and
 * biases.
 * Built for: width 1152, eps 1e-06. */
int launch_vision_post_norm(void* a, void* b, void* g1, void* b1, void* g2, void* b2, void* out, void* scale, int rows, int lda, int ldb, void* stream);
int load_vision_post_norm(void);

/* projector_fc1.cu
 * gelu_tanh(acc * in_scale + bias) * out_scale -> E4M3; N is a multiple of 256 and K a multiple of 128.
 * Built for: output tile of 256 columns (grid_n = N / 256). */
int launch_vision_projector_fc1(void* A, void* B, void* C, void* decode, void* bias, void* encode, int M, int N, int K, int grid_n, int grid_size, void* stream);
int load_vision_projector_fc1(void);

/* qkv.cu
 * Three independent acc * scale + bias projections, fp16, with padded weight rows cropped into separate output
 * planes.
 * Built for: output tile of 256 columns (grid_n = N / 256), 1280 padded outputs a plane, 1152 stored outputs a
 * plane. */
int launch_vision_qkv(void* A, void* B, void* C0, void* C1, void* C2, void* decode, void* bias, int M, int N, int K, int grid_n, int grid_size, void* stream);
int load_vision_qkv(void);

/* quantize.cu
 * out = E4M3(x * scale), saturating, over rows of 512 fp16 values; x and y must be 16-byte aligned. When x is
 * 128-byte aligned it is dropped from the L2 cache as it is read and is undefined afterwards.
 * Built for: width 512. */
int launch_vision_quantize(void* x, void* y, void* scale, int rows, void* stream);
int load_vision_quantize(void);


/* ---- kernels/megakernel ---- */

/* action_layers.cu
 * Per layer: x8 = norm(r); q8, k, v = qkv(x8); a8 = attention(q8, cache, k, v); r += o(a8); x8 = norm(r); h8 =
 * fc1(x8); r += fc2(h8).
 * Built for: 4956 instructions, 2652 barriers, 384 rows, output projection in 128-column tiles.
 * Tensors, in order (22):
 * r fp16[384, 512], x8 e4m3[384, 512], q8 e4m3[384, 2048], k_own e4m3[28, 8, 384, 128], v_own e4m3[28, 8,
 * 384, 128], a8 e4m3[384, 2048], h8 e4m3[384, 3840], rope fp32[128, 64], prefix i32[1], kv e4m3[112, 8,
 * 6656, 128], v_codes e4m3[28, 8, 6656, 128], wqkv e4m3[28, 16384, 128], wo e4m3[28, 4096, 256], w1 e4m3[28,
 * 15360, 128], w2 e4m3[28, 7680, 256], norm fp16[56, 512], s_norm fp32[56], s_qkv fp32[28, 4], s_attn
 * fp32[28, 2], s_o fp32[28], s_fc1 fp32[28, 2], s_fc2 fp32[28] */
int prepare_megakernel_action_layers(void);
int launch_megakernel_action_layers(void* const* tensors, void* stream);

/* block_head.cu
 * top = each row's 16 best logits of x8 @ head^T * s_head, as keys, per SM.
 * Built for: 20 instructions, 0 barriers, 32 rows, 16 best logits a row.
 * Tensors, in order (6):
 * x8 e4m3[32, 2048], head e4m3[135168, 2048], s_head fp32[1], count i32[1], taken i32[16], top u64[20, 32,
 * 16] */
int prepare_megakernel_block_head(void);
int launch_megakernel_block_head(void* const* tensors, void* stream);

/* draft.cu
 * The drafter's layers on a block of 32 rows, the head over the block, each row's 16 candidates and the
 * selector's walk.
 * Built for: 943 instructions, 457 barriers, 32 rows, 5 layers.
 * Tensors, in order (47):
 * emb fp16[135168, 2048], ints i32[5], table fp32[6656, 128], x fp32[32, 2048], a fp16[32, 2048], front
 * fp32[4, 32, 256], behind fp32[4, 256, 32], a8 e4m3[32, 2048], q fp16[32, 2048], k e4m3[5, 8, 3328, 256], v
 * e4m3[5, 8, 3328, 256], part fp32[8, 65, 128], o8 e4m3[32, 2048], m8 e4m3[32, 9216], out fp16[32, 2048], x8
 * e4m3[32, 2048], projected fp16[32, 256], top u64[20, 32, 16], taken i32[16], chosen i32[32], choice
 * i32[32, 16], pick i32[32, 16], mark fp32[5, 8], head e4m3[135168, 2048], s_head fp32[1], count i32[1],
 * head_code fp32[1], projection fp16[256, 2048], predecessor fp16[135168, 256], successor fp16[135168, 256],
 * s_att fp32[5, 4], s_qkv fp32[5, 3], norm fp32[2048], scrap i32[32], norms fp32[10, 2048], conv fp16[10,
 * 512, 2048], base fp32[10, 2, 2, 2048], q_norms fp32[5, 128], k_norms fp32[5, 128], qkv e4m3[5, 4096,
 * 2048], o e4m3[5, 2048, 2048], gate_up e4m3[5, 18432, 2048], down e4m3[5, 2048, 9216], s_in fp32[10], s_o
 * fp32[5], s_gate fp32[5, 2], s_down fp32[5] */
int prepare_megakernel_draft(void);
int launch_megakernel_draft(void* const* tensors, void* stream);

/* draft_with_context.cu
 * The kept rows of the round before into the drafter's context, then the drafter's layers on a block of 32
 * rows, the head over the block, each row's 16 candidates and the selector's walk.
 * Built for: 1031 instructions, 508 barriers, 32 rows, 5 layers.
 * Tensors, in order (55):
 * emb fp16[135168, 2048], ints i32[5], table fp32[6656, 128], x fp32[32, 2048], a fp16[32, 2048], front
 * fp32[4, 32, 256], behind fp32[4, 256, 32], a8 e4m3[32, 2048], q fp16[32, 2048], k e4m3[5, 8, 3328, 256], v
 * e4m3[5, 8, 3328, 256], part fp32[8, 65, 128], o8 e4m3[32, 2048], m8 e4m3[32, 9216], out fp16[32, 2048], x8
 * e4m3[32, 2048], projected fp16[32, 256], top u64[20, 32, 16], taken i32[16], chosen i32[32], choice
 * i32[32, 16], pick i32[32, 16], mark fp32[5, 8], head e4m3[135168, 2048], s_head fp32[1], count i32[1],
 * head_code fp32[1], projection fp16[256, 2048], predecessor fp16[135168, 256], successor fp16[135168, 256],
 * s_att fp32[5, 4], s_qkv fp32[5, 3], norm fp32[2048], scrap i32[32], norms fp32[10, 2048], conv fp16[10,
 * 512, 2048], base fp32[10, 2, 2, 2048], q_norms fp32[5, 128], k_norms fp32[5, 128], qkv e4m3[5, 4096,
 * 2048], o e4m3[5, 2048, 2048], gate_up e4m3[5, 18432, 2048], down e4m3[5, 2048, 9216], s_in fp32[10], s_o
 * fp32[5], s_gate fp32[5, 2], s_down fp32[5], taps fp16[32, 10240], taps8 e4m3[32, 10240], h fp16[32, 2048],
 * h8 e4m3[32, 2048], fc e4m3[2048, 10240], hidden_norm fp16[2048], context_kv e4m3[10240, 2048], s fp32[14] */
int prepare_megakernel_draft_with_context(void);
int launch_megakernel_draft_with_context(void* const* tensors, void* stream);

/* verify.cu
 * Per layer: x8 = norm(x); q, k, v = qkv(x8); a8 = attention(q, cache); x += o(a8); x8 = norm(x); h = fc1(x8);
 * x += fc2(h); hidden = the last x in fp32.
 * Built for: 4928 instructions, 2316 barriers, 32 rows, taps after layers 1, 7, 13, 19, 25.
 * Tensors, in order (25):
 * x fp16[32, 2048], x8 e4m3[32, 2048], q fp16[32, 2048], part fp32[8, 65, 128], a8 e4m3[32, 2048], h
 * e4m3[32, 9216], hidden fp32[32, 2048], tap fp16[32, 10240], rope fp32[32, 128], row i32[1], wqkv e4m3[28,
 * 65536, 128], wo e4m3[28, 32768, 128], w1 e4m3[28, 147456, 128], w2 e4m3[28, 147456, 128], kv e4m3[112, 8,
 * 3328, 256], v_codes e4m3[28, 8, 3328, 256], norm1 fp16[28, 2048], norm2 fp16[28, 2048], s_norm1 fp32[28],
 * s_norm2 fp32[28], s_qkv fp32[28, 3], s_att fp32[28, 4], s_o fp32[28], s_fc1 fp32[28, 2], s_fc2 fp32[28] */
int prepare_megakernel_verify(void);
int launch_megakernel_verify(void* const* tensors, void* stream);


#ifdef __cplusplus
}
#endif
