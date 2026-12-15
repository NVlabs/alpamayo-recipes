// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RMSNorm to E4M3: x fp16 [rows, 2048] -> E4M3 codes of (fp16(x * rrms) * w) / in_scale. fp32 statistics, eps 1e-5, fp16
// weighting, saturating E4M3: the first norm of a prefill layer.
//
// A fixed grid of 320 blocks of 256 threads: block b takes the rows b, b + 320, ..., one row per pass with 8 elements per
// thread, and loads the next row while it reduces the current one. Per row the arithmetic and its order are those of the
// one-block-per-row kernel (kernels/drafter/context_norm.cu), so the codes are the same.
// x is loaded with an L2::evict_last cache-priority hint so that an input read again by a later kernel (the residual
// stream) is preferentially retained in L2 until the consumer reads or discards it.

#include "norm_common.cuh"

extern "C" int launch_prefill_norm_first(void* x, void* w, void* out, void* in_scale, int rows, void* stream) {
  if (rows <= 0) return rows < 0 ? (int)cudaErrorInvalidValue : 0;
  prefill_norm_impl<true><<<rows < kPrefillNormBlocks ? rows : kPrefillNormBlocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const half*>(x), static_cast<const half*>(w), static_cast<__nv_fp8_e4m3*>(out), static_cast<const float*>(in_scale), rows);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int load_prefill_norm_first(void) {
  cudaFuncAttributes attributes;
  return (int)cudaFuncGetAttributes(&attributes, prefill_norm_impl<true>);
}
