// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Shared implementation for the two prefill RMSNorm kernels (norm.cu and norm_first.cu):
// x fp16 [rows, 2048] -> E4M3 codes of (fp16(x * rrms) * w) / in_scale. fp32 statistics, eps 1e-5, fp16 weighting,
// saturating E4M3. `EvictLast` selects an L2::evict_last cache-priority hint (for inputs that a later kernel reads
// again, such as the residual stream) or L2::evict_first.
#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kPrefillNormHidden = 2048;
constexpr int kPrefillNormBlocks = 320;

template <bool EvictLast>
__device__ __forceinline__ uint4 prefill_norm_load(const half* ptr) {
  uint4 v;
  if constexpr (EvictLast) {
    asm volatile("{ .reg .b64 _policy; createpolicy.fractional.L2::evict_last.b64 _policy, 1.0; ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], _policy; }"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
  } else {
    asm volatile("{ .reg .b64 _policy; createpolicy.fractional.L2::evict_first.b64 _policy, 1.0; ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], _policy; }"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
  }
  return v;
}

template <bool EvictLast>
__global__ void __launch_bounds__(256) prefill_norm_impl(const half* __restrict__ x, const half* __restrict__ w,
                                                         __nv_fp8_e4m3* __restrict__ out, const float* __restrict__ in_scale,
                                                         int rows) {
  __shared__ float red[2][8];                                   // one warp sum each, for the rows of even and odd passes
  const int t = threadIdx.x, step = gridDim.x;
  int row = blockIdx.x; if (row >= rows) return;
  const float r = 1.0f / in_scale[0];
  const uint4 wraw = *reinterpret_cast<const uint4*>(w + t * 8); const half* wh = reinterpret_cast<const half*>(&wraw);
  uint4 raw = prefill_norm_load<EvictLast>(x + (size_t)row * kPrefillNormHidden + t * 8);
  for (int pass = 0; row < rows; ++pass, row += step) {
    uint4 next = raw;
    if (row + step < rows) next = prefill_norm_load<EvictLast>(x + (size_t)(row + step) * kPrefillNormHidden + t * 8);
    const half* h = reinterpret_cast<const half*>(&raw);
    float v[8]; float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = __half2float(h[i]); ss = fmaf(v[i], v[i], ss); }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    float* sums = red[pass & 1];
    if ((t & 31) == 0) sums[t >> 5] = ss;
    __syncthreads();                                              // the other buffer is rewritten only after every warp passed this
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += sums[i];
    const float rrms = rsqrtf(tot * (1.0f / kPrefillNormHidden) + 1e-5f);
    __align__(8) uint16_t o8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      // Keep both FP16 rounding points and the FP32 reduction order of the model in PyTorch.
      const half2 n = __floats2half2_rn(v[2 * i] * rrms, v[2 * i + 1] * rrms);
      const half2 weight = __halves2half2(wh[2 * i], wh[2 * i + 1]);
      const float2 y = __half22float2(__hmul2(n, weight));
      o8[i] = __nv_cvt_float2_to_fp8x2(make_float2(y.x * r, y.y * r), __NV_SATFINITE, __NV_E4M3);
    }
    *reinterpret_cast<uint2*>(out + (size_t)row * kPrefillNormHidden + t * 8) = *reinterpret_cast<uint2*>(o8);
    raw = next;
  }
}

}  // namespace
