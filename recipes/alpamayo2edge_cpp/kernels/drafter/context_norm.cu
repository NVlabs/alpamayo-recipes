// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RMSNorm to E4M3: x fp16 [rows, 2048] -> E4M3 codes of fp16(x * rrms) * w * (1.0f / in_scale), using a rounded
// fp32 reciprocal multiply rather than direct division. fp32 statistics, eps 1e-5, fp16 weighting, saturating E4M3.
// One 256-thread block per row, 8 elements per thread.

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int HID = 2048;
__global__ void __launch_bounds__(256) drafter_context_norm_kernel(const half* __restrict__ x, const half* __restrict__ w, __nv_fp8_e4m3* __restrict__ out,
                                                                   const float* __restrict__ in_scale, int rows) {
  __shared__ float red[8];
  const int row = blockIdx.x; if (row >= rows) return;
  const half* xr = x + (size_t)row * HID + threadIdx.x * 8;
  uint4 raw = *reinterpret_cast<const uint4*>(xr); const half* h = reinterpret_cast<const half*>(&raw);
  float v[8]; float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) { v[i] = __half2float(h[i]); ss = fmaf(v[i], v[i], ss); }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) tot += red[i];
  const float rrms = rsqrtf(tot * (1.0f / HID) + 1e-5f), r = 1.0f / in_scale[0];
  uint4 wraw = *reinterpret_cast<const uint4*>(w + threadIdx.x * 8); const half* wh = reinterpret_cast<const half*>(&wraw);
  __align__(8) uint16_t o8[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    // Keep both FP16 rounding points and the FP32 reduction order of the model in PyTorch.
    const half2 n = __floats2half2_rn(v[2 * i] * rrms, v[2 * i + 1] * rrms);
    const half2 weight = __halves2half2(wh[2 * i], wh[2 * i + 1]);
    const float2 y = __half22float2(__hmul2(n, weight));
    o8[i] = __nv_cvt_float2_to_fp8x2(make_float2(y.x * r, y.y * r), __NV_SATFINITE, __NV_E4M3);
  }
  *reinterpret_cast<uint2*>(out + (size_t)row * HID + threadIdx.x * 8) = *reinterpret_cast<uint2*>(o8);
}
}  // namespace

extern "C" int launch_drafter_context_norm(void* x, void* w, void* out, void* in_scale, int rows, void* stream) {
  drafter_context_norm_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<const half*>(x), static_cast<const half*>(w), static_cast<__nv_fp8_e4m3*>(out), static_cast<const float*>(in_scale), rows);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int load_drafter_context_norm(void) {
  cudaFuncAttributes attributes;
  return (int)cudaFuncGetAttributes(&attributes, drafter_context_norm_kernel);
}
