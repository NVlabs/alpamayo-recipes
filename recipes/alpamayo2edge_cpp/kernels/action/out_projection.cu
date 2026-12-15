// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The action head's output projection and Euler update, one launch per step.
//
//   h = fp16(resid + delta)                           the last layer's residual stream
//   n = RMSNorm(h, w_norm)                            fp32 statistics, fp16 weighting, eps 1e-5
//   y_j = fp16(sum_k n_k * wout[j][k]) + bout[j]      j = 0, 1
//   x[row][j] += dt * float(y_j)
//
// One warp per row (16 values per lane), 8 rows per 256-thread block. dt is read from device memory.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
namespace {
constexpr int H = 512; constexpr float EPS = 1e-5f;
__global__ void action_out_projection(const half* __restrict__ resid, const half* __restrict__ delta, const half* __restrict__ wn, const half* __restrict__ wout,
                                     const half* __restrict__ bout, const float* __restrict__ dt, float* __restrict__ x, int rows) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (row >= rows) return;
  const size_t off = (size_t)row * H + lane * 16;
  uint4 r0 = *reinterpret_cast<const uint4*>(resid + off), r1 = *reinterpret_cast<const uint4*>(resid + off + 8);
  uint4 d0 = *reinterpret_cast<const uint4*>(delta + off), d1 = *reinterpret_cast<const uint4*>(delta + off + 8);
  uint4 w0 = *reinterpret_cast<const uint4*>(wn + lane * 16), w1 = *reinterpret_cast<const uint4*>(wn + lane * 16 + 8);
  uint4 a0 = *reinterpret_cast<const uint4*>(wout + lane * 16), a1 = *reinterpret_cast<const uint4*>(wout + lane * 16 + 8);
  uint4 b0 = *reinterpret_cast<const uint4*>(wout + H + lane * 16), b1 = *reinterpret_cast<const uint4*>(wout + H + lane * 16 + 8);
  const half *rh = (const half*)&r0, *rh1 = (const half*)&r1, *dh = (const half*)&d0, *dh1 = (const half*)&d1, *wh = (const half*)&w0, *wh1 = (const half*)&w1;
  const half *ah = (const half*)&a0, *ah1 = (const half*)&a1, *bh = (const half*)&b0, *bh1 = (const half*)&b1;
  float v[16], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) { v[i] = __half2float(__hadd(rh[i], dh[i])); v[8 + i] = __half2float(__hadd(rh1[i], dh1[i])); }
#pragma unroll
  for (int i = 0; i < 16; ++i) ss = fmaf(v[i], v[i], ss);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rr = rsqrtf(ss * (1.f / H) + EPS);
  float y0 = 0.f, y1 = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const half n = __float2half_rn(v[i] * rr);
    const float nw = __half2float(__float2half_rn(__half2float(n) * __half2float(i < 8 ? wh[i] : wh1[i - 8])));
    y0 = fmaf(nw, __half2float(i < 8 ? ah[i] : ah1[i - 8]), y0); y1 = fmaf(nw, __half2float(i < 8 ? bh[i] : bh1[i - 8]), y1);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { y0 += __shfl_xor_sync(0xffffffffu, y0, o); y1 += __shfl_xor_sync(0xffffffffu, y1, o); }
  if (lane == 0) {
    const float d = dt[0];
    x[row * 2] += d * __half2float(__hadd(__float2half_rn(y0), bout[0]));
    x[row * 2 + 1] += d * __half2float(__hadd(__float2half_rn(y1), bout[1]));
  }
}
}  // namespace
extern "C" int launch_action_out_projection(void* resid, void* delta, void* w_norm, void* wout, void* bout, void* dt, void* x, int rows, void* stream) {
  action_out_projection<<<(rows + 7) / 8, 256, 0, (cudaStream_t)stream>>>((const half*)resid, (const half*)delta, (const half*)w_norm, (const half*)wout, (const half*)bout,
                                                                          (const float*)dt, (float*)x, rows);
  return (int)cudaGetLastError();
}

extern "C" int load_action_out_projection(void) {
  cudaFuncAttributes attributes;
  return (int)cudaFuncGetAttributes(&attributes, action_out_projection);
}
