// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Two LayerNorms in a row to E4M3, width 1152: the vision encoder's last norm and the projector's.
//
//   x = fp16(a + b);  out = E4M3(LN2(fp16(LN1(x))) / scale), saturating
//
// Persistent 80 blocks of 256 threads (8 warps per block, 1 warp per row, 36 values per lane), with weights/biases
// cached in shared memory and zero __syncthreads() per row. `a` is loaded with L2::evict_normal.

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int HID = 1152, TPB = 256, GRID = 80;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__global__ void __launch_bounds__(TPB, 4) vision_post_norm_kernel(const half* __restrict__ a, const half* __restrict__ b,
    const float* __restrict__ g1, const float* __restrict__ b1, const float* __restrict__ g2, const float* __restrict__ b2,
    __nv_fp8_e4m3* __restrict__ out, const float* __restrict__ scale, int rows, int lda, int ldb) {
  __shared__ __align__(128) float sg1[HID], sb1[HID], sg2[HID], sb2[HID];
  {
    const int tid = (int)threadIdx.x;
    reinterpret_cast<uint4*>(sg1)[tid] = reinterpret_cast<const uint4*>(g1)[tid];
    reinterpret_cast<uint4*>(sb1)[tid] = reinterpret_cast<const uint4*>(b1)[tid];
    reinterpret_cast<uint4*>(sg2)[tid] = reinterpret_cast<const uint4*>(g2)[tid];
    reinterpret_cast<uint4*>(sb2)[tid] = reinterpret_cast<const uint4*>(b2)[tid];
    if (tid < 32) {
      reinterpret_cast<uint4*>(sg1)[tid + 256] = reinterpret_cast<const uint4*>(g1)[tid + 256];
      reinterpret_cast<uint4*>(sb1)[tid + 256] = reinterpret_cast<const uint4*>(b1)[tid + 256];
      reinterpret_cast<uint4*>(sg2)[tid + 256] = reinterpret_cast<const uint4*>(g2)[tid + 256];
      reinterpret_cast<uint4*>(sb2)[tid + 256] = reinterpret_cast<const uint4*>(b2)[tid + 256];
    }
  }
  __syncthreads();

  const float r = 1.0f / scale[0];
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int stride = (int)gridDim.x * 8;

  for (int row = (int)blockIdx.x * 8 + warp; row < rows; row += stride) {
    const half* pa = a + (size_t)row * lda;
    const half* pb = b + (size_t)row * ldb;
    if (lda >= HID + 128) {
      uint2 ignored;
      asm volatile("{ .reg .b64 _policy; createpolicy.fractional.L2::evict_normal.b64 _policy, 1.0; ld.global.nc.L2::cache_hint.v2.u32 {%0, %1}, [%2], _policy; }"
                   : "=r"(ignored.x), "=r"(ignored.y) : "l"(pa + HID + lane * 4) : "memory");
      (void)ignored;
    }
    float v[36];
    float s1 = 0.0f;
#pragma unroll
    for (int c = 0; c < 9; ++c) {
      const int col = lane * 4 + c * 128;
      uint2 ra;
      asm volatile("{ .reg .b64 _policy; createpolicy.fractional.L2::evict_normal.b64 _policy, 1.0; ld.global.nc.L2::cache_hint.v2.u32 {%0, %1}, [%2], _policy; }"
                   : "=r"(ra.x), "=r"(ra.y) : "l"(pa + col) : "memory");
      const uint2 rb = *reinterpret_cast<const uint2*>(pb + col);
      const half2* ha2 = reinterpret_cast<const half2*>(&ra);
      const half2* hb2 = reinterpret_cast<const half2*>(&rb);
      const float2 f0 = __half22float2(__hadd2(ha2[0], hb2[0]));
      const float2 f1 = __half22float2(__hadd2(ha2[1], hb2[1]));
      v[c * 4 + 0] = f0.x; v[c * 4 + 1] = f0.y; v[c * 4 + 2] = f1.x; v[c * 4 + 3] = f1.y;
      s1 += f0.x + f0.y + f1.x + f1.y;
    }
    const float mu1 = warp_sum(s1) * (1.0f / HID);
    float ss1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 36; ++i) { v[i] -= mu1; ss1 = fmaf(v[i], v[i], ss1); }
    const float inv1 = rsqrtf(warp_sum(ss1) * (1.0f / HID) + 1e-6f);
    float s2 = 0.0f;
#pragma unroll
    for (int c = 0; c < 9; ++c) {
      const int col = lane * 4 + c * 128;
      const uint4 gw = *reinterpret_cast<const uint4*>(sg1 + col);
      const uint4 bw = *reinterpret_cast<const uint4*>(sb1 + col);
      const float* gp = reinterpret_cast<const float*>(&gw);
      const float* bp = reinterpret_cast<const float*>(&bw);
      const half2 h0 = __floats2half2_rn(fmaf(v[c * 4 + 0] * inv1, gp[0], bp[0]), fmaf(v[c * 4 + 1] * inv1, gp[1], bp[1]));
      const half2 h1 = __floats2half2_rn(fmaf(v[c * 4 + 2] * inv1, gp[2], bp[2]), fmaf(v[c * 4 + 3] * inv1, gp[3], bp[3]));
      const float2 f0 = __half22float2(h0);
      const float2 f1 = __half22float2(h1);
      v[c * 4 + 0] = f0.x; v[c * 4 + 1] = f0.y; v[c * 4 + 2] = f1.x; v[c * 4 + 3] = f1.y;
      s2 += f0.x + f0.y + f1.x + f1.y;
    }
    const float mu2 = warp_sum(s2) * (1.0f / HID);
    float ss2 = 0.0f;
#pragma unroll
    for (int i = 0; i < 36; ++i) { v[i] -= mu2; ss2 = fmaf(v[i], v[i], ss2); }
    const float inv2 = rsqrtf(warp_sum(ss2) * (1.0f / HID) + 1e-6f);
    __nv_fp8_e4m3* dst = out + (size_t)row * HID;
#pragma unroll
    for (int c = 0; c < 9; ++c) {
      const int col = lane * 4 + c * 128;
      const uint4 gw = *reinterpret_cast<const uint4*>(sg2 + col);
      const uint4 bw = *reinterpret_cast<const uint4*>(sb2 + col);
      const float* gp = reinterpret_cast<const float*>(&gw);
      const float* bp = reinterpret_cast<const float*>(&bw);
      const half2 h0 = __floats2half2_rn(fmaf(v[c * 4 + 0] * inv2, gp[0], bp[0]), fmaf(v[c * 4 + 1] * inv2, gp[1], bp[1]));
      const half2 h1 = __floats2half2_rn(fmaf(v[c * 4 + 2] * inv2, gp[2], bp[2]), fmaf(v[c * 4 + 3] * inv2, gp[3], bp[3]));
      const float2 f0 = __half22float2(h0);
      const float2 f1 = __half22float2(h1);
      const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * r, f0.y * r), __NV_SATFINITE, __NV_E4M3);
      const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * r, f1.y * r), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<uint32_t*>(dst + col) = (uint32_t)lo | ((uint32_t)hi << 16);
    }
  }
}
}  // namespace

extern "C" int launch_vision_post_norm(void* a, void* b, void* g1, void* b1, void* g2, void* b2, void* out, void* scale, int rows, int lda, int ldb, void* stream) {
  if (lda < HID || lda % 4 || ldb < HID || ldb % 4) return (int)cudaErrorInvalidValue;
  const int blocks = ((rows + 7) / 8) < GRID ? ((rows + 7) / 8) : GRID;
  if (blocks > 0)
    vision_post_norm_kernel<<<blocks, TPB, 0, (cudaStream_t)stream>>>((const half*)a, (const half*)b, (const float*)g1, (const float*)b1, (const float*)g2, (const float*)b2,
                                                                       (__nv_fp8_e4m3*)out, (const float*)scale, rows, lda, ldb);
  return (int)cudaGetLastError();
}

extern "C" int load_vision_post_norm(void) {
  cudaFuncAttributes attributes;
  return (int)cudaFuncGetAttributes(&attributes, vision_post_norm_kernel);
}
