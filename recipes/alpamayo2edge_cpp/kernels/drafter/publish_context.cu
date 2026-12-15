// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Context rows into the drafter's E4M3 cache, all 5 layers in one launch: per-head RMSNorm and rotate-half RoPE on k, k and v written
// at cache rows start.. .
//   kv fp16 [rows, 5 * 2048], layer l at columns l * 2048: k (8 heads x 128) | v (8 x 128); k_norm fp32 [5, 128]; rope fp32 [rows, 128] = cos | sin
//   k_codes, v_codes E4M3 [5, 8, capacity, 128]:  k_codes = E4M3(rope(norm(k)) * k_encode[l]),  v_codes = E4M3(v * v_encode[l])
// Grid (rows, 5), 128 threads (thread = channel of a head).

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace {
constexpr int D = 128, HKV = 8, LAYERS = 5;
constexpr float EPS = 1e-5f;

__global__ void drafter_publish_context(const __half* __restrict__ kv, const float* __restrict__ k_norm, const float* __restrict__ rope,
                                           __nv_fp8_e4m3* __restrict__ k_codes, __nv_fp8_e4m3* __restrict__ v_codes,
                                           const float* __restrict__ k_encode, const float* __restrict__ v_encode, int capacity, int start) {
    __shared__ float hv[D];
    __shared__ float red[4];
    const int m = blockIdx.x, l = blockIdx.y, d = threadIdx.x, pos = start + m;
    const __half* row = kv + ((size_t)m * LAYERS + l) * 2 * HKV * D;
    const float* w = k_norm + l * D;
    const float ke = k_encode[l], ve = v_encode[l];
    const float c = rope[(size_t)m * D + (d & 63)], s = rope[(size_t)m * D + 64 + (d & 63)];
    const size_t plane = (size_t)l * HKV * capacity;
    for (int h = 0; h < HKV; ++h) {
        const float x = __half2float(row[h * D + d]);
        float ss = x * x;
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if ((d & 31) == 0) red[d >> 5] = ss;
        __syncthreads();
        const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / D + EPS);
        hv[d] = x * inv * w[d];
        __syncthreads();
        const float r = d < 64 ? fmaf(hv[d], c, -__fmul_rn(hv[d + 64], s)) : fmaf(hv[d], c, __fmul_rn(hv[d - 64], s));
        k_codes[(plane + (size_t)h * capacity + pos) * D + d] = __nv_fp8_e4m3(r * ke);
        __syncthreads();
    }
    for (int h = 0; h < HKV; ++h) v_codes[(plane + (size_t)h * capacity + pos) * D + d] = __nv_fp8_e4m3(__half2float(row[(HKV + h) * D + d]) * ve);
}
}  // namespace

extern "C" int launch_drafter_publish_context(void* kv, void* k_norm, void* rope, void* k_codes, void* v_codes, void* k_encode, void* v_encode,
                                                 int rows, int capacity, int start, void* stream) {
    if (rows <= 0) return 0;
    if (start < 0 || capacity < start || rows > capacity - start) return (int)cudaErrorInvalidValue;
    drafter_publish_context<<<dim3(rows, LAYERS), 128, 0, (cudaStream_t)stream>>>((const __half*)kv, (const float*)k_norm, (const float*)rope,
        (__nv_fp8_e4m3*)k_codes, (__nv_fp8_e4m3*)v_codes, (const float*)k_encode, (const float*)v_encode, capacity, start);
    return (int)cudaGetLastError();
}

extern "C" int load_drafter_publish_context(void) {
    cudaFuncAttributes attributes;
    return (int)cudaFuncGetAttributes(&attributes, drafter_publish_context);
}
