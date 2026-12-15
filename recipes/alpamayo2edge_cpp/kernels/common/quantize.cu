// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Quantize to E4M3: y = e4m3(x * scale[0]), saturating, for a [rows, 512] fp16 tensor (one warp per row, 16 values per
// lane).

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
__global__ void common_quantize(const half* __restrict__ x, __nv_fp8_e4m3* __restrict__ y, const float* __restrict__ scale, int rows) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 5); int lane = threadIdx.x & 31; if (row >= rows) return;
    float s = scale[0]; const half* src = x + (size_t)row * 512 + lane * 16; __nv_fp8_e4m3* dst = y + (size_t)row * 512 + lane * 16;
    uint4 a = *reinterpret_cast<const uint4*>(src), b = *reinterpret_cast<const uint4*>(src + 8);
    const half* ha = reinterpret_cast<const half*>(&a); const half* hb = reinterpret_cast<const half*>(&b);
    alignas(16) uint8_t out[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) { out[i] = __nv_cvt_float_to_fp8(__half2float(ha[i]) * s, __NV_SATFINITE, __NV_E4M3); out[8 + i] = __nv_cvt_float_to_fp8(__half2float(hb[i]) * s, __NV_SATFINITE, __NV_E4M3); }
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<uint4*>(out);
}
extern "C" int launch_common_quantize(void* x, void* y, void* scale, int rows, void* stream) {
    common_quantize<<<(rows + 7) / 8, 256, 0, (cudaStream_t)stream>>>((const half*)x, (__nv_fp8_e4m3*)y, (const float*)scale, rows);
    return (int)cudaGetLastError();
}

extern "C" int load_common_quantize(void) {
    cudaFuncAttributes attributes;
    return (int)cudaFuncGetAttributes(&attributes, common_quantize);
}
