// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Quantize to E4M3: y = e4m3(x * scale[0]), saturating, for a [rows, 2048] fp16 tensor, into output rows `y_pitch` bytes
// apart: a column band of a wider E4M3 tensor (the drafter's input, one band a tapped layer). One warp per 512 values, 16
// values per lane. Stores with L2::evict_first so tapped states do not evict the residual stream from L2.

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

__global__ void __launch_bounds__(256) prefill_taps(const half* __restrict__ x, __nv_fp8_e4m3* __restrict__ y, const float* __restrict__ scale, int rows, int y_pitch) {
    const int part = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (part >= rows * 4) return;
    const float s = scale[0];
    const half* src = x + (size_t)part * 512 + lane * 16;
    __nv_fp8_e4m3* dst = y + (size_t)(part >> 2) * (size_t)y_pitch + (part & 3) * 512 + lane * 16;
    const uint4 a = *reinterpret_cast<const uint4*>(src);
    const uint4 b = *reinterpret_cast<const uint4*>(src + 8);
    const half2* ha = reinterpret_cast<const half2*>(&a);
    const half2* hb = reinterpret_cast<const half2*>(&b);
    alignas(16) __nv_fp8x2_storage_t out[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fa = __half22float2(ha[i]);
        const float2 fb = __half22float2(hb[i]);
        out[i]     = __nv_cvt_float2_to_fp8x2(make_float2(fa.x * s, fa.y * s), __NV_SATFINITE, __NV_E4M3);
        out[4 + i] = __nv_cvt_float2_to_fp8x2(make_float2(fb.x * s, fb.y * s), __NV_SATFINITE, __NV_E4M3);
    }
    const uint4 v = *reinterpret_cast<const uint4*>(out);
    asm volatile("st.relaxed.cta.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};\n"
        :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

extern "C" int launch_prefill_taps(void* x, void* y, void* scale, int rows, int y_pitch, void* stream) {
    // A lane loads 16 half elements (two uint4s) and stores 16 codes at once: x, y, and y_pitch are multiples of 16.
    if (rows < 0 || y_pitch < 2048 || y_pitch % 16 || reinterpret_cast<uintptr_t>(x) % 16 || reinterpret_cast<uintptr_t>(y) % 16)
        return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    prefill_taps<<<(rows * 4 + 7) / 8, 256, 0, (cudaStream_t)stream>>>((const half*)x, (__nv_fp8_e4m3*)y, (const float*)scale, rows, y_pitch);
    return (int)cudaGetLastError();
}

extern "C" int load_prefill_taps(void) {
    cudaFuncAttributes attributes;
    return (int)cudaFuncGetAttributes(&attributes, prefill_taps);
}
