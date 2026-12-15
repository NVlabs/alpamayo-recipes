// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Quantize to E4M3: y = e4m3(x * scale[0]), saturating, for a [rows, 512] fp16 tensor (one warp per row, 16 values per
// lane): the attention's output of a vision encoder layer.
//
// A row of the input is dropped from the L2 cache once its warp has read it (discard.global.L2), so an input nobody
// reads again is not written back to memory: `x` is undefined afterwards. Nothing is dropped when `x` does not start on
// a 128-byte line.

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
__global__ void vision_quantize(const half* __restrict__ x, __nv_fp8_e4m3* __restrict__ y, const float* __restrict__ scale, int rows, int drop) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 5); int lane = threadIdx.x & 31; if (row >= rows) return;
    float s = scale[0]; const half* src = x + (size_t)row * 512 + lane * 16; __nv_fp8_e4m3* dst = y + (size_t)row * 512 + lane * 16;
    uint4 a = *reinterpret_cast<const uint4*>(src), b = *reinterpret_cast<const uint4*>(src + 8);
    const half2* ha2 = reinterpret_cast<const half2*>(&a); const half2* hb2 = reinterpret_cast<const half2*>(&b);
    alignas(16) uint16_t out2[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fa = __half22float2(ha2[i]);
        const float2 fb = __half22float2(hb2[i]);
        out2[i] = __nv_cvt_float2_to_fp8x2(make_float2(fa.x * s, fa.y * s), __NV_SATFINITE, __NV_E4M3);
        out2[4 + i] = __nv_cvt_float2_to_fp8x2(make_float2(fb.x * s, fb.y * s), __NV_SATFINITE, __NV_E4M3);
    }
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(out2);
    __syncwarp();
    if (drop && (lane & 3) == 0) asm volatile("discard.global.L2 [%0], 128;" :: "l"(src) : "memory");   // this lane's line: the four lanes that share it have read it
}
extern "C" int launch_vision_quantize(void* x, void* y, void* scale, int rows, void* stream) {
    if (rows < 0 || (reinterpret_cast<uintptr_t>(x) & 15u) != 0 || (reinterpret_cast<uintptr_t>(y) & 15u) != 0)
        return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    vision_quantize<<<(rows + 7) / 8, 256, 0, (cudaStream_t)stream>>>((const half*)x, (__nv_fp8_e4m3*)y, (const float*)scale, rows, (((unsigned long long)x & 127ull) == 0) ? 1 : 0);
    return (int)cudaGetLastError();
}

extern "C" int load_vision_quantize(void) {
    cudaFuncAttributes attributes;
    return (int)cudaFuncGetAttributes(&attributes, vision_quantize);
}
