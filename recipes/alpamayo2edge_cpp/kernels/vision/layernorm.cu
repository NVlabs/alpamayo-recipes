// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// LayerNorm to E4M3 codes, width 1152: a norm of a vision encoder layer.
//
//   out = E4M3(((x - mean) * rsqrt(var + eps) * weight + bias) / out_scale), saturating; fp32 statistics, eps 1e-6
//
// Uses 256 threads (8 warps per block, 1 row per warp) and holds only one row's 36 floats in registers (no
// double-buffered half prefetch), cutting register pressure so 4 blocks/SM reach 67% occupancy.

#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_bf16.h>

__global__ void __launch_bounds__(256, 4) vision_layernorm(const half* __restrict__ x, const float* __restrict__ weight, const float* __restrict__ bias, __nv_fp8_e4m3* __restrict__ output, const float* __restrict__ output_scale, const unsigned char* __restrict__ drop, int drop_stride, int num_rows, int ld_in, int grid_size) {
    __shared__ __align__(128) float weight_smem[1152];
    __shared__ __align__(128) float bias_smem[1152];
    // Load weight and bias cooperatively across all 256 threads (1152 / 4 = 288 float4s)
    {
        const int tid = (int)threadIdx.x;
        const uint4* w4 = reinterpret_cast<const uint4*>(weight);
        const uint4* b4 = reinterpret_cast<const uint4*>(bias);
        uint4* ws4 = reinterpret_cast<uint4*>(weight_smem);
        uint4* bs4 = reinterpret_cast<uint4*>(bias_smem);
        ws4[tid] = w4[tid];
        bs4[tid] = b4[tid];
        if (tid < 32) {
            ws4[tid + 256] = w4[tid + 256];
            bs4[tid + 256] = b4[tid + 256];
        }
    }
    __syncthreads();

    const float _scale = output_scale[0];
    const float _rscale = 1.0f / _scale;
    const int _warp = (int)(threadIdx.x >> 5);
    const int _lane = (int)(threadIdx.x & 31);
    const int _stride = grid_size * 8;
    const int _row0 = (int)blockIdx.x * 8 + _warp;

    for (int _row = _row0; _row < num_rows; _row += _stride) {
        const half* _xrow = x + (size_t)_row * (size_t)ld_in;
        uint2 _raw[9];
        #pragma unroll
        for (int _i = 0; _i < 9; _i++) {
            _raw[_i] = *reinterpret_cast<const uint2*>(_xrow + _lane * 4 + _i * 128);
        }
        if (drop != nullptr) {
            const unsigned char* _dead = drop + (size_t)_row * (size_t)drop_stride;
            for (int _d = _lane * 128; _d < drop_stride; _d += 32 * 128)
                asm volatile("discard.global.L2 [%0], 128;" :: "l"(_dead + _d) : "memory");
        }
        float centered[36];
        float _sum = 0.0f;
        #pragma unroll
        for (int _i = 0; _i < 9; _i++) {
            const half2* _h2 = reinterpret_cast<const half2*>(&_raw[_i]);
            const float2 _f0 = __half22float2(_h2[0]);
            const float2 _f1 = __half22float2(_h2[1]);
            centered[_i * 4 + 0] = _f0.x; _sum = __fadd_rn(_sum, _f0.x);
            centered[_i * 4 + 1] = _f0.y; _sum = __fadd_rn(_sum, _f0.y);
            centered[_i * 4 + 2] = _f1.x; _sum = __fadd_rn(_sum, _f1.x);
            centered[_i * 4 + 3] = _f1.y; _sum = __fadd_rn(_sum, _f1.y);
        }
        #pragma unroll
        for (int _mask = 16; _mask > 0; _mask >>= 1) {
            _sum = __fadd_rn(_sum, __shfl_xor_sync(0xffffffffu, _sum, _mask));
        }
        float _sq = 0.0f;
        #pragma unroll
        for (int _k = 0; _k < 36; _k++) {
            centered[_k] = fmaf(_sum, -0.0008680555555555555f, centered[_k]);
            _sq = fmaf(centered[_k], centered[_k], _sq);
        }
        #pragma unroll
        for (int _mask = 16; _mask > 0; _mask >>= 1) {
            _sq = __fadd_rn(_sq, __shfl_xor_sync(0xffffffffu, _sq, _mask));
        }
        const float _inv_std = rsqrtf(fmaf(_sq, 0.0008680555555555555f, 1e-06f));
        __nv_fp8_e4m3* _out_row = output + (size_t)_row * 1152;
        #pragma unroll
        for (int _c = 0; _c < 9; _c++) {
            const uint4 _wv = *reinterpret_cast<const uint4*>(weight_smem + _lane * 4 + _c * 128);
            const uint4 _bv = *reinterpret_cast<const uint4*>(bias_smem + _lane * 4 + _c * 128);
            const float* _w = reinterpret_cast<const float*>(&_wv);
            const float* _b = reinterpret_cast<const float*>(&_bv);
            float _q[4];
            #pragma unroll
            for (int _j = 0; _j < 4; _j++) {
                const float _affine = fmaf(_w[_j], __fmul_rn(centered[_c * 4 + _j], _inv_std), _b[_j]);
                const float _rounded = __half2float(__float2half(_affine));
                const float _q0 = __fmul_rn(_rounded, _rscale);
                const float _rem = fmaf(-_q0, _scale, _rounded);
                const float _q1 = fmaf(_rem, _rscale, _q0);
                _q[_j] = _rounded ? _q1 : _rounded;
            }
            const __nv_fp8x2_storage_t _lo = __nv_cvt_float2_to_fp8x2(make_float2(_q[0], _q[1]), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t _hi = __nv_cvt_float2_to_fp8x2(make_float2(_q[2], _q[3]), __NV_SATFINITE, __NV_E4M3);
            *reinterpret_cast<unsigned*>(_out_row + _lane * 4 + _c * 128) = (unsigned)_lo | ((unsigned)_hi << 16);
        }
    }
}

extern "C" int launch_vision_layernorm(void* x, void* weight, void* bias, void* output, void* output_scale, void* drop, int drop_stride, int num_rows, int ld_in, int grid_size, void* stream) {
    if (num_rows < 0 || grid_size < 1 || ld_in < 1152 || (ld_in % 4) != 0 || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        return (int)cudaErrorInvalidValue;
    if (num_rows == 0) return 0;
    dim3 grid(grid_size, 1);
    dim3 block(256);
    vision_layernorm<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)x, (const float*)weight, (const float*)bias, (__nv_fp8_e4m3*)output, (const float*)output_scale,
        ((((unsigned long long)drop & 127ull) == 0 && drop_stride > 0 && (drop_stride % 128) == 0) ? (const unsigned char*)drop : (const unsigned char*)nullptr), drop_stride,
        num_rows, ld_in, grid_size
    );
    cudaError_t _err = cudaGetLastError();
    return (int)_err;
}

extern "C" int load_vision_layernorm(void) {
    cudaFuncAttributes attributes;
    return (int)cudaFuncGetAttributes(&attributes, vision_layernorm);
}
