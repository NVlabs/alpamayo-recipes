// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Add the residual, RMSNorm the sum, write it as E4M3: a norm of a single token's step. Width 2048.
//
//   r   = fp16(x + residual)                                             also written out: the updated residual stream
//   out = E4M3(fp16(fp16(r * rsqrt(mean(r^2) + eps)) * weight) / out_scale), saturating; fp32 statistics, eps 1e-6

#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_bf16.h>

__global__ void decode_norm(const half* __restrict__ hidden_states, const half* __restrict__ residual, const half* __restrict__ weight, half* __restrict__ residual_output, __nv_fp8_e4m3* __restrict__ output, const float* __restrict__ output_scale, int num_rows) {
    const int _kd_lane = threadIdx.x & 31;
    const int _kd_wid = threadIdx.x >> 5;
    const size_t _row_off = (size_t)blockIdx.x * 2048;
    __align__(8) half x_storage[4];
    #pragma unroll
    for (int _i = 0; _i < 1; _i++) {
        *(uint2*)&x_storage[_i * 4] = *(const uint2*)(hidden_states + _row_off + ((size_t)threadIdx.x * 4 + (size_t)_i * 2048));
    }
    __align__(8) half residual_storage[4];
    #pragma unroll
    for (int _i = 0; _i < 1; _i++) {
        *(uint2*)&residual_storage[_i * 4] = *(const uint2*)(residual + _row_off + ((size_t)threadIdx.x * 4 + (size_t)_i * 2048));
    }
    __align__(8) half weight_storage[4];
    #pragma unroll
    for (int _i = 0; _i < 1; _i++) {
        *(uint2*)&weight_storage[_i * 4] = *(const uint2*)(weight + ((size_t)threadIdx.x * 4 + (size_t)_i * 2048));
    }
    __align__(8) half updated_residual_storage[4];
    float updated_residual_fp32[4];
    float normalized_fp32[4];
    __shared__ __align__(128) float reduce_smem[16];
    // vectorized add [fp16x2, (4 / 2) iters]
    for (int _i = 0; _i < (4 / 2); _i += 1) {
        reinterpret_cast<half2*>(updated_residual_storage)[_i] = __hadd2_rn(reinterpret_cast<half2*>(x_storage)[_i], reinterpret_cast<half2*>(residual_storage)[_i]);
    }
    #pragma unroll
    for (int _i = 0; _i < 1; _i++) {
        uint2 _sv = *(const uint2*)&updated_residual_storage[_i * 4];
        *(uint2*)(residual_output + _row_off + ((size_t)threadIdx.x * 4 + (size_t)_i * 2048)) = _sv;
    }
    for (int _i = 0; _i < 4; _i += 1) {
        updated_residual_fp32[_i] = __half2float(updated_residual_storage[_i]);
    }
    float warp_ss = (float)0;
    #pragma unroll
    for (int _wred_warp_ss_k = 0; _wred_warp_ss_k < 4; _wred_warp_ss_k++) {
        warp_ss += updated_residual_fp32[_wred_warp_ss_k] * updated_residual_fp32[_wred_warp_ss_k];
    }
    for (int _mask = 16; _mask > 0; _mask >>= 1) {
        warp_ss += __shfl_xor_sync(0xffffffff, warp_ss, _mask);
    }
    if (_kd_lane == 0) reduce_smem[_kd_wid] = warp_ss;
    __syncthreads();
    float block_ss = (_kd_lane < 16) ? reduce_smem[_kd_lane] : (float)0;
    for (int _mask = 8; _mask > 0; _mask >>= 1) {
        float _peer = __shfl_xor_sync(0xffffffff, block_ss, _mask);
        block_ss += _peer;
    }
    block_ss = __shfl_sync(0xffffffff, block_ss, 0);
    float _t_1;
    _t_1 = block_ss * 0.00048828125f;
    float _t_2;
    _t_2 = _t_1 + 1e-06f;
    float _rrms_0;
    _rrms_0 = rsqrtf(_t_2);
    for (int _i = 0; _i < 4; _i += 1) {
        normalized_fp32[_i] = updated_residual_fp32[_i] * _rrms_0;
    }
    __align__(8) half normalized_storage[4];
    __align__(8) half weighted_storage[4];
    float weighted_fp32[4];
    for (int _i = 0; _i < 4; _i += 1) {
        normalized_storage[_i] = __float2half(normalized_fp32[_i]);
    }
    // vectorized mul [fp16x2, (4 / 2) iters]
    for (int _i = 0; _i < (4 / 2); _i += 1) {
        reinterpret_cast<half2*>(weighted_storage)[_i] = __hmul2_rn(reinterpret_cast<half2*>(normalized_storage)[_i], reinterpret_cast<half2*>(weight_storage)[_i]);
    }
    for (int _i = 0; _i < 4; _i += 1) {
        weighted_fp32[_i] = __half2float(weighted_storage[_i]);
    }
    __align__(4) __nv_fp8_e4m3 quantized_e4m3[4];
    // quantize: quantized_e4m3 = fp8_e4m3(weighted_fp32 / output_scale)
    for (int _i = 0; _i < 4; _i += 1) {
        float _q_scaled = (float)weighted_fp32[_i] / output_scale[0];
        __nv_fp8_storage_t _q_bits = __nv_cvt_float_to_fp8(_q_scaled, __NV_SATFINITE, __NV_E4M3);
        ((__nv_fp8_storage_t*)quantized_e4m3)[_i] = _q_bits;
    }
    #pragma unroll
    for (int _i = 0; _i < 1; _i++) {
        unsigned _sv = *(const unsigned*)&quantized_e4m3[_i * 4];
        *(unsigned*)(output + _row_off + ((size_t)threadIdx.x * 4 + (size_t)_i * 2048)) = _sv;
    }
}

extern "C" int launch_decode_norm(void* hidden_states, void* residual, void* weight, void* residual_output, void* output, void* output_scale, int num_rows, void* stream) {
    if (num_rows < 1) return (int)cudaErrorInvalidValue;       // a block per row
    dim3 grid(num_rows, 1);
    dim3 block(512);
    decode_norm<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)hidden_states, (const half*)residual, (const half*)weight, (half*)residual_output, (__nv_fp8_e4m3*)output, (const float*)output_scale, num_rows
    );
    cudaError_t _err = cudaGetLastError();
    return (int)_err;
}

extern "C" int load_decode_norm(void) {
    cudaFuncAttributes attributes;
    return (int)cudaFuncGetAttributes(&attributes, decode_norm);
}
