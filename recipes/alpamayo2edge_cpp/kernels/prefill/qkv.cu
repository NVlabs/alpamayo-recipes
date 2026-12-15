// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// q, k and v of a prefill layer in one GEMM, written straight into the attention's layouts.
//
//   q | k | v = acc * scale        columns: 16 query heads x 128, then 8 key heads x 128, then 8 value heads x 128
//   query    E4M3(RoPE(q) * q_encode)
//   k_codes  E4M3(RoPE(k) * k_encode) at cache rows cache_start..
//   v_codes  E4M3(v * v_encode) at the same rows
//
// One epilogue pass per K head and per V head. V goes out as its codes only: every reader of the cache takes V's codes.

#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__device__ __forceinline__ uint64_t _kx_smem_desc_swz_128b_lbo16_sbo1024(uint32_t addr) {
    uint64_t desc = 0;
    desc |= ((uint64_t)(addr >> 4)) & 0x3FFF;           // bits [0:13] base
    desc |= ((uint64_t)(16 >> 4) & 0x3FFF) << 16;    // bits [16:29] LBO
    desc |= ((uint64_t)(1024 >> 4) & 0x3FFF) << 32;    // bits [32:45] SBO
    desc |= (1ULL << 46);                                // bits [46:48] base mode
    desc |= ((uint64_t)2) << 61;               // bits [61:63] swz=128B
    return desc;  // LBO=16, SBO=1024, swz=128B
}

namespace kl {
__device__ __forceinline__ uint32_t elect_one() {
    uint32_t pred = 0;
    asm volatile(
        "{\n\t"
        ".reg .pred %%px;\n\t"
        "elect.sync _|%%px, %1;\n\t"
        "@%%px mov.s32 %0, 1;\n\t"
        "}"
        : "+r"(pred)
        : "r"(0xFFFFFFFF)
    );
    return pred;
}
}  // namespace kl
__global__ void __launch_bounds__(256, 1) prefill_qkv(const __grid_constant__ CUtensorMap tma_A, const __grid_constant__ CUtensorMap tma_B, __nv_fp8_e4m3* __restrict__ query, __nv_fp8_e4m3* __restrict__ k_codes, __nv_fp8_e4m3* __restrict__ v_codes, const float* __restrict__ rope, const float* __restrict__ in_scale, const float* __restrict__ q_encode, const float* __restrict__ k_encode, const float* __restrict__ v_encode, int M, int N, int K, int grid_n, int grid_size, int cache_start) {
    const int _kd_warp_idx = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
    unsigned _kd_cluster_rank, _kd_cluster_size;
    asm volatile("mov.b32 %0, %%cluster_ctarank;\n" : "=r"(_kd_cluster_rank));
    asm volatile("mov.b32 %0, %%cluster_nctarank;\n" : "=r"(_kd_cluster_size));
    int _cta_rank = (int)(_kd_cluster_rank % 2u);
    __shared__ __align__(8) uint64_t _kl_mbar_arena[16];
    const uint32_t _kl_mbar_arena_base = (uint32_t)__cvta_generic_to_shared(&_kl_mbar_arena[0]);
    // device_func(gemm_percta_tile_schedule)
    int _bid = (int)blockIdx.x;
    int _num_bids = (int)gridDim.x;
    int _grid_cm = ((M + 255) / 256);
    int _K_ITERS = (K / 128);
    int _gc = ((13 < _grid_cm) ? 13 : _grid_cm);
    _gc = ((_gc < 1) ? 1 : _gc);
    int _gs = (_gc * grid_n);
    int _num_ctiles = ((((_grid_cm * grid_n) + (_gs - 1)) / _gs) * _gs);
    int _num_tiles = (_num_ctiles * 2);
    extern __shared__ __align__(1024) char _smem_pool[];
    __nv_fp8_e4m3* a_smem = (__nv_fp8_e4m3*)(_smem_pool + 0);
    __nv_fp8_e4m3* b_smem = (__nv_fp8_e4m3*)(_smem_pool + 98304);
    if (_kd_warp_idx == 0 && kl::elect_one()) {
        for (int _s = 0; _s < 6; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (0 + _s))),
                   "r"(1));
        for (int _s = 0; _s < 6; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (6 + _s))),
                   "r"(2));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (12 + _s))),
                   "r"(1));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (14 + _s))),
                   "r"(256));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    uint32_t _phase_tma_mask = 0u;
    uint32_t _phase_mma_mask = 0x3fu;
    uint32_t _phase_epilogue_mask = 0x3u;
    __syncthreads();
    // tmem alloc: acc (512 cols, cta_group::2)
    __shared__ uint32_t _tmem_acc_smem[1];
    if (((threadIdx.x / 32) == 0)) {
        uint32_t _sa = (uint32_t)__cvta_generic_to_shared(&_tmem_acc_smem[0]);
        asm volatile(
            "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n"
            :
            : "r"(_sa), "r"(512)
            : "memory");
    }
    __syncthreads();
    uint32_t _tmem_acc = _tmem_acc_smem[0];
    asm volatile(
        "barrier.cluster.arrive.release.aligned;\n"
        ::: "memory");
    asm volatile(
        "barrier.cluster.wait.acquire.aligned;\n"
        ::: "memory");
    // warp_group(warps=[4, 5, 6, 7], maxnreg=None)
    if ((threadIdx.x / 128) == 1) {
        // warp_role(epilogue, warps=[4, 5, 6, 7])
        // tmem distributed preamble
        int _kd_lane_id = threadIdx.x % 32;
        int _kd_tmem_row = (threadIdx.x / 32 % 4) * 32 + _kd_lane_id;
        int _kd_tmem_addr_slab = _cta_rank * 128 + (threadIdx.x / 32 % 4) * 32;
        int _kd_tmem_col_base_raw = _kd_tmem_addr_slab << 16;
        int _kd_tmem_col_base = __shfl_sync(0xffffffffu, _kd_tmem_col_base_raw, 0);
        float _in_scale = in_scale[0];
        float _q_scale = _in_scale * q_encode[0];
        float _k_scale = _in_scale * k_encode[0];
        float _v_scale = _in_scale * v_encode[0];
        int _accumulator_stage = 0;
        uint32_t _phase_epilogue_mainloop = 0;
        const uint32_t _kx_cursor_epilogue_mainloop_bar_base = (_kl_mbar_arena_base + 96u);
        #pragma unroll 1
        for (int _tile = _bid; _tile < _num_tiles; _tile += _num_bids) {
            int _ctile = (_tile / 2);
            int _tile_cta = (_tile % 2);
            int _bm = ((min((((_ctile / (grid_n * _gc)) * _gc) + (_ctile % _gc)), (_grid_cm - 1)) * 2) + _tile_cta);
            int _bn = ((_ctile / _gc) % grid_n);
            if (((threadIdx.x / 32) == 4)) {
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_mainloop_bar_0:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_mainloop_bar_0;\n"
                    "}\n"
                    :
                    : "r"((_kx_cursor_epilogue_mainloop_bar_base + (uint32_t)(_accumulator_stage * 8))),
                      "r"(_phase_epilogue_mainloop)
                    : "memory");
            }
            asm volatile(
                "bar.sync %0, %1;\n"
                :
                : "r"((1 + (0))), "r"(128)
                : "memory");
            asm volatile(
                "tcgen05.fence::after_thread_sync;\n"
                ::: "memory");
            const int _row = (_bm * 128) + ((int)threadIdx.x % 128);
            const bool _in_m = (_row < M);
            if (_bn < 8) {
                // Q: 2 heads (_bn*2, _bn*2+1) with fused RoPE sharing rope[row] loads across both heads.
                #pragma unroll 1
                for (int _col = 0; _col < 64; _col += 32) {
                    alignas(16) float _rp_c[32], _rp_s[32];
                    if (_in_m) {
                        const uint4* _cp = reinterpret_cast<const uint4*>(&rope[_row * 128 + _col]);
                        const uint4* _sp = reinterpret_cast<const uint4*>(&rope[_row * 128 + 64 + _col]);
                        #pragma unroll
                        for (int _v = 0; _v < 8; _v++) {
                            reinterpret_cast<uint4*>(_rp_c)[_v] = __ldg(&_cp[_v]);
                            reinterpret_cast<uint4*>(_rp_s)[_v] = __ldg(&_sp[_v]);
                        }
                    } else {
                        #pragma unroll
                        for (int _i = 0; _i < 32; _i++) { _rp_c[_i] = 0.0f; _rp_s[_i] = 0.0f; }
                    }
                    #pragma unroll
                    for (int _h = 0; _h < 2; _h++) {
                        float _ep_x[32], _ep_y[32];
                        const int _base_c = (_accumulator_stage * 256) + (_h * 128) + _col;
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                            : "=f"(_ep_x[0]), "=f"(_ep_x[1]), "=f"(_ep_x[2]), "=f"(_ep_x[3]), "=f"(_ep_x[4]), "=f"(_ep_x[5]), "=f"(_ep_x[6]), "=f"(_ep_x[7]),
                              "=f"(_ep_x[8]), "=f"(_ep_x[9]), "=f"(_ep_x[10]), "=f"(_ep_x[11]), "=f"(_ep_x[12]), "=f"(_ep_x[13]), "=f"(_ep_x[14]), "=f"(_ep_x[15]),
                              "=f"(_ep_x[16]), "=f"(_ep_x[17]), "=f"(_ep_x[18]), "=f"(_ep_x[19]), "=f"(_ep_x[20]), "=f"(_ep_x[21]), "=f"(_ep_x[22]), "=f"(_ep_x[23]),
                              "=f"(_ep_x[24]), "=f"(_ep_x[25]), "=f"(_ep_x[26]), "=f"(_ep_x[27]), "=f"(_ep_x[28]), "=f"(_ep_x[29]), "=f"(_ep_x[30]), "=f"(_ep_x[31])
                            : "r"(_tmem_acc + _kd_tmem_col_base + _base_c));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                            : "=f"(_ep_y[0]), "=f"(_ep_y[1]), "=f"(_ep_y[2]), "=f"(_ep_y[3]), "=f"(_ep_y[4]), "=f"(_ep_y[5]), "=f"(_ep_y[6]), "=f"(_ep_y[7]),
                              "=f"(_ep_y[8]), "=f"(_ep_y[9]), "=f"(_ep_y[10]), "=f"(_ep_y[11]), "=f"(_ep_y[12]), "=f"(_ep_y[13]), "=f"(_ep_y[14]), "=f"(_ep_y[15]),
                              "=f"(_ep_y[16]), "=f"(_ep_y[17]), "=f"(_ep_y[18]), "=f"(_ep_y[19]), "=f"(_ep_y[20]), "=f"(_ep_y[21]), "=f"(_ep_y[22]), "=f"(_ep_y[23]),
                              "=f"(_ep_y[24]), "=f"(_ep_y[25]), "=f"(_ep_y[26]), "=f"(_ep_y[27]), "=f"(_ep_y[28]), "=f"(_ep_y[29]), "=f"(_ep_y[30]), "=f"(_ep_y[31])
                            : "r"(_tmem_acc + _kd_tmem_col_base + _base_c + 64));
                        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                        __align__(16) __nv_fp8x2_storage_t _lo_fp8[16], _hi_fp8[16];
                        #pragma unroll
                        for (int _i = 0; _i < 16; _i++) {
                            const float _x0 = _ep_x[2 * _i] * _q_scale, _x1 = _ep_x[2 * _i + 1] * _q_scale;
                            const float _y0 = _ep_y[2 * _i] * _q_scale, _y1 = _ep_y[2 * _i + 1] * _q_scale;
                            const float _c0 = _rp_c[2 * _i], _c1 = _rp_c[2 * _i + 1];
                            const float _s0 = _rp_s[2 * _i], _s1 = _rp_s[2 * _i + 1];
                            _lo_fp8[_i] = __nv_cvt_float2_to_fp8x2(
                                make_float2(fmaf(_x0, _c0, -(_y0 * _s0)), fmaf(_x1, _c1, -(_y1 * _s1))),
                                __NV_SATFINITE, __NV_E4M3);
                            _hi_fp8[_i] = __nv_cvt_float2_to_fp8x2(
                                make_float2(fmaf(_y0, _c0, _x0 * _s0), fmaf(_y1, _c1, _x1 * _s1)),
                                __NV_SATFINITE, __NV_E4M3);
                        }
                        if (_in_m) {
                            const int _qoff = (_row * 2048) + ((_bn * 2 + _h) * 128) + _col;
                            const uint32_t* _wl = reinterpret_cast<const uint32_t*>(_lo_fp8);
                            const uint32_t* _wh = reinterpret_cast<const uint32_t*>(_hi_fp8);
                            asm volatile("st.relaxed.cta.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
                                :: "l"(&query[_qoff]), "r"(_wl[0]), "r"(_wl[1]), "r"(_wl[2]), "r"(_wl[3]), "r"(_wl[4]), "r"(_wl[5]), "r"(_wl[6]), "r"(_wl[7]));
                            asm volatile("st.relaxed.cta.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
                                :: "l"(&query[_qoff + 64]), "r"(_wh[0]), "r"(_wh[1]), "r"(_wh[2]), "r"(_wh[3]), "r"(_wh[4]), "r"(_wh[5]), "r"(_wh[6]), "r"(_wh[7]));
                        }
                    }
                }
            } else if (_bn < 12) {
                // K: 2 heads (_bn*2-16, _bn*2-15) with fused RoPE sharing rope[row] loads across both heads.
                #pragma unroll 1
                for (int _col = 0; _col < 64; _col += 32) {
                    alignas(16) float _rp_c[32], _rp_s[32];
                    if (_in_m) {
                        const uint4* _cp = reinterpret_cast<const uint4*>(&rope[_row * 128 + _col]);
                        const uint4* _sp = reinterpret_cast<const uint4*>(&rope[_row * 128 + 64 + _col]);
                        #pragma unroll
                        for (int _v = 0; _v < 8; _v++) {
                            reinterpret_cast<uint4*>(_rp_c)[_v] = __ldg(&_cp[_v]);
                            reinterpret_cast<uint4*>(_rp_s)[_v] = __ldg(&_sp[_v]);
                        }
                    } else {
                        #pragma unroll
                        for (int _i = 0; _i < 32; _i++) { _rp_c[_i] = 0.0f; _rp_s[_i] = 0.0f; }
                    }
                    #pragma unroll
                    for (int _h = 0; _h < 2; _h++) {
                        float _ep_x[32], _ep_y[32];
                        const int _base_c = (_accumulator_stage * 256) + (_h * 128) + _col;
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                            : "=f"(_ep_x[0]), "=f"(_ep_x[1]), "=f"(_ep_x[2]), "=f"(_ep_x[3]), "=f"(_ep_x[4]), "=f"(_ep_x[5]), "=f"(_ep_x[6]), "=f"(_ep_x[7]),
                              "=f"(_ep_x[8]), "=f"(_ep_x[9]), "=f"(_ep_x[10]), "=f"(_ep_x[11]), "=f"(_ep_x[12]), "=f"(_ep_x[13]), "=f"(_ep_x[14]), "=f"(_ep_x[15]),
                              "=f"(_ep_x[16]), "=f"(_ep_x[17]), "=f"(_ep_x[18]), "=f"(_ep_x[19]), "=f"(_ep_x[20]), "=f"(_ep_x[21]), "=f"(_ep_x[22]), "=f"(_ep_x[23]),
                              "=f"(_ep_x[24]), "=f"(_ep_x[25]), "=f"(_ep_x[26]), "=f"(_ep_x[27]), "=f"(_ep_x[28]), "=f"(_ep_x[29]), "=f"(_ep_x[30]), "=f"(_ep_x[31])
                            : "r"(_tmem_acc + _kd_tmem_col_base + _base_c));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                            : "=f"(_ep_y[0]), "=f"(_ep_y[1]), "=f"(_ep_y[2]), "=f"(_ep_y[3]), "=f"(_ep_y[4]), "=f"(_ep_y[5]), "=f"(_ep_y[6]), "=f"(_ep_y[7]),
                              "=f"(_ep_y[8]), "=f"(_ep_y[9]), "=f"(_ep_y[10]), "=f"(_ep_y[11]), "=f"(_ep_y[12]), "=f"(_ep_y[13]), "=f"(_ep_y[14]), "=f"(_ep_y[15]),
                              "=f"(_ep_y[16]), "=f"(_ep_y[17]), "=f"(_ep_y[18]), "=f"(_ep_y[19]), "=f"(_ep_y[20]), "=f"(_ep_y[21]), "=f"(_ep_y[22]), "=f"(_ep_y[23]),
                              "=f"(_ep_y[24]), "=f"(_ep_y[25]), "=f"(_ep_y[26]), "=f"(_ep_y[27]), "=f"(_ep_y[28]), "=f"(_ep_y[29]), "=f"(_ep_y[30]), "=f"(_ep_y[31])
                            : "r"(_tmem_acc + _kd_tmem_col_base + _base_c + 64));
                        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                        __align__(16) __nv_fp8x2_storage_t _lo_fp8[16], _hi_fp8[16];
                        #pragma unroll
                        for (int _i = 0; _i < 16; _i++) {
                            const float _x0 = _ep_x[2 * _i] * _k_scale, _x1 = _ep_x[2 * _i + 1] * _k_scale;
                            const float _y0 = _ep_y[2 * _i] * _k_scale, _y1 = _ep_y[2 * _i + 1] * _k_scale;
                            const float _c0 = _rp_c[2 * _i], _c1 = _rp_c[2 * _i + 1];
                            const float _s0 = _rp_s[2 * _i], _s1 = _rp_s[2 * _i + 1];
                            _lo_fp8[_i] = __nv_cvt_float2_to_fp8x2(
                                make_float2(fmaf(_x0, _c0, -(_y0 * _s0)), fmaf(_x1, _c1, -(_y1 * _s1))),
                                __NV_SATFINITE, __NV_E4M3);
                            _hi_fp8[_i] = __nv_cvt_float2_to_fp8x2(
                                make_float2(fmaf(_y0, _c0, _x0 * _s0), fmaf(_y1, _c1, _x1 * _s1)),
                                __NV_SATFINITE, __NV_E4M3);
                        }
                        const int _krow = ((_bn * 2 + _h - 16) * 6656) + cache_start + _row;
                        if (_in_m && _krow < 53248) {
                            const uint32_t* _wl = reinterpret_cast<const uint32_t*>(_lo_fp8);
                            const uint32_t* _wh = reinterpret_cast<const uint32_t*>(_hi_fp8);
                            asm volatile("st.relaxed.cta.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
                                :: "l"(&k_codes[_krow * 128 + _col]), "r"(_wl[0]), "r"(_wl[1]), "r"(_wl[2]), "r"(_wl[3]), "r"(_wl[4]), "r"(_wl[5]), "r"(_wl[6]), "r"(_wl[7]));
                            asm volatile("st.relaxed.cta.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
                                :: "l"(&k_codes[_krow * 128 + 64 + _col]), "r"(_wh[0]), "r"(_wh[1]), "r"(_wh[2]), "r"(_wh[3]), "r"(_wh[4]), "r"(_wh[5]), "r"(_wh[6]), "r"(_wh[7]));
                        }
                    }
                }
            } else {
                // V: 2 heads (_bn*2-24, _bn*2-23).
                #pragma unroll
                for (int _h = 0; _h < 2; _h++) {
                    const int _vrow = ((_bn * 2 + _h - 24) * 6656) + cache_start + _row;
                    #pragma unroll
                    for (int _col = 0; _col < 128; _col += 32) {
                        float _ep_acc[32];
                        const int _rd = _tmem_acc + _kd_tmem_col_base + (_accumulator_stage * 256) + (_h * 128) + _col;
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                            : "=f"(_ep_acc[0]), "=f"(_ep_acc[1]), "=f"(_ep_acc[2]), "=f"(_ep_acc[3]), "=f"(_ep_acc[4]), "=f"(_ep_acc[5]), "=f"(_ep_acc[6]), "=f"(_ep_acc[7]),
                              "=f"(_ep_acc[8]), "=f"(_ep_acc[9]), "=f"(_ep_acc[10]), "=f"(_ep_acc[11]), "=f"(_ep_acc[12]), "=f"(_ep_acc[13]), "=f"(_ep_acc[14]), "=f"(_ep_acc[15]),
                              "=f"(_ep_acc[16]), "=f"(_ep_acc[17]), "=f"(_ep_acc[18]), "=f"(_ep_acc[19]), "=f"(_ep_acc[20]), "=f"(_ep_acc[21]), "=f"(_ep_acc[22]), "=f"(_ep_acc[23]),
                              "=f"(_ep_acc[24]), "=f"(_ep_acc[25]), "=f"(_ep_acc[26]), "=f"(_ep_acc[27]), "=f"(_ep_acc[28]), "=f"(_ep_acc[29]), "=f"(_ep_acc[30]), "=f"(_ep_acc[31])
                            : "r"(_rd));
                        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                        __align__(16) __nv_fp8x2_storage_t _vp8[16];
                        #pragma unroll
                        for (int _i = 0; _i < 16; _i++)
                            _vp8[_i] = __nv_cvt_float2_to_fp8x2(
                                make_float2(_ep_acc[2 * _i] * _v_scale, _ep_acc[2 * _i + 1] * _v_scale),
                                __NV_SATFINITE, __NV_E4M3);
                        if (_in_m && _vrow < 53248) {
                            const uint32_t* _w = reinterpret_cast<const uint32_t*>(_vp8);
                            asm volatile("st.relaxed.cta.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
                                :: "l"(&v_codes[_vrow * 128 + _col]), "r"(_w[0]), "r"(_w[1]), "r"(_w[2]), "r"(_w[3]), "r"(_w[4]), "r"(_w[5]), "r"(_w[6]), "r"(_w[7]));
                        }
                    }
                }
            }
            asm volatile(
                "{\n"
                ".reg .u32 _bar_remote_220;\n"
                "mapa.shared::cluster.u32 _bar_remote_220, %0, %1;\n"
                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [_bar_remote_220];\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (14 + (_accumulator_stage))))),
                  "r"((uint32_t)((_kd_cluster_rank - _cta_rank) + 0))
                : "memory");
            ++_accumulator_stage;
            if (_accumulator_stage == 2) {
                _accumulator_stage = 0;
                _phase_epilogue_mainloop ^= 1u;
            }
        }
    }
    // warp_group(warps=[0, 1, 2, 3], maxnreg=None)
    else if ((threadIdx.x / 128) == 0) {
        // warp_role(mma, warps=[0])
        if (_cta_rank == 0 && (_kd_warp_idx) == 0) {
            int _accumulator_stage = 0;
            int _st = 0;
            #pragma unroll 1
            for (int _tile = _bid; _tile < _num_tiles; _tile += _num_bids) {
                int _kd_pair_lock = ((_kd_cluster_size == 4) && ((_tile + (2 - (4 * ((_kd_cluster_rank - _cta_rank) / 2)))) < _num_tiles));
                int _kd_pair_share = (_kd_pair_lock && ((((_tile / 2) - ((_kd_cluster_rank - _cta_rank) / 2)) % _gc) != (_gc - 1)));
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_epilogue_bar_1:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_epilogue_bar_1;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (14 + (_accumulator_stage))))),
                      "r"(((_phase_epilogue_mask >> _accumulator_stage) & 1u))
                    : "memory");
                _phase_epilogue_mask ^= (1u << _accumulator_stage);
                for (int _k = 0; _k < _K_ITERS; _k += 1, _st = (_st == 5 ? 0 : _st + 1)) {
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_tma_bar_2:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                        "@!_p bra _wait_tma_bar_2;\n"
                        "}\n"
                        :
                        : "r"((_kl_mbar_arena_base + (uint32_t)(8 * _st))),
                          "r"(((_phase_tma_mask >> _st) & 1u))
                        : "memory");
                    _phase_tma_mask ^= (1u << _st);
                    asm volatile(
                        "tcgen05.fence::after_thread_sync;\n"
                        ::: "memory");
                    const bool _kx_issue_leader_266 = kl::elect_one();
                    if (_kx_issue_leader_266) {
                        {
                            uint32_t _tc_acc = (_tmem_acc + (_accumulator_stage * 256));
                            uint64_t _tc_a_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(a_smem + _st * 128 * 128)));
                            uint64_t _tc_b_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(b_smem + _st * 128 * 128)));
                            {
                            asm volatile(
                                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.u32 p, %4, 0;\n"
                                "tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p;\n"
                                "}\n"
                                :
                                : "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc),
                                  "r"(272629776), "r"(((_k == 0)) ? 0 : 1)
                                : "memory"); }
                            #pragma unroll
                            for (int _ki = 1; _ki < 4; _ki++) {
                                _tc_a_desc += 2;
                                _tc_b_desc += 2;
                                {
                                asm volatile(
                                    "{\n"
                                    ".reg .pred p;\n"
                                    "setp.ne.u32 p, %4, 0;\n"
                                    "tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p;\n"
                                    "}\n"
                                    :
                                    : "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc),
                                      "r"(272629776), "r"(1)
                                    : "memory"); }
                            }
                        }
                        // tcgen05.commit + mbarrier arrive (pipeline=mma_pipe, barrier=mma_bar)
                        asm volatile(
                            "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                            :
                            : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (6 + _st)))), "h"((int16_t)((_kd_pair_lock ? 15 : (3 * (1 + (3 * ((_kd_cluster_rank - _cta_rank) / 2)))))))
                            : "memory");
                    }
                    if ((_kd_pair_lock == 0)) {
                        const bool _kx_issue_leader_265 = kl::elect_one();
                        if (_kx_issue_leader_265) {
                            // tcgen05.commit + mbarrier arrive (pipeline=mma_pipe, barrier=mma_bar)
                            asm volatile(
                                "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                                :
                                : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (6 + _st)))), "h"((int16_t)((3 * (1 + (3 * ((_kd_cluster_rank - _cta_rank) / 2))))))
                                : "memory");
                        }
                    }
                }
                const bool _kx_issue_leader_267 = kl::elect_one();
                if (_kx_issue_leader_267) {
                    // tcgen05.commit + mbarrier arrive (pipeline=mma_pipe, barrier=mainloop_bar)
                    asm volatile(
                        "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :
                        : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (12 + (_accumulator_stage))))), "h"((int16_t)(((3) << (_kd_cluster_rank - _cta_rank))))
                        : "memory");
                }
                _accumulator_stage = (_accumulator_stage ^ 1);
            }
        }
        // warp_role(scheduler, warps=[1])
        else if ((_kd_warp_idx) == 1) {
            asm volatile(
                "{\n"
                "prefetch.tensormap [%0];\n"
                "prefetch.tensormap [%1];\n"
                "}\n"
                :
                : "l"((unsigned long long)&tma_A),
                  "l"((unsigned long long)&tma_B)
                : "memory");
        }
        // warp_role(tma, warps=[2])
        else if ((_kd_warp_idx) == 2) {
            int _st = 0;
            #pragma unroll 1
            for (int _tile = _bid; _tile < _num_tiles; _tile += _num_bids) {
                int _kd_pair_lock = ((_kd_cluster_size == 4) && ((_tile + (2 - (4 * ((_kd_cluster_rank - _cta_rank) / 2)))) < _num_tiles));
                int _kd_pair_share = (_kd_pair_lock && ((((_tile / 2) - ((_kd_cluster_rank - _cta_rank) / 2)) % _gc) != (_gc - 1)));
                int _ctile = (_tile / 2);
                int _tile_cta = (_tile % 2);
                int _bm = ((min((((_ctile / (grid_n * _gc)) * _gc) + (_ctile % _gc)), (_grid_cm - 1)) * 2) + _tile_cta);
                int _bn = ((_ctile / _gc) % grid_n);
                uint32_t _tma_a_y = (_bm * 128);
                uint32_t _tma_b_y = ((_bn * 256) + (_cta_rank * 128));
                for (int _k = 0; _k < _K_ITERS; _k += 1, _st = (_st == 5 ? 0 : _st + 1)) {
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_mma_bar_3:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                        "@!_p bra _wait_mma_bar_3;\n"
                        "}\n"
                        :
                        : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (6 + _st)))),
                          "r"(((_phase_mma_mask >> _st) & 1u))
                        : "memory");
                    _phase_mma_mask ^= (1u << _st);
                    if (_cta_rank == 0) {
                        const bool _kx_issue_leader_257 = kl::elect_one();
                        if (_kx_issue_leader_257) {
                            asm volatile(
                                "{\n"
                                "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;\n"
                                "}\n"
                                :
                                : "r"((_kl_mbar_arena_base + (uint32_t)(8 * _st))),
                                  "r"((uint32_t)65536)
                                : "memory");
                        }
                    }
                    const bool _kx_issue_leader_33 = kl::elect_one();
                    if (_kx_issue_leader_33) {
                        if (((_kd_pair_share == 0) || ((_k % 2) == ((_kd_cluster_rank - _cta_rank) / 2)))) {
                            {
                                uint32_t _smem = (uint32_t)__cvta_generic_to_shared((char*)b_smem + _st * 16384);
                                asm volatile(
                                    "{\n"
                                    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2 [%0], [%1, {%2, %3}], [%4], %5;\n"
                                    "}\n"
                                    :
                                    : "r"(_smem),
                                      "l"(&tma_B),
                                      "r"((uint32_t)((_k * 128))),
                                      "r"((uint32_t)(_tma_b_y)),
                                      "r"(((_kl_mbar_arena_base + (uint32_t)(8 * _st))) & 0xFEFFFFFFu),
                                      "h"((uint16_t)((_kd_pair_share ? (5 * (1 + _cta_rank)) : ((1 + _cta_rank) * (1 + (3 * ((_kd_cluster_rank - _cta_rank) / 2)))))))
                                    : "memory");
                            }
                        }
                        {
                            uint32_t _smem = (uint32_t)__cvta_generic_to_shared((char*)a_smem + _st * 16384);
                            asm volatile(
                                "{\n"
                                "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2 [%0], [%1, {%2, %3}], [%4];\n"
                                "}\n"
                                :
                                : "r"(_smem),
                                  "l"(&tma_A),
                                  "r"((uint32_t)((_k * 128))),
                                  "r"((uint32_t)(_tma_a_y)),
                                  "r"(((_kl_mbar_arena_base + (uint32_t)(8 * _st))) & 0xFEFFFFFFu)
                                : "memory");
                        }
                    }
                }
            }
        }
        // warp_role(epilogue_load, warps=[3])
        else if ((_kd_warp_idx) == 3) {
        }
    }
    asm volatile(
        "barrier.cluster.arrive.release.aligned;\n"
        ::: "memory");
    asm volatile(
        "barrier.cluster.wait.acquire.aligned;\n"
        ::: "memory");
    // tmem dealloc: acc
    __syncthreads();
    if (((threadIdx.x / 32) == 0)) {
        asm volatile(
            "tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n"
            :
            : "r"(_tmem_acc), "r"(512)
            : "memory");
    }
}

extern "C" int launch_prefill_qkv(void* A, void* B, void* query, void* k_codes, void* v_codes, void* rope, void* in_scale, void* q_encode, void* k_encode, void* v_encode, int M, int N, int K, int grid_n, int grid_size, int cache_start, void* stream) {
    // The outputs are 4096 columns (Q 2048, K 1024, V 1024) in tiles of 256, the input is read in tiles of 128 columns,
    // M is at most 3328 (13 row tiles), and the rows go to cache rows cache_start to cache_start + M - 1 of 6656.
    if (M < 1 || M > 3328 || N != 4096 || grid_n != N / 256 || K < 128 || K % 128 || cache_start < 0 || cache_start > 6656 - M) return (int)cudaErrorInvalidValue;
    CUtensorMap tma_B;
    {
        uint64_t globalDim[2]     = {(uint64_t)(K), (uint64_t)(N)};
        uint64_t globalStrides[1] = {(uint64_t)(K) * 1};
        uint32_t boxDim[2]        = {128, 128};
        uint32_t elemStrides[2]   = {1, 1};
        CUresult _tma_status = cuTensorMapEncodeTiled(
            &tma_B,
            CU_TENSOR_MAP_DATA_TYPE_UINT8,
            2, (void*)B, globalDim, globalStrides, boxDim, elemStrides,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_NONE,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (_tma_status != CUDA_SUCCESS) return (int)_tma_status;
    }
    CUtensorMap tma_A;
    {
        uint64_t globalDim[2]     = {(uint64_t)(K), (uint64_t)(M)};
        uint64_t globalStrides[1] = {(uint64_t)(K) * 1};
        uint32_t boxDim[2]        = {128, 128};
        uint32_t elemStrides[2]   = {1, 1};
        CUresult _tma_status = cuTensorMapEncodeTiled(
            &tma_A,
            CU_TENSOR_MAP_DATA_TYPE_UINT8,
            2, (void*)A, globalDim, globalStrides, boxDim, elemStrides,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_NONE,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (_tma_status != CUDA_SUCCESS) return (int)_tma_status;
    }
    cudaFuncSetAttribute(prefill_qkv, cudaFuncAttributeMaxDynamicSharedMemorySize, 196608);
    cudaFuncSetAttribute(prefill_qkv, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t _config = {};
    _config.gridDim = dim3(grid_size, 1);
    _config.blockDim = dim3(256);
    _config.dynamicSmemBytes = 196608;
    _config.stream = (cudaStream_t)stream;
    cudaLaunchAttribute _attrs[2];
    _attrs[0].id = cudaLaunchAttributeClusterDimension;
    _attrs[0].val.clusterDim = {2, 1, 1};
    _config.attrs = _attrs;
    _config.numAttrs = 1;
    if ((grid_size % 4) == 0) {
        _attrs[1].id = cudaLaunchAttributePreferredClusterDimension;
        _attrs[1].val.preferredClusterDim = {4, 1, 1};
        _config.numAttrs = 2;
    }
    auto _err = cudaLaunchKernelEx(&_config, prefill_qkv, tma_A, tma_B, (__nv_fp8_e4m3*)query, (__nv_fp8_e4m3*)k_codes, (__nv_fp8_e4m3*)v_codes, (const float*)rope, (const float*)in_scale, (const float*)q_encode, (const float*)k_encode, (const float*)v_encode, M, N, K, grid_n, grid_size, cache_start);
    return (int)_err;
}

extern "C" int load_prefill_qkv(void) {
    cudaFuncAttributes attributes;
    return (int)cudaFuncGetAttributes(&attributes, prefill_qkv);
}
