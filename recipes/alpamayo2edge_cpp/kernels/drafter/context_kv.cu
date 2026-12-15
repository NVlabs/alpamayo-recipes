// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A prompt's rows into the drafter's cache: one GEMM whose 10240 output columns are the K and V heads of the drafter's 5
// layers (k | v per layer, 8 heads of 128 channels each), written straight into the E4M3 cache planes. An output tile is
// two heads, and its layer is its number / 8: the code takes any number of layers.
//
//   x          = fp16(acc * scale + bias)
//   k_codes[l] = E4M3(RoPE(rmsnorm(k_l) * k_norm[l]) * k_encode[l])     at cache rows start..start + rows - 1
//   v_codes[l] = E4M3(v_l * v_encode[l])
//
// The fp16 rounding of x is part of the result: the codes are those of the fp16 GEMM (kernels/common/linear_bias.cu)
// followed by kernels/drafter/publish_context.cu, with the same order in a head's sum of squares (a warp per 32 channels
// reduces with xor shuffles, the four warps are added in turn). A tile is two heads. The row tiles are walked in groups of
// thirteen: every weight tile is read once for all of them, for activations that stay in the cache.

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
    desc |= ((uint64_t)(16 >> 4) & 0x3FFF) << 16;       // bits [16:29] LBO
    desc |= ((uint64_t)(1024 >> 4) & 0x3FFF) << 32;     // bits [32:45] SBO
    desc |= (1ULL << 46);                                // bits [46:48] base mode
    desc |= ((uint64_t)2) << 61;                         // bits [61:63] swz=128B
    return desc;  // LBO=16, SBO=1024, swz=128B
}

// A 32-column chunk of the accumulator into V[32] (every thread of the warp, its own row).
#define KVN_LOAD(V, ADDR) \
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n" : "=f"(V[0]), "=f"(V[1]), "=f"(V[2]), "=f"(V[3]), "=f"(V[4]), "=f"(V[5]), "=f"(V[6]), "=f"(V[7]), "=f"(V[8]), "=f"(V[9]), "=f"(V[10]), "=f"(V[11]), "=f"(V[12]), "=f"(V[13]), "=f"(V[14]), "=f"(V[15]), "=f"(V[16]), "=f"(V[17]), "=f"(V[18]), "=f"(V[19]), "=f"(V[20]), "=f"(V[21]), "=f"(V[22]), "=f"(V[23]), "=f"(V[24]), "=f"(V[25]), "=f"(V[26]), "=f"(V[27]), "=f"(V[28]), "=f"(V[29]), "=f"(V[30]), "=f"(V[31]) : "r"(ADDR)); \
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

// 32 fp32 values from a 16-byte aligned table.
#define KVN_TABLE(V, PTR) \
    { \
        _Pragma("unroll") \
        for (int _d0 = 0; _d0 < 32; _d0 += 4) *reinterpret_cast<uint4*>(&V[_d0]) = *reinterpret_cast<const uint4*>((PTR) + _d0); \
    }

// 32 values times SCALE as E4M3 codes, stored at DST (32 bytes).
#define KVN_STORE(V, SCALE, DST) \
    { \
        alignas(4) __nv_fp8x2_storage_t _q[16]; \
        _Pragma("unroll") \
        for (int _i = 0; _i < 16; _i++) \
            _q[_i] = __nv_cvt_float2_to_fp8x2(make_float2(__fmul_rn((SCALE), V[2 * _i]), __fmul_rn((SCALE), V[2 * _i + 1])), __NV_SATFINITE, __NV_E4M3); \
        const uint32_t* _w = reinterpret_cast<const uint32_t*>(_q); \
        asm volatile("st.relaxed.cta.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n" :: "l"(DST), "r"(_w[0]), "r"(_w[1]), "r"(_w[2]), "r"(_w[3]), "r"(_w[4]), "r"(_w[5]), "r"(_w[6]), "r"(_w[7]) : "memory"); \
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

__global__ void __launch_bounds__(384, 1) drafter_context_kv(
    const __grid_constant__ CUtensorMap tma_A,
    const __grid_constant__ CUtensorMap tma_B,
    const float* __restrict__ decode,
    const half* __restrict__ bias,
    const float* __restrict__ k_norm,
    const float* __restrict__ rope,
    __nv_fp8_e4m3* __restrict__ k_codes,
    __nv_fp8_e4m3* __restrict__ v_codes,
    const float* __restrict__ k_encode,
    const float* __restrict__ v_encode,
    int capacity, int start, int M, int N, int K, int grid_n, int grid_size)
{
    const int _kd_warp_idx = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
    unsigned _kd_cluster_rank, _kd_cluster_size;
    asm volatile("mov.b32 %0, %%cluster_ctarank;\n" : "=r"(_kd_cluster_rank));
    asm volatile("mov.b32 %0, %%cluster_nctarank;\n" : "=r"(_kd_cluster_size));
    const int _cta_rank = (int)(_kd_cluster_rank & 1u);
    const int _subpair = (int)((_kd_cluster_rank - (unsigned)_cta_rank) >> 1);

    __shared__ __align__(8) uint64_t _kl_mbar_arena[16];
    __shared__ __align__(16) float _s_bias[256];
    __shared__ __align__(16) float _s_knorm[128];
    const uint32_t _kl_mbar_arena_base = (uint32_t)__cvta_generic_to_shared(&_kl_mbar_arena[0]);

    const int _bid = (int)blockIdx.x;
    const int _num_bids = (int)gridDim.x;
    const int _grid_cm = (M + 255) / 256;
    const int _K_ITERS = K / 128;
    const int _num_tiles = (_grid_cm * grid_n) * 2;

    extern __shared__ __align__(1024) char _smem_pool[];
    __nv_fp8_e4m3* a_smem = (__nv_fp8_e4m3*)(_smem_pool + 0);
    __nv_fp8_e4m3* b_smem = (__nv_fp8_e4m3*)(_smem_pool + 98304);

    if (_kd_warp_idx == 0 && kl::elect_one()) {
        for (int _s = 0; _s < 6; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (0 + _s))), "r"(1));
        for (int _s = 0; _s < 6; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (6 + _s))), "r"(2));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (12 + _s))), "r"(1));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (14 + _s))), "r"(512));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }

    uint32_t _phase_tma_mask = 0u;
    uint32_t _phase_mma_mask = 0x3fu;
    uint32_t _phase_epilogue_mask = 0x3u;
    __syncthreads();

    __shared__ uint32_t _tmem_acc_smem[1];
    if (_kd_warp_idx == 0) {
        uint32_t _sa = (uint32_t)__cvta_generic_to_shared(&_tmem_acc_smem[0]);
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n"
            :: "r"(_sa), "r"(512) : "memory");
    }
    __syncthreads();
    const uint32_t _tmem_acc = _tmem_acc_smem[0];

    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");

    const int _wg = (int)(threadIdx.x >> 7);

    // Epilogue: 8 warps (WG1 handles head 0 = cols 0..127, WG2 handles head 1 = cols 128..255 in parallel)
    if (_wg >= 1) {
        const int _epi_half = _wg - 1;
        const int _epi_tid = (int)threadIdx.x - 128;
        const int _local_row = (int)(threadIdx.x & 127u);
        const int _kd_tmem_addr_slab = _cta_rank * 128 + ((_kd_warp_idx & 3) * 32);
        const int _kd_tmem_col_base = __shfl_sync(0xffffffffu, _kd_tmem_addr_slab << 16, 0);
        const float _decode = decode[0];
        int _accumulator_stage = 0;
        uint32_t _phase_epilogue_mainloop = 0;
        const uint32_t _kx_cursor_epilogue_mainloop_bar_base = _kl_mbar_arena_base + 96u;
        const uint32_t _remote_cta = (uint32_t)(_kd_cluster_rank - (unsigned)_cta_rank);
        int _prev_bn = -1;
        int _prev_knorm_layer = -1;

        #pragma unroll 1
        for (int _tile = _bid; _tile < _num_tiles; _tile += _num_bids) {
            const int _ctile = _tile >> 1;
            const int _tile_cta = _tile & 1;
            const int _group_id = _ctile / (grid_n * 13);
            const int _first_m = _group_id * 13;
            const int _group_m = ((_grid_cm - _first_m) < 13) ? (_grid_cm - _first_m) : 13;
            const int _ctile_in_grp = _ctile - _first_m * grid_n;
            const int _bm = ((_first_m + (_ctile_in_grp % _group_m)) * 2) + _tile_cta;
            const int _bn = _ctile_in_grp / _group_m;

            const int _layer = _bn >> 3;
            const int _pair = _bn & 7;

            if (_bn != _prev_bn) {
                _s_bias[_epi_tid] = (float)bias[_bn * 256 + _epi_tid];
                _prev_bn = _bn;
            }
            if (_pair < 4 && _layer != _prev_knorm_layer) {
                if (_epi_tid < 128) {
                    _s_knorm[_epi_tid] = k_norm[_layer * 128 + _epi_tid];
                }
                _prev_knorm_layer = _layer;
            }

            if (_kd_warp_idx == 4) {
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_mainloop_bar_0:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_mainloop_bar_0;\n"
                    "}\n"
                    :: "r"(_kx_cursor_epilogue_mainloop_bar_base + (uint32_t)(_accumulator_stage * 8)),
                       "r"(_phase_epilogue_mainloop)
                    : "memory");
            }
            asm volatile("bar.sync %0, %1;\n" :: "r"(1), "r"(256) : "memory");
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            const int _row = _bm * 128 + _local_row;
            const bool _live = (_row < M);
            const size_t _plane = ((size_t)_layer * 8) * (size_t)capacity;
            const int _cb = _epi_half * 128;
            const int _acc_base = (int)_tmem_acc + _kd_tmem_col_base + (_accumulator_stage * 256) + _cb;

            if (_pair < 4) {
                // K head: single TMEM read + packed half2 cache avoids double TMEM read and register spill
                const float _ke = k_encode[_layer];
                __nv_fp8_e4m3* _dst = k_codes + ((_plane + ((size_t)((_pair * 2) + _epi_half) * (size_t)capacity)) + (size_t)(start + _row)) * 128;
                half2 _xh[64];
                float _red[4];
                #pragma unroll
                for (int _g = 0; _g < 4; _g++) {
                    float _acc[32], _x[32];
                    KVN_LOAD(_acc, _acc_base + (_g * 32))
                    const float* _bp = &_s_bias[_cb + (_g * 32)];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i++) {
                        half _h0 = __float2half(fmaf(_acc[2 * _i], _decode, _bp[2 * _i]));
                        half _h1 = __float2half(fmaf(_acc[2 * _i + 1], _decode, _bp[2 * _i + 1]));
                        _xh[_g * 16 + _i] = __halves2half2(_h0, _h1);
                        _x[2 * _i] = __half2float(_h0);
                        _x[2 * _i + 1] = __half2float(_h1);
                    }
                    #pragma unroll
                    for (int _i = 0; _i < 32; _i++) _x[_i] = __fmul_rn(_x[_i], _x[_i]);
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i++) _x[_i] = __fadd_rn(_x[_i], _x[_i + 16]);
                    #pragma unroll
                    for (int _i = 0; _i < 8; _i++) _x[_i] = __fadd_rn(_x[_i], _x[_i + 8]);
                    #pragma unroll
                    for (int _i = 0; _i < 4; _i++) _x[_i] = __fadd_rn(_x[_i], _x[_i + 4]);
                    #pragma unroll
                    for (int _i = 0; _i < 2; _i++) _x[_i] = __fadd_rn(_x[_i], _x[_i + 2]);
                    _red[_g] = __fadd_rn(_x[0], _x[1]);
                }
                const float _inv = rsqrtf(fmaf(__fadd_rn(__fadd_rn(__fadd_rn(_red[0], _red[1]), _red[2]), _red[3]), 0.0078125f, 1e-5f));

                if (_live) {
                    const float* _rope_row = rope + ((size_t)_row * 128);
                    #pragma unroll 1
                    for (int _g = 0; _g < 2; _g++) {
                        float _lo[32], _hi[32];
                        #pragma unroll
                        for (int _i = 0; _i < 16; _i++) {
                            float2 _f0 = __half22float2(_xh[_g * 16 + _i]);
                            float2 _f1 = __half22float2(_xh[(2 + _g) * 16 + _i]);
                            _lo[2 * _i]     = __fmul_rn(__fmul_rn(_f0.x, _inv), _s_knorm[_g * 32 + 2 * _i]);
                            _lo[2 * _i + 1] = __fmul_rn(__fmul_rn(_f0.y, _inv), _s_knorm[_g * 32 + 2 * _i + 1]);
                            _hi[2 * _i]     = __fmul_rn(__fmul_rn(_f1.x, _inv), _s_knorm[64 + _g * 32 + 2 * _i]);
                            _hi[2 * _i + 1] = __fmul_rn(__fmul_rn(_f1.y, _inv), _s_knorm[64 + _g * 32 + 2 * _i + 1]);
                        }
                        alignas(16) float _c[32], _s[32];
                        KVN_TABLE(_c, _rope_row + (_g * 32))
                        KVN_TABLE(_s, _rope_row + 64 + (_g * 32))
                        float _r[32];
                        #pragma unroll
                        for (int _i = 0; _i < 32; _i++) _r[_i] = fmaf(_c[_i], _lo[_i], -__fmul_rn(_s[_i], _hi[_i]));
                        KVN_STORE(_r, _ke, _dst + (_g * 32))
                        #pragma unroll
                        for (int _i = 0; _i < 32; _i++) _r[_i] = fmaf(_c[_i], _hi[_i], __fmul_rn(_s[_i], _lo[_i]));
                        KVN_STORE(_r, _ke, _dst + 64 + (_g * 32))
                    }
                }
            } else {
                // V head: WG1 does head 0, WG2 does head 1 in parallel
                const float _ve = v_encode[_layer];
                __nv_fp8_e4m3* _dst = v_codes + ((_plane + ((size_t)(((_pair - 4) * 2) + _epi_half) * (size_t)capacity)) + (size_t)(start + _row)) * 128;
                #pragma unroll
                for (int _c4 = 0; _c4 < 4; _c4++) {
                    float _acc[32], _x[32];
                    KVN_LOAD(_acc, _acc_base + (_c4 * 32))
                    if (_live) {
                        const float* _bp = &_s_bias[_cb + (_c4 * 32)];
                        #pragma unroll
                        for (int _i = 0; _i < 32; _i++)
                            _x[_i] = __half2float(__float2half(fmaf(_acc[_i], _decode, _bp[_i])));
                        KVN_STORE(_x, _ve, _dst + (_c4 * 32))
                    }
                }
            }

            asm volatile("bar.sync %0, %1;\n" :: "r"(2), "r"(256) : "memory");
            asm volatile(
                "{\n"
                ".reg .u32 _bar_remote_0;\n"
                "mapa.shared::cluster.u32 _bar_remote_0, %0, %1;\n"
                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [_bar_remote_0];\n"
                "}\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (14 + _accumulator_stage))),
                   "r"(_remote_cta)
                : "memory");
            ++_accumulator_stage;
            if (_accumulator_stage == 2) {
                _accumulator_stage = 0;
                _phase_epilogue_mainloop ^= 1u;
            }
        }
    }
    // Producer warps: MMA (warp 0), prefetch (warp 1), TMA (warp 2)
    else {
        if (_cta_rank == 0 && _kd_warp_idx == 0) {
            int _accumulator_stage = 0;
            int _st = 0;
            #pragma unroll 1
            for (int _tile = _bid; _tile < _num_tiles; _tile += _num_bids) {
                const int _kd_pair_lock = ((_kd_cluster_size == 4) && ((_tile + (2 - 4 * _subpair)) < _num_tiles));
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_epilogue_bar_0:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_epilogue_bar_0;\n"
                    "}\n"
                    :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (14 + _accumulator_stage))),
                       "r"((_phase_epilogue_mask >> _accumulator_stage) & 1u)
                    : "memory");
                _phase_epilogue_mask ^= (1u << _accumulator_stage);

                const int16_t _mma_mask = (int16_t)(_kd_pair_lock ? 15 : (3 * (1 + 3 * _subpair)));
                const uint32_t _tc_acc = _tmem_acc + (uint32_t)(_accumulator_stage * 256);

                for (int _k = 0; _k < _K_ITERS; _k += 1, _st = (_st == 5 ? 0 : _st + 1)) {
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_tma_bar_0:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                        "@!_p bra _wait_tma_bar_0;\n"
                        "}\n"
                        :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * _st)),
                           "r"((_phase_tma_mask >> _st) & 1u)
                        : "memory");
                    _phase_tma_mask ^= (1u << _st);
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                    if (kl::elect_one()) {
                        uint64_t _tc_a_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(a_smem + _st * 16384)));
                        uint64_t _tc_b_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(b_smem + _st * 16384)));
                        asm volatile(
                            "{\n"
                            ".reg .pred p;\n"
                            "setp.ne.u32 p, %4, 0;\n"
                            "tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p;\n"
                            "}\n"
                            :: "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc),
                               "r"(272629776), "r"((_k == 0) ? 0 : 1)
                            : "memory");
                        #pragma unroll
                        for (int _ki = 1; _ki < 4; _ki++) {
                            _tc_a_desc += 2;
                            _tc_b_desc += 2;
                            asm volatile(
                                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.u32 p, %4, 0;\n"
                                "tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p;\n"
                                "}\n"
                                :: "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc),
                                   "r"(272629776), "r"(1)
                                : "memory");
                        }
                        asm volatile(
                            "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                            :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (6 + _st))), "h"(_mma_mask)
                            : "memory");
                        if (!_kd_pair_lock) {
                            asm volatile(
                                "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (6 + _st))), "h"(_mma_mask)
                                : "memory");
                        }
                    }
                }
                if (kl::elect_one()) {
                    asm volatile(
                        "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (12 + _accumulator_stage))),
                           "h"((int16_t)(3 << (_kd_cluster_rank - (unsigned)_cta_rank)))
                        : "memory");
                }
                _accumulator_stage ^= 1;
            }
        }
        else if (_kd_warp_idx == 1) {
            asm volatile(
                "{\n"
                "prefetch.tensormap [%0];\n"
                "prefetch.tensormap [%1];\n"
                "}\n"
                :: "l"((unsigned long long)&tma_A), "l"((unsigned long long)&tma_B)
                : "memory");
        }
        else if (_kd_warp_idx == 2) {
            int _st = 0;
            #pragma unroll 1
            for (int _tile = _bid; _tile < _num_tiles; _tile += _num_bids) {
                const int _kd_pair_lock = ((_kd_cluster_size == 4) && ((_tile + (2 - 4 * _subpair)) < _num_tiles));
                const int _ctile_base = (_tile >> 1) - _subpair;
                const int _grp0 = _ctile_base / (13 * grid_n);
                const int _first_m0 = _grp0 * 13;
                const int _gm0 = ((_grid_cm - _first_m0) < 13) ? (_grid_cm - _first_m0) : 13;
                const int _kd_pair_share = (_kd_pair_lock && (((_ctile_base - _first_m0 * grid_n) % _gm0) != (_gm0 - 1)));

                const int _ctile = _tile >> 1;
                const int _tile_cta = _tile & 1;
                const int _group_id = _ctile / (grid_n * 13);
                const int _first_m = _group_id * 13;
                const int _group_m = ((_grid_cm - _first_m) < 13) ? (_grid_cm - _first_m) : 13;
                const int _ctile_in_grp = _ctile - _first_m * grid_n;
                const int _bm = ((_first_m + (_ctile_in_grp % _group_m)) * 2) + _tile_cta;
                const int _bn = _ctile_in_grp / _group_m;
                const uint32_t _tma_a_y = (uint32_t)(_bm * 128);
                const uint32_t _tma_b_y = (uint32_t)((_bn * 256) + (_cta_rank * 128));
                const uint16_t _b_mask = (uint16_t)(_kd_pair_share ? (5 * (1 + _cta_rank)) : ((1 + _cta_rank) * (1 + 3 * _subpair)));

                for (int _k = 0; _k < _K_ITERS; _k += 1, _st = (_st == 5 ? 0 : _st + 1)) {
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_mma_bar_0:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                        "@!_p bra _wait_mma_bar_0;\n"
                        "}\n"
                        :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (6 + _st))),
                           "r"((_phase_mma_mask >> _st) & 1u)
                        : "memory");
                    _phase_mma_mask ^= (1u << _st);

                    const uint32_t _tma_bar = (_kl_mbar_arena_base + (uint32_t)(8 * _st)) & 0xFEFFFFFFu;
                    if (_cta_rank == 0 && kl::elect_one()) {
                        asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;\n"
                            :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * _st)), "r"((uint32_t)65536)
                            : "memory");
                    }
                    if (kl::elect_one()) {
                        if (!_kd_pair_share || ((_k & 1) == _subpair)) {
                            uint32_t _smem_b = (uint32_t)__cvta_generic_to_shared((char*)b_smem + _st * 16384);
                            asm volatile(
                                "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2 [%0], [%1, {%2, %3}], [%4], %5;\n"
                                :: "r"(_smem_b), "l"(&tma_B), "r"((uint32_t)(_k * 128)), "r"(_tma_b_y), "r"(_tma_bar), "h"(_b_mask)
                                : "memory");
                        }
                        uint32_t _smem_a = (uint32_t)__cvta_generic_to_shared((char*)a_smem + _st * 16384);
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2 [%0], [%1, {%2, %3}], [%4];\n"
                            :: "r"(_smem_a), "l"(&tma_A), "r"((uint32_t)(_k * 128)), "r"(_tma_a_y), "r"(_tma_bar)
                            : "memory");
                    }
                }
            }
        }
    }

    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    __syncthreads();
    if (_kd_warp_idx == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n"
            :: "r"(_tmem_acc), "r"(512) : "memory");
    }
}

extern "C" int launch_drafter_context_kv(void* A, void* B, void* decode, void* bias, void* k_norm, void* rope, void* k_codes, void* v_codes, void* k_encode, void* v_encode, int capacity, int start, int M, int N, int K, int grid_n, int grid_size, void* stream) {
    // A layer is 2048 output columns (K and V, 8 heads of 128 channels each) in tiles of 256, the input is read in tiles of
    // 128 columns, grid_size is a positive multiple of 2 (2-CTA cluster), and the rows go to cache rows start..start+M-1.
    if (M < 1 || N < 2048 || N % 2048 || grid_n != N / 256 || K < 128 || K % 128 || grid_size < 2 || grid_size % 2 || start < 0 || start > capacity || M > capacity - start) return (int)cudaErrorInvalidValue;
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
    cudaFuncSetAttribute(drafter_context_kv, cudaFuncAttributeMaxDynamicSharedMemorySize, 196608);
    cudaFuncSetAttribute(drafter_context_kv, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t _config = {};
    _config.gridDim = dim3(grid_size, 1);
    _config.blockDim = dim3(384);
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
    auto _err = cudaLaunchKernelEx(&_config, drafter_context_kv, tma_A, tma_B, (const float*)decode, (const half*)bias, (const float*)k_norm, (const float*)rope, (__nv_fp8_e4m3*)k_codes, (__nv_fp8_e4m3*)v_codes, (const float*)k_encode, (const float*)v_encode, capacity, start, M, N, K, grid_n, grid_size);
    return (int)_err;
}

extern "C" int load_drafter_context_kv(void) {
    cudaFuncAttributes attributes;
    return (int)cudaFuncGetAttributes(&attributes, drafter_context_kv);
}
