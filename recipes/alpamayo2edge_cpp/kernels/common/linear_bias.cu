// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// acc * scale + bias as fp16, tiled for many rows.
// acc = A @ B^T in fp32 over E4M3 operands, A [M, K] activations, B [N, K] weights; bias fp16 [N].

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

__global__ void __launch_bounds__(384, 1) common_linear_bias(
    const __grid_constant__ CUtensorMap tma_A,
    const __grid_constant__ CUtensorMap tma_B,
    half* __restrict__ C,
    const float* __restrict__ decode,
    const half* __restrict__ bias,
    int M, int N, int K, int grid_n, int grid_size)
{
    const int _kd_warp_idx = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
    unsigned _kd_cluster_rank, _kd_cluster_size;
    asm volatile("mov.b32 %0, %%cluster_ctarank;\n" : "=r"(_kd_cluster_rank));
    asm volatile("mov.b32 %0, %%cluster_nctarank;\n" : "=r"(_kd_cluster_size));
    const int _cta_rank = (int)(_kd_cluster_rank & 1u);
    const int _subpair = (int)((_kd_cluster_rank - (unsigned)_cta_rank) >> 1);

    __shared__ __align__(8) uint64_t _kl_mbar_arena[16];
    __shared__ __align__(16) float _s_bias[256];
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

    // Epilogue: 8 warps (WG1 = cols 0..127, WG2 = cols 128..255)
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

        const int _GM = (K <= 4608) ? 6 : 5;
        #pragma unroll 1
        for (int _tile = _bid; _tile < _num_tiles; _tile += _num_bids) {
            const int _ctile = _tile >> 1;
            const int _tile_cta = _tile & 1;
            const int _group_id = _ctile / (grid_n * _GM);
            const int _first_m = _group_id * _GM;
            const int _group_m = ((_grid_cm - _first_m) < _GM) ? (_grid_cm - _first_m) : _GM;
            const int _ctile_in_grp = _ctile - _first_m * grid_n;
            const int _bm = ((_first_m + (_ctile_in_grp % _group_m)) * 2) + _tile_cta;
            const int _bn_raw = _ctile_in_grp / _group_m;
            const int _bn = (_group_id & 1) ? (grid_n - 1 - _bn_raw) : _bn_raw;

            if (_bn != _prev_bn) {
                _s_bias[_epi_tid] = (float)bias[_bn * 256 + _epi_tid];
                _prev_bn = _bn;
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
            const bool _row_live = (_row < M);
            const int _col_start = _epi_half * 128;
            const int _acc_base = (int)_tmem_acc + _kd_tmem_col_base + (_accumulator_stage * 256) + _col_start;

            #pragma unroll
            for (int _col = 0; _col < 128; _col += 32) {
                float _ep_acc[32];
                const int _rd_addr = _acc_base + _col;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                    : "=f"(_ep_acc[0]), "=f"(_ep_acc[1]), "=f"(_ep_acc[2]), "=f"(_ep_acc[3]),
                      "=f"(_ep_acc[4]), "=f"(_ep_acc[5]), "=f"(_ep_acc[6]), "=f"(_ep_acc[7]),
                      "=f"(_ep_acc[8]), "=f"(_ep_acc[9]), "=f"(_ep_acc[10]), "=f"(_ep_acc[11]),
                      "=f"(_ep_acc[12]), "=f"(_ep_acc[13]), "=f"(_ep_acc[14]), "=f"(_ep_acc[15]),
                      "=f"(_ep_acc[16]), "=f"(_ep_acc[17]), "=f"(_ep_acc[18]), "=f"(_ep_acc[19]),
                      "=f"(_ep_acc[20]), "=f"(_ep_acc[21]), "=f"(_ep_acc[22]), "=f"(_ep_acc[23]),
                      "=f"(_ep_acc[24]), "=f"(_ep_acc[25]), "=f"(_ep_acc[26]), "=f"(_ep_acc[27]),
                      "=f"(_ep_acc[28]), "=f"(_ep_acc[29]), "=f"(_ep_acc[30]), "=f"(_ep_acc[31])
                    : "r"(_rd_addr));
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

                __align__(16) half _ep1_fp16[32];
                const float* _bptr = &_s_bias[_col_start + _col];
                #pragma unroll
                for (int _i = 0; _i < 32; _i += 1) {
                    _ep1_fp16[_i] = (half)((_ep_acc[_i] * _decode) + _bptr[_i]);
                }

                if (_row_live) {
                    half* _c_row = C + (size_t)_row * (size_t)N + (size_t)(_bn * 256 + _col_start);
                    #pragma unroll
                    for (int _i = 0; _i < 32; _i += 16) {
                        const uint32_t* _w = reinterpret_cast<const uint32_t*>(&_ep1_fp16[_i]);
                        asm volatile("st.relaxed.cta.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
                            :: "l"(_c_row + _col + _i),
                               "r"(_w[0]), "r"(_w[1]), "r"(_w[2]), "r"(_w[3]),
                               "r"(_w[4]), "r"(_w[5]), "r"(_w[6]), "r"(_w[7])
                            : "memory");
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
            const int _GM = (K <= 4608) ? 6 : 5;
            #pragma unroll 1
            for (int _tile = _bid; _tile < _num_tiles; _tile += _num_bids) {
                const int _kd_pair_lock = ((_kd_cluster_size == 4) && ((_tile + (2 - 4 * _subpair)) < _num_tiles));
                const int _ctile_base = (_tile >> 1) - _subpair;
                const int _grp0 = _ctile_base / (_GM * grid_n);
                const int _first_m0 = _grp0 * _GM;
                const int _gm0 = ((_grid_cm - _first_m0) < _GM) ? (_grid_cm - _first_m0) : _GM;
                const int _kd_pair_share = (_kd_pair_lock && (((_ctile_base - _first_m0 * grid_n) % _gm0) != (_gm0 - 1)));

                const int _ctile = _tile >> 1;
                const int _tile_cta = _tile & 1;
                const int _group_id = _ctile / (grid_n * _GM);
                const int _first_m = _group_id * _GM;
                const int _group_m = ((_grid_cm - _first_m) < _GM) ? (_grid_cm - _first_m) : _GM;
                const int _ctile_in_grp = _ctile - _first_m * grid_n;
                const int _local_m = _ctile_in_grp % _group_m;
                const int _bm = ((_first_m + _local_m) * 2) + _tile_cta;
                const int _bn_raw = _ctile_in_grp / _group_m;
                const int _bn = (_group_id & 1) ? (grid_n - 1 - _bn_raw) : _bn_raw;
                const uint32_t _tma_a_y = (uint32_t)(_bm * 128);
                const uint32_t _tma_b_y = (uint32_t)((_bn * 256) + (_cta_rank * 128));
                const uint16_t _b_mask = (uint16_t)(_kd_pair_share ? (5 * (1 + _cta_rank)) : ((1 + _cta_rank) * (1 + 3 * _subpair)));
                const bool _evict_a = (_bn_raw == grid_n - 1);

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
                        if (_evict_a) {
                            uint64_t _pa;
                            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(_pa));
                            asm volatile(
                                "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
                                :: "r"(_smem_a), "l"(&tma_A), "r"((uint32_t)(_k * 128)), "r"(_tma_a_y), "r"(_tma_bar), "l"(_pa)
                                : "memory");
                        } else {
                            asm volatile(
                                "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2 [%0], [%1, {%2, %3}], [%4];\n"
                                :: "r"(_smem_a), "l"(&tma_A), "r"((uint32_t)(_k * 128)), "r"(_tma_a_y), "r"(_tma_bar)
                                : "memory");
                        }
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

extern "C" int launch_common_linear_bias(void* A, void* B, void* C, void* decode, void* bias, int M, int N, int K, int grid_n, int grid_size, void* stream) {
    // A block stores whole tiles of 256 output columns and reads the input in tiles of 128 columns.
    if (M < 1 || N < 256 || N % 256 || grid_n != N / 256 || K < 128 || K % 128) return (int)cudaErrorInvalidValue;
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
    cudaFuncSetAttribute(common_linear_bias, cudaFuncAttributeMaxDynamicSharedMemorySize, 196608);
    cudaFuncSetAttribute(common_linear_bias, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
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
    auto _err = cudaLaunchKernelEx(&_config, common_linear_bias, tma_A, tma_B, (half*)C, (const float*)decode, (const half*)bias, M, N, K, grid_n, grid_size);
    return (int)_err;
}

extern "C" int load_common_linear_bias(void) {
    cudaFuncAttributes attributes;
    return (int)cudaFuncGetAttributes(&attributes, common_linear_bias);
}
