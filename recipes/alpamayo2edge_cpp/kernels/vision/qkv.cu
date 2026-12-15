// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// q, k and v of a vision encoder layer in one launch: three projections of one input (acc * scale + bias each), stored
// as separate fp16 planes with a scale each.
//
// The weights and the biases are the three matrices stacked, each padded to 1280 rows; a plane's first 1152 outputs are
// stored. Each plane's values are those of its own product.
//
// Uses 4-CTA/2-CTA hybrid cluster B-multicast with SMEM-resident A (144 KiB holds all 9 K-tiles of a 128-row slab),
// a 5-stage continuous B pipeline (80 KiB), N=128 MMA + half-B TMA loads on padded tail tiles (_tile_n == 4), and an
// 8-warp epilogue.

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
    desc |= (1ULL << 46);                               // bits [46:48] base mode
    desc |= ((uint64_t)2) << 61;                        // bits [61:63] swz=128B
    return desc;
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

__device__ __forceinline__ void _vision_qkv_schedule(int pair, int num_pairs, int tiles_m, int tiles_n, int idx, int& tile_m, int& tile_n, bool& tile_live) {
    if (tiles_m == 12 && tiles_n == 15 && num_pairs == 10) {
        tile_live = true;
        if (idx < 15) {
            tile_m = pair;
            tile_n = (idx + (pair >> 1) * 3) % 15;
        } else {
            tile_m = 10 + (pair & 1);
            tile_n = (pair >> 1) * 3 + (idx - 15);
        }
    } else {
        const int g = pair >> 1, sub = pair & 1, groups = num_pairs >> 1;
        const int mpairs = (tiles_m + 1) / 2;
        const int total = mpairs * tiles_n;
        const int item = (total * g) / groups + idx;
        const int raw_m = (item / tiles_n) * 2 + sub;
        tile_live = (raw_m < tiles_m);
        tile_m = tile_live ? raw_m : (tiles_m - 1);
        tile_n = item % tiles_n;
    }
}

__global__ void __launch_bounds__(384, 1) vision_qkv(const __grid_constant__ CUtensorMap tma_A, const __grid_constant__ CUtensorMap tma_B, const __grid_constant__ CUtensorMap tma_B_half, half* __restrict__ C0, half* __restrict__ C1, half* __restrict__ C2, const float* __restrict__ decode, const half* __restrict__ bias, int M, int N, int K, int grid_n, int grid_size) {
    const int _kd_warp_idx = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
    unsigned _kd_cluster_rank, _kd_cluster_size;
    asm volatile("mov.b32 %0, %%cluster_ctarank;\n" : "=r"(_kd_cluster_rank));
    asm volatile("mov.b32 %0, %%cluster_nctarank;\n" : "=r"(_kd_cluster_size));
    const int _cta_rank = (int)(_kd_cluster_rank & 1u);
    const int _subpair = (int)(_kd_cluster_rank >> 1);
    const bool _use_4cta = (_kd_cluster_size == 4u);

    __shared__ __align__(8) uint64_t _kl_mbar_arena[14];
    const uint32_t _kl_mbar_arena_base = (uint32_t)__cvta_generic_to_shared(&_kl_mbar_arena[0]);

    const int _tiles_m = (M + 255) / 256;
    const int _tiles_n = (N + 255) / 256;
    const int _k_tiles = (K + 127) / 128;  // 9
    const int _pair = (int)blockIdx.x >> 1;
    const int _num_pairs = (int)gridDim.x >> 1;
    const int _g = _pair >> 1, _groups = _num_pairs >> 1;
    const int _mpairs = (_tiles_m + 1) / 2;
    const int _total = _mpairs * _tiles_n;
    const int _n_items = (_total * (_g + 1)) / _groups - (_total * _g) / _groups;

    // SMEM: a_smem (9 * 16384 = 147456) + b_smem (5 * 16384 = 81920) = 229376 B
    extern __shared__ __align__(1024) char _smem_pool[];
    __nv_fp8_e4m3* a_smem = (__nv_fp8_e4m3*)(_smem_pool + 0);
    __nv_fp8_e4m3* b_smem = (__nv_fp8_e4m3*)(_smem_pool + 147456);
    __shared__ __align__(16) half _cached_bias[2][256];
    __shared__ float _cached_scale[3];

    if (_kd_warp_idx == 0 && kl::elect_one()) {
        for (int _s = 0; _s < 5; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (0 + _s))), "r"(1));
        for (int _s = 0; _s < 5; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (5 + _s))), "r"(_use_4cta ? 2 : 1));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (10 + _s))), "r"(1));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (12 + _s))), "r"(512));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    uint32_t _phase_tma_mask = 0u;
    uint32_t _phase_mma_mask = 0x1fu;
    uint32_t _phase_acc_empty_mask = 0x3u;
    uint32_t _phase_acc_full_mask = 0u;
    __syncthreads();

    __shared__ uint32_t _tmem_acc_smem[1];
    if (_kd_warp_idx == 0) {
        uint32_t _sa = (uint32_t)__cvta_generic_to_shared(&_tmem_acc_smem[0]);
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n"
            :: "r"(_sa), "r"(512) : "memory");
    }
    __syncthreads();
    uint32_t _tmem_acc = _tmem_acc_smem[0];
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");

    if ((threadIdx.x >> 7) == 0) {
        if (_cta_rank == 0 && _kd_warp_idx == 0) {
            int _acc_stage = 0;
            int _st = 0;
            const int16_t _mma_mask = _use_4cta ? (int16_t)15 : (int16_t)3;
            const int16_t _acc_mask = (int16_t)(3 << (_subpair * 2));
            #pragma unroll 1
            for (int _idx = 0; _idx < _n_items; _idx++) {
                int _tile_m, _q;
                bool _tile_live;
                _vision_qkv_schedule(_pair, _num_pairs, _tiles_m, _tiles_n, _idx, _tile_m, _q, _tile_live);
                const uint32_t _idesc = ((_q % 5) == 4) ? 270532624u : 272629776u;
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_acc_empty:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_acc_empty;\n"
                    "}\n"
                    :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (12 + _acc_stage))),
                       "r"((_phase_acc_empty_mask >> _acc_stage) & 1u) : "memory");
                _phase_acc_empty_mask ^= (1u << _acc_stage);

                for (int _k = 0; _k < _k_tiles; _k++) {
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_tma_full:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                        "@!_p bra _wait_tma_full;\n"
                        "}\n"
                        :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * _st)),
                           "r"((_phase_tma_mask >> _st) & 1u) : "memory");
                    _phase_tma_mask ^= (1u << _st);
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    if (kl::elect_one()) {
                        uint32_t _tc_acc = _tmem_acc + (_acc_stage * 256);
                        uint64_t _tc_a_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(a_smem + _k * 16384)));
                        uint64_t _tc_b_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(b_smem + _st * 16384)));
                        asm volatile(
                            "{\n.reg .pred p;\nsetp.ne.u32 p, %4, 0;\ntcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p;\n}\n"
                            :: "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc), "r"(_idesc), "r"(_k == 0 ? 0 : 1) : "memory");
                        #pragma unroll
                        for (int _ki = 1; _ki < 4; _ki++) {
                            _tc_a_desc += 2;
                            _tc_b_desc += 2;
                            asm volatile(
                                "{\n.reg .pred p;\nsetp.ne.u32 p, %4, 0;\ntcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p;\n}\n"
                                :: "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc), "r"(_idesc), "r"(1) : "memory");
                        }
                        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                            :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (5 + _st))), "h"(_mma_mask) : "memory");
                    }
                    _st = (_st == 4 ? 0 : _st + 1);
                }
                if (kl::elect_one()) {
                    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (10 + _acc_stage))), "h"(_acc_mask) : "memory");
                }
                _acc_stage ^= 1;
            }
        } else if (_kd_warp_idx == 1) {
            asm volatile("{\nprefetch.tensormap [%0];\nprefetch.tensormap [%1];\nprefetch.tensormap [%2];\n}\n"
                :: "l"((unsigned long long)&tma_A), "l"((unsigned long long)&tma_B), "l"((unsigned long long)&tma_B_half) : "memory");
        } else if (_kd_warp_idx == 2) {
            int _resident_m = -1;
            int _st = 0;
            int _gstep = 0;
            const uint16_t _b_mcast_mask = _use_4cta ? (uint16_t)(5 * (1 + _cta_rank)) : (uint16_t)(1 + _cta_rank);
            #pragma unroll 1
            for (int _idx = 0; _idx < _n_items; _idx++) {
                int _tile_m, _q;
                bool _tile_live;
                _vision_qkv_schedule(_pair, _num_pairs, _tiles_m, _tiles_n, _idx, _tile_m, _q, _tile_live);
                const bool _reload_a = (_tile_m != _resident_m);
                _resident_m = _tile_m;
                const bool _half_n = ((_q % 5) == 4);
                const uint32_t _tma_a_y = (uint32_t)((_tile_m * 2 + _cta_rank) * 128);
                const uint32_t _tma_b_y = (uint32_t)(_q * 256 + _cta_rank * (_half_n ? 64 : 128));
                const uint32_t _tx_bytes = (_reload_a ? 32768u : 0u) + (_half_n ? 16384u : 32768u);

                for (int _k = 0; _k < _k_tiles; _k++, _gstep++) {
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_mma_empty:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                        "@!_p bra _wait_mma_empty;\n"
                        "}\n"
                        :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (5 + _st))),
                           "r"((_phase_mma_mask >> _st) & 1u) : "memory");
                    _phase_mma_mask ^= (1u << _st);

                    const uint32_t _tma_bar = (_kl_mbar_arena_base + (uint32_t)(8 * _st)) & 0xFEFFFFFFu;
                    if (_cta_rank == 0 && kl::elect_one()) {
                        asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;\n"
                            :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * _st)), "r"(_tx_bytes) : "memory");
                    }
                    if (kl::elect_one()) {
                        if (!_use_4cta || ((_gstep & 1) == _subpair)) {
                            uint32_t _smem_b = (uint32_t)__cvta_generic_to_shared((char*)b_smem + _st * 16384);
                            if (_half_n) {
                                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2 [%0], [%1, {%2, %3}], [%4], %5;\n"
                                    :: "r"(_smem_b), "l"(&tma_B_half), "r"((uint32_t)(_k * 128)), "r"(_tma_b_y),
                                       "r"(_tma_bar), "h"(_b_mcast_mask) : "memory");
                            } else {
                                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2 [%0], [%1, {%2, %3}], [%4], %5;\n"
                                    :: "r"(_smem_b), "l"(&tma_B), "r"((uint32_t)(_k * 128)), "r"(_tma_b_y),
                                       "r"(_tma_bar), "h"(_b_mcast_mask) : "memory");
                            }
                        }
                        if (_reload_a) {
                            uint64_t _a_pol;
                            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(_a_pol));
                            uint32_t _smem_a = (uint32_t)__cvta_generic_to_shared((char*)a_smem + _k * 16384);
                            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
                                :: "r"(_smem_a), "l"(&tma_A), "r"((uint32_t)(_k * 128)), "r"(_tma_a_y),
                                   "r"(_tma_bar), "l"(_a_pol) : "memory");
                        }
                    }
                    _st = (_st == 4 ? 0 : _st + 1);
                }
            }
        }
    } else {
        const int _epi_wg = ((int)threadIdx.x >> 7) - 1;
        const int _local_row = (int)threadIdx.x & 127;
        const int _kd_tmem_addr_slab = _cta_rank * 128 + ((_local_row >> 5) * 32);
        const int _kd_tmem_col_base = __shfl_sync(0xffffffffu, _kd_tmem_addr_slab << 16, 0);
        if (_epi_wg == 0 && _local_row < 3) _cached_scale[_local_row] = decode[_local_row];
        int _acc_stage = 0;
        #pragma unroll 1
        for (int _idx = 0; _idx < _n_items; _idx++) {
            int _tile_m, _q;
            bool _tile_live;
            _vision_qkv_schedule(_pair, _num_pairs, _tiles_m, _tiles_n, _idx, _tile_m, _q, _tile_live);
            const int _plane = _q / 5;
            const int _tile_n = _q % 5;
            half* _C = (_plane == 0) ? C0 : ((_plane == 1) ? C1 : C2);
            const int _row = (_tile_m * 2 + _cta_rank) * 128 + _local_row;
            const bool _row_ok = _tile_live && (_row < M);

            if (_epi_wg == 0) {
                reinterpret_cast<uint32_t*>(_cached_bias[_acc_stage])[_local_row] =
                    reinterpret_cast<const uint32_t*>(bias)[_q * 128 + _local_row];
            }

            if (_kd_warp_idx == 4) {
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_acc_full:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_acc_full;\n"
                    "}\n"
                    :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (10 + _acc_stage))),
                       "r"((_phase_acc_full_mask >> _acc_stage) & 1u) : "memory");
                _phase_acc_full_mask ^= (1u << _acc_stage);
            }
            asm volatile("bar.sync %0, %1;\n" :: "r"(1), "r"(256) : "memory");
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            const float _decode = _cached_scale[_plane];
            const bool _wg_active = (_epi_wg == 0) || (_tile_n < 4);
            const half* _cb = _cached_bias[_acc_stage];

            if (_wg_active) {
                const int _col_start = _epi_wg * 128;
                #pragma unroll
                for (int _off = 0; _off < 128; _off += 32) {
                    const int _col = _col_start + _off;
                    float _acc[32];
                    const int _rd_addr = _tmem_acc + _kd_tmem_col_base + (_acc_stage * 256 + _col);
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                        : "=f"(_acc[0]), "=f"(_acc[1]), "=f"(_acc[2]), "=f"(_acc[3]),
                          "=f"(_acc[4]), "=f"(_acc[5]), "=f"(_acc[6]), "=f"(_acc[7]),
                          "=f"(_acc[8]), "=f"(_acc[9]), "=f"(_acc[10]), "=f"(_acc[11]),
                          "=f"(_acc[12]), "=f"(_acc[13]), "=f"(_acc[14]), "=f"(_acc[15]),
                          "=f"(_acc[16]), "=f"(_acc[17]), "=f"(_acc[18]), "=f"(_acc[19]),
                          "=f"(_acc[20]), "=f"(_acc[21]), "=f"(_acc[22]), "=f"(_acc[23]),
                          "=f"(_acc[24]), "=f"(_acc[25]), "=f"(_acc[26]), "=f"(_acc[27]),
                          "=f"(_acc[28]), "=f"(_acc[29]), "=f"(_acc[30]), "=f"(_acc[31])
                        : "r"(_rd_addr));
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                    if (_row_ok) {
                        half* _out_row = _C + (size_t)_row * 1152 + (size_t)(_tile_n * 256);
                        const uint4* _b4 = reinterpret_cast<const uint4*>(_cb + _col);
                        alignas(16) half2 _out[16];
                        #pragma unroll
                        for (int _g = 0; _g < 4; _g++) {
                            const uint4 _bv = _b4[_g];
                            const half2* _bh = reinterpret_cast<const half2*>(&_bv);
                            #pragma unroll
                            for (int _j = 0; _j < 4; _j++) {
                                const float2 _bf = __half22float2(_bh[_j]);
                                const int _k0 = _g * 8 + _j * 2;
                                _out[_g * 4 + _j] = __floats2half2_rn(_acc[_k0] * _decode + _bf.x, _acc[_k0 + 1] * _decode + _bf.y);
                            }
                        }
                        const uint32_t* _w = reinterpret_cast<const uint32_t*>(_out);
                        asm volatile("st.relaxed.cta.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
                            :: "l"(_out_row + _col), "r"(_w[0]), "r"(_w[1]), "r"(_w[2]), "r"(_w[3]), "r"(_w[4]), "r"(_w[5]), "r"(_w[6]), "r"(_w[7]) : "memory");
                        asm volatile("st.relaxed.cta.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
                            :: "l"(_out_row + _col + 16), "r"(_w[8]), "r"(_w[9]), "r"(_w[10]), "r"(_w[11]), "r"(_w[12]), "r"(_w[13]), "r"(_w[14]), "r"(_w[15]) : "memory");
                    }
                }
            }
            asm volatile(
                "{\n"
                ".reg .u32 _bar_remote_0;\n"
                "mapa.shared::cluster.u32 _bar_remote_0, %0, %1;\n"
                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [_bar_remote_0];\n"
                "}\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (12 + _acc_stage))),
                   "r"((uint32_t)(_subpair * 2)) : "memory");
            _acc_stage ^= 1;
        }
    }

    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    __syncthreads();
    if (_kd_warp_idx == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" :: "r"(_tmem_acc), "r"(512) : "memory");
    }
}

extern "C" int launch_vision_qkv(void* A, void* B, void* C0, void* C1, void* C2, void* decode, void* bias, int M, int N, int K, int grid_n, int grid_size, void* stream) {
    if (K != 1152 || N != 3840 || grid_size != 20) return (int)cudaErrorInvalidValue;
    CUtensorMap tma_A, tma_B, tma_B_half;
    {
        uint64_t gdim[2] = {(uint64_t)K, (uint64_t)M};
        uint64_t gstr[1] = {(uint64_t)K};
        uint32_t box[2] = {128, 128};
        uint32_t estr[2] = {1, 1};
        CUresult st = cuTensorMapEncodeTiled(&tma_A, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, A, gdim, gstr, box, estr,
                                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                             CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (st != CUDA_SUCCESS) return (int)st;
    }
    {
        uint64_t gdim[2] = {(uint64_t)K, (uint64_t)N};
        uint64_t gstr[1] = {(uint64_t)K};
        uint32_t b128[2] = {128, 128};
        uint32_t b64[2] = {128, 64};
        uint32_t estr[2] = {1, 1};
        CUresult st = cuTensorMapEncodeTiled(&tma_B, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, B, gdim, gstr, b128, estr,
                                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                             CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (st != CUDA_SUCCESS) return (int)st;
        st = cuTensorMapEncodeTiled(&tma_B_half, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, B, gdim, gstr, b64, estr,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (st != CUDA_SUCCESS) return (int)st;
    }
    cudaFuncSetAttribute(vision_qkv, cudaFuncAttributeMaxDynamicSharedMemorySize, 229376);
    cudaFuncSetAttribute(vision_qkv, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t _config = {};
    _config.gridDim = dim3(grid_size, 1);
    _config.blockDim = dim3(384);
    _config.dynamicSmemBytes = 229376;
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
    auto _err = cudaLaunchKernelEx(&_config, vision_qkv, tma_A, tma_B, tma_B_half, (half*)C0, (half*)C1, (half*)C2, (const float*)decode, (const half*)bias, M, N, K, grid_n, grid_size);
    return (int)_err;
}

extern "C" int load_vision_qkv(void) {
    cudaFuncAttributes attributes;
    return (int)cudaFuncGetAttributes(&attributes, vision_qkv);
}
