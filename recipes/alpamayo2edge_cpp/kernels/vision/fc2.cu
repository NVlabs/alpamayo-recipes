// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// residual += acc * scale + bias, fp16, in place: fc2 of a vision encoder layer.
// acc = A @ B^T in fp32 over E4M3 operands, A [M, K] activations, B [N, K] weights; bias fp16 [N].
//
// Uses 4-CTA/2-CTA hybrid cluster B-multicast with a continuous 6-stage A+B pipeline (192 KiB, no stage reset
// between tiles), N=128 MMA + half-B TMA loads + skipped dead tail reductions on _tile_n == 4 (cols 1152..1279
// when N == 1280), and an 8-warp parallel TMA-reduce epilogue with L2::evict_last on residual.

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
    desc |= ((uint64_t)(addr >> 4)) & 0x3FFF;
    desc |= ((uint64_t)(16 >> 4) & 0x3FFF) << 16;
    desc |= ((uint64_t)(1024 >> 4) & 0x3FFF) << 32;
    desc |= (1ULL << 46);
    desc |= ((uint64_t)2) << 61;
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

__device__ __forceinline__ void _store_red_sw128b_32(half* red_smem, int buf, int row, int col_off, const half2* h16) {
    const uint32_t base = (uint32_t)__cvta_generic_to_shared(red_smem) + (uint32_t)(((buf * (128 * 64) + row * 64 + col_off) * 2));
    const uint4* v = reinterpret_cast<const uint4*>(h16);
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        const uint32_t addr = base + (uint32_t)(c * 16);
        const uint32_t swz = addr ^ ((addr & 896u) >> 3);
        const uint4 w = v[c];
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(swz), "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w) : "memory");
    }
}

__device__ __forceinline__ void _vision_fc2_schedule(int pair, int num_pairs, int tiles_m, int tiles_n, int idx, int& tile_m, int& tile_n) {
    // N-outer, M-inner across all 5 clusters so all 10 CTA-pairs share one B tile (1.1 MB) in L2 at a time,
    // while adjacent pairs (2*g, 2*g+1) share the exact same tile_n for 4-CTA cluster B-multicast.
    const int g = pair >> 1;
    const int sub = pair & 1;
    const int groups = num_pairs >> 1;
    const int mpairs = (tiles_m + 1) / 2;
    const int item = g + idx * groups;
    tile_n = item / mpairs;
    tile_m = min((item % mpairs) * 2 + sub, tiles_m - 1);
}

__global__ void __launch_bounds__(384, 1) vision_fc2(
    const __grid_constant__ CUtensorMap tma_A,
    const __grid_constant__ CUtensorMap tma_B,
    const __grid_constant__ CUtensorMap tma_B_half,
    const __grid_constant__ CUtensorMap tma_residual,
    const half* __restrict__ bias,
    const float* __restrict__ in_scale,
    int M, int N, int K, int grid_n, int grid_size) {
    const int _kd_warp_idx = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
    unsigned _kd_cluster_rank, _kd_cluster_size;
    asm volatile("mov.b32 %0, %%cluster_ctarank;\n" : "=r"(_kd_cluster_rank));
    asm volatile("mov.b32 %0, %%cluster_nctarank;\n" : "=r"(_kd_cluster_size));
    const int _cta_rank = (int)(_kd_cluster_rank & 1u);
    const int _subpair = (int)(_kd_cluster_rank >> 1);
    const bool _use_4cta = (_kd_cluster_size == 4u);

    // 0..5: tma_full_bar (6 stages), 6..11: mma_empty_bar (6 stages), 12..13: acc_full_bar, 14..15: acc_empty_bar
    __shared__ __align__(8) uint64_t _kl_mbar_arena[16];
    const uint32_t _kl_mbar_arena_base = (uint32_t)__cvta_generic_to_shared(&_kl_mbar_arena[0]);

    const int _tiles_m = (M + 255) / 256;
    const int _tiles_n = grid_n;
    const int _k_tiles = K / 128;
    const int _pair = (int)blockIdx.x >> 1;
    const int _num_pairs = (int)gridDim.x >> 1;
    const int _g = _pair >> 1, _groups = _num_pairs >> 1;
    const int _mpairs = (_tiles_m + 1) / 2;
    const int _total = _mpairs * _tiles_n;
    const int _n_items = (_total - _g + _groups - 1) / _groups;
    const bool _trim_tail = (N == 1280);

    // SMEM: a_smem (6 * 16384 = 98304) + b_smem (6 * 16384 = 98304) + red_smem (2 * 16384 = 32768) = 229376 B
    extern __shared__ __align__(1024) char _smem_pool[];
    __nv_fp8_e4m3* a_smem = (__nv_fp8_e4m3*)(_smem_pool + 0);
    __nv_fp8_e4m3* b_smem = (__nv_fp8_e4m3*)(_smem_pool + 98304);
    half* red_smem = (half*)(_smem_pool + 196608);
    __shared__ __align__(16) half _cached_bias[2][256];

    if (_kd_warp_idx == 0 && kl::elect_one()) {
        for (int _s = 0; _s < 6; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (0 + _s))), "r"(1));
        for (int _s = 0; _s < 6; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (6 + _s))), "r"(_use_4cta ? 2 : 1));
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
                int _tile_m, _tile_n;
                _vision_fc2_schedule(_pair, _num_pairs, _tiles_m, _tiles_n, _idx, _tile_m, _tile_n);
                const uint32_t _idesc = (_trim_tail && _tile_n == 4) ? 270532624u : 272629776u;
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_acc_empty:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_acc_empty;\n"
                    "}\n"
                    :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (14 + _acc_stage))),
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
                        uint64_t _tc_a_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(a_smem + _st * 16384)));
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
                            :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (6 + _st))), "h"(_mma_mask) : "memory");
                    }
                    _st = (_st == 5 ? 0 : _st + 1);
                }
                if (kl::elect_one()) {
                    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (12 + _acc_stage))), "h"(_acc_mask) : "memory");
                }
                _acc_stage ^= 1;
            }
        } else if (_kd_warp_idx == 1) {
            asm volatile("{\nprefetch.tensormap [%0];\nprefetch.tensormap [%1];\nprefetch.tensormap [%2];\nprefetch.tensormap [%3];\n}\n"
                :: "l"((unsigned long long)&tma_A), "l"((unsigned long long)&tma_B), "l"((unsigned long long)&tma_B_half), "l"((unsigned long long)&tma_residual) : "memory");
        } else if (_kd_warp_idx == 2) {
            int _st = 0;
            int _gstep = 0;
            const uint16_t _b_mcast_mask = _use_4cta ? (uint16_t)(5 * (1 + _cta_rank)) : (uint16_t)(1 + _cta_rank);
            #pragma unroll 1
            for (int _idx = 0; _idx < _n_items; _idx++) {
                int _tile_m, _tile_n;
                _vision_fc2_schedule(_pair, _num_pairs, _tiles_m, _tiles_n, _idx, _tile_m, _tile_n);
                const bool _half_n = (_trim_tail && _tile_n == 4);
                const uint32_t _tma_a_y = (uint32_t)((_tile_m * 2 + _cta_rank) * 128);
                const uint32_t _tma_b_y = (uint32_t)(_tile_n * 256 + _cta_rank * (_half_n ? 64 : 128));
                const uint32_t _tx_bytes = 32768u + (_half_n ? 16384u : 32768u);

                for (int _k = 0; _k < _k_tiles; _k++, _gstep++) {
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_mma_empty:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                        "@!_p bra _wait_mma_empty;\n"
                        "}\n"
                        :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (6 + _st))),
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
                        uint32_t _smem_a = (uint32_t)__cvta_generic_to_shared((char*)a_smem + _st * 16384);
                        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2 [%0], [%1, {%2, %3}], [%4];\n"
                            :: "r"(_smem_a), "l"(&tma_A), "r"((uint32_t)(_k * 128)), "r"(_tma_a_y),
                               "r"(_tma_bar) : "memory");
                    }
                    _st = (_st == 5 ? 0 : _st + 1);
                }
            }
        }
    } else {
        // 8-warp parallel TMA-reduce epilogue: WG1 (warps 4..7, buf 0) handles segs 0 & 2; WG2 (warps 8..11, buf 1) handles segs 1 & 3.
        const int _epi_wg = ((int)threadIdx.x >> 7) - 1;
        const int _local_row = (int)threadIdx.x & 127;
        const int _kd_tmem_addr_slab = _cta_rank * 128 + ((_local_row >> 5) * 32);
        const int _kd_tmem_col_base = __shfl_sync(0xffffffffu, _kd_tmem_addr_slab << 16, 0);
        const bool _is_wg_leader_warp = (_kd_warp_idx == (_epi_wg == 0 ? 4 : 8));
        const uint32_t _red_buf = (uint32_t)__cvta_generic_to_shared(red_smem + _epi_wg * (128 * 64));
        const float _in_scale = in_scale[0];

        auto wg_bar = [&]() __attribute__((always_inline)) {
            if (_epi_wg == 0) asm volatile("bar.sync 3, 128;\n" ::: "memory");
            else              asm volatile("bar.sync 4, 128;\n" ::: "memory");
        };
        auto issue_tma_reduce = [&](uint32_t col, uint32_t row) __attribute__((always_inline)) {
            if (_is_wg_leader_warp && kl::elect_one()) {
                asm volatile(
                    "{\n"
                    ".reg .b64 _resid_policy;\n"
                    "createpolicy.fractional.L2::evict_last.b64 _resid_policy, 1.0;\n"
                    "cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group.L2::cache_hint [%0, {%1, %2}], [%3], _resid_policy;\n"
                    "cp.async.bulk.commit_group;\n"
                    "}\n"
                    :: "l"(&tma_residual), "r"(col), "r"(row), "r"(_red_buf) : "memory");
            }
        };
        auto write_seg = [&](int acc_stage, int seg_col) __attribute__((always_inline)) {
            const half* _cb = _cached_bias[acc_stage];
            #pragma unroll
            for (int _half = 0; _half < 2; _half++) {
                const int _col = seg_col + _half * 32;
                float _acc[32];
                const int _rd_addr = _tmem_acc + _kd_tmem_col_base + (acc_stage * 256 + _col);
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
                        _out[_g * 4 + _j] = __floats2half2_rn(_acc[_k0] * _in_scale + _bf.x, _acc[_k0 + 1] * _in_scale + _bf.y);
                    }
                }
                _store_red_sw128b_32(red_smem, _epi_wg, _local_row, _half * 32, _out);
            }
        };

        int _acc_stage = 0;
        bool _has_inflight = false;
        #pragma unroll 1
        for (int _idx = 0; _idx < _n_items; _idx++) {
            int _tile_m, _tile_n;
            _vision_fc2_schedule(_pair, _num_pairs, _tiles_m, _tiles_n, _idx, _tile_m, _tile_n);
            const int _raw_tile_m = ((_g + _idx * _groups) % _mpairs) * 2 + (_pair & 1);
            const bool _live_m = (_raw_tile_m < _tiles_m);
            const uint32_t _row_base = (uint32_t)((_tile_m * 2 + _cta_rank) * 128);
            const uint32_t _col_base = (uint32_t)(_tile_n * 256);

            if (_epi_wg == 0) {
                reinterpret_cast<uint32_t*>(_cached_bias[_acc_stage])[_local_row] =
                    reinterpret_cast<const uint32_t*>(bias)[_tile_n * 128 + _local_row];
            }

            if (_kd_warp_idx == 4) {
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_acc_full:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_acc_full;\n"
                    "}\n"
                    :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (12 + _acc_stage))),
                       "r"((_phase_acc_full_mask >> _acc_stage) & 1u) : "memory");
                _phase_acc_full_mask ^= (1u << _acc_stage);
            }
            asm volatile("bar.sync %0, %1;\n" :: "r"(1), "r"(256) : "memory");
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            if (_live_m) {
                if (_has_inflight) {
                    if (_is_wg_leader_warp && kl::elect_one()) {
                        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
                    }
                    wg_bar();
                }
                write_seg(_acc_stage, _epi_wg * 64);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                wg_bar();
                issue_tma_reduce(_col_base + (uint32_t)(_epi_wg * 64), _row_base);

                if (!(_trim_tail && _tile_n == 4)) {
                    if (_is_wg_leader_warp && kl::elect_one()) {
                        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
                    }
                    wg_bar();
                    write_seg(_acc_stage, 128 + _epi_wg * 64);
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    wg_bar();
                    issue_tma_reduce(_col_base + 128u + (uint32_t)(_epi_wg * 64), _row_base);
                }
                _has_inflight = true;
            }

            asm volatile(
                "{\n"
                ".reg .u32 _bar_remote_0;\n"
                "mapa.shared::cluster.u32 _bar_remote_0, %0, %1;\n"
                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [_bar_remote_0];\n"
                "}\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (14 + _acc_stage))),
                   "r"((uint32_t)(_subpair * 2)) : "memory");
            _acc_stage ^= 1;
        }
        if (_is_wg_leader_warp && kl::elect_one()) {
            asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        }
    }

    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    __syncthreads();
    if (_kd_warp_idx == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" :: "r"(_tmem_acc), "r"(512) : "memory");
    }
}

extern "C" int launch_vision_fc2(void* A, void* B, void* residual, void* bias, void* in_scale, int M, int N, int K, int grid_n, int grid_size, void* stream) {
    // A block stores whole tiles of 256 output columns and reads the input in tiles of 128 columns.
    if (M < 1 || N < 256 || N % 256 || grid_n != N / 256 || K < 128 || K % 128) return (int)cudaErrorInvalidValue;
    CUtensorMap tma_residual, tma_B, tma_B_half, tma_A;
    {
        uint64_t gdim[2] = {(uint64_t)N, (uint64_t)M};
        uint64_t gstr[1] = {(uint64_t)N * 2};
        uint32_t box[2] = {64, 128};
        uint32_t estr[2] = {1, 1};
        CUresult st = cuTensorMapEncodeTiled(&tma_residual, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, residual, gdim, gstr, box, estr,
                                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                             CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA);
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
    cudaFuncSetAttribute(vision_fc2, cudaFuncAttributeMaxDynamicSharedMemorySize, 229376);
    cudaFuncSetAttribute(vision_fc2, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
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
    auto _err = cudaLaunchKernelEx(&_config, vision_fc2, tma_A, tma_B, tma_B_half, tma_residual, (const half*)bias, (const float*)in_scale, M, N, K, grid_n, grid_size);
    return (int)_err;
}

extern "C" int load_vision_fc2(void) {
    cudaFuncAttributes attributes;
    return (int)cudaFuncGetAttributes(&attributes, vision_fc2);
}
