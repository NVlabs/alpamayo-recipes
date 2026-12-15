// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// acc * scale + residual as fp16: fc2 of a prefill layer, onto the residual stream.
// acc = A @ B^T in fp32 over E4M3 operands, A [M, K] activations, B [N, K] weights.
//
// Uses 6 pipeline stages with 4-CTA cluster B-multicast, L2::evict_last on activation TMA loads, and in-place TMA
// reduction (cp.reduce.async.bulk.tensor.2d.add) onto C so the residual does not cross into the SM.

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

__global__ void __launch_bounds__(256, 1) prefill_fc2(const __grid_constant__ CUtensorMap tma_A, const __grid_constant__ CUtensorMap tma_B, const __grid_constant__ CUtensorMap tma_C, const float* __restrict__ in_scale, int M, int N, int K, int grid_n, int grid_size) {
    const int _kd_warp_idx = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
    unsigned _kd_cluster_rank, _kd_cluster_size;
    asm volatile("mov.b32 %0, %%cluster_ctarank;\n" : "=r"(_kd_cluster_rank));
    asm volatile("mov.b32 %0, %%cluster_nctarank;\n" : "=r"(_kd_cluster_size));
    int _cta_rank = (int)(_kd_cluster_rank % 2u);
    __shared__ __align__(8) uint64_t _kl_mbar_arena[16];
    const uint32_t _kl_mbar_arena_base = (uint32_t)__cvta_generic_to_shared(&_kl_mbar_arena[0]);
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
    half* red_smem = (half*)(_smem_pool + 196608);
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
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (14 + _s))), "r"(256));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    uint32_t _phase_tma_mask = 0u;
    uint32_t _phase_mma_mask = 0x3fu;
    uint32_t _phase_epilogue_mask = 0x3u;
    __syncthreads();
    __shared__ uint32_t _tmem_acc_smem[1];
    if (((threadIdx.x / 32) == 0)) {
        uint32_t _sa = (uint32_t)__cvta_generic_to_shared(&_tmem_acc_smem[0]);
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n"
            :: "r"(_sa), "r"(512) : "memory");
    }
    __syncthreads();
    uint32_t _tmem_acc = _tmem_acc_smem[0];
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");

    if ((threadIdx.x / 128) == 1) {
        int _kd_tmem_addr_slab = _cta_rank * 128 + (threadIdx.x / 32 % 4) * 32;
        int _kd_tmem_col_base = __shfl_sync(0xffffffffu, _kd_tmem_addr_slab << 16, 0);
        float _in_scale = in_scale[0];
        int _accumulator_stage = 0;
        uint32_t _phase_epilogue_mainloop = 0;
        const uint32_t _kx_cursor_epilogue_mainloop_bar_base = (_kl_mbar_arena_base + 96u);
        const int _local_row = (int)threadIdx.x % 128;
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
                    :: "r"((_kx_cursor_epilogue_mainloop_bar_base + (uint32_t)(_accumulator_stage * 8))),
                       "r"(_phase_epilogue_mainloop) : "memory");
            }
            asm volatile("bar.sync %0, %1;\n" :: "r"(3), "r"(128) : "memory");
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            #pragma unroll
            for (int _seg = 0; _seg < 4; _seg++) {
                const int _buf = _seg & 1;
                if (_seg >= 2) {
                    if (_local_row < 32) {
                        asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                    }
                    asm volatile("bar.sync %0, %1;\n" :: "r"(2), "r"(128) : "memory");
                }
                #pragma unroll
                for (int _sub = 0; _sub < 2; _sub++) {
                    float _acc[32];
                    int _rd_addr = _tmem_acc + _kd_tmem_col_base + (_accumulator_stage * 256 + _seg * 64 + _sub * 32);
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
                    alignas(16) half2 _h2[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i++) {
                        _h2[_i] = __floats2half2_rn(_acc[2 * _i] * _in_scale, _acc[2 * _i + 1] * _in_scale);
                    }
                    _store_red_sw128b_32(red_smem, _buf, _local_row, _sub * 32, _h2);
                }
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                asm volatile("bar.sync %0, %1;\n" :: "r"(1), "r"(128) : "memory");
                if (_local_row < 32) {
                    if (_kd_warp_idx == 4 && kl::elect_one()) {
                        uint32_t _smem = (uint32_t)__cvta_generic_to_shared(red_smem + _buf * (128 * 64));
                        asm volatile(
                            "cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group [%0, {%1, %2}], [%3];\n"
                            :: "l"(&tma_C), "r"((uint32_t)(_bn * 256 + _seg * 64)), "r"((uint32_t)(_bm * 128)), "r"(_smem) : "memory");
                    }
                    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
                }
            }
            if (_local_row < 32) {
                asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            }
            asm volatile(
                "{\n"
                ".reg .u32 _bar_remote_63;\n"
                "mapa.shared::cluster.u32 _bar_remote_63, %0, %1;\n"
                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [_bar_remote_63];\n"
                "}\n"
                :: "r"((_kl_mbar_arena_base + (uint32_t)(8 * (14 + _accumulator_stage)))),
                   "r"((uint32_t)((_kd_cluster_rank - _cta_rank) + 0)) : "memory");
            ++_accumulator_stage;
            if (_accumulator_stage == 2) {
                _accumulator_stage = 0;
                _phase_epilogue_mainloop ^= 1u;
            }
        }
    } else if ((threadIdx.x / 128) == 0) {
        if (_cta_rank == 0 && (_kd_warp_idx) == 0) {
            int _accumulator_stage = 0;
            #pragma unroll 1
            for (int _tile = _bid; _tile < _num_tiles; _tile += _num_bids) {
                int _kd_pair_lock = ((_kd_cluster_size == 4) && ((_tile + (2 - (4 * ((_kd_cluster_rank - _cta_rank) / 2)))) < _num_tiles));
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_epilogue_bar_1:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_epilogue_bar_1;\n"
                    "}\n"
                    :: "r"((_kl_mbar_arena_base + (uint32_t)(8 * (14 + _accumulator_stage)))),
                       "r"(((_phase_epilogue_mask >> _accumulator_stage) & 1u)) : "memory");
                _phase_epilogue_mask ^= (1u << _accumulator_stage);
                for (int _k = 0, _st = 0; _k < _K_ITERS; _k += 1, _st = (_st == 5 ? 0 : _st + 1)) {
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_tma_bar_2:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                        "@!_p bra _wait_tma_bar_2;\n"
                        "}\n"
                        :: "r"((_kl_mbar_arena_base + (uint32_t)(8 * _st))),
                           "r"(((_phase_tma_mask >> _st) & 1u)) : "memory");
                    _phase_tma_mask ^= (1u << _st);
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    if (kl::elect_one()) {
                        uint32_t _tc_acc = (_tmem_acc + (_accumulator_stage * 256));
                        uint64_t _tc_a_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(a_smem + _st * 128 * 128)));
                        uint64_t _tc_b_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(b_smem + _st * 128 * 128)));
                        asm volatile(
                            "{\n.reg .pred p;\nsetp.ne.u32 p, %4, 0;\ntcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p;\n}\n"
                            :: "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc), "r"(272629776), "r"((_k == 0) ? 0 : 1) : "memory");
                        #pragma unroll
                        for (int _ki = 1; _ki < 4; _ki++) {
                            _tc_a_desc += 2;
                            _tc_b_desc += 2;
                            asm volatile(
                                "{\n.reg .pred p;\nsetp.ne.u32 p, %4, 0;\ntcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p;\n}\n"
                                :: "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc), "r"(272629776), "r"(1) : "memory");
                        }
                        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                            :: "r"((_kl_mbar_arena_base + (uint32_t)(8 * (6 + _st)))),
                               "h"((int16_t)(_kd_pair_lock ? 15 : (3 * (1 + (3 * ((_kd_cluster_rank - _cta_rank) / 2)))))) : "memory");
                    }
                    if (_kd_pair_lock == 0 && kl::elect_one()) {
                        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                            :: "r"((_kl_mbar_arena_base + (uint32_t)(8 * (6 + _st)))),
                               "h"((int16_t)(3 * (1 + (3 * ((_kd_cluster_rank - _cta_rank) / 2))))) : "memory");
                    }
                }
                if (kl::elect_one()) {
                    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :: "r"((_kl_mbar_arena_base + (uint32_t)(8 * (12 + _accumulator_stage)))),
                           "h"((int16_t)(3 << (_kd_cluster_rank - _cta_rank))) : "memory");
                }
                _accumulator_stage ^= 1;
            }
        } else if ((_kd_warp_idx) == 1) {
            asm volatile("{\nprefetch.tensormap [%0];\nprefetch.tensormap [%1];\n}\n"
                :: "l"((unsigned long long)&tma_A), "l"((unsigned long long)&tma_B) : "memory");
        } else if ((_kd_warp_idx) == 2) {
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
                for (int _k = 0, _st = 0; _k < _K_ITERS; _k += 1, _st = (_st == 5 ? 0 : _st + 1)) {
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_mma_bar_3:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                        "@!_p bra _wait_mma_bar_3;\n"
                        "}\n"
                        :: "r"((_kl_mbar_arena_base + (uint32_t)(8 * (6 + _st)))),
                           "r"(((_phase_mma_mask >> _st) & 1u)) : "memory");
                    _phase_mma_mask ^= (1u << _st);
                    if (_cta_rank == 0 && kl::elect_one()) {
                        asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;\n"
                            :: "r"((_kl_mbar_arena_base + (uint32_t)(8 * _st))), "r"((uint32_t)65536) : "memory");
                    }
                    if (kl::elect_one()) {
                        if ((_kd_pair_share == 0) || ((_k % 2) == ((_kd_cluster_rank - _cta_rank) / 2))) {
                            uint32_t _smem = (uint32_t)__cvta_generic_to_shared((char*)b_smem + _st * 16384);
                            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2 [%0], [%1, {%2, %3}], [%4], %5;\n"
                                :: "r"(_smem), "l"(&tma_B), "r"((uint32_t)(_k * 128)), "r"((uint32_t)_tma_b_y),
                                   "r"(((_kl_mbar_arena_base + (uint32_t)(8 * _st))) & 0xFEFFFFFFu),
                                   "h"((uint16_t)(_kd_pair_share ? (5 * (1 + _cta_rank)) : ((1 + _cta_rank) * (1 + (3 * ((_kd_cluster_rank - _cta_rank) / 2)))))) : "memory");
                        }
                        {
                            uint32_t _smem = (uint32_t)__cvta_generic_to_shared((char*)a_smem + _st * 16384);
                            asm volatile(
                                "{\n"
                                ".reg .b64 _pa;\n"
                                "createpolicy.fractional.L2::evict_last.b64 _pa, 1.0;\n"
                                "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3}], [%4], _pa;\n"
                                "}\n"
                                :: "r"(_smem), "l"(&tma_A), "r"((uint32_t)(_k * 128)), "r"((uint32_t)_tma_a_y),
                                   "r"(((_kl_mbar_arena_base + (uint32_t)(8 * _st))) & 0xFEFFFFFFu) : "memory");
                        }
                    }
                }
            }
        }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    __syncthreads();
    if (((threadIdx.x / 32) == 0)) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" :: "r"(_tmem_acc), "r"(512) : "memory");
    }
}

extern "C" int launch_prefill_fc2(void* A, void* B, void* C, void* in_scale, void* resid, int M, int N, int K, int grid_n, int grid_size, void* stream) {
    // A block stores whole tiles of 256 output columns and reads the input in tiles of 128 columns.
    if (M < 1 || M > 13 * 256 || N < 256 || N % 256 || grid_n != N / 256 || K < 128 || K % 128) return (int)cudaErrorInvalidValue;
    if (C != resid) {
        cudaError_t cp = cudaMemcpyAsync(C, resid, (size_t)M * (size_t)N * 2, cudaMemcpyDeviceToDevice, (cudaStream_t)stream);
        if (cp != cudaSuccess) return (int)cp;
    }
    CUtensorMap tma_B;
    {
        uint64_t globalDim[2]     = {(uint64_t)(K), (uint64_t)(N)};
        uint64_t globalStrides[1] = {(uint64_t)(K) * 1};
        uint32_t boxDim[2]        = {128, 128};
        uint32_t elemStrides[2]   = {1, 1};
        CUresult _tma_status = cuTensorMapEncodeTiled(
            &tma_B, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, (void*)B, globalDim, globalStrides, boxDim, elemStrides,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (_tma_status != CUDA_SUCCESS) return (int)_tma_status;
    }
    CUtensorMap tma_A;
    {
        uint64_t globalDim[2]     = {(uint64_t)(K), (uint64_t)(M)};
        uint64_t globalStrides[1] = {(uint64_t)(K) * 1};
        uint32_t boxDim[2]        = {128, 128};
        uint32_t elemStrides[2]   = {1, 1};
        CUresult _tma_status = cuTensorMapEncodeTiled(
            &tma_A, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, (void*)A, globalDim, globalStrides, boxDim, elemStrides,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (_tma_status != CUDA_SUCCESS) return (int)_tma_status;
    }
    CUtensorMap tma_C;
    {
        uint64_t globalDim[2]     = {(uint64_t)(N), (uint64_t)(M)};
        uint64_t globalStrides[1] = {(uint64_t)(N) * 2};
        uint32_t boxDim[2]        = {64, 128};
        uint32_t elemStrides[2]   = {1, 1};
        CUresult _tma_status = cuTensorMapEncodeTiled(
            &tma_C, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, (void*)C, globalDim, globalStrides, boxDim, elemStrides,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA);
        if (_tma_status != CUDA_SUCCESS) return (int)_tma_status;
    }
    cudaFuncSetAttribute(prefill_fc2, cudaFuncAttributeMaxDynamicSharedMemorySize, 229376);
    cudaFuncSetAttribute(prefill_fc2, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t _config = {};
    _config.gridDim = dim3(grid_size, 1);
    _config.blockDim = dim3(256);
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
    auto _err = cudaLaunchKernelEx(&_config, prefill_fc2, tma_A, tma_B, tma_C, (const float*)in_scale, M, N, K, grid_n, grid_size);
    return (int)_err;
}

extern "C" int load_prefill_fc2(void) {
    cudaFuncAttributes attributes;
    return (int)cudaFuncGetAttributes(&attributes, prefill_fc2);
}
