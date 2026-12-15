// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// gelu(acc * in_scale + bias) * out_scale as E4M3, saturating: fc1 of a vision encoder layer.
// acc = A @ B^T in fp32 over E4M3 operands, A [M, K] activations, B [N, K] weights; bias fp16 [N]; GELU in its tanh form.
//
// Uses 4-CTA/2-CTA hybrid cluster B-multicast with N-outer scheduling (each 288 KiB B tile is streamed from DRAM once
// across all 6 M-pairs without thrashing L2), a continuous 6-stage A+B pipeline (192 KiB, no stage reset across tiles),
// and an 8-warp epilogue storing E4M3 outputs with L2::evict_last so fc2 reads them from the 32 MiB L2 cache.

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

__device__ __forceinline__ void _vision_fc1_schedule(int pair, int num_pairs, int tiles_m, int tiles_n, int idx, int& tile_m, int& tile_n) {
    const int g = pair >> 1;
    const int sub = pair & 1;
    const int groups = num_pairs >> 1;
    const int mpairs = (tiles_m + 1) / 2;
    const int item = g + idx * groups;
    tile_n = item / mpairs;
    tile_m = min((item % mpairs) * 2 + sub, tiles_m - 1);
}

__global__ void __launch_bounds__(384, 1) vision_fc1(
    const __grid_constant__ CUtensorMap tma_A,
    const __grid_constant__ CUtensorMap tma_B,
    __nv_fp8_e4m3* __restrict__ C,
    const float* __restrict__ decode,
    const half* __restrict__ bias,
    const float* __restrict__ encode,
    int M, int N, int K, int grid_n, int grid_size) {
    const int _kd_warp_idx = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
    unsigned _kd_cluster_rank, _kd_cluster_size;
    asm volatile("mov.b32 %0, %%cluster_ctarank;\n" : "=r"(_kd_cluster_rank));
    asm volatile("mov.b32 %0, %%cluster_nctarank;\n" : "=r"(_kd_cluster_size));
    const int _cta_rank = (int)(_kd_cluster_rank & 1u);
    const int _subpair = (int)(_kd_cluster_rank >> 1);
    const bool _use_4cta = (_kd_cluster_size == 4u);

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

    // SMEM: a_smem (6 * 16384 = 98304) + b_smem (6 * 16384 = 98304) = 196608 B
    extern __shared__ __align__(1024) char _smem_pool[];
    __nv_fp8_e4m3* a_smem = (__nv_fp8_e4m3*)(_smem_pool + 0);
    __nv_fp8_e4m3* b_smem = (__nv_fp8_e4m3*)(_smem_pool + 98304);
    __shared__ __align__(16) float _bias_f[2][256];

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
                            :: "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc), "r"(272629776), "r"(_k == 0 ? 0 : 1) : "memory");
                        #pragma unroll
                        for (int _ki = 1; _ki < 4; _ki++) {
                            _tc_a_desc += 2;
                            _tc_b_desc += 2;
                            asm volatile(
                                "{\n.reg .pred p;\nsetp.ne.u32 p, %4, 0;\ntcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p;\n}\n"
                                :: "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc), "r"(272629776), "r"(1) : "memory");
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
            asm volatile("{\nprefetch.tensormap [%0];\nprefetch.tensormap [%1];\n}\n"
                :: "l"((unsigned long long)&tma_A), "l"((unsigned long long)&tma_B) : "memory");
        } else if (_kd_warp_idx == 2) {
            int _st = 0;
            int _gstep = 0;
            const uint16_t _b_mcast_mask = _use_4cta ? (uint16_t)(5 * (1 + _cta_rank)) : (uint16_t)(1 + _cta_rank);
            #pragma unroll 1
            for (int _idx = 0; _idx < _n_items; _idx++) {
                int _tile_m, _tile_n;
                _vision_fc1_schedule(_pair, _num_pairs, _tiles_m, _tiles_n, _idx, _tile_m, _tile_n);
                const uint32_t _tma_a_y = (uint32_t)((_tile_m * 2 + _cta_rank) * 128);
                const uint32_t _tma_b_y = (uint32_t)(_tile_n * 256 + _cta_rank * 128);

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
                            :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * _st)), "r"(65536u) : "memory");
                    }
                    if (kl::elect_one()) {
                        if (!_use_4cta || ((_gstep & 1) == _subpair)) {
                            uint64_t _b_pol;
                            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(_b_pol));
                            uint32_t _smem_b = (uint32_t)__cvta_generic_to_shared((char*)b_smem + _st * 16384);
                            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5, %6;\n"
                                :: "r"(_smem_b), "l"(&tma_B), "r"((uint32_t)(_k * 128)), "r"(_tma_b_y),
                                   "r"(_tma_bar), "h"(_b_mcast_mask), "l"(_b_pol) : "memory");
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
        const int _epi_tid = (int)threadIdx.x - 128;
        const int _epi_wg = _epi_tid >> 7;
        const int _local_row = _epi_tid & 127;
        const int _col_start = _epi_wg * 128;
        const int _kd_tmem_addr_slab = _cta_rank * 128 + ((_local_row >> 5) * 32);
        const int _kd_tmem_col_base = __shfl_sync(0xffffffffu, _kd_tmem_addr_slab << 16, 0);
        const float _decode = decode[0];
        const float _encode = encode[0];
        int _acc_stage = 0;

        #pragma unroll 1
        for (int _idx = 0; _idx < _n_items; _idx++) {
            int _tile_m, _tile_n;
            _vision_fc1_schedule(_pair, _num_pairs, _tiles_m, _tiles_n, _idx, _tile_m, _tile_n);

            _bias_f[_acc_stage][_epi_tid] = __half2float(bias[_tile_n * 256 + _epi_tid]);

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

            const int _row = (_tile_m * 2 + _cta_rank) * 128 + _local_row;
            const bool _row_ok = (_row < M);
            __nv_fp8_e4m3* _out_base = C + (size_t)_row * (size_t)N + (size_t)(_tile_n * 256 + _col_start);
            const float* _bf = _bias_f[_acc_stage];

            #pragma unroll
            for (int _col = 0; _col < 128; _col += 32) {
                float _ep_acc[32];
                const int _rd_addr = _tmem_acc + _kd_tmem_col_base + (_acc_stage * 256 + _col_start + _col);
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
                if (_row_ok) {
                    __align__(16) __nv_fp8x2_storage_t _pk[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i++) {
                        const float _a0 = _ep_acc[2 * _i] * _decode + _bf[_col_start + _col + 2 * _i];
                        const float _a1 = _ep_acc[2 * _i + 1] * _decode + _bf[_col_start + _col + 2 * _i + 1];
                        const float2 _x = __half22float2(__floats2half2_rn(_a0, _a1));
                        const float _t0 = _x.x * fmaf(_x.x, _x.x * 0.035677406936883926f, 0.7978845834732056f);
                        const float _t1 = _x.y * fmaf(_x.y, _x.y * 0.035677406936883926f, 0.7978845834732056f);
                        const float _h0 = _x.x * 0.5f, _h1 = _x.y * 0.5f;
                        const float _g0 = fmaf(_h0, __tanhf(_t0), _h0);
                        const float _g1 = fmaf(_h1, __tanhf(_t1), _h1);
                        const float2 _y = __half22float2(__floats2half2_rn(_g0, _g1));
                        _pk[_i] = __nv_cvt_float2_to_fp8x2(make_float2(_y.x * _encode, _y.y * _encode), __NV_SATFINITE, __NV_E4M3);
                    }
                    const uint32_t* _w = reinterpret_cast<const uint32_t*>(_pk);
                    asm volatile("st.relaxed.cta.global.L1::no_allocate.L2::evict_last.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
                        :: "l"(_out_base + _col),
                           "r"(_w[0]), "r"(_w[1]), "r"(_w[2]), "r"(_w[3]),
                           "r"(_w[4]), "r"(_w[5]), "r"(_w[6]), "r"(_w[7]) : "memory");
                }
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
    }

    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    __syncthreads();
    if (_kd_warp_idx == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" :: "r"(_tmem_acc), "r"(512) : "memory");
    }
}

extern "C" int launch_vision_fc1(void* A, void* B, void* C, void* decode, void* bias, void* encode, int M, int N, int K, int grid_n, int grid_size, void* stream) {
    // A block stores whole tiles of 256 output columns and reads the input in tiles of 128 columns.
    if (M < 1 || N < 256 || N % 256 || grid_n != N / 256 || K < 128 || K % 128) return (int)cudaErrorInvalidValue;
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
    cudaFuncSetAttribute(vision_fc1, cudaFuncAttributeMaxDynamicSharedMemorySize, 196608);
    cudaFuncSetAttribute(vision_fc1, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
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
    auto _err = cudaLaunchKernelEx(&_config, vision_fc1, tma_A, tma_B, (__nv_fp8_e4m3*)C, (const float*)decode, (const half*)bias, (const float*)encode, M, N, K, grid_n, grid_size);
    return (int)_err;
}

extern "C" int load_vision_fc1(void) {
    cudaFuncAttributes attributes;
    return (int)cudaFuncGetAttributes(&attributes, vision_fc1);
}
