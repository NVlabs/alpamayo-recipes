// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// q, k and v of a single token's step in one GEMM, for a few rows.
//
//   q | k | v = acc * scale        columns: 16 query heads x 128, then 8 key heads x 128, then 8 value heads x 128
//   query    fp16 of RoPE(q)
//   k_codes  E4M3(RoPE(k) * k_encode) at cache row cache_start
//   v_cache  fp16 v, and v_codes = E4M3(v * v_encode), at the same row

#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_bf16.h>
#include <cuda.h>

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
__global__ void decode_qkv(const __grid_constant__ CUtensorMap tma_A, const __grid_constant__ CUtensorMap tma_B, half* __restrict__ query, __nv_fp8_e4m3* __restrict__ k_codes, half* __restrict__ v_cache, __nv_fp8_e4m3* __restrict__ v_codes, const float* __restrict__ rope, const float* __restrict__ in_scale, const float* __restrict__ k_encode, const float* __restrict__ v_encode, int M, int N, int K, int grid_n, int grid_size, int cache_start) {
    const int _kd_warp_idx = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
    __shared__ __align__(8) uint64_t _kl_mbar_arena[12];
    const uint32_t _kl_mbar_arena_base = (uint32_t)__cvta_generic_to_shared(&_kl_mbar_arena[0]);
    // device_func(fp8e4m3_1sm_persistent_pingpong_tile_schedule)
    int _cluster_idx = (int)blockIdx.x;
    int _num_clusters = (int)gridDim.x;
    int _grid_m = ((M + 127) / 128);
    int _num_tiles = (_grid_m * grid_n);
    int _K_ITERS = (K / 128);
    extern __shared__ __align__(1024) char _smem_pool[];
    __nv_fp8_e4m3* a_smem = (__nv_fp8_e4m3*)(_smem_pool + 0);
    __nv_fp8_e4m3* b_smem = (__nv_fp8_e4m3*)(_smem_pool + 65536);
    if (_kd_warp_idx == 0 && kl::elect_one()) {
        for (int _s = 0; _s < 4; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (0 + _s))),
                   "r"(1));
        for (int _s = 0; _s < 4; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (4 + _s))),
                   "r"(1));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (8 + _s))),
                   "r"(1));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (10 + _s))),
                   "r"(128));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    int _phase_tma_full[4] = {0, 0, 0, 0};
    int _phase_mma_empty[4] = {1, 1, 1, 1};
    int _phase_acc_ready[2] = {0, 0};
    int _phase_acc_clear[2] = {1, 1};
    __syncthreads();
    // tmem alloc: acc (256 cols, cta_group::1)
    __shared__ uint32_t _tmem_acc_smem[1];
    if (((threadIdx.x / 32) == 1)) {
        uint32_t _sa = (uint32_t)__cvta_generic_to_shared(&_tmem_acc_smem[0]);
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
            :
            : "r"(_sa), "r"(256)
            : "memory");
    }
    __syncthreads();
    uint32_t _tmem_acc = _tmem_acc_smem[0];
    // warp_role(tma, warps=[4])
    if ((_kd_warp_idx) == 4) {
        #pragma unroll 1
        for (int _tile = _cluster_idx; _tile < _num_tiles; _tile += _num_clusters) {
            int _bid_m = (_tile / grid_n);
            int _bid_n = (_tile % grid_n);
            for (int _k = 0; _k < _K_ITERS; _k += 1) {
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_mma_empty_0:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_mma_empty_0;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (4 + (_k % 4))))),
                      "r"(_phase_mma_empty[_k % 4])
                    : "memory");
                _phase_mma_empty[_k % 4] ^= 1;
                const bool _kx_issue_leader_192 = kl::elect_one();
                if (_kx_issue_leader_192) {
                    // TMA load: tma_A → smem (stage=(_k % 4), tx=16384B)
                    {
                        uint32_t _smem = (uint32_t)__cvta_generic_to_shared((char*)a_smem + ((_k % 4)) * 16384);
                        asm volatile(
                            "{\n"
                            "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                            "}\n"
                            :
                            : "r"(_smem),
                              "l"(&tma_A),
                              "r"((uint32_t)((_k * 128))),
                              "r"((uint32_t)((_bid_m * 128))),
                              "r"((_kl_mbar_arena_base + (uint32_t)(8 * (0 + ((_k % 4))))))
                            : "memory");
                    }
                    // TMA load: tma_B → smem (stage=(_k % 4), tx=16384B)
                    {
                        uint32_t _smem = (uint32_t)__cvta_generic_to_shared((char*)b_smem + ((_k % 4)) * 16384);
                        asm volatile(
                            "{\n"
                            "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                            "}\n"
                            :
                            : "r"(_smem),
                              "l"(&tma_B),
                              "r"((uint32_t)((_k * 128))),
                              "r"((uint32_t)((_bid_n * 128))),
                              "r"((_kl_mbar_arena_base + (uint32_t)(8 * (0 + ((_k % 4))))))
                            : "memory");
                        asm volatile(
                            "{\n"
                            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                            "}\n"
                            :
                            : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (0 + ((_k % 4)))))),
                              "r"((uint32_t)32768)
                            : "memory");
                    }
                }
            }
        }
    }
    // warp_role(mma, warps=[5])
    else if ((_kd_warp_idx) == 5) {
        int _acc_stage = 0;
        #pragma unroll 1
        for (int _tile = _cluster_idx; _tile < _num_tiles; _tile += _num_clusters) {
            int _bid_m = (_tile / grid_n);
            int _bid_n = (_tile % grid_n);
            asm volatile(
                "{\n"
                ".reg .pred _p;\n"
                "_wait_acc_clear_1:\n"
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                "@!_p bra _wait_acc_clear_1;\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (10 + (_acc_stage))))),
                  "r"(_phase_acc_clear[_acc_stage])
                : "memory");
            _phase_acc_clear[_acc_stage] ^= 1;
            for (int _k = 0; _k < _K_ITERS; _k += 1) {
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_tma_full_2:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_tma_full_2;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (0 + (_k % 4))))),
                      "r"(_phase_tma_full[_k % 4])
                    : "memory");
                _phase_tma_full[_k % 4] ^= 1;
                asm volatile(
                    "tcgen05.fence::after_thread_sync;\n"
                    ::: "memory");
                const bool _kx_issue_leader_193 = kl::elect_one();
                if (_kx_issue_leader_193) {
                    // tcgen05.dot: acc += a_smem @ b_smem  [128x128x32, f8f6f4] (bk=128) (zero=(_k == 0))
                    // tcgen05.mma.cta_group::1.kind::f8f6f4 idesc=0x08200010 (bk=128, 4 inner iters, desc_iter=a+2/b+2)
                    {
                        uint32_t _tc_acc = (_tmem_acc + (_acc_stage * 128));
                        uint64_t _tc_a_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(a_smem + ((_k % 4)) * 128 * 128)));
                        uint64_t _tc_b_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(b_smem + ((_k % 4)) * 128 * 128)));
                        { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                        asm volatile(
                            "{\n"
                            ".reg .pred p;\n"
                            "setp.ne.u32 p, %4, 0;\n"
                            "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n"
                            "}\n"
                            :
                            : "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc),
                              "r"(136314896), "r"(((_k == 0)) ? 0 : 1),
                              "r"(_dm0), "r"(_dm1), "r"(_dm2), "r"(_dm3)
                            : "memory"); }
                        #pragma unroll
                        for (int _ki = 1; _ki < 4; _ki++) {
                            _tc_a_desc += 2;
                            _tc_b_desc += 2;
                            { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                            asm volatile(
                                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.u32 p, %4, 0;\n"
                                "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n"
                                "}\n"
                                :
                                : "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc),
                                  "r"(136314896), "r"(1),
                                  "r"(_dm0), "r"(_dm1), "r"(_dm2), "r"(_dm3)
                                : "memory"); }
                        }
                    }
                    // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=mma_empty)
                    asm volatile(
                        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                        :
                        : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (4 + (_k % 4)))))
                        : "memory");
                }
            }
            const bool _kx_issue_leader_194 = kl::elect_one();
            if (_kx_issue_leader_194) {
                // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=acc_ready)
                asm volatile(
                    "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                    :
                    : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (8 + (_acc_stage)))))
                    : "memory");
            }
            _acc_stage = (_acc_stage ^ 1);
        }
    }
    // warp_role(epilogue, warps=[0, 1, 2, 3])
    else if ((threadIdx.x / 128) == 0) {
        // tmem distributed preamble
        int _kd_lane_id = threadIdx.x % 32;
        int _kd_tmem_row = (threadIdx.x / 32 % 4) * 32 + _kd_lane_id;
        int _kd_tmem_addr_slab = (threadIdx.x / 32 % 4) * 32;
        int _kd_tmem_col_base_raw = _kd_tmem_addr_slab << 16;
        int _kd_tmem_col_base = __shfl_sync(0xffffffffu, _kd_tmem_col_base_raw, 0);
        int _acc_stage = 0;
        uint32_t _kx_cursor_epilogue_acc_phase = 0;
        float _in_scale = in_scale[0];
        float _k_encode = k_encode[0];
        float _v_encode = v_encode[0];
        #pragma unroll 1
        for (int _tile = _cluster_idx; _tile < _num_tiles; _tile += _num_clusters) {
            int _bid_m = (_tile / grid_n);
            int _bid_n = (_tile % grid_n);
            asm volatile(
                "{\n"
                ".reg .pred _p;\n"
                "_wait_acc_ready_3:\n"
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                "@!_p bra _wait_acc_ready_3;\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (8 + (_acc_stage))))),
                  "r"(_phase_acc_ready[_acc_stage])
                : "memory");
            _phase_acc_ready[_acc_stage] ^= 1;
            if ((_bid_n < 16)) {
                asm volatile(
                    "bar.sync %0, %1;\n"
                    :
                    : "r"((1 + (0))), "r"(128)
                    : "memory");
                asm volatile(
                    "tcgen05.fence::after_thread_sync;\n"
                    ::: "memory");
                #pragma unroll
                for (int _col = 0; _col < 64; _col += 16) {
                    float _ep_x[16];
                    // tmem load: _ep_x ← acc[row=_kd_tmem_row, cols=((_acc_stage * 128) + _col)..(((_acc_stage * 128) + _col) + 16)]
                    int _rd_addr_195 = _tmem_acc + _kd_tmem_col_base + (((_acc_stage * 128) + _col));
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
                        : "=f"(_ep_x[0]), "=f"(_ep_x[1]), "=f"(_ep_x[2]), "=f"(_ep_x[3]),
                          "=f"(_ep_x[4]), "=f"(_ep_x[5]), "=f"(_ep_x[6]), "=f"(_ep_x[7]), "=f"(_ep_x[8]), "=f"(_ep_x[9]), "=f"(_ep_x[10]), "=f"(_ep_x[11]), "=f"(_ep_x[12]), "=f"(_ep_x[13]), "=f"(_ep_x[14]), "=f"(_ep_x[15])
                        : "r"(_rd_addr_195));
                    asm volatile(
                        "tcgen05.wait::ld.sync.aligned;\n"
                        ::: "memory");
                    float _ep_y[16];
                    // tmem load: _ep_y ← acc[row=_kd_tmem_row, cols=(((_acc_stage * 128) + _col) + 64)..((((_acc_stage * 128) + _col) + 64) + 16)]
                    int _rd_addr_196 = _tmem_acc + _kd_tmem_col_base + ((((_acc_stage * 128) + _col) + 64));
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
                        : "=f"(_ep_y[0]), "=f"(_ep_y[1]), "=f"(_ep_y[2]), "=f"(_ep_y[3]),
                          "=f"(_ep_y[4]), "=f"(_ep_y[5]), "=f"(_ep_y[6]), "=f"(_ep_y[7]), "=f"(_ep_y[8]), "=f"(_ep_y[9]), "=f"(_ep_y[10]), "=f"(_ep_y[11]), "=f"(_ep_y[12]), "=f"(_ep_y[13]), "=f"(_ep_y[14]), "=f"(_ep_y[15])
                        : "r"(_rd_addr_196));
                    asm volatile(
                        "tcgen05.wait::ld.sync.aligned;\n"
                        ::: "memory");
                    float _ep_xo0[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _ep_xo0[_i] = _ep_x[_i] * _in_scale;
                    }
                    float _ep_yo0[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _ep_yo0[_i] = _ep_y[_i] * _in_scale;
                    }
                    alignas(16) float _rp_c[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 4) {
                        if ((((_bid_m * 128) + ((int)threadIdx.x % 128)) < M)) {
                            *reinterpret_cast<uint4*>(&_rp_c[_i]) = *reinterpret_cast<const uint4*>(&rope[((((_bid_m * 128) + ((int)threadIdx.x % 128)) * 128) + (_col + _i))]);
                        } else {
                            #pragma unroll
                            for (int _v = 0; _v < 4; _v++) {
                                _rp_c[_i + _v] = (float)(0);
                            }
                        }
                    }
                    alignas(16) float _rp_s[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 4) {
                        if ((((_bid_m * 128) + ((int)threadIdx.x % 128)) < M)) {
                            *reinterpret_cast<uint4*>(&_rp_s[_i]) = *reinterpret_cast<const uint4*>(&rope[((((_bid_m * 128) + ((int)threadIdx.x % 128)) * 128) + ((64 + _col) + _i))]);
                        } else {
                            #pragma unroll
                            for (int _v = 0; _v < 4; _v++) {
                                _rp_s[_i + _v] = (float)(0);
                            }
                        }
                    }
                    float _rp_t[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _rp_t[_i] = _ep_yo0[_i] * _rp_s[_i];
                    }
                    float _rp_n[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _rp_n[_i] = _rp_t[_i] * -1.0f;
                    }
                    float _rp_out[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _rp_out[_i] = fmaf(_ep_xo0[_i], _rp_c[_i], _rp_n[_i]);
                    }
                    __align__(16) half _rp_out_fp16[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i++)
                        _rp_out_fp16[_i] = (half)_rp_out[_i];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 16) {
                        if (((((_bid_m * 128) + ((int)threadIdx.x % 128)) < M) && ((((_bid_n * 128) + _col) + _i) < 2048))) {
                            const uint32_t* _w = reinterpret_cast<const uint32_t*>(&_rp_out_fp16[_i]);
                            asm volatile("st.relaxed.cta.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n" :: "l"(&query[((((_bid_m * 128) + ((int)threadIdx.x % 128)) * 2048) + (((_bid_n * 128) + _col) + _i))]), "r"(_w[0]), "r"(_w[1]), "r"(_w[2]), "r"(_w[3]), "r"(_w[4]), "r"(_w[5]), "r"(_w[6]), "r"(_w[7]));
                        }
                    }
                }
                #pragma unroll
                for (int _col = 0; _col < 64; _col += 16) {
                    float _ep_x[16];
                    // tmem load: _ep_x ← acc[row=_kd_tmem_row, cols=((_acc_stage * 128) + _col)..(((_acc_stage * 128) + _col) + 16)]
                    int _rd_addr_197 = _tmem_acc + _kd_tmem_col_base + (((_acc_stage * 128) + _col));
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
                        : "=f"(_ep_x[0]), "=f"(_ep_x[1]), "=f"(_ep_x[2]), "=f"(_ep_x[3]),
                          "=f"(_ep_x[4]), "=f"(_ep_x[5]), "=f"(_ep_x[6]), "=f"(_ep_x[7]), "=f"(_ep_x[8]), "=f"(_ep_x[9]), "=f"(_ep_x[10]), "=f"(_ep_x[11]), "=f"(_ep_x[12]), "=f"(_ep_x[13]), "=f"(_ep_x[14]), "=f"(_ep_x[15])
                        : "r"(_rd_addr_197));
                    asm volatile(
                        "tcgen05.wait::ld.sync.aligned;\n"
                        ::: "memory");
                    float _ep_y[16];
                    // tmem load: _ep_y ← acc[row=_kd_tmem_row, cols=(((_acc_stage * 128) + _col) + 64)..((((_acc_stage * 128) + _col) + 64) + 16)]
                    int _rd_addr_198 = _tmem_acc + _kd_tmem_col_base + ((((_acc_stage * 128) + _col) + 64));
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
                        : "=f"(_ep_y[0]), "=f"(_ep_y[1]), "=f"(_ep_y[2]), "=f"(_ep_y[3]),
                          "=f"(_ep_y[4]), "=f"(_ep_y[5]), "=f"(_ep_y[6]), "=f"(_ep_y[7]), "=f"(_ep_y[8]), "=f"(_ep_y[9]), "=f"(_ep_y[10]), "=f"(_ep_y[11]), "=f"(_ep_y[12]), "=f"(_ep_y[13]), "=f"(_ep_y[14]), "=f"(_ep_y[15])
                        : "r"(_rd_addr_198));
                    asm volatile(
                        "tcgen05.wait::ld.sync.aligned;\n"
                        ::: "memory");
                    float _ep_xo0[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _ep_xo0[_i] = _ep_x[_i] * _in_scale;
                    }
                    float _ep_yo0[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _ep_yo0[_i] = _ep_y[_i] * _in_scale;
                    }
                    alignas(16) float _rp_c[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 4) {
                        if ((((_bid_m * 128) + ((int)threadIdx.x % 128)) < M)) {
                            *reinterpret_cast<uint4*>(&_rp_c[_i]) = *reinterpret_cast<const uint4*>(&rope[((((_bid_m * 128) + ((int)threadIdx.x % 128)) * 128) + (_col + _i))]);
                        } else {
                            #pragma unroll
                            for (int _v = 0; _v < 4; _v++) {
                                _rp_c[_i + _v] = (float)(0);
                            }
                        }
                    }
                    alignas(16) float _rp_s[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 4) {
                        if ((((_bid_m * 128) + ((int)threadIdx.x % 128)) < M)) {
                            *reinterpret_cast<uint4*>(&_rp_s[_i]) = *reinterpret_cast<const uint4*>(&rope[((((_bid_m * 128) + ((int)threadIdx.x % 128)) * 128) + ((64 + _col) + _i))]);
                        } else {
                            #pragma unroll
                            for (int _v = 0; _v < 4; _v++) {
                                _rp_s[_i + _v] = (float)(0);
                            }
                        }
                    }
                    float _rp_t[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _rp_t[_i] = _ep_xo0[_i] * _rp_s[_i];
                    }
                    float _rp_out[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _rp_out[_i] = fmaf(_ep_yo0[_i], _rp_c[_i], _rp_t[_i]);
                    }
                    __align__(16) half _rp_out_fp16[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i++)
                        _rp_out_fp16[_i] = (half)_rp_out[_i];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 16) {
                        if (((((_bid_m * 128) + ((int)threadIdx.x % 128)) < M) && (((((_bid_n * 128) + 64) + _col) + _i) < 2048))) {
                            const uint32_t* _w = reinterpret_cast<const uint32_t*>(&_rp_out_fp16[_i]);
                            asm volatile("st.relaxed.cta.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n" :: "l"(&query[((((_bid_m * 128) + ((int)threadIdx.x % 128)) * 2048) + ((((_bid_n * 128) + 64) + _col) + _i))]), "r"(_w[0]), "r"(_w[1]), "r"(_w[2]), "r"(_w[3]), "r"(_w[4]), "r"(_w[5]), "r"(_w[6]), "r"(_w[7]));
                        }
                    }
                }
            } else if ((_bid_n < 24)) {
                asm volatile(
                    "bar.sync %0, %1;\n"
                    :
                    : "r"((1 + (0))), "r"(128)
                    : "memory");
                asm volatile(
                    "tcgen05.fence::after_thread_sync;\n"
                    ::: "memory");
                #pragma unroll
                for (int _col = 0; _col < 64; _col += 16) {
                    float _ep_x[16];
                    // tmem load: _ep_x ← acc[row=_kd_tmem_row, cols=((_acc_stage * 128) + _col)..(((_acc_stage * 128) + _col) + 16)]
                    int _rd_addr_199 = _tmem_acc + _kd_tmem_col_base + (((_acc_stage * 128) + _col));
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
                        : "=f"(_ep_x[0]), "=f"(_ep_x[1]), "=f"(_ep_x[2]), "=f"(_ep_x[3]),
                          "=f"(_ep_x[4]), "=f"(_ep_x[5]), "=f"(_ep_x[6]), "=f"(_ep_x[7]), "=f"(_ep_x[8]), "=f"(_ep_x[9]), "=f"(_ep_x[10]), "=f"(_ep_x[11]), "=f"(_ep_x[12]), "=f"(_ep_x[13]), "=f"(_ep_x[14]), "=f"(_ep_x[15])
                        : "r"(_rd_addr_199));
                    asm volatile(
                        "tcgen05.wait::ld.sync.aligned;\n"
                        ::: "memory");
                    float _ep_y[16];
                    // tmem load: _ep_y ← acc[row=_kd_tmem_row, cols=(((_acc_stage * 128) + _col) + 64)..((((_acc_stage * 128) + _col) + 64) + 16)]
                    int _rd_addr_200 = _tmem_acc + _kd_tmem_col_base + ((((_acc_stage * 128) + _col) + 64));
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
                        : "=f"(_ep_y[0]), "=f"(_ep_y[1]), "=f"(_ep_y[2]), "=f"(_ep_y[3]),
                          "=f"(_ep_y[4]), "=f"(_ep_y[5]), "=f"(_ep_y[6]), "=f"(_ep_y[7]), "=f"(_ep_y[8]), "=f"(_ep_y[9]), "=f"(_ep_y[10]), "=f"(_ep_y[11]), "=f"(_ep_y[12]), "=f"(_ep_y[13]), "=f"(_ep_y[14]), "=f"(_ep_y[15])
                        : "r"(_rd_addr_200));
                    asm volatile(
                        "tcgen05.wait::ld.sync.aligned;\n"
                        ::: "memory");
                    float _ep_xo0[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _ep_xo0[_i] = _ep_x[_i] * _in_scale;
                    }
                    float _ep_yo0[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _ep_yo0[_i] = _ep_y[_i] * _in_scale;
                    }
                    alignas(16) float _rp_c[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 4) {
                        if ((((_bid_m * 128) + ((int)threadIdx.x % 128)) < M)) {
                            *reinterpret_cast<uint4*>(&_rp_c[_i]) = *reinterpret_cast<const uint4*>(&rope[((((_bid_m * 128) + ((int)threadIdx.x % 128)) * 128) + (_col + _i))]);
                        } else {
                            #pragma unroll
                            for (int _v = 0; _v < 4; _v++) {
                                _rp_c[_i + _v] = (float)(0);
                            }
                        }
                    }
                    alignas(16) float _rp_s[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 4) {
                        if ((((_bid_m * 128) + ((int)threadIdx.x % 128)) < M)) {
                            *reinterpret_cast<uint4*>(&_rp_s[_i]) = *reinterpret_cast<const uint4*>(&rope[((((_bid_m * 128) + ((int)threadIdx.x % 128)) * 128) + ((64 + _col) + _i))]);
                        } else {
                            #pragma unroll
                            for (int _v = 0; _v < 4; _v++) {
                                _rp_s[_i + _v] = (float)(0);
                            }
                        }
                    }
                    float _rp_t[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _rp_t[_i] = _ep_yo0[_i] * _rp_s[_i];
                    }
                    float _rp_n[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _rp_n[_i] = _rp_t[_i] * -1.0f;
                    }
                    float _rp_out[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _rp_out[_i] = fmaf(_ep_xo0[_i], _rp_c[_i], _rp_n[_i]);
                    }
                    float _ep_p0[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _ep_p0[_i] = _rp_out[_i] * _k_encode;
                    }
                    __align__(16) __nv_fp8_e4m3 _ep_p0_fp8e4m3[16];
                    #pragma unroll
                    for (int _i = 0; _i < 8; _i++)
                        reinterpret_cast<__nv_fp8x2_storage_t*>(_ep_p0_fp8e4m3)[_i] = __nv_cvt_float2_to_fp8x2(make_float2(_ep_p0[2 * _i], _ep_p0[2 * _i + 1]), __NV_SATFINITE, __NV_E4M3);
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 16) {
                        if (((((((_bid_m * 128) + ((_bid_n - 16) * 6656)) + cache_start) + ((int)threadIdx.x % 128)) < 53248) && (((((_bid_m * 128) + ((_bid_n - 16) * 6656)) + cache_start) + ((int)threadIdx.x % 128)) < ((((_bid_m * 128) + ((_bid_n - 16) * 6656)) + cache_start) + (M - (_bid_m * 128)))))) {
                            const uint4 _v = *reinterpret_cast<const uint4*>(&_ep_p0_fp8e4m3[_i]);
                            asm volatile("st.relaxed.cta.global.L1::no_allocate.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "l"(&k_codes[((((((_bid_m * 128) + ((_bid_n - 16) * 6656)) + cache_start) + ((int)threadIdx.x % 128)) * 128) + (_col + _i))]), "r"(_v.x), "r"(_v.y), "r"(_v.z), "r"(_v.w));
                        }
                    }
                }
                #pragma unroll
                for (int _col = 0; _col < 64; _col += 16) {
                    float _ep_x[16];
                    // tmem load: _ep_x ← acc[row=_kd_tmem_row, cols=((_acc_stage * 128) + _col)..(((_acc_stage * 128) + _col) + 16)]
                    int _rd_addr_201 = _tmem_acc + _kd_tmem_col_base + (((_acc_stage * 128) + _col));
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
                        : "=f"(_ep_x[0]), "=f"(_ep_x[1]), "=f"(_ep_x[2]), "=f"(_ep_x[3]),
                          "=f"(_ep_x[4]), "=f"(_ep_x[5]), "=f"(_ep_x[6]), "=f"(_ep_x[7]), "=f"(_ep_x[8]), "=f"(_ep_x[9]), "=f"(_ep_x[10]), "=f"(_ep_x[11]), "=f"(_ep_x[12]), "=f"(_ep_x[13]), "=f"(_ep_x[14]), "=f"(_ep_x[15])
                        : "r"(_rd_addr_201));
                    asm volatile(
                        "tcgen05.wait::ld.sync.aligned;\n"
                        ::: "memory");
                    float _ep_y[16];
                    // tmem load: _ep_y ← acc[row=_kd_tmem_row, cols=(((_acc_stage * 128) + _col) + 64)..((((_acc_stage * 128) + _col) + 64) + 16)]
                    int _rd_addr_202 = _tmem_acc + _kd_tmem_col_base + ((((_acc_stage * 128) + _col) + 64));
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
                        : "=f"(_ep_y[0]), "=f"(_ep_y[1]), "=f"(_ep_y[2]), "=f"(_ep_y[3]),
                          "=f"(_ep_y[4]), "=f"(_ep_y[5]), "=f"(_ep_y[6]), "=f"(_ep_y[7]), "=f"(_ep_y[8]), "=f"(_ep_y[9]), "=f"(_ep_y[10]), "=f"(_ep_y[11]), "=f"(_ep_y[12]), "=f"(_ep_y[13]), "=f"(_ep_y[14]), "=f"(_ep_y[15])
                        : "r"(_rd_addr_202));
                    asm volatile(
                        "tcgen05.wait::ld.sync.aligned;\n"
                        ::: "memory");
                    float _ep_xo0[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _ep_xo0[_i] = _ep_x[_i] * _in_scale;
                    }
                    float _ep_yo0[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _ep_yo0[_i] = _ep_y[_i] * _in_scale;
                    }
                    alignas(16) float _rp_c[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 4) {
                        if ((((_bid_m * 128) + ((int)threadIdx.x % 128)) < M)) {
                            *reinterpret_cast<uint4*>(&_rp_c[_i]) = *reinterpret_cast<const uint4*>(&rope[((((_bid_m * 128) + ((int)threadIdx.x % 128)) * 128) + (_col + _i))]);
                        } else {
                            #pragma unroll
                            for (int _v = 0; _v < 4; _v++) {
                                _rp_c[_i + _v] = (float)(0);
                            }
                        }
                    }
                    alignas(16) float _rp_s[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 4) {
                        if ((((_bid_m * 128) + ((int)threadIdx.x % 128)) < M)) {
                            *reinterpret_cast<uint4*>(&_rp_s[_i]) = *reinterpret_cast<const uint4*>(&rope[((((_bid_m * 128) + ((int)threadIdx.x % 128)) * 128) + ((64 + _col) + _i))]);
                        } else {
                            #pragma unroll
                            for (int _v = 0; _v < 4; _v++) {
                                _rp_s[_i + _v] = (float)(0);
                            }
                        }
                    }
                    float _rp_t[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _rp_t[_i] = _ep_xo0[_i] * _rp_s[_i];
                    }
                    float _rp_out[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _rp_out[_i] = fmaf(_ep_yo0[_i], _rp_c[_i], _rp_t[_i]);
                    }
                    float _ep_p0[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _ep_p0[_i] = _rp_out[_i] * _k_encode;
                    }
                    __align__(16) __nv_fp8_e4m3 _ep_p0_fp8e4m3[16];
                    #pragma unroll
                    for (int _i = 0; _i < 8; _i++)
                        reinterpret_cast<__nv_fp8x2_storage_t*>(_ep_p0_fp8e4m3)[_i] = __nv_cvt_float2_to_fp8x2(make_float2(_ep_p0[2 * _i], _ep_p0[2 * _i + 1]), __NV_SATFINITE, __NV_E4M3);
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 16) {
                        if (((((((_bid_m * 128) + ((_bid_n - 16) * 6656)) + cache_start) + ((int)threadIdx.x % 128)) < 53248) && (((((_bid_m * 128) + ((_bid_n - 16) * 6656)) + cache_start) + ((int)threadIdx.x % 128)) < ((((_bid_m * 128) + ((_bid_n - 16) * 6656)) + cache_start) + (M - (_bid_m * 128)))))) {
                            const uint4 _v = *reinterpret_cast<const uint4*>(&_ep_p0_fp8e4m3[_i]);
                            asm volatile("st.relaxed.cta.global.L1::no_allocate.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "l"(&k_codes[((((((_bid_m * 128) + ((_bid_n - 16) * 6656)) + cache_start) + ((int)threadIdx.x % 128)) * 128) + ((64 + _col) + _i))]), "r"(_v.x), "r"(_v.y), "r"(_v.z), "r"(_v.w));
                        }
                    }
                }
            } else {
                asm volatile(
                    "bar.sync %0, %1;\n"
                    :
                    : "r"((1 + (0))), "r"(128)
                    : "memory");
                asm volatile(
                    "tcgen05.fence::after_thread_sync;\n"
                    ::: "memory");
                #pragma unroll
                for (int _col = 0; _col < 128; _col += 16) {
                    float _ep_acc[16];
                    // tmem load: _ep_acc ← acc[row=_kd_tmem_row, cols=((_acc_stage * 128) + _col)..(((_acc_stage * 128) + _col) + 16)]
                    int _rd_addr_203 = _tmem_acc + _kd_tmem_col_base + (((_acc_stage * 128) + _col));
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
                        : "=f"(_ep_acc[0]), "=f"(_ep_acc[1]), "=f"(_ep_acc[2]), "=f"(_ep_acc[3]),
                          "=f"(_ep_acc[4]), "=f"(_ep_acc[5]), "=f"(_ep_acc[6]), "=f"(_ep_acc[7]), "=f"(_ep_acc[8]), "=f"(_ep_acc[9]), "=f"(_ep_acc[10]), "=f"(_ep_acc[11]), "=f"(_ep_acc[12]), "=f"(_ep_acc[13]), "=f"(_ep_acc[14]), "=f"(_ep_acc[15])
                        : "r"(_rd_addr_203));
                    asm volatile(
                        "tcgen05.wait::ld.sync.aligned;\n"
                        ::: "memory");
                    float _ep0[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 1) {
                        _ep0[_i] = _ep_acc[_i] * _in_scale;
                    }
                    __align__(16) half _ep0_fp16[16];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i++)
                        _ep0_fp16[_i] = (half)_ep0[_i];
                    #pragma unroll
                    for (int _i = 0; _i < 16; _i += 16) {
                        if (((((((_bid_m * 128) + ((_bid_n - 24) * 6656)) + cache_start) + ((int)threadIdx.x % 128)) < 53248) && (((((_bid_m * 128) + ((_bid_n - 24) * 6656)) + cache_start) + ((int)threadIdx.x % 128)) < ((((_bid_m * 128) + ((_bid_n - 24) * 6656)) + cache_start) + (M - (_bid_m * 128)))))) {
                            const uint32_t* _w = reinterpret_cast<const uint32_t*>(&_ep0_fp16[_i]);
                            asm volatile("st.relaxed.cta.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n" :: "l"(&v_cache[((((((_bid_m * 128) + ((_bid_n - 24) * 6656)) + cache_start) + ((int)threadIdx.x % 128)) * 128) + (_col + _i))]), "r"(_w[0]), "r"(_w[1]), "r"(_w[2]), "r"(_w[3]), "r"(_w[4]), "r"(_w[5]), "r"(_w[6]), "r"(_w[7]));
                        }
                    }
                }
            }
            if ((_bid_n >= 24)) {
                if ((_bid_n < 32)) {
                    asm volatile(
                        "bar.sync %0, %1;\n"
                        :
                        : "r"((1 + (0))), "r"(128)
                        : "memory");
                    asm volatile(
                        "tcgen05.fence::after_thread_sync;\n"
                        ::: "memory");
                    #pragma unroll
                    for (int _col = 0; _col < 128; _col += 16) {
                        float _ep_acc[16];
                        // tmem load: _ep_acc ← acc[row=_kd_tmem_row, cols=((_acc_stage * 128) + _col)..(((_acc_stage * 128) + _col) + 16)]
                        int _rd_addr_204 = _tmem_acc + _kd_tmem_col_base + (((_acc_stage * 128) + _col));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
                            : "=f"(_ep_acc[0]), "=f"(_ep_acc[1]), "=f"(_ep_acc[2]), "=f"(_ep_acc[3]),
                              "=f"(_ep_acc[4]), "=f"(_ep_acc[5]), "=f"(_ep_acc[6]), "=f"(_ep_acc[7]), "=f"(_ep_acc[8]), "=f"(_ep_acc[9]), "=f"(_ep_acc[10]), "=f"(_ep_acc[11]), "=f"(_ep_acc[12]), "=f"(_ep_acc[13]), "=f"(_ep_acc[14]), "=f"(_ep_acc[15])
                            : "r"(_rd_addr_204));
                        asm volatile(
                            "tcgen05.wait::ld.sync.aligned;\n"
                            ::: "memory");
                        float _ep0[16];
                        #pragma unroll
                        for (int _i = 0; _i < 16; _i += 1) {
                            _ep0[_i] = _ep_acc[_i] * _in_scale;
                        }
                        float _ep_p0[16];
                        #pragma unroll
                        for (int _i = 0; _i < 16; _i += 1) {
                            _ep_p0[_i] = _ep0[_i] * _v_encode;
                        }
                        __align__(16) __nv_fp8_e4m3 _ep_p0_fp8e4m3[16];
                        #pragma unroll
                        for (int _i = 0; _i < 8; _i++)
                            reinterpret_cast<__nv_fp8x2_storage_t*>(_ep_p0_fp8e4m3)[_i] = __nv_cvt_float2_to_fp8x2(make_float2(_ep_p0[2 * _i], _ep_p0[2 * _i + 1]), __NV_SATFINITE, __NV_E4M3);
                        #pragma unroll
                        for (int _i = 0; _i < 16; _i += 16) {
                            if (((((((_bid_m * 128) + ((_bid_n - 24) * 6656)) + cache_start) + ((int)threadIdx.x % 128)) < 53248) && (((((_bid_m * 128) + ((_bid_n - 24) * 6656)) + cache_start) + ((int)threadIdx.x % 128)) < ((((_bid_m * 128) + ((_bid_n - 24) * 6656)) + cache_start) + (M - (_bid_m * 128)))))) {
                                const uint4 _v = *reinterpret_cast<const uint4*>(&_ep_p0_fp8e4m3[_i]);
                                asm volatile("st.relaxed.cta.global.L1::no_allocate.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "l"(&v_codes[((((((_bid_m * 128) + ((_bid_n - 24) * 6656)) + cache_start) + ((int)threadIdx.x % 128)) * 128) + (_col + _i))]), "r"(_v.x), "r"(_v.y), "r"(_v.z), "r"(_v.w));
                            }
                        }
                    }
                }
            }
            asm volatile(
                "{\n"
                "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (10 + (_acc_stage)))))
                : "memory");
            _acc_stage = (_acc_stage ^ 1);
        }
    }
    // tmem dealloc: acc
    __syncthreads();
    if (((threadIdx.x / 32) == 1)) {
        asm volatile(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
            :
            : "r"(_tmem_acc), "r"(256)
            : "memory");
    }
}

extern "C" int launch_decode_qkv(void* A, void* B, void* query, void* k_codes, void* v_cache, void* v_codes, void* rope, void* in_scale, void* k_encode, void* v_encode, int M, int N, int K, int grid_n, int grid_size, int cache_start, void* stream) {
    // The outputs are 4096 columns (Q 2048, K 1024, V 1024) in tiles of 128, the input is read in tiles of 128 columns, and
    // the rows go to cache rows cache_start to cache_start + M - 1 of 6656.
    if (M < 1 || M > 6656 || N != 4096 || grid_n != N / 128 || K < 128 || K % 128 || cache_start < 0 || cache_start > 6656 - M) return (int)cudaErrorInvalidValue;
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
    cudaFuncSetAttribute(decode_qkv, cudaFuncAttributeMaxDynamicSharedMemorySize, 131072);
    dim3 grid(grid_size, 1);
    dim3 block(192);
    decode_qkv<<<grid, block, 131072, (cudaStream_t)stream>>>(
        tma_A, tma_B, (half*)query, (__nv_fp8_e4m3*)k_codes, (half*)v_cache, (__nv_fp8_e4m3*)v_codes, (const float*)rope, (const float*)in_scale, (const float*)k_encode, (const float*)v_encode, M, N, K, grid_n, grid_size, cache_start
    );
    cudaError_t _err = cudaGetLastError();
    return (int)_err;
}

extern "C" int load_decode_qkv(void) {
    cudaFuncAttributes attributes;
    return (int)cudaFuncGetAttributes(&attributes, decode_qkv);
}
