// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// One query row over the cached rows (a single token's step of the language model):
// out = softmax(q . k / sqrt(dim)) . v over cache rows 0..length-1.
//
//   Q_in, O_out      fp16 [1, 16 heads x 128]; q already has RoPE applied
//   K_cache, V_cache E4M3 codes [8 heads, 6656 rows, 128]: k = code * k_scale, v = code * v_scale (fp32 on the device)
//   cu_kv_seq_lens   int32 [2] = {0, length}
//   workspace, counters   the kernel's scratch: zero before the first launch, and left zero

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

__device__ __forceinline__ uint64_t _kx_smem_desc_swz_128b_lbo16384_sbo1024(uint32_t addr) {
    uint64_t desc = 0;
    desc |= ((uint64_t)(addr >> 4)) & 0x3FFF;           // bits [0:13] base
    desc |= ((uint64_t)(16384 >> 4) & 0x3FFF) << 16;    // bits [16:29] LBO
    desc |= ((uint64_t)(1024 >> 4) & 0x3FFF) << 32;    // bits [32:45] SBO
    desc |= (1ULL << 46);                                // bits [46:48] base mode
    desc |= ((uint64_t)2) << 61;               // bits [61:63] swz=128B
    return desc;  // LBO=16384, SBO=1024, swz=128B
}

__device__ __forceinline__ uint64_t _kx_smem_desc_swz_none_lbo128_sbo2048(uint32_t addr) {
    uint64_t desc = 0;
    desc |= ((uint64_t)(addr >> 4)) & 0x3FFF;           // bits [0:13] base
    desc |= ((uint64_t)(128 >> 4) & 0x3FFF) << 16;    // bits [16:29] LBO
    desc |= ((uint64_t)(2048 >> 4) & 0x3FFF) << 32;    // bits [32:45] SBO
    desc |= (1ULL << 46);                                // bits [46:48] base mode
    return desc;  // LBO=128, SBO=2048, swz=none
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
__global__ void __launch_bounds__(256, 1) decode_attention(const half* __restrict__ Q_in, const __grid_constant__ CUtensorMap tma_K_cache, const __grid_constant__ CUtensorMap tma_V_cache, half* __restrict__ O_out, const int* __restrict__ cu_kv_seq_lens, float* __restrict__ workspace, int* __restrict__ counters, const float* __restrict__ k_scale, const float* __restrict__ v_scale) {
    const int _kd_warp_idx = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
    const int _kd_warp_group_idx = _kd_warp_idx / 4;
    int _cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;\n" : "=r"(_cta_rank));
    extern __shared__ __align__(1024) char _smem_pool[];
    const uint32_t _kl_mbar_arena_base = (uint32_t)__cvta_generic_to_shared(_smem_pool + 204800);
    const int _pair = blockIdx.y;
    const int _split = blockIdx.x;
    const int _tid = threadIdx.x;
    __nv_fp8_e4m3* q8 = (__nv_fp8_e4m3*)(_smem_pool + 0);
    float* q_csc = (float*)(_smem_pool + 2048);
    float* kl2 = (float*)(_smem_pool + 2176);
    half* k8_raw = (half*)(_smem_pool + 3072);
    __nv_fp8_e4m3* k8_a = reinterpret_cast<__nv_fp8_e4m3*>(k8_raw);  // alias view
    half* v8_raw = (half*)(_smem_pool + 101376);
    __nv_fp8_e4m3* v8_t = reinterpret_cast<__nv_fp8_e4m3*>(v8_raw);  // alias view
    __nv_fp8_e4m3* p8 = (__nv_fp8_e4m3*)(_smem_pool + 199680);
    float* red = (float*)(_smem_pool + 203776);
    float* fin_ml = (float*)(_smem_pool + 204672);
    // tmem alloc: S (64 cols, cta_group::1)
    uint32_t* _tmem_S_smem = (uint32_t*)(_smem_pool + 205064);
    if ((_kd_warp_idx == 1)) {
        uint32_t _sa = (uint32_t)__cvta_generic_to_shared(&_tmem_S_smem[0]);
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
            :
            : "r"(_sa), "r"(64)
            : "memory");
    }
    __syncthreads();
    uint32_t _tmem_S = _tmem_S_smem[0];
    // tmem alloc: O_acc (32 cols, cta_group::1)
    uint32_t* _tmem_O_acc_smem = (uint32_t*)(_smem_pool + 205068);
    if ((_kd_warp_idx == 1)) {
        uint32_t _sa = (uint32_t)__cvta_generic_to_shared(&_tmem_O_acc_smem[0]);
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
            :
            : "r"(_sa), "r"(32)
            : "memory");
    }
    __syncthreads();
    uint32_t _tmem_O_acc = _tmem_O_acc_smem[0];
    if (_kd_warp_idx == 0 && kl::elect_one()) {
        for (int _s = 0; _s < 6; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (0 + _s))),
                   "r"(1));
        for (int _s = 0; _s < 6; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (6 + _s))),
                   "r"(1));
        for (int _s = 0; _s < 6; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (12 + _s))),
                   "r"(1));
        for (int _s = 0; _s < 6; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (18 + _s))),
                   "r"(1));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (24 + _s))),
                   "r"(1));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (26 + _s))),
                   "r"(128));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (28 + _s))),
                   "r"(128));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (30 + _s))),
                   "r"(1));
        for (int _s = 0; _s < 1; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (32 + _s))),
                   "r"(1));
        // O_all: one arrival, when every product into O_acc is complete.
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
            :: "r"(_kl_mbar_arena_base + 272u),
               "r"(1));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    uint32_t _phase_k8_full_0 = 0;
    uint32_t _phase_k8_full_1 = 0;
    uint32_t _phase_k8_full_2 = 0;
    uint32_t _phase_k8_full_3 = 0;
    uint32_t _phase_k8_full_4 = 0;
    uint32_t _phase_k8_full_5 = 0;
    uint32_t _phase_k_free_0 = 1;
    uint32_t _phase_k_free_1 = 1;
    uint32_t _phase_k_free_2 = 1;
    uint32_t _phase_k_free_3 = 1;
    uint32_t _phase_k_free_4 = 1;
    uint32_t _phase_k_free_5 = 1;
    uint32_t _phase_v8_full_0 = 0;
    uint32_t _phase_v8_full_1 = 0;
    uint32_t _phase_v8_full_2 = 0;
    uint32_t _phase_v8_full_3 = 0;
    uint32_t _phase_v8_full_4 = 0;
    uint32_t _phase_v8_full_5 = 0;
    uint32_t _phase_slot_free_0 = 1;
    uint32_t _phase_slot_free_1 = 1;
    uint32_t _phase_slot_free_2 = 1;
    uint32_t _phase_slot_free_3 = 1;
    uint32_t _phase_slot_free_4 = 1;
    uint32_t _phase_slot_free_5 = 1;
    uint32_t _phase_S_full_0 = 0;
    uint32_t _phase_S_full_1 = 0;
    uint32_t _phase_S_free_0 = 1;
    uint32_t _phase_S_free_1 = 1;
    uint32_t _phase_P_full_0 = 0;
    uint32_t _phase_P_full_1 = 0;
    uint32_t _phase_P_free_0 = 1;
    uint32_t _phase_P_free_1 = 1;
    __syncthreads();
    int _kv_length = cu_kv_seq_lens[1];
    float _k_scale = k_scale[0];
    float _v_scale = v_scale[0];
    const int _tiles_total = (_kv_length + 127) / 128;
    const int _t0 = (_tiles_total * _split) / 2;
    const int _t1 = (_tiles_total * (_split + 1)) / 2;
    const int _ntiles = _t1 - _t0;
    const int _ntiles_pad = (_ntiles == 0) ? 2 : ((_ntiles + 1) / 2) * 2;
    const int _nt_last = (_ntiles == 0) ? 2 : _ntiles;
    // warp_role(loader, warps=[0])
    if ((_kd_warp_idx) == 0) {
        #pragma unroll 1
        for (int _grp = 0; _grp < _ntiles_pad; _grp += 2) {
            const int _tok0 = (((_grp + 0) < _ntiles) ? (_t0 + _grp + 0) : _t0) * 128;
            asm volatile(
                "{\n"
                ".reg .pred _p;\n"
                "_wait_slot_free_0:\n"
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                "@!_p bra _wait_slot_free_0;\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (18 + (_grp % 6))))),
                  "r"(((_grp % 6) == 0 ? _phase_slot_free_0 : ((_grp % 6) == 1 ? _phase_slot_free_1 : ((_grp % 6) == 2 ? _phase_slot_free_2 : ((_grp % 6) == 3 ? _phase_slot_free_3 : ((_grp % 6) == 4 ? _phase_slot_free_4 : _phase_slot_free_5))))))
                : "memory");
            if ((_grp % 6) == 0) {
                _phase_slot_free_0 ^= 1;
            }
            else if ((_grp % 6) == 1) {
                _phase_slot_free_1 ^= 1;
            }
            else if ((_grp % 6) == 2) {
                _phase_slot_free_2 ^= 1;
            }
            else if ((_grp % 6) == 3) {
                _phase_slot_free_3 ^= 1;
            }
            else if ((_grp % 6) == 4) {
                _phase_slot_free_4 ^= 1;
            }
            else if ((_grp % 6) == 5) {
                _phase_slot_free_5 ^= 1;
            }
            asm volatile(
                "{\n"
                ".reg .pred _p;\n"
                "_wait_k_free_1:\n"
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                "@!_p bra _wait_k_free_1;\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (6 + (_grp % 6))))),
                  "r"(((_grp % 6) == 0 ? _phase_k_free_0 : ((_grp % 6) == 1 ? _phase_k_free_1 : ((_grp % 6) == 2 ? _phase_k_free_2 : ((_grp % 6) == 3 ? _phase_k_free_3 : ((_grp % 6) == 4 ? _phase_k_free_4 : _phase_k_free_5))))))
                : "memory");
            if ((_grp % 6) == 0) {
                _phase_k_free_0 ^= 1;
            }
            else if ((_grp % 6) == 1) {
                _phase_k_free_1 ^= 1;
            }
            else if ((_grp % 6) == 2) {
                _phase_k_free_2 ^= 1;
            }
            else if ((_grp % 6) == 3) {
                _phase_k_free_3 ^= 1;
            }
            else if ((_grp % 6) == 4) {
                _phase_k_free_4 ^= 1;
            }
            else if ((_grp % 6) == 5) {
                _phase_k_free_5 ^= 1;
            }
            const bool _kx_issue_leader_210 = kl::elect_one();
            if (_kx_issue_leader_210) {
                asm volatile(
                    "{\n\t.reg .u64 _klptx_smem64_0;\n\t.reg .u32 _klptx_smem_0, _klptx_bar_0;\n\tcvta.to.shared.u64 _klptx_smem64_0, %1;\n\tcvt.u32.u64 _klptx_smem_0, _klptx_smem64_0;\n\tmov.u32 _klptx_bar_0, %2;\n\t.reg .u64 _klptx_smem64_1;\n\t.reg .u32 _klptx_smem_1, _klptx_bar_1;\n\tcvta.to.shared.u64 _klptx_smem64_1, %7;\n\tcvt.u32.u64 _klptx_smem_1, _klptx_smem64_1;\n\tmov.u32 _klptx_bar_1, %8;\n\tcp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [_klptx_smem_0], [%0, {%3, %4, %3}], [_klptx_bar_0];\n\tmbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [_klptx_bar_0], %5;\n\tcp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [_klptx_smem_1], [%6, {%3, %4, %3}], [_klptx_bar_1];\n\tmbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [_klptx_bar_1], %5;\n\t}\n"
                    :
                    : "l"(&tma_K_cache), "l"((char*)k8_raw + ((_grp % 6)) * 16384), "r"((_kl_mbar_arena_base + (uint32_t)(8 * (0 + ((_grp % 6)))))), "r"((uint32_t)(0)), "r"((uint32_t)((((_pair * 6656) + _tok0) / 2))), "r"((uint32_t)16384), "l"(&tma_V_cache), "l"((char*)v8_raw + ((_grp % 6)) * 16384), "r"((_kl_mbar_arena_base + (uint32_t)(8 * (12 + ((_grp % 6))))))
                    : "memory");
            }
            if (((_grp + 1) < _nt_last)) {
                const int _tok1 = (((_grp + 1) < _ntiles) ? (_t0 + _grp + 1) : _t0) * 128;
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_slot_free_2:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_slot_free_2;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (18 + ((_grp + 1) % 6))))),
                      "r"((((_grp + 1) % 6) == 0 ? _phase_slot_free_0 : (((_grp + 1) % 6) == 1 ? _phase_slot_free_1 : (((_grp + 1) % 6) == 2 ? _phase_slot_free_2 : (((_grp + 1) % 6) == 3 ? _phase_slot_free_3 : (((_grp + 1) % 6) == 4 ? _phase_slot_free_4 : _phase_slot_free_5))))))
                    : "memory");
                if (((_grp + 1) % 6) == 0) {
                    _phase_slot_free_0 ^= 1;
                }
                else if (((_grp + 1) % 6) == 1) {
                    _phase_slot_free_1 ^= 1;
                }
                else if (((_grp + 1) % 6) == 2) {
                    _phase_slot_free_2 ^= 1;
                }
                else if (((_grp + 1) % 6) == 3) {
                    _phase_slot_free_3 ^= 1;
                }
                else if (((_grp + 1) % 6) == 4) {
                    _phase_slot_free_4 ^= 1;
                }
                else if (((_grp + 1) % 6) == 5) {
                    _phase_slot_free_5 ^= 1;
                }
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_k_free_3:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_k_free_3;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (6 + ((_grp + 1) % 6))))),
                      "r"((((_grp + 1) % 6) == 0 ? _phase_k_free_0 : (((_grp + 1) % 6) == 1 ? _phase_k_free_1 : (((_grp + 1) % 6) == 2 ? _phase_k_free_2 : (((_grp + 1) % 6) == 3 ? _phase_k_free_3 : (((_grp + 1) % 6) == 4 ? _phase_k_free_4 : _phase_k_free_5))))))
                    : "memory");
                if (((_grp + 1) % 6) == 0) {
                    _phase_k_free_0 ^= 1;
                }
                else if (((_grp + 1) % 6) == 1) {
                    _phase_k_free_1 ^= 1;
                }
                else if (((_grp + 1) % 6) == 2) {
                    _phase_k_free_2 ^= 1;
                }
                else if (((_grp + 1) % 6) == 3) {
                    _phase_k_free_3 ^= 1;
                }
                else if (((_grp + 1) % 6) == 4) {
                    _phase_k_free_4 ^= 1;
                }
                else if (((_grp + 1) % 6) == 5) {
                    _phase_k_free_5 ^= 1;
                }
                const bool _kx_issue_leader_209 = kl::elect_one();
                if (_kx_issue_leader_209) {
                    asm volatile(
                        "{\n\t.reg .u64 _klptx_smem64_6;\n\t.reg .u32 _klptx_smem_6, _klptx_bar_6;\n\tcvta.to.shared.u64 _klptx_smem64_6, %1;\n\tcvt.u32.u64 _klptx_smem_6, _klptx_smem64_6;\n\tmov.u32 _klptx_bar_6, %2;\n\t.reg .u64 _klptx_smem64_7;\n\t.reg .u32 _klptx_smem_7, _klptx_bar_7;\n\tcvta.to.shared.u64 _klptx_smem64_7, %7;\n\tcvt.u32.u64 _klptx_smem_7, _klptx_smem64_7;\n\tmov.u32 _klptx_bar_7, %8;\n\tcp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [_klptx_smem_6], [%0, {%3, %4, %3}], [_klptx_bar_6];\n\tmbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [_klptx_bar_6], %5;\n\tcp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [_klptx_smem_7], [%6, {%3, %4, %3}], [_klptx_bar_7];\n\tmbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [_klptx_bar_7], %5;\n\t}\n"
                        :
                        : "l"(&tma_K_cache), "l"((char*)k8_raw + (((_grp + 1) % 6)) * 16384), "r"((_kl_mbar_arena_base + (uint32_t)(8 * (0 + (((_grp + 1) % 6)))))), "r"((uint32_t)(0)), "r"((uint32_t)((((_pair * 6656) + _tok1) / 2))), "r"((uint32_t)16384), "l"(&tma_V_cache), "l"((char*)v8_raw + (((_grp + 1) % 6)) * 16384), "r"((_kl_mbar_arena_base + (uint32_t)(8 * (12 + (((_grp + 1) % 6))))))
                        : "memory");
                }
            }
        }
    }
    // warp_role(mma, warps=[1])
    else if ((_kd_warp_idx) == 1) {
        asm volatile("bar.sync 13, 160;" ::: "memory");
        asm volatile(
            "{\n"
            ".reg .pred _p;\n"
            "_wait_k8_full_4:\n"
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
            "@!_p bra _wait_k8_full_4;\n"
            "}\n"
            :
            : "r"((_kl_mbar_arena_base + 0u)),
              "r"(_phase_k8_full_0)
            : "memory");
        _phase_k8_full_0 ^= 1;
        asm volatile(
            "{\n"
            ".reg .pred _p;\n"
            "_wait_S_free_5:\n"
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
            "@!_p bra _wait_S_free_5;\n"
            "}\n"
            :
            : "r"((_kl_mbar_arena_base + 208u)),
              "r"(_phase_S_free_0)
            : "memory");
        _phase_S_free_0 ^= 1;
        const bool _kx_issue_leader_215 = kl::elect_one();
        if (_kx_issue_leader_215) {
            // tcgen05.dot: S += k8_a @ q8  [128x16x32, f8f6f4] (bk=128) (zero=True)
            // tcgen05.mma.cta_group::1.kind::f8f6f4 idesc=0x08040010 (bk=128, 4 inner iters, desc_iter=a+2/b+2)
            {
                uint32_t _tc_acc = (_tmem_S + 0);
                uint64_t _tc_a_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)((char*)k8_a + (0) * 16384)));
                uint64_t _tc_b_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)q8));
                { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                asm volatile(
                    "{\n"
                    ".reg .pred p;\n"
                    "setp.ne.u32 p, %4, 0;\n"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n"
                    "}\n"
                    :
                    : "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc),
                      "r"(134479888), "r"(0),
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
                          "r"(134479888), "r"(1),
                          "r"(_dm0), "r"(_dm1), "r"(_dm2), "r"(_dm3)
                        : "memory"); }
                }
            }
            // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=S_full)
            asm volatile(
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                :
                : "r"((_kl_mbar_arena_base + 192u))
                : "memory");
            // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=k_free)
            asm volatile(
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                :
                : "r"((_kl_mbar_arena_base + 48u))
                : "memory");
        }
        #pragma unroll 1
        for (int _grp = 0; _grp < _ntiles_pad; _grp += 2) {
            if (((_grp + 1) < _nt_last)) {
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_k8_full_6:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_k8_full_6;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (0 + ((_grp + 1) % 6))))),
                      "r"((((_grp + 1) % 6) == 0 ? _phase_k8_full_0 : (((_grp + 1) % 6) == 1 ? _phase_k8_full_1 : (((_grp + 1) % 6) == 2 ? _phase_k8_full_2 : (((_grp + 1) % 6) == 3 ? _phase_k8_full_3 : (((_grp + 1) % 6) == 4 ? _phase_k8_full_4 : _phase_k8_full_5))))))
                    : "memory");
                if (((_grp + 1) % 6) == 0) {
                    _phase_k8_full_0 ^= 1;
                }
                else if (((_grp + 1) % 6) == 1) {
                    _phase_k8_full_1 ^= 1;
                }
                else if (((_grp + 1) % 6) == 2) {
                    _phase_k8_full_2 ^= 1;
                }
                else if (((_grp + 1) % 6) == 3) {
                    _phase_k8_full_3 ^= 1;
                }
                else if (((_grp + 1) % 6) == 4) {
                    _phase_k8_full_4 ^= 1;
                }
                else if (((_grp + 1) % 6) == 5) {
                    _phase_k8_full_5 ^= 1;
                }
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_S_free_7:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_S_free_7;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 216u)),
                      "r"(_phase_S_free_1)
                    : "memory");
                _phase_S_free_1 ^= 1;
                const bool _kx_issue_leader_211 = kl::elect_one();
                if (_kx_issue_leader_211) {
                    // tcgen05.dot: S += k8_a @ q8  [128x16x32, f8f6f4] (bk=128) (zero=True)
                    // tcgen05.mma.cta_group::1.kind::f8f6f4 idesc=0x08040010 (bk=128, 4 inner iters, desc_iter=a+2/b+2)
                    {
                        uint32_t _tc_acc = (_tmem_S + 32);
                        uint64_t _tc_a_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)((char*)k8_a + (((_grp + 1) % 6)) * 16384)));
                        uint64_t _tc_b_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)q8));
                        { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                        asm volatile(
                            "{\n"
                            ".reg .pred p;\n"
                            "setp.ne.u32 p, %4, 0;\n"
                            "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n"
                            "}\n"
                            :
                            : "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc),
                              "r"(134479888), "r"(0),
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
                                  "r"(134479888), "r"(1),
                                  "r"(_dm0), "r"(_dm1), "r"(_dm2), "r"(_dm3)
                                : "memory"); }
                        }
                    }
                    // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=S_full)
                    asm volatile(
                        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                        :
                        : "r"((_kl_mbar_arena_base + 200u))
                        : "memory");
                    // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=k_free)
                    asm volatile(
                        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                        :
                        : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (6 + ((_grp + 1) % 6)))))
                        : "memory");
                }
            }
            asm volatile(
                "{\n"
                ".reg .pred _p;\n"
                "_wait_P_full_8:\n"
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                "@!_p bra _wait_P_full_8;\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + 224u)),
                  "r"(_phase_P_full_0)
                : "memory");
            _phase_P_full_0 ^= 1;
            asm volatile(
                "{\n"
                ".reg .pred _p;\n"
                "_wait_v8_full_9:\n"
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                "@!_p bra _wait_v8_full_9;\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (12 + (_grp % 6))))),
                  "r"(((_grp % 6) == 0 ? _phase_v8_full_0 : ((_grp % 6) == 1 ? _phase_v8_full_1 : ((_grp % 6) == 2 ? _phase_v8_full_2 : ((_grp % 6) == 3 ? _phase_v8_full_3 : ((_grp % 6) == 4 ? _phase_v8_full_4 : _phase_v8_full_5))))))
                : "memory");
            if ((_grp % 6) == 0) {
                _phase_v8_full_0 ^= 1;
            }
            else if ((_grp % 6) == 1) {
                _phase_v8_full_1 ^= 1;
            }
            else if ((_grp % 6) == 2) {
                _phase_v8_full_2 ^= 1;
            }
            else if ((_grp % 6) == 3) {
                _phase_v8_full_3 ^= 1;
            }
            else if ((_grp % 6) == 4) {
                _phase_v8_full_4 ^= 1;
            }
            else if ((_grp % 6) == 5) {
                _phase_v8_full_5 ^= 1;
            }
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            const bool _kx_issue_leader_214 = kl::elect_one();
            if (_kx_issue_leader_214) {
                // tcgen05.dot: O_acc += v8_t @ p8  [128x16x32, f8f6f4] (bk=128) (zero=((_grp + 0) == 0))
                // tcgen05.mma.cta_group::1.kind::f8f6f4 idesc=0x08058010 (bk=128, 4 inner iters, desc_iter=a+256/b+32, b_layout=mn_major_core)
                {
                    uint32_t _tc_acc = _tmem_O_acc;
                    uint64_t _tc_a_desc = _kx_smem_desc_swz_128b_lbo16384_sbo1024(__cvta_generic_to_shared((char*)((char*)v8_t + ((_grp % 6)) * 16384)));
                    uint64_t _tc_b_desc = _kx_smem_desc_swz_none_lbo128_sbo2048(__cvta_generic_to_shared((char*)(p8 + (0) * 128 * 16)));
                    { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                    asm volatile(
                        "{\n"
                        ".reg .pred p;\n"
                        "setp.ne.u32 p, %4, 0;\n"
                        "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n"
                        "}\n"
                        :
                        : "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc),
                          "r"(134578192), "r"(((_grp == 0)) ? 0 : 1),
                          "r"(_dm0), "r"(_dm1), "r"(_dm2), "r"(_dm3)
                        : "memory"); }
                    #pragma unroll
                    for (int _ki = 1; _ki < 4; _ki++) {
                        _tc_a_desc += 256;
                        _tc_b_desc += 32;
                        { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                        asm volatile(
                            "{\n"
                            ".reg .pred p;\n"
                            "setp.ne.u32 p, %4, 0;\n"
                            "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n"
                            "}\n"
                            :
                            : "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc),
                              "r"(134578192), "r"(1),
                              "r"(_dm0), "r"(_dm1), "r"(_dm2), "r"(_dm3)
                            : "memory"); }
                    }
                }
                // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=O_done)
                asm volatile(
                    "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                    :
                    : "r"((_kl_mbar_arena_base + 256u))
                    : "memory");
                // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=P_free)
                asm volatile(
                    "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                    :
                    : "r"((_kl_mbar_arena_base + 240u))
                    : "memory");
                // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=slot_free)
                asm volatile(
                    "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                    :
                    : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (18 + (_grp % 6)))))
                    : "memory");
            }
            if (((_grp + 1) < _nt_last)) {
                if ((((_grp + 1) + 1) < _nt_last)) {
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_k8_full_10:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                        "@!_p bra _wait_k8_full_10;\n"
                        "}\n"
                        :
                        : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (0 + ((_grp + 2) % 6))))),
                          "r"((((_grp + 2) % 6) == 0 ? _phase_k8_full_0 : (((_grp + 2) % 6) == 1 ? _phase_k8_full_1 : (((_grp + 2) % 6) == 2 ? _phase_k8_full_2 : (((_grp + 2) % 6) == 3 ? _phase_k8_full_3 : (((_grp + 2) % 6) == 4 ? _phase_k8_full_4 : _phase_k8_full_5))))))
                        : "memory");
                    if (((_grp + 2) % 6) == 0) {
                        _phase_k8_full_0 ^= 1;
                    }
                    else if (((_grp + 2) % 6) == 1) {
                        _phase_k8_full_1 ^= 1;
                    }
                    else if (((_grp + 2) % 6) == 2) {
                        _phase_k8_full_2 ^= 1;
                    }
                    else if (((_grp + 2) % 6) == 3) {
                        _phase_k8_full_3 ^= 1;
                    }
                    else if (((_grp + 2) % 6) == 4) {
                        _phase_k8_full_4 ^= 1;
                    }
                    else if (((_grp + 2) % 6) == 5) {
                        _phase_k8_full_5 ^= 1;
                    }
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_S_free_11:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                        "@!_p bra _wait_S_free_11;\n"
                        "}\n"
                        :
                        : "r"((_kl_mbar_arena_base + 208u)),
                          "r"(_phase_S_free_0)
                        : "memory");
                    _phase_S_free_0 ^= 1;
                    const bool _kx_issue_leader_212 = kl::elect_one();
                    if (_kx_issue_leader_212) {
                        // tcgen05.dot: S += k8_a @ q8  [128x16x32, f8f6f4] (bk=128) (zero=True)
                        // tcgen05.mma.cta_group::1.kind::f8f6f4 idesc=0x08040010 (bk=128, 4 inner iters, desc_iter=a+2/b+2)
                        {
                            uint32_t _tc_acc = (_tmem_S + 0);
                            uint64_t _tc_a_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)((char*)k8_a + (((_grp + 2) % 6)) * 16384)));
                            uint64_t _tc_b_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)q8));
                            { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                            asm volatile(
                                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.u32 p, %4, 0;\n"
                                "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n"
                                "}\n"
                                :
                                : "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc),
                                  "r"(134479888), "r"(0),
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
                                      "r"(134479888), "r"(1),
                                      "r"(_dm0), "r"(_dm1), "r"(_dm2), "r"(_dm3)
                                    : "memory"); }
                            }
                        }
                        // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=S_full)
                        asm volatile(
                            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                            :
                            : "r"((_kl_mbar_arena_base + 192u))
                            : "memory");
                        // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=k_free)
                        asm volatile(
                            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                            :
                            : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (6 + ((_grp + 2) % 6)))))
                            : "memory");
                    }
                }
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_P_full_12:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_P_full_12;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 232u)),
                      "r"(_phase_P_full_1)
                    : "memory");
                _phase_P_full_1 ^= 1;
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_v8_full_13:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_v8_full_13;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (12 + ((_grp + 1) % 6))))),
                      "r"((((_grp + 1) % 6) == 0 ? _phase_v8_full_0 : (((_grp + 1) % 6) == 1 ? _phase_v8_full_1 : (((_grp + 1) % 6) == 2 ? _phase_v8_full_2 : (((_grp + 1) % 6) == 3 ? _phase_v8_full_3 : (((_grp + 1) % 6) == 4 ? _phase_v8_full_4 : _phase_v8_full_5))))))
                    : "memory");
                if (((_grp + 1) % 6) == 0) {
                    _phase_v8_full_0 ^= 1;
                }
                else if (((_grp + 1) % 6) == 1) {
                    _phase_v8_full_1 ^= 1;
                }
                else if (((_grp + 1) % 6) == 2) {
                    _phase_v8_full_2 ^= 1;
                }
                else if (((_grp + 1) % 6) == 3) {
                    _phase_v8_full_3 ^= 1;
                }
                else if (((_grp + 1) % 6) == 4) {
                    _phase_v8_full_4 ^= 1;
                }
                else if (((_grp + 1) % 6) == 5) {
                    _phase_v8_full_5 ^= 1;
                }
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                const bool _kx_issue_leader_213 = kl::elect_one();
                if (_kx_issue_leader_213) {
                    // tcgen05.dot: O_acc += v8_t @ p8  [128x16x32, f8f6f4] (bk=128) (zero=((_grp + 1) == 0))
                    // tcgen05.mma.cta_group::1.kind::f8f6f4 idesc=0x08058010 (bk=128, 4 inner iters, desc_iter=a+256/b+32, b_layout=mn_major_core)
                    {
                        uint32_t _tc_acc = _tmem_O_acc;
                        uint64_t _tc_a_desc = _kx_smem_desc_swz_128b_lbo16384_sbo1024(__cvta_generic_to_shared((char*)((char*)v8_t + (((_grp + 1) % 6)) * 16384)));
                        uint64_t _tc_b_desc = _kx_smem_desc_swz_none_lbo128_sbo2048(__cvta_generic_to_shared((char*)(p8 + (1) * 128 * 16)));
                        { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                        asm volatile(
                            "{\n"
                            ".reg .pred p;\n"
                            "setp.ne.u32 p, %4, 0;\n"
                            "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n"
                            "}\n"
                            :
                            : "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc),
                              "r"(134578192), "r"((((_grp + 1) == 0)) ? 0 : 1),
                              "r"(_dm0), "r"(_dm1), "r"(_dm2), "r"(_dm3)
                            : "memory"); }
                        #pragma unroll
                        for (int _ki = 1; _ki < 4; _ki++) {
                            _tc_a_desc += 256;
                            _tc_b_desc += 32;
                            { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                            asm volatile(
                                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.u32 p, %4, 0;\n"
                                "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n"
                                "}\n"
                                :
                                : "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc),
                                  "r"(134578192), "r"(1),
                                  "r"(_dm0), "r"(_dm1), "r"(_dm2), "r"(_dm3)
                                : "memory"); }
                        }
                    }
                    // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=O_done)
                    asm volatile(
                        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                        :
                        : "r"((_kl_mbar_arena_base + 256u))
                        : "memory");
                    // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=P_free)
                    asm volatile(
                        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                        :
                        : "r"((_kl_mbar_arena_base + 248u))
                        : "memory");
                    // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=slot_free)
                    asm volatile(
                        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                        :
                        : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (18 + ((_grp + 1) % 6)))))
                        : "memory");
                }
            }
        }
        // tcgen05.commit + mbarrier arrive (barrier=O_all): after the last product into O_acc. O_done flips once per
        // tile, so a waiter that is two tiles behind cannot tell its phases apart by parity; O_all arrives once.
        if (kl::elect_one()) {
            asm volatile(
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                :
                : "r"((_kl_mbar_arena_base + 272u))
                : "memory");
        }
    }
    // warp_role(softmax, warps=[4, 5, 6, 7])
    else if ((_kd_warp_group_idx) == 1) {
        const int _sr = (int)threadIdx.x - 128; const int _r = _sr & 127; const int _gi = _sr >> 7; const int _lane = _r & 31; const int _wq = _r >> 5; const int _tcol = _wq * 32 << 16; (void)_gi;
        { const int _r = ((int)threadIdx.x - 128) & 127;
  if (_r < 16 && (int)threadIdx.x < 256) {
    const uint4* _src = reinterpret_cast<const uint4*>(&Q_in[(((_r / 2) * 16) + _pair * 2 + (_r % 2)) * 128]);
    float _am = 0.0f;
    if (_r < 2) {
      #pragma unroll
      for (int _c = 0; _c < 16; ++_c) { const uint4 _u = _src[_c]; const __half2* _h2 = reinterpret_cast<const __half2*>(&_u);
        #pragma unroll
        for (int _e = 0; _e < 4; ++_e) { const float2 _f = __half22float2(_h2[_e]); _am = fmaxf(_am, fmaxf(fabsf(_f.x), fabsf(_f.y))); } } }
    const float _qs = (_am > 0.0f) ? (_am * (1.0f / 448.0f)) : 1.0f; const float _inv = 1.0f / _qs;
    char* _qb = reinterpret_cast<char*>(q8) + _r * 128;
    #pragma unroll
    for (int _c = 0; _c < 8; ++_c) { uint32_t _w[4];
      uint4 _u0 = make_uint4(0u, 0u, 0u, 0u), _u1 = make_uint4(0u, 0u, 0u, 0u);
      if (_r < 2) { _u0 = _src[2 * _c]; _u1 = _src[2 * _c + 1]; }
      const __half2* _h0 = reinterpret_cast<const __half2*>(&_u0); const __half2* _h1 = reinterpret_cast<const __half2*>(&_u1);
      #pragma unroll
      for (int _e = 0; _e < 4; ++_e) { const float2 _a = __half22float2(_e < 2 ? _h0[2 * _e] : _h1[2 * _e - 4]); const float2 _b = __half22float2(_e < 2 ? _h0[2 * _e + 1] : _h1[2 * _e - 3]);
        unsigned short _lo, _hi;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_lo) : "f"(_a.y * _inv), "f"(_a.x * _inv));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_hi) : "f"(_b.y * _inv), "f"(_b.x * _inv));
        _w[_e] = (uint32_t)_lo | ((uint32_t)_hi << 16); }
      *reinterpret_cast<uint4*>(_qb + ((_c ^ (_r & 7)) << 4)) = make_uint4(_w[0], _w[1], _w[2], _w[3]); }
    q_csc[_r] = _qs; } }
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
asm volatile("bar.sync 13, 160;" ::: "memory");
        float _s[16], l_c[2]; bool _any = false; float _mt_own = -3.4028234663852886e+38f; float _m_own = -3.4028234663852886e+38f;
        auto _kd_ex2 = [](float _x) { float _y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(_y) : "f"(_x)); return _y; };
        auto _kd_p8 = [](float _e0, float _e1, float _e2, float _e3) { unsigned short _lo, _hi; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_lo) : "f"(_e1 * 256.0f), "f"(_e0 * 256.0f)); asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_hi) : "f"(_e3 * 256.0f), "f"(_e2 * 256.0f)); return (uint32_t)_lo | ((uint32_t)_hi << 16); };
        if (_gi == 0 && _r < 2) kl2[_r] = 0.12751743082459868f * _k_scale * q_csc[_r];
asm volatile("bar.sync 15, 128;" ::: "memory");
#pragma unroll
for (int _c = 0; _c < 2; ++_c) { l_c[_c] = 0.0f; }
        #pragma unroll 1
        for (int _grp = 0; _grp < _ntiles_pad; _grp += 2) {
            asm volatile(
                "{\n"
                ".reg .pred _p;\n"
                "_wait_S_full_14:\n"
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                "@!_p bra _wait_S_full_14;\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + 192u)),
                  "r"(_phase_S_full_0)
                : "memory");
            _phase_S_full_0 ^= 1;
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            { const int _a = _tmem_S + 0 + 0 + _tcol;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];" : "=f"(_s[0]), "=f"(_s[1]), "=f"(_s[2]), "=f"(_s[3]), "=f"(_s[4]), "=f"(_s[5]), "=f"(_s[6]), "=f"(_s[7]), "=f"(_s[8]), "=f"(_s[9]), "=f"(_s[10]), "=f"(_s[11]), "=f"(_s[12]), "=f"(_s[13]), "=f"(_s[14]), "=f"(_s[15]) : "r"(_a + 0));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
            asm volatile(
                "{\n"
                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + 208u))
                : "memory");
            { const bool _need = ((_t0 + _grp + 0) * 128 + 128 > _kv_length - 1) || ((_grp + 0) >= _ntiles);
  const int _key = (_t0 + _grp + 0) * 128 + ((_r) < 64 ? 2 * (_r) : 2 * (_r) - 127);
  #pragma unroll
  for (int _c = 0; _c < 2; ++_c) {
    float _v = _s[_c] * kl2[0 + _c];
    if (_need) { const bool _ok = (_key < _kv_length) && ((_grp + 0) < _ntiles) && (_key < _kv_length - 1 + (0 + _c) / 2 + 1); if (!_ok) _v = -3.4028234663852886e+38f; }
    _s[_c] = _v; }
  #pragma unroll
  for (int _c = 0; _c < 2; ++_c) {
    float _mx = _s[_c];
    #pragma unroll
    for (int _o = 16; _o > 0; _o >>= 1) _mx = fmaxf(_mx, __shfl_xor_sync(0xffffffffu, _mx, _o));
    if (_lane == 0) red[((0) * 7 + _wq) * 16 + 0 + _c] = _mx; }
  asm volatile("bar.sync 12, 128;" ::: "memory");
  if (_r >= 0 && _r < 2) { _mt_own = fmaxf(_mt_own, fmaxf(fmaxf(red[((0) * 7 + 0) * 16 + _r], red[((0) * 7 + 1) * 16 + _r]), fmaxf(red[((0) * 7 + 2) * 16 + _r], red[((0) * 7 + 3) * 16 + _r]))); red[((0) * 7 + 4) * 16 + _r] = _mt_own;
    const bool _mv = (_mt_own - _m_own > 0.75f);
    const float _al = (_mv && _m_own != -3.4028234663852886e+38f) ? _kd_ex2(_m_own - _mt_own) : 1.0f;
    if (_mv) _m_own = _mt_own;
    red[((0) * 7 + 5) * 16 + _r] = _m_own; red[((0) * 7 + 6) * 16 + _r] = _al; }
  asm volatile("bar.sync 12, 128;" ::: "memory");
  _any = false;
  #pragma unroll
  for (int _c = 0; _c < 2; ++_c) {
    const float _m = red[((0) * 7 + 5) * 16 + 0 + _c]; const float _al = red[((0) * 7 + 6) * 16 + 0 + _c];
    const float _e = (_m == -3.4028234663852886e+38f) ? 0.0f : _kd_ex2(_s[_c] - _m);
    _s[_c] = _e; l_c[_c] = l_c[_c] * _al + _e; _any |= (_al != 1.0f); } }
            asm volatile(
                "{\n"
                ".reg .pred _p;\n"
                "_wait_P_free_15:\n"
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                "@!_p bra _wait_P_free_15;\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + 240u)),
                  "r"(_phase_P_free_0)
                : "memory");
            _phase_P_free_0 ^= 1;
            { char* _pb = reinterpret_cast<char*>(p8) + 0 * 2048 + _r * 16;
  *reinterpret_cast<uint4*>(_pb + 0) = make_uint4(_kd_p8(_s[0], _s[1], 0.0f, 0.0f), _kd_p8(0.0f, 0.0f, 0.0f, 0.0f), _kd_p8(0.0f, 0.0f, 0.0f, 0.0f), _kd_p8(0.0f, 0.0f, 0.0f, 0.0f));
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
            if (_grp != 0) {
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_O_done_16:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_O_done_16;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 256u)),
                      "r"(((_grp - 1) & 1))
                    : "memory");
                if (_any) {
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    { const int _a = _tmem_O_acc + 0 + _tcol;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];" : "=f"(_s[0]), "=f"(_s[1]), "=f"(_s[2]), "=f"(_s[3]), "=f"(_s[4]), "=f"(_s[5]), "=f"(_s[6]), "=f"(_s[7]), "=f"(_s[8]), "=f"(_s[9]), "=f"(_s[10]), "=f"(_s[11]), "=f"(_s[12]), "=f"(_s[13]), "=f"(_s[14]), "=f"(_s[15]) : "r"(_a + 0));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  #pragma unroll
  for (int _c = 0; _c < 2; ++_c) _s[_c] *= red[((0) * 7 + 6) * 16 + 0 + _c];
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%8], {%0, %1, %2, %3, %4, %5, %6, %7};" : : "f"(_s[0]), "f"(_s[1]), "f"(_s[2]), "f"(_s[3]), "f"(_s[4]), "f"(_s[5]), "f"(_s[6]), "f"(_s[7]), "r"(_a + 0) : "memory");
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%8], {%0, %1, %2, %3, %4, %5, %6, %7};" : : "f"(_s[8]), "f"(_s[9]), "f"(_s[10]), "f"(_s[11]), "f"(_s[12]), "f"(_s[13]), "f"(_s[14]), "f"(_s[15]), "r"(_a + 8) : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
                }
            }
            asm volatile(
                "{\n"
                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + 224u))
                : "memory");
            if (((_grp + 1) < _nt_last)) {
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_S_full_17:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_S_full_17;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 200u)),
                      "r"(_phase_S_full_1)
                    : "memory");
                _phase_S_full_1 ^= 1;
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                { const int _a = _tmem_S + 32 + 0 + _tcol;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];" : "=f"(_s[0]), "=f"(_s[1]), "=f"(_s[2]), "=f"(_s[3]), "=f"(_s[4]), "=f"(_s[5]), "=f"(_s[6]), "=f"(_s[7]), "=f"(_s[8]), "=f"(_s[9]), "=f"(_s[10]), "=f"(_s[11]), "=f"(_s[12]), "=f"(_s[13]), "=f"(_s[14]), "=f"(_s[15]) : "r"(_a + 0));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
                asm volatile(
                    "{\n"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 216u))
                    : "memory");
                { const bool _need = ((_t0 + _grp + 1) * 128 + 128 > _kv_length - 1) || ((_grp + 1) >= _ntiles);
  const int _key = (_t0 + _grp + 1) * 128 + ((_r) < 64 ? 2 * (_r) : 2 * (_r) - 127);
  #pragma unroll
  for (int _c = 0; _c < 2; ++_c) {
    float _v = _s[_c] * kl2[0 + _c];
    if (_need) { const bool _ok = (_key < _kv_length) && ((_grp + 1) < _ntiles) && (_key < _kv_length - 1 + (0 + _c) / 2 + 1); if (!_ok) _v = -3.4028234663852886e+38f; }
    _s[_c] = _v; }
  #pragma unroll
  for (int _c = 0; _c < 2; ++_c) {
    float _mx = _s[_c];
    #pragma unroll
    for (int _o = 16; _o > 0; _o >>= 1) _mx = fmaxf(_mx, __shfl_xor_sync(0xffffffffu, _mx, _o));
    if (_lane == 0) red[((1) * 7 + _wq) * 16 + 0 + _c] = _mx; }
  asm volatile("bar.sync 12, 128;" ::: "memory");
  if (_r >= 0 && _r < 2) { _mt_own = fmaxf(_mt_own, fmaxf(fmaxf(red[((1) * 7 + 0) * 16 + _r], red[((1) * 7 + 1) * 16 + _r]), fmaxf(red[((1) * 7 + 2) * 16 + _r], red[((1) * 7 + 3) * 16 + _r]))); red[((1) * 7 + 4) * 16 + _r] = _mt_own;
    const bool _mv = (_mt_own - _m_own > 0.75f);
    const float _al = (_mv && _m_own != -3.4028234663852886e+38f) ? _kd_ex2(_m_own - _mt_own) : 1.0f;
    if (_mv) _m_own = _mt_own;
    red[((1) * 7 + 5) * 16 + _r] = _m_own; red[((1) * 7 + 6) * 16 + _r] = _al; }
  asm volatile("bar.sync 12, 128;" ::: "memory");
  _any = false;
  #pragma unroll
  for (int _c = 0; _c < 2; ++_c) {
    const float _m = red[((1) * 7 + 5) * 16 + 0 + _c]; const float _al = red[((1) * 7 + 6) * 16 + 0 + _c];
    const float _e = (_m == -3.4028234663852886e+38f) ? 0.0f : _kd_ex2(_s[_c] - _m);
    _s[_c] = _e; l_c[_c] = l_c[_c] * _al + _e; _any |= (_al != 1.0f); } }
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_P_free_18:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                    "@!_p bra _wait_P_free_18;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 248u)),
                      "r"(_phase_P_free_1)
                    : "memory");
                _phase_P_free_1 ^= 1;
                { char* _pb = reinterpret_cast<char*>(p8) + 1 * 2048 + _r * 16;
  *reinterpret_cast<uint4*>(_pb + 0) = make_uint4(_kd_p8(_s[0], _s[1], 0.0f, 0.0f), _kd_p8(0.0f, 0.0f, 0.0f, 0.0f), _kd_p8(0.0f, 0.0f, 0.0f, 0.0f), _kd_p8(0.0f, 0.0f, 0.0f, 0.0f));
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
                if ((_grp + 1) != 0) {
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_O_done_19:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
                        "@!_p bra _wait_O_done_19;\n"
                        "}\n"
                        :
                        : "r"((_kl_mbar_arena_base + 256u)),
                          "r"((_grp & 1))
                        : "memory");
                    if (_any) {
                        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                        { const int _a = _tmem_O_acc + 0 + _tcol;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];" : "=f"(_s[0]), "=f"(_s[1]), "=f"(_s[2]), "=f"(_s[3]), "=f"(_s[4]), "=f"(_s[5]), "=f"(_s[6]), "=f"(_s[7]), "=f"(_s[8]), "=f"(_s[9]), "=f"(_s[10]), "=f"(_s[11]), "=f"(_s[12]), "=f"(_s[13]), "=f"(_s[14]), "=f"(_s[15]) : "r"(_a + 0));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  #pragma unroll
  for (int _c = 0; _c < 2; ++_c) _s[_c] *= red[((1) * 7 + 6) * 16 + 0 + _c];
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%8], {%0, %1, %2, %3, %4, %5, %6, %7};" : : "f"(_s[0]), "f"(_s[1]), "f"(_s[2]), "f"(_s[3]), "f"(_s[4]), "f"(_s[5]), "f"(_s[6]), "f"(_s[7]), "r"(_a + 0) : "memory");
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%8], {%0, %1, %2, %3, %4, %5, %6, %7};" : : "f"(_s[8]), "f"(_s[9]), "f"(_s[10]), "f"(_s[11]), "f"(_s[12]), "f"(_s[13]), "f"(_s[14]), "f"(_s[15]), "r"(_a + 8) : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
                    }
                }
                asm volatile(
                    "{\n"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 232u))
                    : "memory");
            }
        }
        asm volatile(
            "{\n"
            ".reg .pred _p;\n"
            "_wait_O_all_20:\n"
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1, 0x989680;\n"
            "@!_p bra _wait_O_all_20;\n"
            "}\n"
            :
            : "r"((_kl_mbar_arena_base + 272u)),
              "r"(0)
            : "memory");
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        { const int _a = _tmem_O_acc + 0 + _tcol;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];" : "=f"(_s[0]), "=f"(_s[1]), "=f"(_s[2]), "=f"(_s[3]), "=f"(_s[4]), "=f"(_s[5]), "=f"(_s[6]), "=f"(_s[7]), "=f"(_s[8]), "=f"(_s[9]), "=f"(_s[10]), "=f"(_s[11]), "=f"(_s[12]), "=f"(_s[13]), "=f"(_s[14]), "=f"(_s[15]) : "r"(_a + 0));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  #pragma unroll
  for (int _c = 0; _c < 2; ++_c) reinterpret_cast<float*>(k8_raw)[(0 + _c) * 128 + _r] = _s[_c];
  #pragma unroll
  for (int _c = 0; _c < 2; ++_c) { float _l = l_c[_c];
    #pragma unroll
    for (int _o = 16; _o > 0; _o >>= 1) _l += __shfl_xor_sync(0xffffffffu, _l, _o);
    l_c[_c] = _l; }
  asm volatile("bar.sync 12, 128;" ::: "memory");
  if (_lane == 0) {
    #pragma unroll
    for (int _c = 0; _c < 2; ++_c) red[((0) * 7 + _wq) * 16 + 0 + _c] = l_c[_c]; }
  asm volatile("bar.sync 12, 128;" ::: "memory");
  if (_r >= 0 && _r < 2) { fin_ml[_r] = _m_own; fin_ml[16 + _r] = red[((0) * 7 + 0) * 16 + _r] + red[((0) * 7 + 1) * 16 + _r] + red[((0) * 7 + 2) * 16 + _r] + red[((0) * 7 + 3) * 16 + _r]; } }
    }
    // tmem dealloc: S
    __syncthreads();
    if ((_kd_warp_idx == 1)) {
        asm volatile(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
            :
            : "r"(_tmem_S), "r"(64)
            : "memory");
    }
    // tmem dealloc: O_acc
    __syncthreads();
    if ((_kd_warp_idx == 1)) {
        asm volatile(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
            :
            : "r"(_tmem_O_acc), "r"(32)
            : "memory");
    }
    asm volatile(
        "barrier.cluster.arrive.release.aligned;\n"
        ::: "memory");
    asm volatile(
        "barrier.cluster.wait.acquire.aligned;\n"
        ::: "memory");
    if (_split == 1) {
  const float4* _part = reinterpret_cast<const float4*>(k8_raw);
  uint32_t _dst; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(_dst) : "r"((uint32_t)__cvta_generic_to_shared(v8_raw)), "r"(0u));
  for (int _i = _tid; _i < 64; _i += 256) { const float4 _v = _part[_i];
    asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(_dst + 16u * (uint32_t)_i), "f"(_v.x), "f"(_v.y), "f"(_v.z), "f"(_v.w) : "memory"); }
  if (_tid == 0 || _tid == 1 || _tid == 16 || _tid == 17) { const float _v = fin_ml[_tid];
    asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(_dst + 4u * (uint32_t)(256 + _tid)), "f"(_v) : "memory"); }
}
    asm volatile(
        "barrier.cluster.arrive.release.aligned;\n"
        ::: "memory");
    asm volatile(
        "barrier.cluster.wait.acquire.aligned;\n"
        ::: "memory");
    if (_split == 0) {
  const float* _own = reinterpret_cast<const float*>(k8_raw); const float* _peer = reinterpret_cast<const float*>(v8_raw);
  if (_tid < 2) { const float _m0 = fin_ml[_tid], _l0 = fin_ml[16 + _tid], _m1 = _peer[256 + _tid], _l1 = _peer[272 + _tid];
    const float _M = fmaxf(_m0, _m1);
    const float _w0 = (_m0 == -3.4028234663852886e+38f) ? 0.0f : exp2f(_m0 - _M); const float _w1 = (_m1 == -3.4028234663852886e+38f) ? 0.0f : exp2f(_m1 - _M);
    const float _f = _v_scale * 0.00390625f / (_w0 * _l0 + _w1 * _l1);
    fin_ml[_tid] = _w0 * _f; fin_ml[16 + _tid] = _w1 * _f; }
  __syncthreads();
  for (int _i = _tid; _i < 256; _i += 256) { const int _c = _i / 128, _d = _i % 128;
    O_out[((_c / 2) * 16 + _pair * 2 + (_c % 2)) * 128 + _d] = __float2half(fmaf(fin_ml[_c], _own[_i], fin_ml[16 + _c] * _peer[_i])); }
}
}

extern "C" int launch_decode_attention(void* Q_in, void* K_cache, void* V_cache, void* O_out, void* cu_kv_seq_lens, void* workspace, void* counters, void* k_scale, void* v_scale, void* stream) {
    CUtensorMap tma_K_cache;
    {
        uint64_t globalDim[3]     = {(uint64_t)64, (uint64_t)26624, (uint64_t)128 / 64};
        uint64_t globalStrides[2] = {(uint64_t)128 * sizeof(half), 128};
        uint32_t boxDim[3]        = {64, 64, 128 / 64};
        uint32_t elemStrides[3]   = {1, 1, 1};
        CUresult _tma_status = cuTensorMapEncodeTiled(
            &tma_K_cache,
            CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
            3, (void*)K_cache, globalDim, globalStrides, boxDim, elemStrides,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_NONE,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA);
        if (_tma_status != CUDA_SUCCESS) return (int)_tma_status;
    }
    CUtensorMap tma_V_cache;
    {
        uint64_t globalDim[3]     = {(uint64_t)64, (uint64_t)26624, (uint64_t)128 / 64};
        uint64_t globalStrides[2] = {(uint64_t)128 * sizeof(half), 128};
        uint32_t boxDim[3]        = {64, 64, 128 / 64};
        uint32_t elemStrides[3]   = {1, 1, 1};
        CUresult _tma_status = cuTensorMapEncodeTiled(
            &tma_V_cache,
            CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
            3, (void*)V_cache, globalDim, globalStrides, boxDim, elemStrides,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_NONE,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA);
        if (_tma_status != CUDA_SUCCESS) return (int)_tma_status;
    }
    cudaFuncSetAttribute(decode_attention, cudaFuncAttributeMaxDynamicSharedMemorySize, 205080);
    cudaFuncSetAttribute(decode_attention, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t _config = {};
    _config.gridDim = dim3(2, 8);
    _config.blockDim = dim3(256);
    _config.dynamicSmemBytes = 205080;
    _config.stream = (cudaStream_t)stream;
    cudaLaunchAttribute _attrs[1];
    _attrs[0].id = cudaLaunchAttributeClusterDimension;
    _attrs[0].val.clusterDim = {2, 1, 1};
    _config.attrs = _attrs;
    _config.numAttrs = 1;
    auto _err = cudaLaunchKernelEx(&_config, decode_attention, (const half*)Q_in, tma_K_cache, tma_V_cache, (half*)O_out, (const int*)cu_kv_seq_lens, (float*)workspace, (int*)counters, (const float*)k_scale, (const float*)v_scale);
    return (int)_err;
}

extern "C" int load_decode_attention(void) {
    cudaFuncAttributes attributes;
    return (int)cudaFuncGetAttributes(&attributes, decode_attention);
}
