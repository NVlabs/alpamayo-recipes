// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Causal self-attention of a prompt's rows, in work items of one query tile (256 rows) and one head.
// The blocks run the first `items` of the 208 work items (the launch's last argument; 208 is all of them). The list
// starts with the last query tile's 16 heads, so 16 x n items are the last n query tiles of 256 rows: for a caller
// that reads the output of the last rows only (a prompt's last layer). An item's rows are the same bits however many
// items run; the output of the other query tiles is not written.
// With fewer items than 20 the grid is that many blocks.
// The launch's output_reciprocal argument is not an address: it holds the bits of an fp32 value in its low four bytes.
// How the work is laid out:
// 1. Persistent. 20 blocks each run a list of the 208 work items (13 query tiles of 256 rows x 16 heads) instead of one block
//    per item: a block keeps its tensor memory and its barriers, and every role (the two softmax groups, the correction, the
//    loader, the products, the output store) loops over the block's items. The items are dealt largest first, back and forth
//    over the blocks, so every block gets the same number of key tiles within 2. Before an item's queries are loaded, the loader
//    waits for the last score products of the item before, which still read the query buffer; everything else an item shares
//    with the next (tensor memory, staging buffers) is already ordered by the roles' barriers and by each role's own order.
// 2. Queries are already rotated with RoPE in prefill/qkv.cu and double-buffered in shared memory (q_smem[2]), so the
//    loader prefetches the next item's queries while the current item's last tiles finish.
// 3. No score MMA, softmax, or value MMA work on the last key tile for the first softmax group: the group covers the
//    first 128 queries of an item's 256, and the item's last key tile starts after every one of them, so S0/O0 and
//    Softmax0 skip that tile completely and commit O0 after the penultimate key tile.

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

__device__ __forceinline__ uint64_t _kx_smem_desc_swz_128b_lbo16384_sbo1024(uint32_t addr) {
    uint64_t desc = 0;
    desc |= ((uint64_t)(addr >> 4)) & 0x3FFF;           // bits [0:13] base
    desc |= ((uint64_t)(16384 >> 4) & 0x3FFF) << 16;    // bits [16:29] LBO
    desc |= ((uint64_t)(1024 >> 4) & 0x3FFF) << 32;    // bits [32:45] SBO
    desc |= (1ULL << 46);                                // bits [46:48] base mode
    desc |= ((uint64_t)2) << 61;               // bits [61:63] swz=128B
    return desc;  // LBO=16384, SBO=1024, swz=128B
}

namespace kl {
namespace cvt {
__device__ __forceinline__ unsigned int e4m3x4_f32(float k0, float k1, float k2, float k3) {
    // byte 0 = k0 .. byte 3 = k3: cvt.rn.satfinite.e4m3x2.f32 d, a, b puts a in the upper byte of d
    unsigned short lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(k1), "f"(k0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(k3), "f"(k2));
    return ((unsigned int)hi << 16) | (unsigned int)lo;
}
}  // namespace cvt
}  // namespace kl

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

namespace kl {
namespace f32x2 {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ float2 add(float2 a, float2 b) {
    float2 r;
    asm("{ .reg .b64 _pa, _pb, _pr;"
        " mov.b64 _pa, {%2, %3};"
        " mov.b64 _pb, {%4, %5};"
        " add.rn.f32x2 _pr, _pa, _pb;"
        " mov.b64 {%0, %1}, _pr; }"
        : "=f"(r.x), "=f"(r.y)
        : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
    return r;
}
#else
__device__ __forceinline__ float2 add(float2 a, float2 b)
    { return make_float2(a.x + b.x, a.y + b.y); }
#endif
}  // namespace f32x2
}  // namespace kl

namespace kl {
namespace f32x2 {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ float2 fma(float2 a, float2 b, float2 c) {
    float2 r;
    asm("{ .reg .b64 _pa, _pb, _pc, _pr;"
        " mov.b64 _pa, {%2, %3};"
        " mov.b64 _pb, {%4, %5};"
        " mov.b64 _pc, {%6, %7};"
        " fma.rn.f32x2 _pr, _pa, _pb, _pc;"
        " mov.b64 {%0, %1}, _pr; }"
        : "=f"(r.x), "=f"(r.y)
        : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y),
          "f"(c.x), "f"(c.y));
    return r;
}
#else
__device__ __forceinline__ float2 fma(float2 a, float2 b, float2 c)
    { return make_float2(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y)); }
#endif
}  // namespace f32x2
}  // namespace kl

namespace kl {
namespace f32x2 {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ float2 mul(float2 a, float2 b) {
    float2 r;
    asm("{ .reg .b64 _pa, _pb, _pr;"
        " mov.b64 _pa, {%2, %3};"
        " mov.b64 _pb, {%4, %5};"
        " mul.rn.f32x2 _pr, _pa, _pb;"
        " mov.b64 {%0, %1}, _pr; }"
        : "=f"(r.x), "=f"(r.y)
        : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
    return r;
}
#else
__device__ __forceinline__ float2 mul(float2 a, float2 b)
    { return make_float2(a.x * b.x, a.y * b.y); }
#endif
}  // namespace f32x2
}  // namespace kl
__global__ void __launch_bounds__(512, 1) prefill_attention(const __grid_constant__ CUtensorMap tma_Q, const __grid_constant__ CUtensorMap tma_KV, const __grid_constant__ CUtensorMap tma_V, const float* __restrict__ rope_cos_sin, const __grid_constant__ CUtensorMap tma_O, float* __restrict__ lse, float output_reciprocal, int items) {
    const int _kd_warp_idx = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
    const int _kd_warp_group_idx = _kd_warp_idx / 4;
    const int _blocks = (int)gridDim.x, _block = (int)blockIdx.x;
    int _qt = 0, _head = 0;                                     // the work item: its query tile (256 rows) and head
    extern __shared__ __align__(1024) char _smem_pool[];
    const uint32_t _kl_mbar_arena_base = (uint32_t)__cvta_generic_to_shared(_smem_pool + 165888);
    __nv_fp8_e4m3* q_smem = (__nv_fp8_e4m3*)(_smem_pool + 0);
    __nv_fp8_e4m3* k_raw = (__nv_fp8_e4m3*)(_smem_pool + 65536);
    __nv_fp8_e4m3* v_raw = (__nv_fp8_e4m3*)(_smem_pool + 98304);
    __nv_fp8_e4m3* v_smem = reinterpret_cast<__nv_fp8_e4m3*>(v_raw);  // alias view
    // tmem alloc: S (256 cols, cta_group::1)
    uint32_t* _tmem_S_smem = (uint32_t*)(_smem_pool + 166080);
    if ((_kd_warp_idx == 9)) {
        uint32_t _sa = (uint32_t)__cvta_generic_to_shared(&_tmem_S_smem[0]);
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
            :
            : "r"(_sa), "r"(256)
            : "memory");
    }
    __syncthreads();
    uint32_t _tmem_S = _tmem_S_smem[0];
    // tmem alloc: O_acc (256 cols, cta_group::1)
    uint32_t* _tmem_O_acc_smem = (uint32_t*)(_smem_pool + 166084);
    if ((_kd_warp_idx == 9)) {
        uint32_t _sa = (uint32_t)__cvta_generic_to_shared(&_tmem_O_acc_smem[0]);
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
            :
            : "r"(_sa), "r"(256)
            : "memory");
    }
    __syncthreads();
    uint32_t _tmem_O_acc = _tmem_O_acc_smem[0];
    float* sScale_0 = (float*)(_smem_pool + 131072);
    float* sScale_1 = (float*)(_smem_pool + 132096);
    __nv_fp8_e4m3* sO = (__nv_fp8_e4m3*)(_smem_pool + 133120);
    __nv_fp8_e4m3* sO_b = (__nv_fp8_e4m3*)(_smem_pool + 149504);
    if (_kd_warp_idx == 0 && kl::elect_one()) {
        // 0, 1: Q_full_bar[0..1] (2 TMA loads each); 2, 23: Q_empty_bar[0..1] (1 MMA commit each)
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (0 + _s))),
                   "r"(2));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
            :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * 2)),
               "r"(1));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
            :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * 23)),
               "r"(1));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (3 + _s))),
                   "r"(1));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (5 + _s))),
                   "r"(1));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (7 + _s))),
                   "r"(1));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (9 + _s))),
                   "r"(4));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (11 + _s))),
                   "r"(8));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (13 + _s))),
                   "r"(1));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (15 + _s))),
                   "r"(1));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (17 + _s))),
                   "r"(4));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (19 + _s))),
                   "r"(1));
        for (int _s = 0; _s < 2; _s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                :: "r"(_kl_mbar_arena_base + (uint32_t)(8 * (21 + _s))),
                   "r"(1));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    uint32_t _phase_Q_full_bar_0 = 0;
    uint32_t _phase_Q_full_bar_1 = 0;
    uint32_t _phase_Q_empty_bar_0 = 0;
    uint32_t _phase_Q_empty_bar_1 = 1;
    uint32_t _phase_K_full_bar_0 = 0;
    uint32_t _phase_K_full_bar_1 = 0;
    uint32_t _phase_V_full_bar_0 = 0;
    uint32_t _phase_V_full_bar_1 = 0;
    uint32_t _phase_S_full_bar_0 = 0;
    uint32_t _phase_S_full_bar_1 = 0;
    uint32_t _phase_sm_stats_bar_0 = 0;
    uint32_t _phase_sm_stats_bar_1 = 0;
    uint32_t _phase_P_full_bar_0 = 0;
    uint32_t _phase_P_full_bar_1 = 0;
    uint32_t _phase_K_empty_bar_0 = 1;
    uint32_t _phase_K_empty_bar_1 = 1;
    uint32_t _phase_V_empty_bar_0 = 1;
    uint32_t _phase_V_empty_bar_1 = 1;
    uint32_t _phase_O_smem_full_bar_0 = 0;
    uint32_t _phase_O_smem_full_bar_1 = 0;
    uint32_t _phase_O_smem_empty_bar_0 = 1;
    uint32_t _phase_O_smem_empty_bar_1 = 1;
    uint32_t _phase_O_acc_bar_0 = 0;
    uint32_t _phase_O_acc_bar_1 = 0;
    __syncthreads();
    // warp_group(warps=[0, 1, 2, 3], maxnreg=192)
    if ((_kd_warp_group_idx) == 0) {
        asm volatile(
            "{\n"
            "setmaxnreg.inc.sync.aligned.u32 192;\n"
            "}\n"
            :
            :
            : "memory");
        // warp_role(softmax, warps=[0, 1, 2, 3])
        // tmem distributed preamble
        int _kd_lane_id = threadIdx.x % 32;
        int _kd_tmem_row = (threadIdx.x / 32 % 4) * 32 + _kd_lane_id;
        int _kd_tmem_addr_slab = (threadIdx.x / 32 % 4) * 32;
        int _kd_tmem_col_base_raw = _kd_tmem_addr_slab << 16;
        int _kd_tmem_col_base = __shfl_sync(0xffffffffu, _kd_tmem_col_base_raw, 0);
        // mbarrier address cache
        uint32_t _bar_S_full_0 = (_kl_mbar_arena_base + 56u);
        uint32_t _bar_sm_stats_0 = (_kl_mbar_arena_base + 72u);
        uint32_t _bar_P_full_0 = (_kl_mbar_arena_base + 88u);
        for (int _slot = 0; ; ++_slot) {                  // this block's work items: the same list in every role
            const int _item = _slot * _blocks + ((_slot & 1) ? _blocks - 1 - _block : _block);
            if (_item >= items) break;
            _qt = 12 - _item / 16; _head = _item % 16;
            float m_i_0;
            m_i_0 = -1e+30f;
            float l_i_0;
            l_i_0 = 0.0f;
            const int _nkv_g0 = (((((_qt + 1) * 256) + 127) / 128) < 26) ? ((((_qt + 1) * 256) + 127) / 128) : 26;
            for (int _kv = 0; _kv < _nkv_g0 - 1; _kv += 1) {
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_S_full_bar_1:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                    "@!_p bra _wait_S_full_bar_1;\n"
                    "}\n"
                    :
                    : "r"(_bar_S_full_0),
                      "r"(_phase_S_full_bar_0)
                    : "memory");
                _phase_S_full_bar_0 ^= 1;
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                {                             // every tile but the block's last
                float _g0_s[128];
                // tmem load + row max: _g0_s, _g0_m_ij <- S[row=_kd_tmem_row, cols=0..128]
                float __g0_m_ij_red[4];
                #pragma unroll
                for (int _tc = 0; _tc < 128; _tc += 32) {
                    int _rd_addr = _tmem_S + _kd_tmem_col_base + (0) + _tc;
                    asm volatile(
                        "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];\n"
                        : "=f"(_g0_s[_tc + 0]), "=f"(_g0_s[_tc + 1]), "=f"(_g0_s[_tc + 2]), "=f"(_g0_s[_tc + 3]),
                          "=f"(_g0_s[_tc + 4]), "=f"(_g0_s[_tc + 5]), "=f"(_g0_s[_tc + 6]), "=f"(_g0_s[_tc + 7]), "=f"(_g0_s[_tc + 8]), "=f"(_g0_s[_tc + 9]), "=f"(_g0_s[_tc + 10]), "=f"(_g0_s[_tc + 11]), "=f"(_g0_s[_tc + 12]), "=f"(_g0_s[_tc + 13]), "=f"(_g0_s[_tc + 14]), "=f"(_g0_s[_tc + 15]), "=f"(_g0_s[_tc + 16]), "=f"(_g0_s[_tc + 17]), "=f"(_g0_s[_tc + 18]), "=f"(_g0_s[_tc + 19]), "=f"(_g0_s[_tc + 20]), "=f"(_g0_s[_tc + 21]), "=f"(_g0_s[_tc + 22]), "=f"(_g0_s[_tc + 23]), "=f"(_g0_s[_tc + 24]), "=f"(_g0_s[_tc + 25]), "=f"(_g0_s[_tc + 26]), "=f"(_g0_s[_tc + 27]), "=f"(_g0_s[_tc + 28]), "=f"(_g0_s[_tc + 29]), "=f"(_g0_s[_tc + 30]), "=f"(_g0_s[_tc + 31]), "=f"(__g0_m_ij_red[_tc / 32])
                        : "r"(_rd_addr));
                }
                asm volatile(
                    "tcgen05.wait::ld.sync.aligned;\n"
                    ::: "memory");
                float _g0_m_ij = fmaxf(fmaxf(__g0_m_ij_red[0], __g0_m_ij_red[1]), fmaxf(__g0_m_ij_red[2], __g0_m_ij_red[3]));
                if (((((_kv * 128) + 127) - 1) >= (_qt * 256))) {
                    // causal mask (per-thread row)
                    #pragma unroll
                    for (int _j = 0; _j < 128; _j++) {
                        if (!((_j < (_kd_tmem_row + (((_qt * 256) - (_kv * 128)) + 1))))) _g0_s[_j] = (-INFINITY);
                    }
                    // 4-way parallel reduce (max, 128 elems → 4 partials × 32 deep)
                    float _g0_m_ij_p0 = -INFINITY;
                    float _g0_m_ij_p1 = -INFINITY;
                    float _g0_m_ij_p2 = -INFINITY;
                    float _g0_m_ij_p3 = -INFINITY;
                    #pragma unroll
                    for (int _ri = 0; _ri < 128; _ri += 4) {
                        _g0_m_ij_p0 = fmaxf(_g0_m_ij_p0, _g0_s[_ri + 0]);
                        _g0_m_ij_p1 = fmaxf(_g0_m_ij_p1, _g0_s[_ri + 1]);
                        _g0_m_ij_p2 = fmaxf(_g0_m_ij_p2, _g0_s[_ri + 2]);
                        _g0_m_ij_p3 = fmaxf(_g0_m_ij_p3, _g0_s[_ri + 3]);
                    }
                    _g0_m_ij = fmaxf(fmaxf(_g0_m_ij_p0, _g0_m_ij_p1), fmaxf(_g0_m_ij_p2, _g0_m_ij_p3));
                }
                _g0_m_ij = _g0_m_ij * 0.00012452874103964715f;
                float _g0_m_new;
                _g0_m_new = ((_g0_m_ij) > (m_i_0) + 0.8073549220576041f ? (_g0_m_ij) : (m_i_0));
                float _g0_alpha;
                _g0_alpha = m_i_0 - _g0_m_new;
                if (_g0_alpha == 0.0f) {
                    _g0_alpha = 1.0f;
                } else {
                    asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_g0_alpha));
                }
                sScale_0[((_kv & 1)) * (128) + _kd_tmem_row] = _g0_alpha;
                __syncwarp();
                const bool _kx_issue_leader_338 = kl::elect_one();
                if (_kx_issue_leader_338) {
                    asm volatile(
                        "{\n"
                        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                        "}\n"
                        :
                        : "r"(_bar_sm_stats_0)
                        : "memory");
                }
                float _g0_m_neg;
                _g0_m_neg = _g0_m_new * -1.0f;
                _g0_m_neg = _g0_m_neg + 8.0f;
                float _g0_ps0 = 0.0f, _g0_ps1 = 0.0f, _g0_ps2 = 0.0f, _g0_ps3 = 0.0f;
                float _g0_ps4 = 0.0f, _g0_ps5 = 0.0f, _g0_ps6 = 0.0f, _g0_ps7 = 0.0f;
                #pragma unroll
                for (int _tc = 0; _tc < 32; _tc += 8) {
                    const int _base = 4 * _tc;
                    unsigned int _p8[8];
                    #pragma unroll
                    for (int _k = 0; _k < 32; _k += 8) {
                        float _e0 = fmaf(0.00012452874103964715f, _g0_s[_base + _k + 0], _g0_m_neg);
                        float _e1 = fmaf(0.00012452874103964715f, _g0_s[_base + _k + 1], _g0_m_neg);
                        float _e2 = fmaf(0.00012452874103964715f, _g0_s[_base + _k + 2], _g0_m_neg);
                        float _e3 = fmaf(0.00012452874103964715f, _g0_s[_base + _k + 3], _g0_m_neg);
                        float _e4 = fmaf(0.00012452874103964715f, _g0_s[_base + _k + 4], _g0_m_neg);
                        float _e5 = fmaf(0.00012452874103964715f, _g0_s[_base + _k + 5], _g0_m_neg);
                        float _e6 = fmaf(0.00012452874103964715f, _g0_s[_base + _k + 6], _g0_m_neg);
                        float _e7 = fmaf(0.00012452874103964715f, _g0_s[_base + _k + 7], _g0_m_neg);
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_e0));
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_e1));
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_e2));
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_e3));
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_e4));
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_e5));
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_e6));
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_e7));
                        _g0_ps0 = __fadd_rn(_g0_ps0, _e0);
                        _g0_ps1 = __fadd_rn(_g0_ps1, _e1);
                        _g0_ps2 = __fadd_rn(_g0_ps2, _e2);
                        _g0_ps3 = __fadd_rn(_g0_ps3, _e3);
                        _g0_ps4 = __fadd_rn(_g0_ps4, _e4);
                        _g0_ps5 = __fadd_rn(_g0_ps5, _e5);
                        _g0_ps6 = __fadd_rn(_g0_ps6, _e6);
                        _g0_ps7 = __fadd_rn(_g0_ps7, _e7);
                        _p8[(_k >> 2) + 0] = kl::cvt::e4m3x4_f32(_e0, _e1, _e2, _e3);
                        _p8[(_k >> 2) + 1] = kl::cvt::e4m3x4_f32(_e4, _e5, _e6, _e7);
                    }
                    int _wr_addr = _tmem_S + _kd_tmem_col_base + (0) + _tc;
                    asm volatile(
                        "{\n"
                        "tcgen05.st.sync.aligned.32x32b.x8.b32 [%8], {%0, %1, %2, %3, %4, %5, %6, %7};\n"
                        "}\n"
                        :
                        : "r"(_p8[0]), "r"(_p8[1]), "r"(_p8[2]), "r"(_p8[3]),
                          "r"(_p8[4]), "r"(_p8[5]), "r"(_p8[6]), "r"(_p8[7]),
                          "r"(_wr_addr)
                        : "memory");
                }
                m_i_0 = _g0_m_new;
                asm volatile(
                    "{\n"
                    "tcgen05.wait::st.sync.aligned;\n"
                    "tcgen05.fence::before_thread_sync;\n"
                    "}\n"
                    :
                    :
                    : "memory");
                const bool _kx_issue_leader_340 = kl::elect_one();
                if (_kx_issue_leader_340) {
                    asm volatile(
                        "{\n"
                        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                        "}\n"
                        :
                        : "r"(_bar_P_full_0)
                        : "memory");
                }
                float _g0_p_sum = __fadd_rn(
                    __fadd_rn(__fadd_rn(_g0_ps0, _g0_ps2), __fadd_rn(_g0_ps4, _g0_ps6)),
                    __fadd_rn(__fadd_rn(_g0_ps1, _g0_ps3), __fadd_rn(_g0_ps5, _g0_ps7)));
                l_i_0 = fmaf(_g0_alpha, l_i_0, _g0_p_sum);
                }
            }
            asm volatile(
                "{\n"
                ".reg .pred _p;\n"
                "_wait_O_acc_bar_2:\n"
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                "@!_p bra _wait_O_acc_bar_2;\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + 168u)),
                  "r"(_phase_O_acc_bar_0)
                : "memory");
            _phase_O_acc_bar_0 ^= 1;
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            float _sm_epi_0_inv_l;
            _sm_epi_0_inv_l = __frcp_rn(l_i_0);
            _sm_epi_0_inv_l = _sm_epi_0_inv_l * 0.0625f;
            asm volatile(
                "{\n"
                ".reg .pred _p;\n"
                "_wait_O_smem_empty_bar_3:\n"
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                "@!_p bra _wait_O_smem_empty_bar_3;\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + 152u)),
                  "r"(_phase_O_smem_empty_bar_0)
                : "memory");
            _phase_O_smem_empty_bar_0 ^= 1;
            float _sm_epi_0_0_o[64];
            // tmem load: _sm_epi_0_0_o ← O_acc[row=_kd_tmem_row, cols=0..64]
            #pragma unroll
            for (int _tc = 0; _tc < 64; _tc += 32) {
                int _rd_addr = _tmem_O_acc + _kd_tmem_col_base + (0) + _tc;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                    : "=f"(_sm_epi_0_0_o[_tc + 0]), "=f"(_sm_epi_0_0_o[_tc + 1]), "=f"(_sm_epi_0_0_o[_tc + 2]), "=f"(_sm_epi_0_0_o[_tc + 3]),
                      "=f"(_sm_epi_0_0_o[_tc + 4]), "=f"(_sm_epi_0_0_o[_tc + 5]), "=f"(_sm_epi_0_0_o[_tc + 6]), "=f"(_sm_epi_0_0_o[_tc + 7]), "=f"(_sm_epi_0_0_o[_tc + 8]), "=f"(_sm_epi_0_0_o[_tc + 9]), "=f"(_sm_epi_0_0_o[_tc + 10]), "=f"(_sm_epi_0_0_o[_tc + 11]), "=f"(_sm_epi_0_0_o[_tc + 12]), "=f"(_sm_epi_0_0_o[_tc + 13]), "=f"(_sm_epi_0_0_o[_tc + 14]), "=f"(_sm_epi_0_0_o[_tc + 15]), "=f"(_sm_epi_0_0_o[_tc + 16]), "=f"(_sm_epi_0_0_o[_tc + 17]), "=f"(_sm_epi_0_0_o[_tc + 18]), "=f"(_sm_epi_0_0_o[_tc + 19]), "=f"(_sm_epi_0_0_o[_tc + 20]), "=f"(_sm_epi_0_0_o[_tc + 21]), "=f"(_sm_epi_0_0_o[_tc + 22]), "=f"(_sm_epi_0_0_o[_tc + 23]), "=f"(_sm_epi_0_0_o[_tc + 24]), "=f"(_sm_epi_0_0_o[_tc + 25]), "=f"(_sm_epi_0_0_o[_tc + 26]), "=f"(_sm_epi_0_0_o[_tc + 27]), "=f"(_sm_epi_0_0_o[_tc + 28]), "=f"(_sm_epi_0_0_o[_tc + 29]), "=f"(_sm_epi_0_0_o[_tc + 30]), "=f"(_sm_epi_0_0_o[_tc + 31])
                    : "r"(_rd_addr));
            }
            asm volatile(
                "tcgen05.wait::ld.sync.aligned;\n"
                ::: "memory");
            #pragma unroll
            for (int _i = 0; _i < 64; _i++) {
                _sm_epi_0_0_o[_i] = _sm_epi_0_0_o[_i] * _sm_epi_0_inv_l;
                _sm_epi_0_0_o[_i] = _sm_epi_0_0_o[_i] * output_reciprocal;
            }
            __align__(16) __nv_fp8_e4m3 _sm_epi_0_0_o8[64];
            // quantize: _sm_epi_0_0_o8 = fp8_e4m3(_sm_epi_0_0_o) [x4 words]
            #pragma unroll
            for (int _i = 0; _i < 64; _i += 4) {
                __nv_fp8x2_storage_t _q2_0 = __nv_cvt_float2_to_fp8x2(make_float2((float)_sm_epi_0_0_o[_i + 0], (float)_sm_epi_0_0_o[_i + 1]), __NV_SATFINITE, __NV_E4M3);
                __nv_fp8x2_storage_t _q2_1 = __nv_cvt_float2_to_fp8x2(make_float2((float)_sm_epi_0_0_o[_i + 2], (float)_sm_epi_0_0_o[_i + 3]), __NV_SATFINITE, __NV_E4M3);
                *reinterpret_cast<uint32_t*>(&_sm_epi_0_0_o8[_i]) = (uint32_t)_q2_0 | ((uint32_t)_q2_1 << 16);
            }
            // smem store (swizzled fp8x16): sO[_kd_tmem_row] ← _sm_epi_0_0_o8
            #pragma unroll
            for (int _sc = 0; _sc < 64; _sc += 16) {
                int _byte = (0 + _kd_tmem_row) * 128 + (0 + _sc);
                int _swz = (int)((((((uint32_t)__cvta_generic_to_shared(sO)) + ((uint32_t)(_byte))) ^ (((((uint32_t)__cvta_generic_to_shared(sO)) + ((uint32_t)(_byte))) & 896) >> 3)) - ((uint32_t)__cvta_generic_to_shared(sO))));
                *reinterpret_cast<uint4*>(&sO[_swz]) = *reinterpret_cast<const uint4*>(&_sm_epi_0_0_o8[_sc]);
            }
            asm volatile(
                "fence.proxy.async.shared::cta;\n"
                ::: "memory");
            __syncwarp();
            const bool _kx_issue_leader_342 = kl::elect_one();
            if (_kx_issue_leader_342) {
                asm volatile(
                    "{\n"
                    "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 136u))
                    : "memory");
            }
            asm volatile(
                "{\n"
                ".reg .pred _p;\n"
                "_wait_O_smem_empty_bar_4:\n"
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                "@!_p bra _wait_O_smem_empty_bar_4;\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + 152u)),
                  "r"(_phase_O_smem_empty_bar_0)
                : "memory");
            _phase_O_smem_empty_bar_0 ^= 1;
            float _sm_epi_0_1_o[64];
            // tmem load: _sm_epi_0_1_o ← O_acc[row=_kd_tmem_row, cols=64..128]
            #pragma unroll
            for (int _tc = 0; _tc < 64; _tc += 32) {
                int _rd_addr = _tmem_O_acc + _kd_tmem_col_base + (64) + _tc;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                    : "=f"(_sm_epi_0_1_o[_tc + 0]), "=f"(_sm_epi_0_1_o[_tc + 1]), "=f"(_sm_epi_0_1_o[_tc + 2]), "=f"(_sm_epi_0_1_o[_tc + 3]),
                      "=f"(_sm_epi_0_1_o[_tc + 4]), "=f"(_sm_epi_0_1_o[_tc + 5]), "=f"(_sm_epi_0_1_o[_tc + 6]), "=f"(_sm_epi_0_1_o[_tc + 7]), "=f"(_sm_epi_0_1_o[_tc + 8]), "=f"(_sm_epi_0_1_o[_tc + 9]), "=f"(_sm_epi_0_1_o[_tc + 10]), "=f"(_sm_epi_0_1_o[_tc + 11]), "=f"(_sm_epi_0_1_o[_tc + 12]), "=f"(_sm_epi_0_1_o[_tc + 13]), "=f"(_sm_epi_0_1_o[_tc + 14]), "=f"(_sm_epi_0_1_o[_tc + 15]), "=f"(_sm_epi_0_1_o[_tc + 16]), "=f"(_sm_epi_0_1_o[_tc + 17]), "=f"(_sm_epi_0_1_o[_tc + 18]), "=f"(_sm_epi_0_1_o[_tc + 19]), "=f"(_sm_epi_0_1_o[_tc + 20]), "=f"(_sm_epi_0_1_o[_tc + 21]), "=f"(_sm_epi_0_1_o[_tc + 22]), "=f"(_sm_epi_0_1_o[_tc + 23]), "=f"(_sm_epi_0_1_o[_tc + 24]), "=f"(_sm_epi_0_1_o[_tc + 25]), "=f"(_sm_epi_0_1_o[_tc + 26]), "=f"(_sm_epi_0_1_o[_tc + 27]), "=f"(_sm_epi_0_1_o[_tc + 28]), "=f"(_sm_epi_0_1_o[_tc + 29]), "=f"(_sm_epi_0_1_o[_tc + 30]), "=f"(_sm_epi_0_1_o[_tc + 31])
                    : "r"(_rd_addr));
            }
            asm volatile(
                "tcgen05.wait::ld.sync.aligned;\n"
                ::: "memory");
            #pragma unroll
            for (int _i = 0; _i < 64; _i++) {
                _sm_epi_0_1_o[_i] = _sm_epi_0_1_o[_i] * _sm_epi_0_inv_l;
                _sm_epi_0_1_o[_i] = _sm_epi_0_1_o[_i] * output_reciprocal;
            }
            __align__(16) __nv_fp8_e4m3 _sm_epi_0_1_o8[64];
            // quantize: _sm_epi_0_1_o8 = fp8_e4m3(_sm_epi_0_1_o) [x4 words]
            #pragma unroll
            for (int _i = 0; _i < 64; _i += 4) {
                __nv_fp8x2_storage_t _q2_0 = __nv_cvt_float2_to_fp8x2(make_float2((float)_sm_epi_0_1_o[_i + 0], (float)_sm_epi_0_1_o[_i + 1]), __NV_SATFINITE, __NV_E4M3);
                __nv_fp8x2_storage_t _q2_1 = __nv_cvt_float2_to_fp8x2(make_float2((float)_sm_epi_0_1_o[_i + 2], (float)_sm_epi_0_1_o[_i + 3]), __NV_SATFINITE, __NV_E4M3);
                *reinterpret_cast<uint32_t*>(&_sm_epi_0_1_o8[_i]) = (uint32_t)_q2_0 | ((uint32_t)_q2_1 << 16);
            }
            // smem store (swizzled fp8x16): sO[_kd_tmem_row] ← _sm_epi_0_1_o8
            #pragma unroll
            for (int _sc = 0; _sc < 64; _sc += 16) {
                int _byte = (0 + _kd_tmem_row) * 128 + (64 + _sc);
                int _swz = (int)((((((uint32_t)__cvta_generic_to_shared(sO)) + ((uint32_t)(_byte))) ^ (((((uint32_t)__cvta_generic_to_shared(sO)) + ((uint32_t)(_byte))) & 896) >> 3)) - ((uint32_t)__cvta_generic_to_shared(sO))));
                *reinterpret_cast<uint4*>(&sO[_swz]) = *reinterpret_cast<const uint4*>(&_sm_epi_0_1_o8[_sc]);
            }
            asm volatile(
                "fence.proxy.async.shared::cta;\n"
                ::: "memory");
            __syncwarp();
            const bool _kx_issue_leader_344 = kl::elect_one();
            if (_kx_issue_leader_344) {
                asm volatile(
                    "{\n"
                    "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 136u))
                    : "memory");
            }
            (void)lse;
        }
    }
    // warp_group(warps=[4, 5, 6, 7], maxnreg=192)
    else if ((_kd_warp_group_idx) == 1) {
        asm volatile(
            "{\n"
            "setmaxnreg.inc.sync.aligned.u32 192;\n"
            "}\n"
            :
            :
            : "memory");
        // warp_role(softmax, warps=[4, 5, 6, 7])
        // tmem distributed preamble
        int _kd_lane_id = threadIdx.x % 32;
        int _kd_tmem_row = (threadIdx.x / 32 % 4) * 32 + _kd_lane_id;
        int _kd_tmem_addr_slab = (threadIdx.x / 32 % 4) * 32;
        int _kd_tmem_col_base_raw = _kd_tmem_addr_slab << 16;
        int _kd_tmem_col_base = __shfl_sync(0xffffffffu, _kd_tmem_col_base_raw, 0);
        // mbarrier address cache
        uint32_t _bar_S_full_1 = (_kl_mbar_arena_base + 64u);
        uint32_t _bar_sm_stats_1 = (_kl_mbar_arena_base + 80u);
        uint32_t _bar_P_full_1 = (_kl_mbar_arena_base + 96u);
        for (int _slot = 0; ; ++_slot) {                  // this block's work items: the same list in every role
            const int _item = _slot * _blocks + ((_slot & 1) ? _blocks - 1 - _block : _block);
            if (_item >= items) break;
            _qt = 12 - _item / 16; _head = _item % 16;
            float m_i_1;
            m_i_1 = -1e+30f;
            float l_i_1;
            l_i_1 = 0.0f;
            for (int _kv = 0; _kv < ((((((_qt + 1) * 256) + 127) / 128) < 26) ? ((((_qt + 1) * 256) + 127) / 128) : 26); _kv += 1) {
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_S_full_bar_6:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                    "@!_p bra _wait_S_full_bar_6;\n"
                    "}\n"
                    :
                    : "r"(_bar_S_full_1),
                      "r"(_phase_S_full_bar_1)
                    : "memory");
                _phase_S_full_bar_1 ^= 1;
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                float _g1_s[128];
                // tmem load + row max: _g1_s, _g1_m_ij <- S[row=_kd_tmem_row, cols=128..256]
                float __g1_m_ij_red[4];
                #pragma unroll
                for (int _tc = 0; _tc < 128; _tc += 32) {
                    int _rd_addr = _tmem_S + _kd_tmem_col_base + (128) + _tc;
                    asm volatile(
                        "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];\n"
                        : "=f"(_g1_s[_tc + 0]), "=f"(_g1_s[_tc + 1]), "=f"(_g1_s[_tc + 2]), "=f"(_g1_s[_tc + 3]),
                          "=f"(_g1_s[_tc + 4]), "=f"(_g1_s[_tc + 5]), "=f"(_g1_s[_tc + 6]), "=f"(_g1_s[_tc + 7]), "=f"(_g1_s[_tc + 8]), "=f"(_g1_s[_tc + 9]), "=f"(_g1_s[_tc + 10]), "=f"(_g1_s[_tc + 11]), "=f"(_g1_s[_tc + 12]), "=f"(_g1_s[_tc + 13]), "=f"(_g1_s[_tc + 14]), "=f"(_g1_s[_tc + 15]), "=f"(_g1_s[_tc + 16]), "=f"(_g1_s[_tc + 17]), "=f"(_g1_s[_tc + 18]), "=f"(_g1_s[_tc + 19]), "=f"(_g1_s[_tc + 20]), "=f"(_g1_s[_tc + 21]), "=f"(_g1_s[_tc + 22]), "=f"(_g1_s[_tc + 23]), "=f"(_g1_s[_tc + 24]), "=f"(_g1_s[_tc + 25]), "=f"(_g1_s[_tc + 26]), "=f"(_g1_s[_tc + 27]), "=f"(_g1_s[_tc + 28]), "=f"(_g1_s[_tc + 29]), "=f"(_g1_s[_tc + 30]), "=f"(_g1_s[_tc + 31]), "=f"(__g1_m_ij_red[_tc / 32])
                        : "r"(_rd_addr));
                }
                asm volatile(
                    "tcgen05.wait::ld.sync.aligned;\n"
                    ::: "memory");
                float _g1_m_ij = fmaxf(fmaxf(__g1_m_ij_red[0], __g1_m_ij_red[1]), fmaxf(__g1_m_ij_red[2], __g1_m_ij_red[3]));
                if (((((_kv * 128) + 127) - 1) >= ((_qt * 256) + 128))) {
                    // causal mask (per-thread row)
                    #pragma unroll
                    for (int _j = 0; _j < 128; _j++) {
                        if (!((_j < (_kd_tmem_row + ((((_qt * 256) + 128) - (_kv * 128)) + 1))))) _g1_s[_j] = (-INFINITY);
                    }
                    // 4-way parallel reduce (max, 128 elems → 4 partials × 32 deep)
                    float _g1_m_ij_p0 = -INFINITY;
                    float _g1_m_ij_p1 = -INFINITY;
                    float _g1_m_ij_p2 = -INFINITY;
                    float _g1_m_ij_p3 = -INFINITY;
                    #pragma unroll
                    for (int _ri = 0; _ri < 128; _ri += 4) {
                        _g1_m_ij_p0 = fmaxf(_g1_m_ij_p0, _g1_s[_ri + 0]);
                        _g1_m_ij_p1 = fmaxf(_g1_m_ij_p1, _g1_s[_ri + 1]);
                        _g1_m_ij_p2 = fmaxf(_g1_m_ij_p2, _g1_s[_ri + 2]);
                        _g1_m_ij_p3 = fmaxf(_g1_m_ij_p3, _g1_s[_ri + 3]);
                    }
                    _g1_m_ij = fmaxf(fmaxf(_g1_m_ij_p0, _g1_m_ij_p1), fmaxf(_g1_m_ij_p2, _g1_m_ij_p3));
                }
                _g1_m_ij = _g1_m_ij * 0.00012452874103964715f;
                float _g1_m_new;
                _g1_m_new = ((_g1_m_ij) > (m_i_1) + 0.8073549220576041f ? (_g1_m_ij) : (m_i_1));
                float _g1_alpha;
                _g1_alpha = m_i_1 - _g1_m_new;
                if (_g1_alpha == 0.0f) {
                    _g1_alpha = 1.0f;
                } else {
                    asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_g1_alpha));
                }
                sScale_1[((_kv & 1)) * (128) + _kd_tmem_row] = _g1_alpha;
                __syncwarp();
                const bool _kx_issue_leader_348 = kl::elect_one();
                if (_kx_issue_leader_348) {
                    asm volatile(
                        "{\n"
                        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                        "}\n"
                        :
                        : "r"(_bar_sm_stats_1)
                        : "memory");
                }
                float _g1_m_neg;
                _g1_m_neg = _g1_m_new * -1.0f;
                _g1_m_neg = _g1_m_neg + 8.0f;
                float _g1_ps0 = 0.0f, _g1_ps1 = 0.0f, _g1_ps2 = 0.0f, _g1_ps3 = 0.0f;
                float _g1_ps4 = 0.0f, _g1_ps5 = 0.0f, _g1_ps6 = 0.0f, _g1_ps7 = 0.0f;
                #pragma unroll
                for (int _tc = 0; _tc < 32; _tc += 8) {
                    const int _base = 4 * _tc;
                    unsigned int _p8[8];
                    #pragma unroll
                    for (int _k = 0; _k < 32; _k += 8) {
                        float _e0 = fmaf(0.00012452874103964715f, _g1_s[_base + _k + 0], _g1_m_neg);
                        float _e1 = fmaf(0.00012452874103964715f, _g1_s[_base + _k + 1], _g1_m_neg);
                        float _e2 = fmaf(0.00012452874103964715f, _g1_s[_base + _k + 2], _g1_m_neg);
                        float _e3 = fmaf(0.00012452874103964715f, _g1_s[_base + _k + 3], _g1_m_neg);
                        float _e4 = fmaf(0.00012452874103964715f, _g1_s[_base + _k + 4], _g1_m_neg);
                        float _e5 = fmaf(0.00012452874103964715f, _g1_s[_base + _k + 5], _g1_m_neg);
                        float _e6 = fmaf(0.00012452874103964715f, _g1_s[_base + _k + 6], _g1_m_neg);
                        float _e7 = fmaf(0.00012452874103964715f, _g1_s[_base + _k + 7], _g1_m_neg);
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_e0));
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_e1));
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_e2));
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_e3));
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_e4));
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_e5));
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_e6));
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(_e7));
                        _g1_ps0 = __fadd_rn(_g1_ps0, _e0);
                        _g1_ps1 = __fadd_rn(_g1_ps1, _e1);
                        _g1_ps2 = __fadd_rn(_g1_ps2, _e2);
                        _g1_ps3 = __fadd_rn(_g1_ps3, _e3);
                        _g1_ps4 = __fadd_rn(_g1_ps4, _e4);
                        _g1_ps5 = __fadd_rn(_g1_ps5, _e5);
                        _g1_ps6 = __fadd_rn(_g1_ps6, _e6);
                        _g1_ps7 = __fadd_rn(_g1_ps7, _e7);
                        _p8[(_k >> 2) + 0] = kl::cvt::e4m3x4_f32(_e0, _e1, _e2, _e3);
                        _p8[(_k >> 2) + 1] = kl::cvt::e4m3x4_f32(_e4, _e5, _e6, _e7);
                    }
                    int _wr_addr = _tmem_S + _kd_tmem_col_base + (128) + _tc;
                    asm volatile(
                        "{\n"
                        "tcgen05.st.sync.aligned.32x32b.x8.b32 [%8], {%0, %1, %2, %3, %4, %5, %6, %7};\n"
                        "}\n"
                        :
                        : "r"(_p8[0]), "r"(_p8[1]), "r"(_p8[2]), "r"(_p8[3]),
                          "r"(_p8[4]), "r"(_p8[5]), "r"(_p8[6]), "r"(_p8[7]),
                          "r"(_wr_addr)
                        : "memory");
                }
                m_i_1 = _g1_m_new;
                asm volatile(
                    "{\n"
                    "tcgen05.wait::st.sync.aligned;\n"
                    "tcgen05.fence::before_thread_sync;\n"
                    "}\n"
                    :
                    :
                    : "memory");
                const bool _kx_issue_leader_350 = kl::elect_one();
                if (_kx_issue_leader_350) {
                    asm volatile(
                        "{\n"
                        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                        "}\n"
                        :
                        : "r"(_bar_P_full_1)
                        : "memory");
                }
                float _g1_p_sum = __fadd_rn(
                    __fadd_rn(__fadd_rn(_g1_ps0, _g1_ps2), __fadd_rn(_g1_ps4, _g1_ps6)),
                    __fadd_rn(__fadd_rn(_g1_ps1, _g1_ps3), __fadd_rn(_g1_ps5, _g1_ps7)));
                l_i_1 = fmaf(_g1_alpha, l_i_1, _g1_p_sum);
            }
            asm volatile(
                "{\n"
                ".reg .pred _p;\n"
                "_wait_O_acc_bar_7:\n"
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                "@!_p bra _wait_O_acc_bar_7;\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + 176u)),
                  "r"(_phase_O_acc_bar_1)
                : "memory");
            _phase_O_acc_bar_1 ^= 1;
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            float _sm_epi_1_inv_l;
            _sm_epi_1_inv_l = __frcp_rn(l_i_1);
            _sm_epi_1_inv_l = _sm_epi_1_inv_l * 0.0625f;
            asm volatile(
                "{\n"
                ".reg .pred _p;\n"
                "_wait_O_smem_empty_bar_8:\n"
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                "@!_p bra _wait_O_smem_empty_bar_8;\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + 160u)),
                  "r"(_phase_O_smem_empty_bar_1)
                : "memory");
            _phase_O_smem_empty_bar_1 ^= 1;
            float _sm_epi_1_0_o[64];
            // tmem load: _sm_epi_1_0_o ← O_acc[row=_kd_tmem_row, cols=128..192]
            #pragma unroll
            for (int _tc = 0; _tc < 64; _tc += 32) {
                int _rd_addr = _tmem_O_acc + _kd_tmem_col_base + (128) + _tc;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                    : "=f"(_sm_epi_1_0_o[_tc + 0]), "=f"(_sm_epi_1_0_o[_tc + 1]), "=f"(_sm_epi_1_0_o[_tc + 2]), "=f"(_sm_epi_1_0_o[_tc + 3]),
                      "=f"(_sm_epi_1_0_o[_tc + 4]), "=f"(_sm_epi_1_0_o[_tc + 5]), "=f"(_sm_epi_1_0_o[_tc + 6]), "=f"(_sm_epi_1_0_o[_tc + 7]), "=f"(_sm_epi_1_0_o[_tc + 8]), "=f"(_sm_epi_1_0_o[_tc + 9]), "=f"(_sm_epi_1_0_o[_tc + 10]), "=f"(_sm_epi_1_0_o[_tc + 11]), "=f"(_sm_epi_1_0_o[_tc + 12]), "=f"(_sm_epi_1_0_o[_tc + 13]), "=f"(_sm_epi_1_0_o[_tc + 14]), "=f"(_sm_epi_1_0_o[_tc + 15]), "=f"(_sm_epi_1_0_o[_tc + 16]), "=f"(_sm_epi_1_0_o[_tc + 17]), "=f"(_sm_epi_1_0_o[_tc + 18]), "=f"(_sm_epi_1_0_o[_tc + 19]), "=f"(_sm_epi_1_0_o[_tc + 20]), "=f"(_sm_epi_1_0_o[_tc + 21]), "=f"(_sm_epi_1_0_o[_tc + 22]), "=f"(_sm_epi_1_0_o[_tc + 23]), "=f"(_sm_epi_1_0_o[_tc + 24]), "=f"(_sm_epi_1_0_o[_tc + 25]), "=f"(_sm_epi_1_0_o[_tc + 26]), "=f"(_sm_epi_1_0_o[_tc + 27]), "=f"(_sm_epi_1_0_o[_tc + 28]), "=f"(_sm_epi_1_0_o[_tc + 29]), "=f"(_sm_epi_1_0_o[_tc + 30]), "=f"(_sm_epi_1_0_o[_tc + 31])
                    : "r"(_rd_addr));
            }
            asm volatile(
                "tcgen05.wait::ld.sync.aligned;\n"
                ::: "memory");
            #pragma unroll
            for (int _i = 0; _i < 64; _i++) {
                _sm_epi_1_0_o[_i] = _sm_epi_1_0_o[_i] * _sm_epi_1_inv_l;
                _sm_epi_1_0_o[_i] = _sm_epi_1_0_o[_i] * output_reciprocal;
            }
            __align__(16) __nv_fp8_e4m3 _sm_epi_1_0_o8[64];
            // quantize: _sm_epi_1_0_o8 = fp8_e4m3(_sm_epi_1_0_o) [x4 words]
            #pragma unroll
            for (int _i = 0; _i < 64; _i += 4) {
                __nv_fp8x2_storage_t _q2_0 = __nv_cvt_float2_to_fp8x2(make_float2((float)_sm_epi_1_0_o[_i + 0], (float)_sm_epi_1_0_o[_i + 1]), __NV_SATFINITE, __NV_E4M3);
                __nv_fp8x2_storage_t _q2_1 = __nv_cvt_float2_to_fp8x2(make_float2((float)_sm_epi_1_0_o[_i + 2], (float)_sm_epi_1_0_o[_i + 3]), __NV_SATFINITE, __NV_E4M3);
                *reinterpret_cast<uint32_t*>(&_sm_epi_1_0_o8[_i]) = (uint32_t)_q2_0 | ((uint32_t)_q2_1 << 16);
            }
            // smem store (swizzled fp8x16): sO_b[_kd_tmem_row] ← _sm_epi_1_0_o8
            #pragma unroll
            for (int _sc = 0; _sc < 64; _sc += 16) {
                int _byte = (0 + _kd_tmem_row) * 128 + (0 + _sc);
                int _swz = (int)((((((uint32_t)__cvta_generic_to_shared(sO_b)) + ((uint32_t)(_byte))) ^ (((((uint32_t)__cvta_generic_to_shared(sO_b)) + ((uint32_t)(_byte))) & 896) >> 3)) - ((uint32_t)__cvta_generic_to_shared(sO_b))));
                *reinterpret_cast<uint4*>(&sO_b[_swz]) = *reinterpret_cast<const uint4*>(&_sm_epi_1_0_o8[_sc]);
            }
            asm volatile(
                "fence.proxy.async.shared::cta;\n"
                ::: "memory");
            __syncwarp();
            const bool _kx_issue_leader_352 = kl::elect_one();
            if (_kx_issue_leader_352) {
                asm volatile(
                    "{\n"
                    "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 144u))
                    : "memory");
            }
            asm volatile(
                "{\n"
                ".reg .pred _p;\n"
                "_wait_O_smem_empty_bar_9:\n"
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                "@!_p bra _wait_O_smem_empty_bar_9;\n"
                "}\n"
                :
                : "r"((_kl_mbar_arena_base + 160u)),
                  "r"(_phase_O_smem_empty_bar_1)
                : "memory");
            _phase_O_smem_empty_bar_1 ^= 1;
            float _sm_epi_1_1_o[64];
            // tmem load: _sm_epi_1_1_o ← O_acc[row=_kd_tmem_row, cols=192..256]
            #pragma unroll
            for (int _tc = 0; _tc < 64; _tc += 32) {
                int _rd_addr = _tmem_O_acc + _kd_tmem_col_base + (192) + _tc;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                    : "=f"(_sm_epi_1_1_o[_tc + 0]), "=f"(_sm_epi_1_1_o[_tc + 1]), "=f"(_sm_epi_1_1_o[_tc + 2]), "=f"(_sm_epi_1_1_o[_tc + 3]),
                      "=f"(_sm_epi_1_1_o[_tc + 4]), "=f"(_sm_epi_1_1_o[_tc + 5]), "=f"(_sm_epi_1_1_o[_tc + 6]), "=f"(_sm_epi_1_1_o[_tc + 7]), "=f"(_sm_epi_1_1_o[_tc + 8]), "=f"(_sm_epi_1_1_o[_tc + 9]), "=f"(_sm_epi_1_1_o[_tc + 10]), "=f"(_sm_epi_1_1_o[_tc + 11]), "=f"(_sm_epi_1_1_o[_tc + 12]), "=f"(_sm_epi_1_1_o[_tc + 13]), "=f"(_sm_epi_1_1_o[_tc + 14]), "=f"(_sm_epi_1_1_o[_tc + 15]), "=f"(_sm_epi_1_1_o[_tc + 16]), "=f"(_sm_epi_1_1_o[_tc + 17]), "=f"(_sm_epi_1_1_o[_tc + 18]), "=f"(_sm_epi_1_1_o[_tc + 19]), "=f"(_sm_epi_1_1_o[_tc + 20]), "=f"(_sm_epi_1_1_o[_tc + 21]), "=f"(_sm_epi_1_1_o[_tc + 22]), "=f"(_sm_epi_1_1_o[_tc + 23]), "=f"(_sm_epi_1_1_o[_tc + 24]), "=f"(_sm_epi_1_1_o[_tc + 25]), "=f"(_sm_epi_1_1_o[_tc + 26]), "=f"(_sm_epi_1_1_o[_tc + 27]), "=f"(_sm_epi_1_1_o[_tc + 28]), "=f"(_sm_epi_1_1_o[_tc + 29]), "=f"(_sm_epi_1_1_o[_tc + 30]), "=f"(_sm_epi_1_1_o[_tc + 31])
                    : "r"(_rd_addr));
            }
            asm volatile(
                "tcgen05.wait::ld.sync.aligned;\n"
                ::: "memory");
            #pragma unroll
            for (int _i = 0; _i < 64; _i++) {
                _sm_epi_1_1_o[_i] = _sm_epi_1_1_o[_i] * _sm_epi_1_inv_l;
                _sm_epi_1_1_o[_i] = _sm_epi_1_1_o[_i] * output_reciprocal;
            }
            __align__(16) __nv_fp8_e4m3 _sm_epi_1_1_o8[64];
            // quantize: _sm_epi_1_1_o8 = fp8_e4m3(_sm_epi_1_1_o) [x4 words]
            #pragma unroll
            for (int _i = 0; _i < 64; _i += 4) {
                __nv_fp8x2_storage_t _q2_0 = __nv_cvt_float2_to_fp8x2(make_float2((float)_sm_epi_1_1_o[_i + 0], (float)_sm_epi_1_1_o[_i + 1]), __NV_SATFINITE, __NV_E4M3);
                __nv_fp8x2_storage_t _q2_1 = __nv_cvt_float2_to_fp8x2(make_float2((float)_sm_epi_1_1_o[_i + 2], (float)_sm_epi_1_1_o[_i + 3]), __NV_SATFINITE, __NV_E4M3);
                *reinterpret_cast<uint32_t*>(&_sm_epi_1_1_o8[_i]) = (uint32_t)_q2_0 | ((uint32_t)_q2_1 << 16);
            }
            // smem store (swizzled fp8x16): sO_b[_kd_tmem_row] ← _sm_epi_1_1_o8
            #pragma unroll
            for (int _sc = 0; _sc < 64; _sc += 16) {
                int _byte = (0 + _kd_tmem_row) * 128 + (64 + _sc);
                int _swz = (int)((((((uint32_t)__cvta_generic_to_shared(sO_b)) + ((uint32_t)(_byte))) ^ (((((uint32_t)__cvta_generic_to_shared(sO_b)) + ((uint32_t)(_byte))) & 896) >> 3)) - ((uint32_t)__cvta_generic_to_shared(sO_b))));
                *reinterpret_cast<uint4*>(&sO_b[_swz]) = *reinterpret_cast<const uint4*>(&_sm_epi_1_1_o8[_sc]);
            }
            asm volatile(
                "fence.proxy.async.shared::cta;\n"
                ::: "memory");
            __syncwarp();
            const bool _kx_issue_leader_354 = kl::elect_one();
            if (_kx_issue_leader_354) {
                asm volatile(
                    "{\n"
                    "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 144u))
                    : "memory");
            }
            (void)lse;
        }
    }
    // warp_group(warps=[12, 13, 14, 15], maxnreg=64)
    else if ((_kd_warp_group_idx) == 3) {
        asm volatile(
            "{\n"
            "setmaxnreg.dec.sync.aligned.u32 64;\n"
            "}\n"
            :
            :
            : "memory");
        // warp_role(correction, warps=[12, 13, 14, 15])
        // tmem distributed preamble
        int _kd_lane_id = threadIdx.x % 32;
        int _kd_tmem_row = (threadIdx.x / 32 % 4) * 32 + _kd_lane_id;
        int _kd_tmem_addr_slab = (threadIdx.x / 32 % 4) * 32;
        int _kd_tmem_col_base_raw = _kd_tmem_addr_slab << 16;
        int _kd_tmem_col_base = __shfl_sync(0xffffffffu, _kd_tmem_col_base_raw, 0);
        for (int _slot = 0; ; ++_slot) {                  // this block's work items: the same list in every role
            const int _item = _slot * _blocks + ((_slot & 1) ? _blocks - 1 - _block : _block);
            if (_item >= items) break;
            _qt = 12 - _item / 16; _head = _item % 16;
            const int _nkv_c = (((((_qt + 1) * 256) + 127) / 128) < 26) ? ((((_qt + 1) * 256) + 127) / 128) : 26;
            for (int _kv = 0; _kv < _nkv_c; _kv += 1) {
                if (_kv < _nkv_c - 1) {
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_sm_stats_bar_10:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                    "@!_p bra _wait_sm_stats_bar_10;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 72u)),
                      "r"(_phase_sm_stats_bar_0)
                    : "memory");
                _phase_sm_stats_bar_0 ^= 1;
                if ((_kv != 0)) {
                    float _g0_alpha_corr = sScale_0[((_kv & 1)) * (128) + _kd_tmem_row];
                    if ((__any_sync(4294967295u, (_g0_alpha_corr < 1.0f)) != 0)) {
                        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                        for (int _corr_col_g0 = 0; _corr_col_g0 < 128; _corr_col_g0 += 32) {
                            float _o_corr_g0[32];
                            // tmem load: _o_corr_g0 ← O_acc[row=_kd_tmem_row, cols=_corr_col_g0..(_corr_col_g0 + 32)]
                            int _rd_addr_180 = _tmem_O_acc + _kd_tmem_col_base + (_corr_col_g0);
                            asm volatile(
                                "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                                : "=f"(_o_corr_g0[0]), "=f"(_o_corr_g0[1]), "=f"(_o_corr_g0[2]), "=f"(_o_corr_g0[3]),
                                  "=f"(_o_corr_g0[4]), "=f"(_o_corr_g0[5]), "=f"(_o_corr_g0[6]), "=f"(_o_corr_g0[7]), "=f"(_o_corr_g0[8]), "=f"(_o_corr_g0[9]), "=f"(_o_corr_g0[10]), "=f"(_o_corr_g0[11]), "=f"(_o_corr_g0[12]), "=f"(_o_corr_g0[13]), "=f"(_o_corr_g0[14]), "=f"(_o_corr_g0[15]), "=f"(_o_corr_g0[16]), "=f"(_o_corr_g0[17]), "=f"(_o_corr_g0[18]), "=f"(_o_corr_g0[19]), "=f"(_o_corr_g0[20]), "=f"(_o_corr_g0[21]), "=f"(_o_corr_g0[22]), "=f"(_o_corr_g0[23]), "=f"(_o_corr_g0[24]), "=f"(_o_corr_g0[25]), "=f"(_o_corr_g0[26]), "=f"(_o_corr_g0[27]), "=f"(_o_corr_g0[28]), "=f"(_o_corr_g0[29]), "=f"(_o_corr_g0[30]), "=f"(_o_corr_g0[31])
                                : "r"(_rd_addr_180));
                            asm volatile(
                                "tcgen05.wait::ld.sync.aligned;\n"
                                ::: "memory");
                            // f32x2 packed elementwise (mul, 32 elems)
                            #pragma unroll
                            for (int _i = 0; _i < 16; _i++) {
                                float2 _kd_f32x2_a = make_float2(_o_corr_g0[2 * _i], _o_corr_g0[2 * _i + 1]);
                                float2 _kd_f32x2_b = make_float2(_g0_alpha_corr, _g0_alpha_corr);
                                float2 _kd_f32x2_r = kl::f32x2::mul(_kd_f32x2_a, _kd_f32x2_b);
                                _o_corr_g0[2 * _i] = _kd_f32x2_r.x;
                                _o_corr_g0[2 * _i + 1] = _kd_f32x2_r.y;
                            }
                            // tmem store: O_acc[row=_kd_tmem_row, cols=_corr_col_g0..(_corr_col_g0 + 32)] ← _o_corr_g0
                            #pragma unroll
                            for (int _tc = 0; _tc < (((_corr_col_g0 + 32) + 0) - (_corr_col_g0 + 0)); _tc += 8) {
                                int _wr_addr = _tmem_O_acc + _kd_tmem_col_base + (_corr_col_g0) + _tc;
                                asm volatile(
                                    "tcgen05.st.sync.aligned.32x32b.x8.b32 [%8], {%0, %1, %2, %3, %4, %5, %6, %7};\n"
                                    :
                                    : "f"(_o_corr_g0[_tc + 0]), "f"(_o_corr_g0[_tc + 1]), "f"(_o_corr_g0[_tc + 2]), "f"(_o_corr_g0[_tc + 3]), "f"(_o_corr_g0[_tc + 4]), "f"(_o_corr_g0[_tc + 5]), "f"(_o_corr_g0[_tc + 6]), "f"(_o_corr_g0[_tc + 7]),
                                      "r"(_wr_addr));
                            }
                            asm volatile(
                                "tcgen05.wait::st.sync.aligned;\n"
                                ::: "memory");
                        }
                        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
                    }
                }
                const bool _kx_issue_leader_356 = kl::elect_one();
                if (_kx_issue_leader_356) {
                    asm volatile(
                        "{\n"
                        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                        "}\n"
                        :
                        : "r"((_kl_mbar_arena_base + 88u))
                        : "memory");
                }
                }
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_sm_stats_bar_11:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                    "@!_p bra _wait_sm_stats_bar_11;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 80u)),
                      "r"(_phase_sm_stats_bar_1)
                    : "memory");
                _phase_sm_stats_bar_1 ^= 1;
                if ((_kv != 0)) {
                    float _g1_alpha_corr = sScale_1[((_kv & 1)) * (128) + _kd_tmem_row];
                    if ((__any_sync(4294967295u, (_g1_alpha_corr < 1.0f)) != 0)) {
                        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                        for (int _corr_col_g1 = 0; _corr_col_g1 < 128; _corr_col_g1 += 32) {
                            float _o_corr_g1[32];
                            // tmem load: _o_corr_g1 ← O_acc[row=_kd_tmem_row, cols=(_corr_col_g1 + 128)..((_corr_col_g1 + 128) + 32)]
                            int _rd_addr_189 = _tmem_O_acc + _kd_tmem_col_base + ((_corr_col_g1 + 128));
                            asm volatile(
                                "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                                : "=f"(_o_corr_g1[0]), "=f"(_o_corr_g1[1]), "=f"(_o_corr_g1[2]), "=f"(_o_corr_g1[3]),
                                  "=f"(_o_corr_g1[4]), "=f"(_o_corr_g1[5]), "=f"(_o_corr_g1[6]), "=f"(_o_corr_g1[7]), "=f"(_o_corr_g1[8]), "=f"(_o_corr_g1[9]), "=f"(_o_corr_g1[10]), "=f"(_o_corr_g1[11]), "=f"(_o_corr_g1[12]), "=f"(_o_corr_g1[13]), "=f"(_o_corr_g1[14]), "=f"(_o_corr_g1[15]), "=f"(_o_corr_g1[16]), "=f"(_o_corr_g1[17]), "=f"(_o_corr_g1[18]), "=f"(_o_corr_g1[19]), "=f"(_o_corr_g1[20]), "=f"(_o_corr_g1[21]), "=f"(_o_corr_g1[22]), "=f"(_o_corr_g1[23]), "=f"(_o_corr_g1[24]), "=f"(_o_corr_g1[25]), "=f"(_o_corr_g1[26]), "=f"(_o_corr_g1[27]), "=f"(_o_corr_g1[28]), "=f"(_o_corr_g1[29]), "=f"(_o_corr_g1[30]), "=f"(_o_corr_g1[31])
                                : "r"(_rd_addr_189));
                            asm volatile(
                                "tcgen05.wait::ld.sync.aligned;\n"
                                ::: "memory");
                            // f32x2 packed elementwise (mul, 32 elems)
                            #pragma unroll
                            for (int _i = 0; _i < 16; _i++) {
                                float2 _kd_f32x2_a = make_float2(_o_corr_g1[2 * _i], _o_corr_g1[2 * _i + 1]);
                                float2 _kd_f32x2_b = make_float2(_g1_alpha_corr, _g1_alpha_corr);
                                float2 _kd_f32x2_r = kl::f32x2::mul(_kd_f32x2_a, _kd_f32x2_b);
                                _o_corr_g1[2 * _i] = _kd_f32x2_r.x;
                                _o_corr_g1[2 * _i + 1] = _kd_f32x2_r.y;
                            }
                            // tmem store: O_acc[row=_kd_tmem_row, cols=(_corr_col_g1 + 128)..((_corr_col_g1 + 128) + (((_corr_col_g1 + 32) + 128) - (_corr_col_g1 + 128)))] ← _o_corr_g1
                            #pragma unroll
                            for (int _tc = 0; _tc < (((_corr_col_g1 + 32) + 128) - (_corr_col_g1 + 128)); _tc += 8) {
                                int _wr_addr = _tmem_O_acc + _kd_tmem_col_base + ((_corr_col_g1 + 128)) + _tc;
                                asm volatile(
                                    "tcgen05.st.sync.aligned.32x32b.x8.b32 [%8], {%0, %1, %2, %3, %4, %5, %6, %7};\n"
                                    :
                                    : "f"(_o_corr_g1[_tc + 0]), "f"(_o_corr_g1[_tc + 1]), "f"(_o_corr_g1[_tc + 2]), "f"(_o_corr_g1[_tc + 3]), "f"(_o_corr_g1[_tc + 4]), "f"(_o_corr_g1[_tc + 5]), "f"(_o_corr_g1[_tc + 6]), "f"(_o_corr_g1[_tc + 7]),
                                      "r"(_wr_addr));
                            }
                            asm volatile(
                                "tcgen05.wait::st.sync.aligned;\n"
                                ::: "memory");
                        }
                        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
                    }
                }
                const bool _kx_issue_leader_358 = kl::elect_one();
                if (_kx_issue_leader_358) {
                    asm volatile(
                        "{\n"
                        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                        "}\n"
                        :
                        : "r"((_kl_mbar_arena_base + 96u))
                        : "memory");
                }
            }
        }
    }
    // warp_group(warps=[8, 9, 10, 11], maxnreg=64)
    else if ((_kd_warp_group_idx) == 2) {
        asm volatile(
            "{\n"
            "setmaxnreg.dec.sync.aligned.u32 64;\n"
            "}\n"
            :
            :
            : "memory");
        // warp_role(tma, warps=[8])
        if ((_kd_warp_idx) == 8) {
            // Prefetch slot 0's Q into q_smem[0] immediately.
            if (_block < items) {
                const int _qt0 = 12 - _block / 16, _h0 = _block % 16;
                if (kl::elect_one()) {
                    asm volatile(
                        "{\n\t.reg .u64 _klptx_smem64_200;\n\t.reg .u32 _klptx_smem_200, _klptx_bar_200;\n\tcvta.to.shared.u64 _klptx_smem64_200, %1;\n\tcvt.u32.u64 _klptx_smem_200, _klptx_smem64_200;\n\tmov.u32 _klptx_bar_200, %2;\n\t.reg .u64 _klptx_smem64_201;\n\t.reg .u32 _klptx_smem_201, _klptx_bar_201;\n\tcvta.to.shared.u64 _klptx_smem64_201, %7;\n\tcvt.u32.u64 _klptx_smem_201, _klptx_smem64_201;\n\tmov.u32 _klptx_bar_201, %2;\n\tcp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [_klptx_smem_200], [%0, {%3, %4, %5}], [_klptx_bar_200];\n\tmbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [_klptx_bar_200], %6;\n\tcp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [_klptx_smem_201], [%0, {%3, %4, %8}], [_klptx_bar_201];\n\tmbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [_klptx_bar_201], %6;\n\t}\n"
                        :
                        : "l"(&tma_Q), "l"((char*)q_smem + 0), "r"((_kl_mbar_arena_base + 0u)), "r"((uint32_t)(0)), "r"((uint32_t)(_h0)), "r"((uint32_t)((_qt0 * 256))), "r"((uint32_t)16384), "l"((char*)q_smem + 16384), "r"((uint32_t)(((_qt0 * 256) + 128)))
                        : "memory");
                }
            }
            for (int _slot = 0; ; ++_slot) {                  // this block's work items: the same list in every role
                const int _item = _slot * _blocks + ((_slot & 1) ? _blocks - 1 - _block : _block);
                if (_item >= items) break;
                _qt = 12 - _item / 16; _head = _item % 16;
                const int _nkv = (((((_qt + 1) * 256) + 127) / 128) < 26) ? ((((_qt + 1) * 256) + 127) / 128) : 26;
                for (int _kv = 0; _kv < _nkv; _kv += 1) {
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_K_empty_bar_12:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                        "@!_p bra _wait_K_empty_bar_12;\n"
                        "}\n"
                        :
                        : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (13 + (_kv % 2))))),
                          "r"(((_kv % 2) == 0 ? _phase_K_empty_bar_0 : _phase_K_empty_bar_1))
                        : "memory");
                    if ((_kv % 2) == 0) {
                        _phase_K_empty_bar_0 ^= 1;
                    }
                    else if ((_kv % 2) == 1) {
                        _phase_K_empty_bar_1 ^= 1;
                    }
                    const bool _kx_issue_leader_396 = kl::elect_one();
                    if (_kx_issue_leader_396) {
                        asm volatile(
                            "{\n\t.reg .u64 _klptx_smem64_203;\n\t.reg .u32 _klptx_smem_203, _klptx_bar_203;\n\tcvta.to.shared.u64 _klptx_smem64_203, %1;\n\tcvt.u32.u64 _klptx_smem_203, _klptx_smem64_203;\n\tmov.u32 _klptx_bar_203, %2;\n\tcp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [_klptx_smem_203], [%0, {%3, %4, %5}], [_klptx_bar_203];\n\tmbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [_klptx_bar_203], %6;\n\t}\n"
                            :
                            : "l"(&tma_KV), "l"((char*)k_raw + (_kv % 2) * 16384), "r"((_kl_mbar_arena_base + (uint32_t)(8 * (3 + (_kv % 2))))), "r"((uint32_t)(0)), "r"((uint32_t)((_kv * 128))), "r"((uint32_t)((_head / 2))), "r"((uint32_t)16384)
                            : "memory");
                    }
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_V_empty_bar_13:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                        "@!_p bra _wait_V_empty_bar_13;\n"
                        "}\n"
                        :
                        : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (15 + (_kv % 2))))),
                          "r"(((_kv % 2) == 0 ? _phase_V_empty_bar_0 : _phase_V_empty_bar_1))
                        : "memory");
                    if ((_kv % 2) == 0) {
                        _phase_V_empty_bar_0 ^= 1;
                    }
                    else if ((_kv % 2) == 1) {
                        _phase_V_empty_bar_1 ^= 1;
                    }
                    const bool _kx_issue_leader_397 = kl::elect_one();
                    if (_kx_issue_leader_397) {
                        asm volatile(
                            "{\n\t.reg .u64 _klptx_smem64_205;\n\t.reg .u32 _klptx_smem_205, _klptx_bar_205;\n\tcvta.to.shared.u64 _klptx_smem64_205, %1;\n\tcvt.u32.u64 _klptx_smem_205, _klptx_smem64_205;\n\tmov.u32 _klptx_bar_205, %2;\n\tcp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [_klptx_smem_205], [%0, {%3, %4, %5}], [_klptx_bar_205];\n\tmbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [_klptx_bar_205], %6;\n\t}\n"
                            :
                            : "l"(&tma_V), "l"((char*)v_raw + (_kv % 2) * 16384), "r"((_kl_mbar_arena_base + (uint32_t)(8 * (5 + (_kv % 2))))), "r"((uint32_t)(0)), "r"((uint32_t)((_kv * 128))), "r"((uint32_t)((_head / 2))), "r"((uint32_t)16384)
                            : "memory");
                    }
                    // Prefetch next item's Q into the alternate q_smem slot right after kv == 0.
                    if (_kv == 0) {
                        const int _next = (_slot + 1) * _blocks + (((_slot + 1) & 1) ? _blocks - 1 - _block : _block);
                        if (_next < items) {
                            const int _nqs = (_slot + 1) & 1;
                            const uint32_t _qe_bar = _kl_mbar_arena_base + (uint32_t)(8 * (_nqs == 0 ? 2 : 23));
                            asm volatile(
                                "{\n"
                                ".reg .pred _p;\n"
                                "_wait_Q_empty_bar:\n"
                                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                                "@!_p bra _wait_Q_empty_bar;\n"
                                "}\n"
                                :
                                : "r"(_qe_bar), "r"(_nqs == 0 ? _phase_Q_empty_bar_0 : _phase_Q_empty_bar_1)
                                : "memory");
                            if (_nqs == 0) _phase_Q_empty_bar_0 ^= 1;
                            else _phase_Q_empty_bar_1 ^= 1;
                            const int _nqt = 12 - _next / 16, _nh = _next % 16;
                            if (kl::elect_one()) {
                                asm volatile(
                                    "{\n\t.reg .u64 _klptx_smem64_200;\n\t.reg .u32 _klptx_smem_200, _klptx_bar_200;\n\tcvta.to.shared.u64 _klptx_smem64_200, %1;\n\tcvt.u32.u64 _klptx_smem_200, _klptx_smem64_200;\n\tmov.u32 _klptx_bar_200, %2;\n\t.reg .u64 _klptx_smem64_201;\n\t.reg .u32 _klptx_smem_201, _klptx_bar_201;\n\tcvta.to.shared.u64 _klptx_smem64_201, %7;\n\tcvt.u32.u64 _klptx_smem_201, _klptx_smem64_201;\n\tmov.u32 _klptx_bar_201, %2;\n\tcp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [_klptx_smem_200], [%0, {%3, %4, %5}], [_klptx_bar_200];\n\tmbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [_klptx_bar_200], %6;\n\tcp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [_klptx_smem_201], [%0, {%3, %4, %8}], [_klptx_bar_201];\n\tmbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [_klptx_bar_201], %6;\n\t}\n"
                                    :
                                    : "l"(&tma_Q), "l"((char*)q_smem + (_nqs * 2) * 16384), "r"((_kl_mbar_arena_base + (uint32_t)(8 * _nqs))), "r"((uint32_t)(0)), "r"((uint32_t)(_nh)), "r"((uint32_t)((_nqt * 256))), "r"((uint32_t)16384), "l"((char*)q_smem + (_nqs * 2 + 1) * 16384), "r"((uint32_t)(((_nqt * 256) + 128)))
                                    : "memory");
                            }
                        }
                    }
                }
            }
        }
        // warp_role(mma, warps=[9])
        else if ((_kd_warp_idx) == 9) {
            for (int _slot = 0; ; ++_slot) {                  // this block's work items: the same list in every role
                const int _item = _slot * _blocks + ((_slot & 1) ? _blocks - 1 - _block : _block);
                if (_item >= items) break;
                _qt = 12 - _item / 16; _head = _item % 16;
                const int _qs = _slot & 1;
                const int _nkv = (((((_qt + 1) * 256) + 127) / 128) < 26) ? ((((_qt + 1) * 256) + 127) / 128) : 26;
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_Q_full_bar_mma:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                    "@!_p bra _wait_Q_full_bar_mma;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + (uint32_t)(8 * _qs))),
                      "r"(_qs == 0 ? _phase_Q_full_bar_0 : _phase_Q_full_bar_1)
                    : "memory");
                if (_qs == 0) _phase_Q_full_bar_0 ^= 1;
                else _phase_Q_full_bar_1 ^= 1;
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_K_full_bar_16:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                    "@!_p bra _wait_K_full_bar_16;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 24u)),
                      "r"(_phase_K_full_bar_0)
                    : "memory");
                _phase_K_full_bar_0 ^= 1;
                // Per PTX ISA 9.7.18.6.2, tcgen05.mma.cta_group::1 A-operand reads (O += P @ V) and
                // subsequent D-accumulator writes (S = Q @ K) issued by warp 9 are implicitly pipelined.
                // transpose skipped: k_smem = k_raw^T  (tcgen05 B-operand layout resolution handles this)
                const bool _kx_issue_leader_403 = kl::elect_one();
                if (_kx_issue_leader_403) {
                    // tcgen05.dot: S += q_smem @ k_smem  [128x128x32, f8f6f4] (bk=128) (zero=True)
                    // tcgen05.mma.cta_group::1.kind::f8f6f4 idesc=0x08200010 (bk=128, 4 inner iters, desc_iter=a+2/b+2)
                    {
                        uint32_t _tc_acc = (_tmem_S + 0);
                        uint64_t _tc_a_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(q_smem + (_qs * 2 + 0) * 128 * 128)));
                        uint64_t _tc_b_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(k_raw + (0) * 128 * 128)));
                        { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                        asm volatile(
                            "{\n"
                            ".reg .pred p;\n"
                            "setp.ne.u32 p, %4, 0;\n"
                            "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n"
                            "}\n"
                            :
                            : "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc),
                              "r"(136314896), "r"(0),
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
                    // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=S_full_bar)
                    asm volatile(
                        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                        :
                        : "r"((_kl_mbar_arena_base + 56u))
                        : "memory");
                    // tcgen05.dot: S += q_smem @ k_smem  [128x128x32, f8f6f4] (bk=128) (zero=True)
                    // tcgen05.mma.cta_group::1.kind::f8f6f4 idesc=0x08200010 (bk=128, 4 inner iters, desc_iter=a+2/b+2)
                    {
                        uint32_t _tc_acc = (_tmem_S + 128);
                        uint64_t _tc_a_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(q_smem + (_qs * 2 + 1) * 128 * 128)));
                        uint64_t _tc_b_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(k_raw + (0) * 128 * 128)));
                        { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                        asm volatile(
                            "{\n"
                            ".reg .pred p;\n"
                            "setp.ne.u32 p, %4, 0;\n"
                            "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n"
                            "}\n"
                            :
                            : "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc),
                              "r"(136314896), "r"(0),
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
                    // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=K_empty_bar)
                    asm volatile(
                        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                        :
                        : "r"((_kl_mbar_arena_base + 104u))
                        : "memory");
                }
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_P_full_bar_17:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                    "@!_p bra _wait_P_full_bar_17;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 88u)),
                      "r"(_phase_P_full_bar_0)
                    : "memory");
                _phase_P_full_bar_0 ^= 1;
                if (kl::elect_one()) {
                    // Phase-stagger Softmax1 behind Softmax0 so XU stays saturated while MMA computes O+=P@V and next S=Q@K.
                    asm volatile(
                        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                        :
                        : "r"((_kl_mbar_arena_base + 64u))
                        : "memory");
                }
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_V_full_bar_18:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                    "@!_p bra _wait_V_full_bar_18;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 40u)),
                      "r"(_phase_V_full_bar_0)
                    : "memory");
                _phase_V_full_bar_0 ^= 1;
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                const bool _kx_issue_leader_404 = kl::elect_one();
                if (_kx_issue_leader_404) {
                    // tcgen05.dot: O_acc += S @ v_smem  [128x128x32, f8f6f4] (bk=128) (zero=True)
                    // tcgen05.mma.cta_group::1.kind::f8f6f4 idesc=0x08210010 (bk=128, 4 inner iters, A from tmem, iter=tmem+8/bsmem+256, b_layout=mn_major_atom)
                    {
                        uint32_t _tc_acc = (_tmem_O_acc + 0);
                        uint32_t _tc_a_tmem = (_tmem_S + (0) * 128);
                        uint32_t _tc_b_smem = __cvta_generic_to_shared((char*)((char*)v_smem + (0) * 16384));
                        uint64_t _tc_b_desc = _kx_smem_desc_swz_128b_lbo16384_sbo1024(_tc_b_smem);
                        { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                        asm volatile(
                            "{\n"
                            ".reg .pred p;\n"
                            "setp.ne.u32 p, %4, 0;\n"
                            "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, {%5, %6, %7, %8}, p;\n"
                            "}\n"
                            :
                            : "r"(_tc_acc), "r"(_tc_a_tmem), "l"(_tc_b_desc),
                              "r"(136380432), "r"(0),
                              "r"(_dm0), "r"(_dm1), "r"(_dm2), "r"(_dm3)
                            : "memory"); }
                        #pragma unroll
                        for (int _ki = 1; _ki < 4; _ki++) {
                            _tc_a_tmem += 8;
                            _tc_b_desc += 256;
                            { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                            asm volatile(
                                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.u32 p, %4, 0;\n"
                                "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, {%5, %6, %7, %8}, p;\n"
                                "}\n"
                                :
                                : "r"(_tc_acc), "r"(_tc_a_tmem), "l"(_tc_b_desc),
                                  "r"(136380432), "r"(1),
                                  "r"(_dm0), "r"(_dm1), "r"(_dm2), "r"(_dm3)
                                : "memory"); }
                        }
                    }
                    if (_nkv == 2) {
                        asm volatile(
                            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                            :
                            : "r"((_kl_mbar_arena_base + 168u))
                            : "memory");
                    }
                }
                for (int _kv = 1; _kv < _nkv; _kv += 1) {
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_K_full_bar_19:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                        "@!_p bra _wait_K_full_bar_19;\n"
                        "}\n"
                        :
                        : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (3 + (_kv % 2))))),
                          "r"(((_kv % 2) == 0 ? _phase_K_full_bar_0 : _phase_K_full_bar_1))
                        : "memory");
                    if ((_kv % 2) == 0) {
                        _phase_K_full_bar_0 ^= 1;
                    }
                    else if ((_kv % 2) == 1) {
                        _phase_K_full_bar_1 ^= 1;
                    }
                    // Skip dead S0 = Q0 @ K(nkv-1) for g0's fully masked last tile.
                    if (_kv < _nkv - 1) {
                    const bool _kx_issue_leader_400 = kl::elect_one();
                    if (_kx_issue_leader_400) {
                        // tcgen05.dot: S += q_smem @ k_smem  [128x128x32, f8f6f4] (bk=128) (zero=True)
                        // tcgen05.mma.cta_group::1.kind::f8f6f4 idesc=0x08200010 (bk=128, 4 inner iters, desc_iter=a+2/b+2)
                        {
                            uint32_t _tc_acc = (_tmem_S + 0);
                            uint64_t _tc_a_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(q_smem + (_qs * 2 + 0) * 128 * 128)));
                            uint64_t _tc_b_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(k_raw + ((_kv % 2)) * 128 * 128)));
                            { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                            asm volatile(
                                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.u32 p, %4, 0;\n"
                                "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n"
                                "}\n"
                                :
                                : "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc),
                                  "r"(136314896), "r"(0),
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
                        // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=S_full_bar)
                        asm volatile(
                            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                            :
                            : "r"((_kl_mbar_arena_base + 56u))
                            : "memory");
                    }
                    }
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_P_full_bar_20:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                        "@!_p bra _wait_P_full_bar_20;\n"
                        "}\n"
                        :
                        : "r"((_kl_mbar_arena_base + 96u)),
                          "r"(_phase_P_full_bar_1)
                        : "memory");
                    _phase_P_full_bar_1 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    const bool _kx_issue_leader_401 = kl::elect_one();
                    if (_kx_issue_leader_401) {
                        // tcgen05.dot: O_acc += S @ v_smem  [128x128x32, f8f6f4] (bk=128) (zero=(_kv == 1))
                        // tcgen05.mma.cta_group::1.kind::f8f6f4 idesc=0x08210010 (bk=128, 4 inner iters, A from tmem, iter=tmem+8/bsmem+256, b_layout=mn_major_atom)
                        {
                            uint32_t _tc_acc = (_tmem_O_acc + 128);
                            uint32_t _tc_a_tmem = (_tmem_S + (1) * 128);
                            uint32_t _tc_b_smem = __cvta_generic_to_shared((char*)((char*)v_smem + (((_kv + -1) % 2)) * 16384));
                            uint64_t _tc_b_desc = _kx_smem_desc_swz_128b_lbo16384_sbo1024(_tc_b_smem);
                            { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                            asm volatile(
                                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.u32 p, %4, 0;\n"
                                "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, {%5, %6, %7, %8}, p;\n"
                                "}\n"
                                :
                                : "r"(_tc_acc), "r"(_tc_a_tmem), "l"(_tc_b_desc),
                                  "r"(136380432), "r"(((_kv == 1)) ? 0 : 1),
                                  "r"(_dm0), "r"(_dm1), "r"(_dm2), "r"(_dm3)
                                : "memory"); }
                            #pragma unroll
                            for (int _ki = 1; _ki < 4; _ki++) {
                                _tc_a_tmem += 8;
                                _tc_b_desc += 256;
                                { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                                asm volatile(
                                    "{\n"
                                    ".reg .pred p;\n"
                                    "setp.ne.u32 p, %4, 0;\n"
                                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, {%5, %6, %7, %8}, p;\n"
                                    "}\n"
                                    :
                                    : "r"(_tc_acc), "r"(_tc_a_tmem), "l"(_tc_b_desc),
                                      "r"(136380432), "r"(1),
                                      "r"(_dm0), "r"(_dm1), "r"(_dm2), "r"(_dm3)
                                    : "memory"); }
                            }
                        }
                        // tcgen05.dot: S += q_smem @ k_smem  [128x128x32, f8f6f4] (bk=128) (zero=True)
                        // tcgen05.mma.cta_group::1.kind::f8f6f4 idesc=0x08200010 (bk=128, 4 inner iters, desc_iter=a+2/b+2)
                        {
                            uint32_t _tc_acc = (_tmem_S + 128);
                            uint64_t _tc_a_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(q_smem + (_qs * 2 + 1) * 128 * 128)));
                            uint64_t _tc_b_desc = _kx_smem_desc_swz_128b_lbo16_sbo1024(__cvta_generic_to_shared((char*)(k_raw + ((_kv % 2)) * 128 * 128)));
                            { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                            asm volatile(
                                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.u32 p, %4, 0;\n"
                                "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n"
                                "}\n"
                                :
                                : "r"(_tc_acc), "l"(_tc_a_desc), "l"(_tc_b_desc),
                                  "r"(136314896), "r"(0),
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
                        // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=S_full_bar)
                        asm volatile(
                            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                            :
                            : "r"((_kl_mbar_arena_base + 64u))
                            : "memory");
                        // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=K_empty_bar)
                        asm volatile(
                            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                            :
                            : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (13 + (_kv % 2)))))
                            : "memory");
                        if (_kv == _nkv - 1) {
                            asm volatile(
                                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                                :
                                : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (_qs == 0 ? 2 : 23))))
                                : "memory");
                        }
                        // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=V_empty_bar)
                        asm volatile(
                            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                            :
                            : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (15 + ((_kv + -1) % 2)))))
                            : "memory");
                    }
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_V_full_bar_21:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                        "@!_p bra _wait_V_full_bar_21;\n"
                        "}\n"
                        :
                        : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (5 + (_kv % 2))))),
                          "r"(((_kv % 2) == 0 ? _phase_V_full_bar_0 : _phase_V_full_bar_1))
                        : "memory");
                    if ((_kv % 2) == 0) {
                        _phase_V_full_bar_0 ^= 1;
                    }
                    else if ((_kv % 2) == 1) {
                        _phase_V_full_bar_1 ^= 1;
                    }
                    if (_kv < _nkv - 1) {
                    asm volatile(
                        "{\n"
                        ".reg .pred _p;\n"
                        "_wait_P_full_bar_22:\n"
                        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                        "@!_p bra _wait_P_full_bar_22;\n"
                        "}\n"
                        :
                        : "r"((_kl_mbar_arena_base + 88u)),
                          "r"(_phase_P_full_bar_0)
                        : "memory");
                    _phase_P_full_bar_0 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    const bool _kx_issue_leader_402 = kl::elect_one();
                    if (_kx_issue_leader_402) {
                        // tcgen05.dot: O_acc += S @ v_smem  [128x128x32, f8f6f4] (bk=128)
                        // tcgen05.mma.cta_group::1.kind::f8f6f4 idesc=0x08210010 (bk=128, 4 inner iters, A from tmem, iter=tmem+8/bsmem+256, b_layout=mn_major_atom)
                        {
                            uint32_t _tc_acc = (_tmem_O_acc + 0);
                            uint32_t _tc_a_tmem = (_tmem_S + (0) * 128);
                            uint32_t _tc_b_smem = __cvta_generic_to_shared((char*)((char*)v_smem + ((_kv % 2)) * 16384));
                            uint64_t _tc_b_desc = _kx_smem_desc_swz_128b_lbo16384_sbo1024(_tc_b_smem);
                            { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                            asm volatile(
                                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.u32 p, %4, 0;\n"
                                "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, {%5, %6, %7, %8}, p;\n"
                                "}\n"
                                :
                                : "r"(_tc_acc), "r"(_tc_a_tmem), "l"(_tc_b_desc),
                                  "r"(136380432), "r"(1),
                                  "r"(_dm0), "r"(_dm1), "r"(_dm2), "r"(_dm3)
                                : "memory"); }
                            #pragma unroll
                            for (int _ki = 1; _ki < 4; _ki++) {
                                _tc_a_tmem += 8;
                                _tc_b_desc += 256;
                                { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                                asm volatile(
                                    "{\n"
                                    ".reg .pred p;\n"
                                    "setp.ne.u32 p, %4, 0;\n"
                                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, {%5, %6, %7, %8}, p;\n"
                                    "}\n"
                                    :
                                    : "r"(_tc_acc), "r"(_tc_a_tmem), "l"(_tc_b_desc),
                                      "r"(136380432), "r"(1),
                                      "r"(_dm0), "r"(_dm1), "r"(_dm2), "r"(_dm3)
                                    : "memory"); }
                            }
                        }
                        if (_kv == _nkv - 2) {
                            asm volatile(
                                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                                :
                                : "r"((_kl_mbar_arena_base + 168u))
                                : "memory");
                        }
                    }
                    }
                }
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_P_full_bar_23:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                    "@!_p bra _wait_P_full_bar_23;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 96u)),
                      "r"(_phase_P_full_bar_1)
                    : "memory");
                _phase_P_full_bar_1 ^= 1;
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                const bool _kx_issue_leader_405 = kl::elect_one();
                if (_kx_issue_leader_405) {
                    // tcgen05.dot: O_acc += S @ v_smem  [128x128x32, f8f6f4] (bk=128) (zero=(((((((((_blockIdx_x // 2) + ((_blockIdx_x % 2) * (12 - ((_blockIdx_x // 2) * 2)))) + 1) * 256) + 127) // 128) < 26) ? ((((((_blockIdx_x // 2) + ((_blockIdx_x % 2) * (12 - ((_blockIdx_x // 2) * 2)))) + 1) * 256) + 127) // 128) : 26) == 1))
                    // tcgen05.mma.cta_group::1.kind::f8f6f4 idesc=0x08210010 (bk=128, 4 inner iters, A from tmem, iter=tmem+8/bsmem+256, b_layout=mn_major_atom)
                    {
                        uint32_t _tc_acc = (_tmem_O_acc + 128);
                        uint32_t _tc_a_tmem = (_tmem_S + (1) * 128);
                        uint32_t _tc_b_smem = __cvta_generic_to_shared((char*)((char*)v_smem + (((((((((_qt + 1) * 256) + 127) / 128) < 26) ? ((((_qt + 1) * 256) + 127) / 128) : 26) + -1) % 2)) * 16384));
                        uint64_t _tc_b_desc = _kx_smem_desc_swz_128b_lbo16384_sbo1024(_tc_b_smem);
                        { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                        asm volatile(
                            "{\n"
                            ".reg .pred p;\n"
                            "setp.ne.u32 p, %4, 0;\n"
                            "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, {%5, %6, %7, %8}, p;\n"
                            "}\n"
                            :
                            : "r"(_tc_acc), "r"(_tc_a_tmem), "l"(_tc_b_desc),
                              "r"(136380432), "r"(((((((((_qt + 1) * 256) + 127) / 128) < 26) ? ((((_qt + 1) * 256) + 127) / 128) : 26) == 1)) ? 0 : 1),
                              "r"(_dm0), "r"(_dm1), "r"(_dm2), "r"(_dm3)
                            : "memory"); }
                        #pragma unroll
                        for (int _ki = 1; _ki < 4; _ki++) {
                            _tc_a_tmem += 8;
                            _tc_b_desc += 256;
                            { const uint32_t _dm0 = 0, _dm1 = 0, _dm2 = 0, _dm3 = 0;
                            asm volatile(
                                "{\n"
                                ".reg .pred p;\n"
                                "setp.ne.u32 p, %4, 0;\n"
                                "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, {%5, %6, %7, %8}, p;\n"
                                "}\n"
                                :
                                : "r"(_tc_acc), "r"(_tc_a_tmem), "l"(_tc_b_desc),
                                  "r"(136380432), "r"(1),
                                  "r"(_dm0), "r"(_dm1), "r"(_dm2), "r"(_dm3)
                                : "memory"); }
                        }
                    }
                    // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=O_acc_bar)
                    asm volatile(
                        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                        :
                        : "r"((_kl_mbar_arena_base + 176u))
                        : "memory");
                    // tcgen05.commit + mbarrier arrive (pipeline=tcgen05.default, barrier=V_empty_bar)
                    asm volatile(
                        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                        :
                        : "r"((_kl_mbar_arena_base + (uint32_t)(8 * (15 + ((((((((_qt + 1) * 256) + 127) / 128) < 26) ? ((((_qt + 1) * 256) + 127) / 128) : 26) + -1) % 2)))))
                        : "memory");
                }
            }
        }
        // warp_role(epilogue, warps=[10])
        else if ((_kd_warp_idx) == 10) {
            for (int _slot = 0; ; ++_slot) {                  // this block's work items: the same list in every role
                const int _item = _slot * _blocks + ((_slot & 1) ? _blocks - 1 - _block : _block);
                if (_item >= items) break;
                _qt = 12 - _item / 16; _head = _item % 16;
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_O_smem_full_bar_24:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                    "@!_p bra _wait_O_smem_full_bar_24;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 136u)),
                      "r"(_phase_O_smem_full_bar_0)
                    : "memory");
                _phase_O_smem_full_bar_0 ^= 1;
                const bool _kx_issue_leader_360 = kl::elect_one();
                if (_kx_issue_leader_360) {
                    asm volatile(
                        "{\n"
                        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                        "}\n"
                        :
                        : "r"((_kl_mbar_arena_base + 152u))
                        : "memory");
                }
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_O_smem_full_bar_25:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                    "@!_p bra _wait_O_smem_full_bar_25;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 136u)),
                      "r"(_phase_O_smem_full_bar_0)
                    : "memory");
                _phase_O_smem_full_bar_0 ^= 1;
                // TMA store: smem -> tma_O
                if (kl::elect_one()) {
                    uint32_t _smem = (uint32_t)__cvta_generic_to_shared(sO);
                    asm volatile(
                        "{\n"
                        "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%1, %2, %3}], [%4];\n"
                        "}\n"
                        :
                        : "l"(&tma_O),
                          "r"((uint32_t)(0)),
                          "r"((uint32_t)(_head)),
                          "r"((uint32_t)((_qt * 256))),
                          "r"(_smem)
                        : "memory");
                }
                asm volatile(
                    "{\n"
                    "cp.async.bulk.commit_group;\n"
                    "cp.async.bulk.wait_group.read 0;\n"
                    "}\n"
                    :
                    :
                    : "memory");
                const bool _kx_issue_leader_362 = kl::elect_one();
                if (_kx_issue_leader_362) {
                    asm volatile(
                        "{\n"
                        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                        "}\n"
                        :
                        : "r"((_kl_mbar_arena_base + 152u))
                        : "memory");
                }
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_O_smem_full_bar_26:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                    "@!_p bra _wait_O_smem_full_bar_26;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 144u)),
                      "r"(_phase_O_smem_full_bar_1)
                    : "memory");
                _phase_O_smem_full_bar_1 ^= 1;
                const bool _kx_issue_leader_364 = kl::elect_one();
                if (_kx_issue_leader_364) {
                    asm volatile(
                        "{\n"
                        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                        "}\n"
                        :
                        : "r"((_kl_mbar_arena_base + 160u))
                        : "memory");
                }
                asm volatile(
                    "{\n"
                    ".reg .pred _p;\n"
                    "_wait_O_smem_full_bar_27:\n"
                    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n"
                    "@!_p bra _wait_O_smem_full_bar_27;\n"
                    "}\n"
                    :
                    : "r"((_kl_mbar_arena_base + 144u)),
                      "r"(_phase_O_smem_full_bar_1)
                    : "memory");
                _phase_O_smem_full_bar_1 ^= 1;
                // TMA store: smem -> tma_O
                if (kl::elect_one()) {
                    uint32_t _smem = (uint32_t)__cvta_generic_to_shared(sO_b);
                    asm volatile(
                        "{\n"
                        "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%1, %2, %3}], [%4];\n"
                        "}\n"
                        :
                        : "l"(&tma_O),
                          "r"((uint32_t)(0)),
                          "r"((uint32_t)(_head)),
                          "r"((uint32_t)(((_qt * 256) + 128))),
                          "r"(_smem)
                        : "memory");
                }
                asm volatile(
                    "{\n"
                    "cp.async.bulk.commit_group;\n"
                    "cp.async.bulk.wait_group.read 0;\n"
                    "}\n"
                    :
                    :
                    : "memory");
                const bool _kx_issue_leader_366 = kl::elect_one();
                if (_kx_issue_leader_366) {
                    asm volatile(
                        "{\n"
                        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                        "}\n"
                        :
                        : "r"((_kl_mbar_arena_base + 160u))
                        : "memory");
                }
            }
        }
    }
    // tmem dealloc: S
    __syncthreads();
    if ((_kd_warp_idx == 9)) {
        asm volatile(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
            :
            : "r"(_tmem_S), "r"(256)
            : "memory");
    }
    // tmem dealloc: O_acc
    __syncthreads();
    if ((_kd_warp_idx == 9)) {
        asm volatile(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
            :
            : "r"(_tmem_O_acc), "r"(256)
            : "memory");
    }
}

extern "C" int launch_prefill_attention(void* Q, void* KV, void* V, void* rope_cos_sin, void* O, void* lse, void* output_reciprocal, int items, void* stream) {
    if (items < 1 || items > 208) return (int)cudaErrorInvalidValue;       // the work list holds 208 items
    const uintptr_t _payload_output_reciprocal = reinterpret_cast<uintptr_t>(output_reciprocal);
    static_assert(sizeof(float) <= sizeof(uintptr_t));
    float _scalar_output_reciprocal;
    std::memcpy(&_scalar_output_reciprocal, &_payload_output_reciprocal, sizeof(float));
    CUtensorMap tma_Q;
    {
        uint64_t globalDim[3]     = {(uint64_t)128, (uint64_t)16, (uint64_t)3328};
        uint64_t globalStrides[2] = {(uint64_t)128, (uint64_t)2048};
        uint32_t boxDim[3]        = {128, 1, 128};
        uint32_t elemStrides[3]   = {1, 1, 1};
        CUresult _tma_status = cuTensorMapEncodeTiled(
            &tma_Q,
            CU_TENSOR_MAP_DATA_TYPE_UINT8,
            3, (void*)Q, globalDim, globalStrides, boxDim, elemStrides,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_NONE,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (_tma_status != CUDA_SUCCESS) return (int)_tma_status;
    }
    CUtensorMap tma_KV;
    {
        uint64_t globalDim[3]     = {(uint64_t)128, (uint64_t)6656, (uint64_t)16};
        uint64_t globalStrides[2] = {(uint64_t)128, (uint64_t)851968};
        uint32_t boxDim[3]        = {128, 128, 1};
        uint32_t elemStrides[3]   = {1, 1, 1};
        CUresult _tma_status = cuTensorMapEncodeTiled(
            &tma_KV,
            CU_TENSOR_MAP_DATA_TYPE_UINT8,
            3, (void*)KV, globalDim, globalStrides, boxDim, elemStrides,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_NONE,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (_tma_status != CUDA_SUCCESS) return (int)_tma_status;
    }
    CUtensorMap tma_V;
    {
        uint64_t globalDim[3]     = {(uint64_t)128, (uint64_t)6656, (uint64_t)8};
        uint64_t globalStrides[2] = {(uint64_t)128, (uint64_t)851968};
        uint32_t boxDim[3]        = {128, 128, 1};
        uint32_t elemStrides[3]   = {1, 1, 1};
        CUresult _tma_status = cuTensorMapEncodeTiled(
            &tma_V,
            CU_TENSOR_MAP_DATA_TYPE_UINT8,
            3, (void*)V, globalDim, globalStrides, boxDim, elemStrides,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_NONE,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (_tma_status != CUDA_SUCCESS) return (int)_tma_status;
    }
    CUtensorMap tma_O;
    {
        uint64_t globalDim[3]     = {(uint64_t)128, (uint64_t)16, (uint64_t)3328};
        uint64_t globalStrides[2] = {(uint64_t)128, (uint64_t)2048};
        uint32_t boxDim[3]        = {128, 1, 128};
        uint32_t elemStrides[3]   = {1, 1, 1};
        CUresult _tma_status = cuTensorMapEncodeTiled(
            &tma_O,
            CU_TENSOR_MAP_DATA_TYPE_UINT8,
            3, (void*)O, globalDim, globalStrides, boxDim, elemStrides,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_NONE,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (_tma_status != CUDA_SUCCESS) return (int)_tma_status;
    }
    cudaFuncSetAttribute(prefill_attention, cudaFuncAttributeMaxDynamicSharedMemorySize, 166144);
    dim3 grid(items < 20 ? items : 20, 1);                    // every block has an item (a block without one does not end)
    dim3 block(512);
    prefill_attention<<<grid, block, 166144, (cudaStream_t)stream>>>(
        tma_Q, tma_KV, tma_V, (const float*)rope_cos_sin, tma_O, (float*)lse, _scalar_output_reciprocal, items
    );
    cudaError_t _err = cudaGetLastError();
    return (int)_err;
}

extern "C" int load_prefill_attention(void) {
    cudaFuncAttributes attributes;
    return (int)cudaFuncGetAttributes(&attributes, prefill_attention);
}
