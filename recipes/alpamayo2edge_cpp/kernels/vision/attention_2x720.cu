// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Full attention within each of 2 images of 720 patches (a layer of the vision encoder), fp16 in and out:
// out = softmax(q . k / sqrt(dim)) . v, separately for each image. 16 heads of 72 channels.
//
// Continuous-pipeline 2-Q-tile Shared-KV architecture (20 CTAs = 1 CTA/SM, 96 items = 2 images x 16 heads x 3 Q-pairs):
//   - Consecutive Q-pairs of each (image, head) are assigned to the same CTA so K[0..5] and V[0..5]
//     remain hot in L2 across all 3 Q-pairs.
//   - Single straight-line step loop across all items (zero pipeline drain between items), with inline
//     O_acc rescaling (eliminating the 4-warp Correction warpgroup -> 384 threads, 0 register spills),
//     dedicated sO buffers per warpgroup, coalesced TMA stores, and early c==5 XU handoff between WG0 and WG1.

#include <cstdint>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

__device__ __forceinline__ uint64_t smem_desc_swz128b(uint32_t addr, uint32_t lbo, uint32_t sbo) {
    uint64_t desc = 0;
    desc |= ((uint64_t)(addr >> 4)) & 0x3FFF;
    desc |= ((uint64_t)(lbo >> 4) & 0x3FFF) << 16;
    desc |= ((uint64_t)(sbo >> 4) & 0x3FFF) << 32;
    desc |= (1ULL << 46);
    desc |= ((uint64_t)2) << 61;  // 128B swizzle
    return desc;
}

__device__ __forceinline__ uint64_t smem_desc_swz32b(uint32_t addr, uint32_t lbo, uint32_t sbo) {
    uint64_t desc = 0;
    desc |= ((uint64_t)(addr >> 4)) & 0x3FFF;
    desc |= ((uint64_t)(lbo >> 4) & 0x3FFF) << 16;
    desc |= ((uint64_t)(sbo >> 4) & 0x3FFF) << 32;
    desc |= (1ULL << 46);
    desc |= ((uint64_t)6) << 61;  // 32B swizzle
    return desc;
}

__device__ __forceinline__ uint32_t elect_one() {
    uint32_t pred = 0;
    asm volatile(
        "{\n\t"
        ".reg .pred %%px;\n\t"
        "elect.sync _|%%px, 0xffffffff;\n\t"
        "@%%px mov.s32 %0, 1;\n\t"
        "}"
        : "+r"(pred));
    return pred;
}

__device__ __forceinline__ unsigned int cvt_f16x2(float lo, float hi) {
    unsigned int r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ void mbar_wait(uint32_t bar_addr, int& phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred _p;\n\t"
        "_mbar_w_%=:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 _p, [%0], %1;\n\t"
        "@!_p bra _mbar_w_%=;\n\t"
        "}"
        :
        : "r"(bar_addr), "r"(phase)
        : "memory");
    phase ^= 1;
}

__device__ __forceinline__ void mbar_arrive(uint32_t bar_addr) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(bar_addr) : "memory");
}

__device__ __forceinline__ void tcgen05_commit(uint32_t bar_addr) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n" :: "r"(bar_addr) : "memory");
}

__device__ __forceinline__ void store_sw128b_row64(half* dst, int row, const float* vals) {
    int phase = row & 7;
    uint4* dst4 = reinterpret_cast<uint4*>(dst + row * 64);
    #pragma unroll
    for (int g = 0; g < 8; g++) {
        uint4 v;
        v.x = cvt_f16x2(vals[g * 8 + 0], vals[g * 8 + 1]);
        v.y = cvt_f16x2(vals[g * 8 + 2], vals[g * 8 + 3]);
        v.z = cvt_f16x2(vals[g * 8 + 4], vals[g * 8 + 5]);
        v.w = cvt_f16x2(vals[g * 8 + 6], vals[g * 8 + 7]);
        dst4[g ^ phase] = v;
    }
}

__device__ __forceinline__ void store_sw32b_row16(half* dst, int row, const float* vals) {
    int phase = (row >> 2) & 1;
    uint4* dst4 = reinterpret_cast<uint4*>(dst + row * 16);
    #pragma unroll
    for (int g = 0; g < 2; g++) {
        uint4 v;
        v.x = cvt_f16x2(vals[g * 8 + 0], vals[g * 8 + 1]);
        v.y = cvt_f16x2(vals[g * 8 + 2], vals[g * 8 + 3]);
        v.z = cvt_f16x2(vals[g * 8 + 4], vals[g * 8 + 5]);
        v.w = cvt_f16x2(vals[g * 8 + 6], vals[g * 8 + 7]);
        dst4[g ^ phase] = v;
    }
}

// 96 items = 32 (img, head) pairs x 3 Q-pairs (q0..q1, q2..q3, q4..q5) across 20 CTAs:
//   blockIdx 0..15: 5 items each (80 items)
//   blockIdx 16..19: 4 items each (16 items) — finish ~9 us early to start vision_attention_4x364!
__device__ __forceinline__ void block_item_range(int bid, int& start, int& count) {
    if (bid < 16) {
        start = bid * 5;
        count = 5;
    } else {
        start = 80 + (bid - 16) * 4;
        count = 4;
    }
}

__device__ __forceinline__ void decode_item(int gid, int& img, int& head, int& q0_row) {
    int ih = gid / 3;
    int qp = gid - ih * 3;
    img = ih >> 4;
    head = ih & 15;
    q0_row = qp * 256;
}

// SMEM layout (total 230,400 B = 225 KiB <= 232,448 B):
//   q_smem[4]  [0      .. 65536)    4 x 128 x 64 fp16 (SW128B)  (2 stages x 2 Q-tiles)
//   q_tail[4]  [65536  .. 81920)    4 x 128 x 16 fp16 (SW32B)
//   k_raw[2]   [81920  .. 114688)   2 x 128 x 64 fp16 (SW128B)
//   k_tail[2]  [114688 .. 122880)   2 x 128 x 16 fp16 (SW32B)
//   v_smem[2]  [122880 .. 188416)   2 x 128 x 128 fp16 (SW128B)
//   sO[2]      [188416 .. 221184)   2 x 128 x 64 fp16 (SW128B)  (dedicated per WG)
//   sO_lo[2]   [221184 .. 229376)   2 x 128 x 16 fp16 (SW32B)
//   mbar[30]   [229376 .. 229616)   30 x 8 B
//   tmem_smem  [229632 .. 229636)    4 B
static constexpr int kSmemBytes = 230400;

static constexpr int kBarQFull0    = 0;   // 0..3
static constexpr int kBarQEmpty0   = 4;   // 4..7
static constexpr int kBarKFull0    = 8;   // 8..9
static constexpr int kBarKEmpty0   = 10;  // 10..11
static constexpr int kBarVFull0    = 12;  // 12..13
static constexpr int kBarVEmpty0   = 14;  // 14..15
static constexpr int kBarSFull0    = 16;  // 16..17 (wg 0, 1)
static constexpr int kBarPFull0    = 18;  // 18..19 (wg 0, 1, cnt=4)
static constexpr int kBarODone0    = 20;  // 20..21 (wg 0, 1)
static constexpr int kBarOFree0    = 22;  // 22..23 (wg 0, 1, cnt=4)
static constexpr int kBarOSmFull0  = 24;  // 24..25 (wg 0, 1, cnt=4)
static constexpr int kBarOSmEmpty0 = 26;  // 26..27 (wg 0, 1)
static constexpr int kBarWgTurn0   = 28;  // 28..29 (wg 0, 1)
static constexpr int kNumBars      = 30;

}  // namespace

__global__ void __launch_bounds__(384, 1) vision_attention_2x720(
    const __grid_constant__ CUtensorMap tma_Q,
    const __grid_constant__ CUtensorMap tma_Q_tail,
    const __grid_constant__ CUtensorMap tma_K,
    const __grid_constant__ CUtensorMap tma_K_tail,
    const __grid_constant__ CUtensorMap tma_V,
    const __grid_constant__ CUtensorMap tma_O,
    const __grid_constant__ CUtensorMap tma_O_lo,
    float* __restrict__ lse) {
    (void)lse;
    const int warp_idx = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);
    const int wg_idx = warp_idx >> 2;
    const int local_warp = warp_idx & 3;
    const int lane_id = threadIdx.x & 31;

    extern __shared__ __align__(1024) char smem[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t mbar_base = smem_base + 229376u;
    uint32_t* tmem_smem = reinterpret_cast<uint32_t*>(smem + 229632);

    if (warp_idx == 9) {
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n"
            :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(tmem_smem))) : "memory");
    }
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int i = 0; i < kNumBars; i++) {
            uint32_t cnt = (i == kBarPFull0 || i == kBarPFull0 + 1 ||
                            i == kBarOFree0 || i == kBarOFree0 + 1 ||
                            i == kBarOSmFull0 || i == kBarOSmFull0 + 1) ? 4u : 1u;
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                         :: "r"(mbar_base + (uint32_t)(i * 8)), "r"(cnt) : "memory");
        }
        for (int i = 0; i < 4; i++) mbar_arrive(mbar_base + (uint32_t)((kBarQEmpty0 + i) * 8));
        for (int i = 0; i < 2; i++) mbar_arrive(mbar_base + (uint32_t)((kBarKEmpty0 + i) * 8));
        for (int i = 0; i < 2; i++) mbar_arrive(mbar_base + (uint32_t)((kBarVEmpty0 + i) * 8));
        for (int i = 0; i < 2; i++) mbar_arrive(mbar_base + (uint32_t)((kBarOSmEmpty0 + i) * 8));
        mbar_arrive(mbar_base + (uint32_t)(kBarWgTurn0 * 8));
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncthreads();
    const uint32_t tmem_base = *tmem_smem;

    int item_start, item_count;
    block_item_range(blockIdx.x, item_start, item_count);

    if (wg_idx < 2) {
        // WG0 (warps 0..3, qt=0) and WG1 (warps 4..7, qt=1)
        asm volatile("setmaxnreg.inc.sync.aligned.u32 192;\n" ::: "memory");

        const int wg = wg_idx;
        const uint32_t tmem_O = tmem_base + (uint32_t)(wg * 128);
        const uint32_t tmem_S = tmem_base + (uint32_t)(256 + wg * 128);
        const int tmem_row = local_warp * 32 + lane_id;
        const int tmem_row_addr = __shfl_sync(0xffffffffu, local_warp * 32, 0) << 16;

        half* sO = reinterpret_cast<half*>(smem + 188416 + wg * 16384);
        half* sO_lo = reinterpret_cast<half*>(smem + 221184 + wg * 4096);

        const uint32_t bar_S_full = mbar_base + (uint32_t)((kBarSFull0 + wg) * 8);
        const uint32_t bar_P_full = mbar_base + (uint32_t)((kBarPFull0 + wg) * 8);
        const uint32_t bar_O_done = mbar_base + (uint32_t)((kBarODone0 + wg) * 8);
        const uint32_t bar_O_free = mbar_base + (uint32_t)((kBarOFree0 + wg) * 8);
        const uint32_t bar_Osm_full = mbar_base + (uint32_t)((kBarOSmFull0 + wg) * 8);
        const uint32_t bar_Osm_empty = mbar_base + (uint32_t)((kBarOSmEmpty0 + wg) * 8);
        const uint32_t bar_turn_self = mbar_base + (uint32_t)((kBarWgTurn0 + wg) * 8);
        const uint32_t bar_turn_other = mbar_base + (uint32_t)((kBarWgTurn0 + (1 - wg)) * 8);

        int ph_S = 0;
        int ph_turn = 0;
        int ph_Od = 0;
        int ph_Osm_empty = 0;

        #pragma unroll 1
        for (int it = 0; it < item_count; it++) {
            float m_i = -1e+30f;
            float l_i = 0.0f;

            #pragma unroll 1
            for (int kv = 0; kv < 6; kv++) {
                mbar_wait(bar_turn_self, ph_turn);
                mbar_wait(bar_S_full, ph_S);
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                float s[128];
                float m_red[4];
                #pragma unroll
                for (int tc = 0; tc < 128; tc += 32) {
                    uint32_t rd_addr = tmem_S + tmem_row_addr + tc;
                    asm volatile(
                        "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32 "
                        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];\n"
                        : "=f"(s[tc + 0]), "=f"(s[tc + 1]), "=f"(s[tc + 2]), "=f"(s[tc + 3]),
                          "=f"(s[tc + 4]), "=f"(s[tc + 5]), "=f"(s[tc + 6]), "=f"(s[tc + 7]),
                          "=f"(s[tc + 8]), "=f"(s[tc + 9]), "=f"(s[tc + 10]), "=f"(s[tc + 11]),
                          "=f"(s[tc + 12]), "=f"(s[tc + 13]), "=f"(s[tc + 14]), "=f"(s[tc + 15]),
                          "=f"(s[tc + 16]), "=f"(s[tc + 17]), "=f"(s[tc + 18]), "=f"(s[tc + 19]),
                          "=f"(s[tc + 20]), "=f"(s[tc + 21]), "=f"(s[tc + 22]), "=f"(s[tc + 23]),
                          "=f"(s[tc + 24]), "=f"(s[tc + 25]), "=f"(s[tc + 26]), "=f"(s[tc + 27]),
                          "=f"(s[tc + 28]), "=f"(s[tc + 29]), "=f"(s[tc + 30]), "=f"(s[tc + 31]),
                          "=f"(m_red[tc / 32])
                        : "r"(rd_addr));
                }
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

                float m_ij;
                if (kv == 5) {
                    // Valid keys in tile 5 are 0..79 (720 - 640 = 80); mask 80..127.
                    #pragma unroll
                    for (int j = 80; j < 128; j++) s[j] = -INFINITY;
                    float m2a = fmaxf(fmaxf(s[64], s[65]), fmaxf(s[66], s[67]));
                    float m2b = fmaxf(fmaxf(s[68], s[69]), fmaxf(s[70], s[71]));
                    float m2c = fmaxf(fmaxf(s[72], s[73]), fmaxf(s[74], s[75]));
                    float m2d = fmaxf(fmaxf(s[76], s[77]), fmaxf(s[78], s[79]));
                    m_ij = fmaxf(fmaxf(m_red[0], m_red[1]), fmaxf(fmaxf(m2a, m2b), fmaxf(m2c, m2d)));
                } else {
                    m_ij = fmaxf(fmaxf(m_red[0], m_red[1]), fmaxf(m_red[2], m_red[3]));
                }

                constexpr float kScaleLog2e = 0.17002324109946493f;
                m_ij *= kScaleLog2e;
                float m_new = (m_ij > m_i + 8.0f) ? m_ij : m_i;
                float alpha = m_i - m_new;
                if (alpha == 0.0f) {
                    alpha = 1.0f;
                } else {
                    asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(alpha));
                }

                if (kv != 0 && __any_sync(0xffffffffu, alpha < 1.0f)) {
                    #pragma unroll 1
                    for (int cc = 0; cc < 80; cc += 16) {
                        float oc[16];
                        uint32_t rd_o = tmem_O + tmem_row_addr + cc;
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                            "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
                            : "=f"(oc[0]), "=f"(oc[1]), "=f"(oc[2]), "=f"(oc[3]),
                              "=f"(oc[4]), "=f"(oc[5]), "=f"(oc[6]), "=f"(oc[7]),
                              "=f"(oc[8]), "=f"(oc[9]), "=f"(oc[10]), "=f"(oc[11]),
                              "=f"(oc[12]), "=f"(oc[13]), "=f"(oc[14]), "=f"(oc[15])
                            : "r"(rd_o));
                        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                        #pragma unroll
                        for (int i = 0; i < 16; i++) oc[i] *= alpha;
                        #pragma unroll
                        for (int tc = 0; tc < 16; tc += 8) {
                            uint32_t wr_o = tmem_O + tmem_row_addr + cc + tc;
                            asm volatile(
                                "tcgen05.st.sync.aligned.32x32b.x8.b32 [%8], {%0, %1, %2, %3, %4, %5, %6, %7};\n"
                                :: "f"(oc[tc+0]), "f"(oc[tc+1]), "f"(oc[tc+2]), "f"(oc[tc+3]),
                                   "f"(oc[tc+4]), "f"(oc[tc+5]), "f"(oc[tc+6]), "f"(oc[tc+7]),
                                   "r"(wr_o));
                        }
                    }
                    asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
                }

                float m_neg = -m_new;
                float ps_sum[8];
                #pragma unroll
                for (int c = 0; c < 8; c++) {
                    float sum = 0.0f;
                    unsigned int p8[8];
                    #pragma unroll
                    for (int k = 0; k < 8; k++) {
                        float e0 = fmaf(kScaleLog2e, s[c + 16 * k], m_neg);
                        float e1 = fmaf(kScaleLog2e, s[c + 16 * k + 8], m_neg);
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(e0));
                        asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(e1));
                        sum = __fadd_rn(sum, e0);
                        sum = __fadd_rn(sum, e1);
                        p8[k] = cvt_f16x2(e0, e1);
                    }
                    ps_sum[c] = sum;
                    uint32_t wr_addr = tmem_S + tmem_row_addr + c * 8;
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x8.b32 [%8], {%0, %1, %2, %3, %4, %5, %6, %7};\n"
                        :: "r"(p8[0]), "r"(p8[1]), "r"(p8[2]), "r"(p8[3]),
                           "r"(p8[4]), "r"(p8[5]), "r"(p8[6]), "r"(p8[7]),
                           "r"(wr_addr) : "memory");
                    if (c == 5 && local_warp == 0 && elect_one()) {
                        mbar_arrive(bar_turn_other);
                    }
                }
                m_i = m_new;
                asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
                if (elect_one()) mbar_arrive(bar_P_full);

                float p_sum = __fadd_rn(
                    __fadd_rn(__fadd_rn(ps_sum[0], ps_sum[2]), __fadd_rn(ps_sum[4], ps_sum[6])),
                    __fadd_rn(__fadd_rn(ps_sum[1], ps_sum[3]), __fadd_rn(ps_sum[5], ps_sum[7])));
                l_i = fmaf(alpha, l_i, p_sum);
            }

            // Epilogue: load O_acc -> release O_free -> write dedicated sO[wg] + sO_lo[wg] -> Warp 10 TMA store.
            mbar_wait(bar_O_done, ph_Od);
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            float inv_l = __frcp_rn(l_i);

            float o_main[64];
            #pragma unroll
            for (int tc = 0; tc < 64; tc += 32) {
                uint32_t rd_addr = tmem_O + tmem_row_addr + tc;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                    : "=f"(o_main[tc + 0]), "=f"(o_main[tc + 1]), "=f"(o_main[tc + 2]), "=f"(o_main[tc + 3]),
                      "=f"(o_main[tc + 4]), "=f"(o_main[tc + 5]), "=f"(o_main[tc + 6]), "=f"(o_main[tc + 7]),
                      "=f"(o_main[tc + 8]), "=f"(o_main[tc + 9]), "=f"(o_main[tc + 10]), "=f"(o_main[tc + 11]),
                      "=f"(o_main[tc + 12]), "=f"(o_main[tc + 13]), "=f"(o_main[tc + 14]), "=f"(o_main[tc + 15]),
                      "=f"(o_main[tc + 16]), "=f"(o_main[tc + 17]), "=f"(o_main[tc + 18]), "=f"(o_main[tc + 19]),
                      "=f"(o_main[tc + 20]), "=f"(o_main[tc + 21]), "=f"(o_main[tc + 22]), "=f"(o_main[tc + 23]),
                      "=f"(o_main[tc + 24]), "=f"(o_main[tc + 25]), "=f"(o_main[tc + 26]), "=f"(o_main[tc + 27]),
                      "=f"(o_main[tc + 28]), "=f"(o_main[tc + 29]), "=f"(o_main[tc + 30]), "=f"(o_main[tc + 31])
                    : "r"(rd_addr));
            }
            float o_tail[16];
            {
                uint32_t rd_addr = tmem_O + tmem_row_addr + 64;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
                    : "=f"(o_tail[0]), "=f"(o_tail[1]), "=f"(o_tail[2]), "=f"(o_tail[3]),
                      "=f"(o_tail[4]), "=f"(o_tail[5]), "=f"(o_tail[6]), "=f"(o_tail[7]),
                      "=f"(o_tail[8]), "=f"(o_tail[9]), "=f"(o_tail[10]), "=f"(o_tail[11]),
                      "=f"(o_tail[12]), "=f"(o_tail[13]), "=f"(o_tail[14]), "=f"(o_tail[15])
                    : "r"(rd_addr));
            }
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
            if (elect_one()) mbar_arrive(bar_O_free);

            #pragma unroll
            for (int i = 0; i < 64; i++) o_main[i] *= inv_l;
            #pragma unroll
            for (int i = 0; i < 16; i++) o_tail[i] *= inv_l;

            mbar_wait(bar_Osm_empty, ph_Osm_empty);
            store_sw128b_row64(sO, tmem_row, o_main);
            store_sw32b_row16(sO_lo, tmem_row, o_tail);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncwarp();
            if (elect_one()) mbar_arrive(bar_Osm_full);
        }
    } else {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 64;\n" ::: "memory");

        if (warp_idx == 8) {
            int ph_Qe0 = 0, ph_Qe1 = 0, ph_Qe2 = 0, ph_Qe3 = 0;
            int ph_Ke0 = 0, ph_Ke1 = 0;
            int ph_Ve0 = 0, ph_Ve1 = 0;

            auto load_Q = [&](int qs, int img, int head, int q_row) {
                uint32_t bar_e = mbar_base + (uint32_t)((kBarQEmpty0 + qs) * 8);
                if (qs == 0)      mbar_wait(bar_e, ph_Qe0);
                else if (qs == 1) mbar_wait(bar_e, ph_Qe1);
                else if (qs == 2) mbar_wait(bar_e, ph_Qe2);
                else              mbar_wait(bar_e, ph_Qe3);
                if (elect_one()) {
                    uint32_t bar_f = mbar_base + (uint32_t)((kBarQFull0 + qs) * 8);
                    asm volatile(
                        "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];\n"
                        "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%7], [%8, {%9, %3, %4, %5}], [%6];\n"
                        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%6], 20480;\n"
                        :: "r"(smem_base + (uint32_t)(qs * 16384)), "l"(&tma_Q), "r"(0u), "r"((uint32_t)q_row),
                           "r"((uint32_t)head), "r"((uint32_t)img), "r"(bar_f),
                           "r"(smem_base + 65536u + (uint32_t)(qs * 4096)), "l"(&tma_Q_tail), "r"(64u) : "memory");
                }
            };
            auto load_K = [&](int ks, int img, int head, int kv) {
                if (ks == 0) mbar_wait(mbar_base + kBarKEmpty0 * 8, ph_Ke0);
                else         mbar_wait(mbar_base + (kBarKEmpty0 + 1) * 8, ph_Ke1);
                if (elect_one()) {
                    uint32_t bar_f = mbar_base + (uint32_t)((kBarKFull0 + ks) * 8);
                    asm volatile(
                        "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];\n"
                        "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%7], [%8, {%9, %3, %4, %5}], [%6];\n"
                        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%6], 20480;\n"
                        :: "r"(smem_base + 81920u + (uint32_t)(ks * 16384)), "l"(&tma_K), "r"(0u), "r"((uint32_t)(kv * 128)),
                           "r"((uint32_t)head), "r"((uint32_t)img), "r"(bar_f),
                           "r"(smem_base + 114688u + (uint32_t)(ks * 4096)), "l"(&tma_K_tail), "r"(64u) : "memory");
                }
            };
            auto load_V = [&](int ks, int img, int head, int kv) {
                if (ks == 0) mbar_wait(mbar_base + kBarVEmpty0 * 8, ph_Ve0);
                else         mbar_wait(mbar_base + (kBarVEmpty0 + 1) * 8, ph_Ve1);
                if (elect_one()) {
                    uint32_t bar_f = mbar_base + (uint32_t)((kBarVFull0 + ks) * 8);
                    uint32_t sv = smem_base + 122880u + (uint32_t)(ks * 32768);
                    uint32_t v_row8 = (uint32_t)((img * 720 + kv * 128) >> 3);
                    asm volatile(
                        "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %2, %4}], [%5];\n"
                        "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%6], [%1, {%7, %3, %2, %4}], [%5];\n"
                        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%5], 32768;\n"
                        :: "r"(sv), "l"(&tma_V), "r"(0u), "r"(v_row8), "r"((uint32_t)head),
                           "r"(bar_f), "r"(sv + 16384u), "r"(64u) : "memory");
                }
            };

            for (int it = 0; it < item_count; it++) {
                int img, head, q0_row;
                decode_item(item_start + it, img, head, q0_row);
                int q_base = (it & 1) * 2;
                load_Q(q_base + 0, img, head, q0_row);
                load_K(0, img, head, 0);
                load_Q(q_base + 1, img, head, q0_row + 128);
                load_V(0, img, head, 0);
                for (int kv = 1; kv < 6; kv++) {
                    load_K(kv & 1, img, head, kv);
                    load_V(kv & 1, img, head, kv);
                }
            }
        } else if (warp_idx == 9) {
            // Deterministic continuous-step MMA loop across all item_count * 12 steps (zero item-boundary drain!).
            int ph_Qf0 = 0, ph_Qf1 = 0, ph_Qf2 = 0, ph_Qf3 = 0;
            int ph_Kf0 = 0, ph_Kf1 = 0;
            int ph_Vf0 = 0, ph_Vf1 = 0;
            int ph_Pf0 = 0, ph_Pf1 = 0;
            int ph_Of0 = 0, ph_Of1 = 0;
            const uint32_t dm0 = 0, dm1 = 0, dm2 = 0, dm3 = 0;

            const int total_steps = item_count * 12;

            auto issue_S = [&](int step) {
                int it = step / 12;
                int rem = step - it * 12;
                int kv = rem >> 1;
                int wg = rem & 1;
                int qs = (it & 1) * 2 + wg;
                int ks = kv & 1;

                // Per PTX ISA 9.7.18.6.2, tcgen05.mma.cta_group::1 A-operand reads (issue_O) and
                // subsequent D-accumulator writes (issue_S) issued by warp 9 are implicitly pipelined.
                if (kv == 0) {
                    uint32_t bar_q = mbar_base + (uint32_t)((kBarQFull0 + qs) * 8);
                    if (qs == 0)      mbar_wait(bar_q, ph_Qf0);
                    else if (qs == 1) mbar_wait(bar_q, ph_Qf1);
                    else if (qs == 2) mbar_wait(bar_q, ph_Qf2);
                    else              mbar_wait(bar_q, ph_Qf3);
                }
                if (wg == 0) {
                    if (ks == 0) mbar_wait(mbar_base + kBarKFull0 * 8, ph_Kf0);
                    else         mbar_wait(mbar_base + (kBarKFull0 + 1) * 8, ph_Kf1);
                }
                if (elect_one()) {
                    uint32_t tmem_S = tmem_base + (uint32_t)(256 + wg * 128);
                    uint64_t a_d = smem_desc_swz128b(smem_base + (uint32_t)(qs * 16384), 16, 1024);
                    uint64_t b_d = smem_desc_swz128b(smem_base + 81920u + (uint32_t)(ks * 16384), 16, 1024);
                    #pragma unroll
                    for (int ki = 0; ki < 4; ki++) {
                        asm volatile(
                            "{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %3, 0;\n\t"
                            "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, 0x08200010, {%4, %5, %6, %7}, p;\n\t}"
                            :: "r"(tmem_S), "l"(a_d), "l"(b_d), "r"(ki),
                               "r"(dm0), "r"(dm1), "r"(dm2), "r"(dm3) : "memory");
                        a_d += 2;
                        b_d += 2;
                    }
                    uint64_t at_d = smem_desc_swz32b(smem_base + 65536u + (uint32_t)(qs * 4096), 16, 256);
                    uint64_t bt_d = smem_desc_swz32b(smem_base + 114688u + (uint32_t)(ks * 4096), 16, 256);
                    asm volatile(
                        "{\n\t.reg .pred p;\n\tsetp.ne.u32 p, 1, 0;\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, 0x08200010, {%3, %4, %5, %6}, p;\n\t}"
                        :: "r"(tmem_S), "l"(at_d), "l"(bt_d),
                           "r"(dm0), "r"(dm1), "r"(dm2), "r"(dm3) : "memory");
                    tcgen05_commit(mbar_base + (uint32_t)((kBarSFull0 + wg) * 8));
                    if (kv == 5) tcgen05_commit(mbar_base + (uint32_t)((kBarQEmpty0 + qs) * 8));
                    if (wg == 1) tcgen05_commit(mbar_base + (uint32_t)((kBarKEmpty0 + ks) * 8));
                }
            };

            issue_S(0);

            #pragma unroll 1
            for (int step = 0; step < total_steps; step++) {
                if (step + 1 < total_steps) {
                    issue_S(step + 1);
                }

                int it = step / 12;
                int rem = step - it * 12;
                int kv = rem >> 1;
                int wg = rem & 1;
                int ks = kv & 1;

                if (wg == 0) mbar_wait(mbar_base + kBarPFull0 * 8, ph_Pf0);
                else         mbar_wait(mbar_base + (kBarPFull0 + 1) * 8, ph_Pf1);

                if (wg == 0) {
                    if (ks == 0) mbar_wait(mbar_base + kBarVFull0 * 8, ph_Vf0);
                    else         mbar_wait(mbar_base + (kBarVFull0 + 1) * 8, ph_Vf1);
                }
                if (kv == 0 && it > 0) {
                    if (wg == 0) mbar_wait(mbar_base + kBarOFree0 * 8, ph_Of0);
                    else         mbar_wait(mbar_base + (kBarOFree0 + 1) * 8, ph_Of1);
                }
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                if (elect_one()) {
                    uint32_t tmem_O = tmem_base + (uint32_t)(wg * 128);
                    uint32_t a_tm = tmem_base + (uint32_t)(256 + wg * 128);
                    uint64_t b_v = smem_desc_swz128b(smem_base + 122880u + (uint32_t)(ks * 32768), 16384, 1024);
                    #pragma unroll
                    for (int ki = 0; ki < 8; ki++) {
                        int acc_en = (kv == 0 && ki == 0) ? 0 : 1;
                        asm volatile(
                            "{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %3, 0;\n\t"
                            "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, 0x08150010, {%4, %5, %6, %7}, p;\n\t}"
                            :: "r"(tmem_O), "r"(a_tm), "l"(b_v), "r"(acc_en),
                               "r"(dm0), "r"(dm1), "r"(dm2), "r"(dm3) : "memory");
                        a_tm += 8;
                        b_v += 128;
                    }
                    if (kv == 5) tcgen05_commit(mbar_base + (uint32_t)((kBarODone0 + wg) * 8));
                    if (wg == 1) tcgen05_commit(mbar_base + (uint32_t)((kBarVEmpty0 + ks) * 8));
                }
            }
        } else if (warp_idx == 10) {
            int ph_f0 = 0, ph_f1 = 0;
            for (int it = 0; it < item_count; it++) {
                int img, head, q0_row;
                decode_item(item_start + it, img, head, q0_row);

                mbar_wait(mbar_base + kBarOSmFull0 * 8, ph_f0);
                if (elect_one()) {
                    asm volatile(
                        "cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%1, %2, %3, %4}], [%5];\n"
                        "cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%6, {%7, %2, %3, %4}], [%8];\n"
                        "cp.async.bulk.commit_group;\n"
                        :: "l"(&tma_O), "r"(0u), "r"((uint32_t)q0_row), "r"((uint32_t)head), "r"((uint32_t)img), "r"(smem_base + 188416u),
                           "l"(&tma_O_lo), "r"(64u), "r"(smem_base + 221184u) : "memory");
                }
                mbar_wait(mbar_base + (kBarOSmFull0 + 1) * 8, ph_f1);
                if (elect_one()) {
                    asm volatile(
                        "cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%1, %2, %3, %4}], [%5];\n"
                        "cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%6, {%7, %2, %3, %4}], [%8];\n"
                        "cp.async.bulk.commit_group;\n"
                        "cp.async.bulk.wait_group.read 0;\n"
                        :: "l"(&tma_O), "r"(0u), "r"((uint32_t)(q0_row + 128)), "r"((uint32_t)head), "r"((uint32_t)img), "r"(smem_base + 204800u),
                           "l"(&tma_O_lo), "r"(64u), "r"(smem_base + 225280u) : "memory");
                    mbar_arrive(mbar_base + kBarOSmEmpty0 * 8);
                    mbar_arrive(mbar_base + (kBarOSmEmpty0 + 1) * 8);
                }
            }
        }
    }

    __syncthreads();
    if (warp_idx == 9) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem_base) : "memory");
    }
}

extern "C" int launch_vision_attention_2x720(void* Q, void* K, void* V, void* O, void* lse, void* stream) {
    CUtensorMap tma_Q, tma_Q_tail, tma_K, tma_K_tail, tma_V, tma_O, tma_O_lo;
    {
        uint64_t gdim[4] = {72, 720, 16, 2};
        uint64_t gstr[3] = {2304, 144, 1658880};
        uint32_t b64[4] = {64, 128, 1, 1};
        uint32_t b16[4] = {16, 128, 1, 1};
        uint32_t estr[4] = {1, 1, 1, 1};
        CUresult st;
        st = cuTensorMapEncodeTiled(&tma_Q, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, Q, gdim, gstr, b64, estr,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (st != CUDA_SUCCESS) return (int)st;
        st = cuTensorMapEncodeTiled(&tma_Q_tail, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, Q, gdim, gstr, b16, estr,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
                                    CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (st != CUDA_SUCCESS) return (int)st;
        st = cuTensorMapEncodeTiled(&tma_K, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, K, gdim, gstr, b64, estr,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (st != CUDA_SUCCESS) return (int)st;
        st = cuTensorMapEncodeTiled(&tma_K_tail, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, K, gdim, gstr, b16, estr,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
                                    CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (st != CUDA_SUCCESS) return (int)st;
        st = cuTensorMapEncodeTiled(&tma_O, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, O, gdim, gstr, b64, estr,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (st != CUDA_SUCCESS) return (int)st;
        st = cuTensorMapEncodeTiled(&tma_O_lo, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, O, gdim, gstr, b16, estr,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
                                    CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (st != CUDA_SUCCESS) return (int)st;
    }
    {
        uint64_t gdim[4] = {72, 180, 8, 16};
        uint64_t gstr[3] = {18432, 2304, 144};
        uint32_t bv64[4] = {64, 16, 8, 1};
        uint32_t estr[4] = {1, 1, 1, 1};
        CUresult st = cuTensorMapEncodeTiled(&tma_V, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, V, gdim, gstr, bv64, estr,
                                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                             CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (st != CUDA_SUCCESS) return (int)st;
    }

    cudaFuncSetAttribute(vision_attention_2x720, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
    vision_attention_2x720<<<dim3(20, 1, 1), dim3(384, 1, 1), kSmemBytes, (cudaStream_t)stream>>>(
        tma_Q, tma_Q_tail, tma_K, tma_K_tail, tma_V, tma_O, tma_O_lo, (float*)lse);
    return (int)cudaGetLastError();
}

extern "C" int load_vision_attention_2x720(void) {
    cudaFuncAttributes attributes;
    return (int)cudaFuncGetAttributes(&attributes, vision_attention_2x720);
}
