// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// a2e_fp8_verify/attention.cuh: the verify pass's attention (A2eFvAttentionEarly, A2eFvAttentionLate): the block's 32
// query rows over the cache, causal inside the block; each KV head's cache tiles are split between two instructions,
// and the one with the earlier half merges their results. The draft megakernels run it too.
//
// This file is generated and is not edited by hand; its code carries no comments. Its code is in namespace
// megakernel and names PTX instructions and CUDA facilities through megakernel_primitives.cuh (namespace mk).
#pragma once

#include "megakernel_runtime.cuh"
#include "megakernel_primitives.cuh"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include "a2e_fp8_verify/verify.cuh"

namespace megakernel {

namespace a2e_fv {

static constexpr float NONE = -3.4028234663852886e+38f;

__device__ static __forceinline__ float ex2_ftz(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ static __forceinline__ float ex2(float x) { float y; asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ static __forceinline__ float rcp(float x) { float y; asm("rcp.rn.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

__device__ static __forceinline__ uint32_t e4m3x2(float a, float b) {
    uint16_t w;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(w) : "f"(b), "f"(a));
    return w;
}
__device__ static __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) { return e4m3x2(a, b) | (e4m3x2(c, d) << 16); }

__device__ static __forceinline__ void tmem_st32(uint32_t addr, const float (&v)[32]) {
    asm volatile("{tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, "
                 "%17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};}"
        :: "r"(addr), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]),
           "f"(v[8]), "f"(v[9]), "f"(v[10]), "f"(v[11]), "f"(v[12]), "f"(v[13]), "f"(v[14]), "f"(v[15]),
           "f"(v[16]), "f"(v[17]), "f"(v[18]), "f"(v[19]), "f"(v[20]), "f"(v[21]), "f"(v[22]), "f"(v[23]),
           "f"(v[24]), "f"(v[25]), "f"(v[26]), "f"(v[27]), "f"(v[28]), "f"(v[29]), "f"(v[30]), "f"(v[31]) : "memory");
}

__device__ static __forceinline__ uint64_t smem_desc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint64_t swizzle) {
    return ((uint64_t)(addr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32) | (1ULL << 46) | (swizzle << 61);
}

__device__ static __forceinline__ void mma_k128(uint32_t acc, uint64_t a, uint64_t b, uint32_t idesc, uint32_t a_step, uint32_t b_step, bool accumulate) {
    #pragma unroll
    for (int ki = 0; ki < 4; ki++) {
        asm volatile("{.reg .pred p; setp.ne.u32 p, %4, 0; tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, %5, %5, %5}, p;}"
                     :: "r"(acc), "l"(a), "l"(b), "r"(idesc), "r"((ki > 0 || accumulate) ? 1u : 0u), "r"(0u) : "memory");
        a += a_step;
        b += b_step;
    }
}

struct Split {
    int t0, n;
    __device__ __forceinline__ Split(int len, int split) {
        const int total = (len + 127) / 128;
        t0 = total * split / 2;
        n = total * (split + 1) / 2 - t0;
    }
};

}

template <typename Config, typename Globals, int SPLIT, bool CAUSAL, int KSTEP, int FIRST, int SRC_Q, int SRC_KV, int SRC_VC, int SRC_ROW, int SRC_S, int SRC_WN, int SRC_P, int DST>
struct A2eFvAttention {
    static_assert(Config::CLUSTER_SIZE == 1 && Config::NUM_PAGES == 7 && Config::NUM_CONSUMER_WARPS == 8);
    static constexpr int RING = 5, MISC = 5, LAST = 6, ROWS = a2e_fv::ROWS;
    static constexpr int FULL = 0, FREE = RING, S_FULL = 2 * RING, S_FREE = S_FULL + 2, P_FULL = S_FREE + 2, P_FREE = P_FULL + 2;
    static constexpr int O_DONE = P_FREE + 2, O_FINAL = O_DONE + 1, Q_READY = O_FINAL + 1, PART_IN = Q_READY + 1, Q_IN = PART_IN + 1, SEM_COUNT = Q_IN + 1;
    static constexpr uint32_t IDESC_S = 0x08100010, IDESC_PV = 0x08118010;
    static constexpr int Q8 = 0, P8 = 8192, KL2 = 24576, RED = KL2 + 256, MAL = RED + 1024, FIN = MAL + 512, PML = FIN + 512;
    using half_tile = mk::st<a2e_fv::fp8, 64, 128>;
    using tt64 = mk::tt<float, 128, 64>;
    __device__ static __forceinline__ mk::semaphore &sem(state_t<Config> &s, int i) { return s.semaphores()[i]; }
    __device__ static __forceinline__ uint32_t page(state_t<Config> &s, int lid) {
        return static_cast<uint32_t>(__cvta_generic_to_shared(s.pages[s.lid_to_pid(lid)].ptr()));
    }
    template <typename T> __device__ static __forceinline__ T *misc(state_t<Config> &s, int offset) {
        return reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(s.pages[s.lid_to_pid(MISC)].ptr()) + offset);
    }
    __device__ static __forceinline__ int length(const Globals &g) { return g.template gls<SRC_ROW>().raw_ptr[0] + ROWS; }

    template <typename F>
    __device__ static __forceinline__ void for_tiles(int n, F &&f) {
        for (int base = 0; base < n; base += RING) {
            #pragma unroll
            for (int slot = 0; slot < RING; slot++)
                if (base + slot < n) f(base + slot, slot);
        }
    }

    __device__ static __forceinline__ int older(const instruction_t &inst) { return inst.num_src_input_barriers - (SPLIT == 0 ? 3 : 2); }
    __device__ static __forceinline__ void query_wait(const Globals &g, const instruction_t &inst) {
        barrier_range_wait<Config>(g, inst, older(inst) + inst.indices[2], older(inst) + inst.indices[2] + 1);
    }
    __device__ static __forceinline__ void cache_wait(const Globals &g, const instruction_t &inst) {
        barrier_range_wait<Config>(g, inst, 0, older(inst));
        barrier_range_wait<Config>(g, inst, older(inst) + 1 - inst.indices[2], older(inst) + 2 - inst.indices[2]);
    }

    struct controller {
        __device__ __forceinline__ static int lid_release_order(const Globals &g, state_t<Config> &s, int query) { return query; }

        __device__ __forceinline__ static int late_inputs(const Globals &g, state_t<Config> &s) {
            const auto &inst = s.instruction();
            return inst.indices[2] == 0 ? inst.num_src_input_barriers - older(inst) - 1 : inst.num_src_input_barriers;
        }
        __device__ __forceinline__ static int init_semaphores(const Globals &g, state_t<Config> &s) {
            const int lane = mk::laneid();
            const bool by_warp = (lane >= S_FREE && lane < S_FREE + 2) || (lane >= P_FULL && lane < P_FULL + 2);
            if (lane < SEM_COUNT) mk::init_semaphore(sem(s, lane), by_warp ? Config::NUM_CONSUMER_WARPS : 1);
            return SEM_COUNT;
        }
    };
    struct loader {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (!mk::warp::elect_leader()) return;
            const auto &inst = s.instruction();
            const int head = inst.indices[0], L = inst.indices[1];
            const int *rows = g.template gls<SRC_ROW>().raw_ptr;
            const int row = rows[FIRST];
            const a2e_fv::Split sp(rows[0] + ROWS, SPLIT);
            auto &kv = g.template gls<SRC_KV>();
            auto &vc = g.template gls<SRC_VC>();
            {
                const size_t at = ((size_t)head * 2 * kv.rows() + (size_t)sp.t0 * 128) * 128;
                const uint32_t bytes = (sp.n < RING ? sp.n : RING) * 16384;
                const uint8_t *k = reinterpret_cast<const uint8_t *>(kv.raw_ptr) + (size_t)KSTEP * L * a2e_fv::KV_HEADS * 2 * kv.rows() * 128 + at;
                const uint8_t *v = reinterpret_cast<const uint8_t *>(vc.raw_ptr) + (size_t)L * a2e_fv::KV_HEADS * 2 * vc.rows() * 128 + at;
                asm volatile("{cp.async.bulk.prefetch.L2.global [%0], %1;}" :: "l"(k), "r"(bytes) : "memory");
                asm volatile("{cp.async.bulk.prefetch.L2.global [%0], %1;}" :: "l"(v), "r"(bytes) : "memory");
            }
            s.page_wait(s.lid_to_pid(LAST));

            bool ready = false;
            for_tiles(sp.n, [&](int i, int slot) {
                if (!ready && (sp.t0 + i + 1) * 128 > row) {
                    cache_wait(g, inst);
                    ready = true;
                }
                if (i < RING) s.page_wait(s.lid_to_pid(slot));
                else          mk::wait(sem(s, FREE + slot), ((i / RING) - 1) & 1);
                auto &pg = s.pages[s.lid_to_pid(slot)];
                mk::tma::expect_bytes(sem(s, FULL + slot), 4 * sizeof(half_tile));
                #pragma unroll
                for (int odd = 0; odd < 2; odd++) {
                    mk::tma::load_async_evict_first(pg.template as<half_tile>(odd * sizeof(half_tile)), kv, {KSTEP * L, head, sp.t0 + i, odd}, sem(s, FULL + slot));
                    mk::tma::load_async_evict_first(pg.template as<half_tile>((2 + odd) * sizeof(half_tile)), vc, {L, head, sp.t0 + i, odd}, sem(s, FULL + slot));
                }
            });
            #pragma unroll
            for (int slot = 0; slot < RING; slot++)
                if (slot >= sp.n) {
                    s.page_wait(s.lid_to_pid(slot));
                    s.page_finish(s.lid_to_pid(slot));
                }
            if (inst.indices[3] >= 0) {
                auto &wn = g.template gls<SRC_WN>();
                const size_t rows = (size_t)(a2e_fv::HIDDEN / 128) * 128;
                const uint8_t *w = reinterpret_cast<const uint8_t *>(wn.raw_ptr) + ((size_t)L * wn.rows() + inst.indices[3] * rows) * 128;
                asm volatile("{cp.async.bulk.prefetch.L2.global [%0], %1;}" :: "l"(w), "r"((uint32_t)(rows * 128)) : "memory");
            }
        }
    };
    struct launcher {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (!mk::warp::elect_leader()) return;
            const a2e_fv::Split sp(length(g), SPLIT);
            s.tensor_wait();
            const uint32_t s_addr = s.tensor_alloc.template allocate<tt64>(0).addr, o_addr = s.tensor_alloc.template allocate<tt64>(128).addr;
            const uint32_t q8 = page(s, MISC) + Q8, p8 = page(s, MISC) + P8;
            mk::wait(sem(s, Q_READY), 0);
            auto scores = [&](int i, int slot) {
                mk::wait(sem(s, FULL + slot), (i / RING) & 1);
                if (i >= 2) mk::wait(sem(s, S_FREE + (i & 1)), ((i / 2) - 1) & 1);
                a2e_fv::mma_k128(s_addr + 64 * (i & 1), a2e_fv::smem_desc(page(s, slot), 16, 1024, 2), a2e_fv::smem_desc(q8, 16, 1024, 2), IDESC_S, 2, 2, false);
                mk::tensor_commit<1>(sem(s, S_FULL + (i & 1)));
            };
            auto values = [&](int i, int slot) {
                mk::wait(sem(s, P_FULL + (i & 1)), (i / 2) & 1);
                a2e_fv::mma_k128(o_addr, a2e_fv::smem_desc(page(s, slot) + 16384, 16384, 1024, 2), a2e_fv::smem_desc(p8 + 8192 * (i & 1), 128, 2048, 0),
                                 IDESC_PV, 256, 32, i > 0);
                mk::tensor_commit<1>(sem(s, O_DONE));
                mk::tensor_commit<1>(sem(s, P_FREE + (i & 1)));
                if (i + RING < sp.n) mk::tensor_commit<1>(sem(s, FREE + slot));
                else                 mk::tensor_commit<1>(s.page_sem(s.lid_to_pid(slot)));
            };

            scores(0, 0);
            for (int base = 0; base < sp.n; base += RING) {
                #pragma unroll
                for (int slot = 0; slot < RING; slot++) {
                    const int i = base + slot;
                    if (i < sp.n) {
                        if (i + 1 < sp.n) scores(i + 1, (slot + 1) % RING);
                        values(i, slot);
                    }
                }
            }
            mk::tensor_commit<1>(sem(s, O_FINAL));
        }
    };
    struct storer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) { }
    };
    struct consumer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const auto &inst = s.instruction();
            const int head = inst.indices[0], L = inst.indices[1];
            const int warp = mk::warpid(), lane = mk::laneid(), gi = warp / 4, wq = warp % 4;
            const int r = wq * 32 + lane;
            const int cbase = 32 * gi;
            const uint32_t lanes = (uint32_t)(wq * 32) << 16;
            const bool leader = warp == 0 && mk::warp::elect_leader();
            uint8_t *last = reinterpret_cast<uint8_t *>(s.pages[s.lid_to_pid(LAST)].ptr());
            if (leader) {
                s.page_wait(s.lid_to_pid(MISC));
                s.page_wait(s.lid_to_pid(LAST));
                if (inst.indices[2] == 0) all_input_barrier_wait<Config>(g, inst);
                else                      query_wait(g, inst);
                mk::tma::expect_bytes(sem(s, Q_IN), ROWS * 512);
            }
            if (warp == 0) {

                __syncwarp();
                const __half *q = reinterpret_cast<const __half *>(g.template gls<SRC_Q>().raw_ptr) + 2 * head * 128;
                a2e_fv::bulk_load(last + lane * 512, q + (size_t)lane * a2e_fv::HIDDEN, 512, sem(s, Q_IN));
            }
            const int len = length(g);
            const a2e_fv::Split sp(len, SPLIT);
            const float *scales = g.template gls<SRC_S>().raw_ptr + 4 * L;
            const float k_scale = scales[0], v_scale = scales[1], o_inv = scales[2];
            float *kl2 = misc<float>(s, KL2), *red = misc<float>(s, RED) + gi * 128, *mal = misc<float>(s, MAL) + gi * 64;
            float *fin = misc<float>(s, FIN);
            float *scr = reinterpret_cast<float *>(last) + gi * 4096;
            mk::wait(sem(s, Q_IN), 0);
            {
                const int t4 = warp * 32 + lane, col = t4 >> 2, quarter = t4 & 3;
                float *quarters = misc<float>(s, RED);
                float f[32], am = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const uint4 u = *reinterpret_cast<const uint4 *>(last + col * 256 + quarter * 64 + 16 * j);
                    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
                    #pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const float2 h = __half22float2(*reinterpret_cast<const __half2 *>(&w[e]));
                        f[8 * j + 2 * e] = h.x;
                        f[8 * j + 2 * e + 1] = h.y;
                        am = fmaxf(am, fmaxf(fabsf(h.x), fabsf(h.y)));
                    }
                }
                quarters[t4] = am;
                a2e_fv::sync_all();
                am = fmaxf(fmaxf(quarters[4 * col], quarters[4 * col + 1]), fmaxf(quarters[4 * col + 2], quarters[4 * col + 3]));
                const float qs = am > 0.0f ? __fmul_rn(am, 1.0f / 448.0f) : 1.0f, inv = a2e_fv::rcp(qs);
                uint8_t *q8 = misc<uint8_t>(s, Q8) + col * 128;
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    uint32_t c4[4];
                    #pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const float *v = f + 16 * j + 4 * e;
                        c4[e] = a2e_fv::e4m3x4(__fmul_rn(inv, v[0]), __fmul_rn(inv, v[1]), __fmul_rn(inv, v[2]), __fmul_rn(inv, v[3]));
                    }
                    *reinterpret_cast<uint4 *>(q8 + (((2 * quarter + j) ^ (col & 7)) << 4)) = make_uint4(c4[0], c4[1], c4[2], c4[3]);
                }
                if (quarter == 0) kl2[col] = __fmul_rn(__fmul_rn(0.12751743082459868f, k_scale), qs);
                asm volatile("{fence.proxy.async.shared::cta;}" ::: "memory");
            }
            a2e_fv::sync_all();
            if (leader) mk::arrive(sem(s, Q_READY));

            const uint32_t s_addr = s.tensor_alloc.template allocate<tt64>(0).addr + lanes + cbase;
            const uint32_t o_addr = s.tensor_alloc.template allocate<tt64>(128).addr + lanes + cbase;
            uint8_t *p8 = misc<uint8_t>(s, P8) + r * 16 + gi * 4096;
            float l[32], sc[32], next[32];
            float kc[32];
            #pragma unroll
            for (int c = 0; c < 32; c++) kc[c] = kl2[cbase + c];
            #pragma unroll
            for (int c = 0; c < 32; c++) l[c] = 0.0f;
            float tile_max = a2e_fv::NONE, column_max = a2e_fv::NONE;
            auto read_scores = [&](int i) {
                mk::wait(sem(s, S_FULL + (i & 1)), (i / 2) & 1);
                asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");
                a2e_fv::tmem_ld32(next, s_addr + 64 * (i & 1));
                mk::tensor_load_wait();
                __syncwarp();
                if (lane == 0) mk::arrive(sem(s, S_FREE + (i & 1)));
            };
            for (int i = 0; i < sp.n; i++) {
                const int b = i & 1;
                read_scores(i);

                const int tile = sp.t0 + i, key = tile * 128 + (r < 64 ? 2 * r : 2 * r - 127);
                const bool edge = tile * 128 + 128 > len - (CAUSAL ? ROWS : 0);
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int c = 4 * k + j;
                        float v = __fmul_rn(next[c], kc[c]);
                        if (edge && !(key < len && (!CAUSAL || key < len - ROWS + (cbase + c) / 2 + 1))) v = a2e_fv::NONE;
                        sc[c] = v;
                    }
                    *reinterpret_cast<float4 *>(scr + r * 32 + 4 * k) = make_float4(sc[4 * k], sc[4 * k + 1], sc[4 * k + 2], sc[4 * k + 3]);
                }
                a2e_fv::sync_group(gi);
                {
                    float m[4];
                    #pragma unroll
                    for (int k = 0; k < 32; k++) {
                        const float v = scr[(32 * wq + k) * 32 + lane];
                        m[k % 4] = k < 4 ? v : fmaxf(m[k % 4], v);
                    }
                    red[wq * 32 + lane] = fmaxf(fmaxf(m[0], m[1]), fmaxf(m[2], m[3]));
                }
                a2e_fv::sync_group(gi);
                if (r < 32) {

                    tile_max = fmaxf(tile_max, a2e_fv::r16(fmaxf(fmaxf(red[r], red[32 + r]), fmaxf(red[64 + r], red[96 + r]))));
                    const bool moves = __fsub_rn(tile_max, column_max) > 0.49f;
                    const float alpha = (moves && column_max != a2e_fv::NONE) ? a2e_fv::ex2_ftz(__fsub_rn(column_max, tile_max)) : 1.0f;
                    if (moves) column_max = tile_max;
                    mal[r] = column_max;
                    mal[32 + r] = alpha;
                }
                a2e_fv::sync_group(gi);
                bool any = false;
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    const float4 mq = *reinterpret_cast<const float4 *>(mal + 4 * k), aq = *reinterpret_cast<const float4 *>(mal + 32 + 4 * k);
                    const float m[4] = {mq.x, mq.y, mq.z, mq.w}, alpha[4] = {aq.x, aq.y, aq.z, aq.w};
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int c = 4 * k + j;
                        const float e = m[j] == a2e_fv::NONE ? 0.0f : a2e_fv::ex2_ftz(__fsub_rn(sc[c], m[j]));
                        sc[c] = e;
                        l[c] = __fmaf_rn(alpha[j], l[c], e);
                        any |= alpha[j] != 1.0f;
                    }
                }

                if (i >= 2) mk::wait(sem(s, P_FREE + b), ((i / 2) - 1) & 1);
                #pragma unroll
                for (int cg = 0; cg < 2; cg++) {
                    uint32_t w[4];
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const int c = 16 * cg + 4 * k;
                        w[k] = a2e_fv::e4m3x4(__fmul_rn(sc[c], 256.0f), __fmul_rn(sc[c + 1], 256.0f), __fmul_rn(sc[c + 2], 256.0f), __fmul_rn(sc[c + 3], 256.0f));
                    }
                    *reinterpret_cast<uint4 *>(p8 + 8192 * b + 2048 * cg) = make_uint4(w[0], w[1], w[2], w[3]);
                }
                asm volatile("{fence.proxy.async.shared::cta;}" ::: "memory");
                if (i > 0) {
                    mk::wait(sem(s, O_DONE), (i - 1) & 1);
                    if (any) {
                        asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");
                        a2e_fv::tmem_ld32(sc, o_addr);
                        mk::tensor_load_wait();
                        #pragma unroll
                        for (int k = 0; k < 8; k++) {
                            const float4 aq = *reinterpret_cast<const float4 *>(mal + 32 + 4 * k);
                            sc[4 * k] = __fmul_rn(sc[4 * k], aq.x); sc[4 * k + 1] = __fmul_rn(sc[4 * k + 1], aq.y);
                            sc[4 * k + 2] = __fmul_rn(sc[4 * k + 2], aq.z); sc[4 * k + 3] = __fmul_rn(sc[4 * k + 3], aq.w);
                        }
                        a2e_fv::tmem_st32(o_addr, sc);
                        asm volatile("{tcgen05.wait::st.sync.aligned;}" ::: "memory");
                        asm volatile("{tcgen05.fence::before_thread_sync;}" ::: "memory");
                    }
                }
                __syncwarp();
                if (lane == 0) mk::arrive(sem(s, P_FULL + b));
            }

            mk::wait(sem(s, O_FINAL), 0);
            asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");
            a2e_fv::tmem_ld32(sc, o_addr);
            mk::tensor_load_wait();
            asm volatile("{tcgen05.fence::before_thread_sync;}" ::: "memory");

            #pragma unroll
            for (int k = 0; k < 8; k++) *reinterpret_cast<float4 *>(scr + r * 32 + 4 * k) = make_float4(l[4 * k], l[4 * k + 1], l[4 * k + 2], l[4 * k + 3]);
            a2e_fv::sync_all();
            if (leader) s.tensor_finish();
            float sum = 0.0f;
            if (r < 32) {
                #pragma unroll
                for (int w = 0; w < 4; w++) {
                    float v[32];
                    #pragma unroll
                    for (int k = 0; k < 32; k++) v[k] = scr[(32 * w + k) * 32 + r];
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1)
                        #pragma unroll
                        for (int k = 0; k < o; k++) v[k] = __fadd_rn(v[k], v[k + o]);
                    sum = w == 0 ? v[0] : __fadd_rn(sum, v[0]);
                }
            }
            float *part = g.template gls<SRC_P>().raw_ptr + (size_t)head * 65 * 128;
            if (leader) a2e_fv::reuse_wait<Config>(g, inst);
            a2e_fv::sync_all();
            if constexpr (SPLIT == 1) {
                #pragma unroll
                for (int c = 0; c < 32; c++) part[(cbase + c) * 128 + r] = sc[c];
                if (r < 32) {
                    part[64 * 128 + cbase + r] = column_max;
                    part[64 * 128 + 64 + cbase + r] = sum;
                }
            } else {
                a2e_fv::sync_all();
                const float *peer = scr - gi * 4096, *pml = misc<float>(s, PML);
                if (leader) {
                    barrier_range_wait<Config>(g, inst, inst.num_src_input_barriers - 1, inst.num_src_input_barriers);
                    mk::tma::expect_bytes(sem(s, PART_IN), 65 * 128 * sizeof(float));
                    a2e_fv::bulk_load(const_cast<float *>(peer), part, 64 * 128 * sizeof(float), sem(s, PART_IN));
                    a2e_fv::bulk_load(const_cast<float *>(pml), part + 64 * 128, 128 * sizeof(float), sem(s, PART_IN));
                }
                mk::wait(sem(s, PART_IN), 0);
                if (r < 32) {
                    const float m1 = pml[cbase + r], l1 = pml[64 + cbase + r];
                    const float top = fmaxf(column_max, m1);
                    const float w0 = column_max == a2e_fv::NONE ? 0.0f : a2e_fv::ex2(__fsub_rn(column_max, top));
                    const float w1 = m1 == a2e_fv::NONE ? 0.0f : a2e_fv::ex2(__fsub_rn(m1, top));
                    const float f = __fdiv_rn(__fmul_rn(v_scale, 0.00390625f), __fmaf_rn(sum, w0, __fmul_rn(l1, w1)));
                    fin[cbase + r] = __fmul_rn(w0, f);
                    fin[64 + cbase + r] = __fmul_rn(w1, f);
                }
                a2e_fv::sync_group(gi);
                uint8_t *a8 = reinterpret_cast<uint8_t *>(g.template gls<DST>().raw_ptr) + 2 * head * 128 + r;
                #pragma unroll
                for (int c = 0; c < 32; c++) {
                    const int col = cbase + c;
                    const float out = __fmaf_rn(fin[col], sc[c], __fmul_rn(fin[64 + col], peer[col * 128 + r]));

                    a8[(size_t)(col / 2) * a2e_fv::HIDDEN + (col % 2) * 128] = a2e_fv::e4m3(__fmul_rn(a2e_fv::r16(out), o_inv));
                }
            }
            a2e_fv::sync_all();
            if (leader) {
                all_barrier_arrive<Config>(g, inst);
                s.page_finish(s.lid_to_pid(MISC));
                s.page_finish(s.lid_to_pid(LAST));
            }
        }
    };
};

template <typename Config, typename Globals, int SRC_Q, int SRC_KV, int SRC_VC, int SRC_ROW, int SRC_S, int SRC_WN, int SRC_P, int DST_P>
using A2eFvAttentionLate = A2eFvAttention<Config, Globals, 1, true, 4, 0, SRC_Q, SRC_KV, SRC_VC, SRC_ROW, SRC_S, SRC_WN, SRC_P, DST_P>;
template <typename Config, typename Globals, int SRC_Q, int SRC_KV, int SRC_VC, int SRC_ROW, int SRC_S, int SRC_WN, int SRC_P, int SRC_A, int DST_A>
using A2eFvAttentionEarly = A2eFvAttention<Config, Globals, 0, true, 4, 0, SRC_Q, SRC_KV, SRC_VC, SRC_ROW, SRC_S, SRC_WN, SRC_P, DST_A>;

}
