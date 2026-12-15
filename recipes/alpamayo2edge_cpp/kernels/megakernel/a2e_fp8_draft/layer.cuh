// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// a2e_fp8_draft/layer.cuh: the drafter's layers over a block of 32 rows: the fp32 RMSNorms, the two-tap convolutions in
// front of and behind each sublayer, the q, k and v projections with per-head norm and RoPE, the attention (the verify
// pass's), the gated MLP, and the projection of the language model's tapped rows into the drafter's cache, which only
// draft_with_context.cu runs.
//
// This file is generated and is not edited by hand; its code carries no comments. Its code is in namespace
// megakernel and names PTX instructions and CUDA facilities through megakernel_primitives.cuh (namespace mk).
#pragma once

#include "megakernel_runtime.cuh"
#include "megakernel_primitives.cuh"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include "a2e_fp8_verify/attention.cuh"

namespace megakernel {

namespace a2e_fd {

static constexpr int WIDTH = 2048, DIM = 128, GROUPS = 128, QUARTERS = 4;
static constexpr int LAST = 6;

template <typename Config, typename T> __device__ static __forceinline__ T *last_page(state_t<Config> &s, int offset = 0) {
    return reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(s.pages[s.lid_to_pid(LAST)].ptr()) + offset);
}

__device__ static __forceinline__ void halves8(const void *p, float (&v)[8]) {
    const uint4 u = *reinterpret_cast<const uint4 *>(p);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&w[i]));
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
    }
}
__device__ static __forceinline__ uint4 pack_halves8(const float (&v)[8]) {
    uint32_t w[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) *reinterpret_cast<__half2 *>(&w[i]) = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
    return make_uint4(w[0], w[1], w[2], w[3]);
}
__device__ static __forceinline__ uint2 pack_e4m3x8(const float (&v)[8]) {
    return make_uint2(a2e_fv::e4m3x4(v[0], v[1], v[2], v[3]), a2e_fv::e4m3x4(v[4], v[5], v[6], v[7]));
}

template <typename GL>
__device__ static __forceinline__ void fetch_block(const GL &w, int layer, int block) {
    const uint32_t bytes = 128 * w.cols() * sizeof(*w.raw_ptr);
    const uint8_t *p = reinterpret_cast<const uint8_t *>(w.raw_ptr) + ((size_t)layer * (w.rows() / 128) + block) * bytes;
    asm volatile("{cp.async.bulk.prefetch.L2.global [%0], %1;}" :: "l"(p), "r"(bytes) : "memory");
}

__device__ static __forceinline__ float tree32(float (&v)[32]) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        #pragma unroll
        for (int k = 0; k < o; k++) v[k] = __fadd_rn(v[k], v[k + o]);
    return v[0];
}

template <typename Config, typename Globals> struct pass_loader {
    __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
        if (mk::warp::elect_leader())
            #pragma unroll
            for (int i = 0; i < LAST; i++) {
                s.page_wait(s.lid_to_pid(i));
                s.page_finish(s.lid_to_pid(i));
            }
    }
};

template <typename Config, typename Globals, int FIRST> struct pass_first {
    __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
        if (mk::warp::elect_leader())
            #pragma unroll
            for (int i = 0; i < FIRST; i++) {
                s.page_wait(s.lid_to_pid(i));
                s.page_finish(s.lid_to_pid(i));
            }
    }
};
template <typename Config, typename Globals> struct pass_launcher {
    __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
        if (mk::warp::elect_leader()) {
            s.tensor_wait();
            s.tensor_finish();
        }
    }
};
template <typename Config, typename Globals> struct no_storer {
    __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) { }
};
template <typename Config, typename Globals> struct one_semaphore {
    __device__ __forceinline__ static int lid_release_order(const Globals &g, state_t<Config> &s, int query) { return query; }
    __device__ __forceinline__ static int init_semaphores(const Globals &g, state_t<Config> &s) {
        if (mk::laneid() == 0) mk::init_semaphore(s.semaphores()[0], 1);
        return 1;
    }
};

}

namespace a2e_fd { enum { ROWS_F32, ROWS_SEED, ROWS_LAST }; }
template <typename Config, typename Globals, int KIND, int SRC_X, int SRC_W, int SRC_S, int DST_A, int DST_B>
struct A2eFdNormRows {
    static_assert(Config::NUM_CONSUMER_WARPS == 8 && Config::NUM_PAGES == 7);
    static constexpr bool HALVES = KIND == a2e_fd::ROWS_SEED;
    static constexpr int N = 8, ROW_BYTES = a2e_fd::WIDTH * (HALVES ? 2 : 4), REDS = N * 256 * 4;
    static_assert(4 * ROW_BYTES <= Config::PAGE_SIZE);
    using controller = a2e_fd::one_semaphore<Config, Globals>;
    using loader = a2e_fd::pass_first<Config, Globals, 4>;
    using launcher = a2e_fd::pass_launcher<Config, Globals>;
    using storer = a2e_fd::no_storer<Config, Globals>;
    __device__ static __forceinline__ uint8_t *page(state_t<Config> &s, int lid) { return reinterpret_cast<uint8_t *>(s.pages[s.lid_to_pid(lid)].ptr()); }
    __device__ static __forceinline__ void values(const uint8_t *row, int at, float (&v)[8]) {
        if constexpr (HALVES) {
            a2e_fd::halves8(row + 2 * at, v);
        } else {
            const float *xp = reinterpret_cast<const float *>(row) + at;
            const float4 lo = *reinterpret_cast<const float4 *>(xp), hi = *reinterpret_cast<const float4 *>(xp + 4);
            v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w; v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
        }
    }
    struct consumer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const auto &inst = s.instruction();
            const int b = inst.indices[0], warp = mk::warpid(), lane = mk::laneid(), at = 8 * (32 * warp + lane);
            const bool leader = warp == 0 && mk::warp::elect_leader();
            uint8_t *const first = page(s, 4), *const second = page(s, 5);
            float w[8];
            {
                const float *wp = g.template gls<SRC_W>().raw_ptr + inst.indices[1] * a2e_fd::WIDTH + at;
                const float4 lo = *reinterpret_cast<const float4 *>(wp), hi = *reinterpret_cast<const float4 *>(wp + 4);
                w[0] = lo.x; w[1] = lo.y; w[2] = lo.z; w[3] = lo.w; w[4] = hi.x; w[5] = hi.y; w[6] = hi.z; w[7] = hi.w;
            }
            if (leader) {
                s.page_wait(s.lid_to_pid(4));
                s.page_wait(s.lid_to_pid(5));
                s.page_wait(s.lid_to_pid(a2e_fd::LAST));
                a2e_fv::reuse_wait<Config>(g, inst);
                all_input_barrier_wait<Config>(g, inst);
                mk::tma::expect_bytes(s.semaphores()[0], N * ROW_BYTES);
                if constexpr (KIND == a2e_fd::ROWS_SEED) {
                    const int *ints = g.template gls<SRC_S>().raw_ptr;
                    const __half *emb = reinterpret_cast<const __half *>(g.template gls<SRC_X>().raw_ptr);
                    #pragma unroll
                    for (int i = 0; i < N; i++)
                        a2e_fv::bulk_load((i < 4 ? first : second) + (i % 4) * ROW_BYTES, emb + (size_t)ints[N * b + i == 0 ? 3 : 4] * a2e_fd::WIDTH, ROW_BYTES, s.semaphores()[0]);
                } else {
                    #pragma unroll
                    for (int h = 0; h < 2; h++)
                        a2e_fv::bulk_load(h ? second : first, reinterpret_cast<const uint8_t *>(g.template gls<SRC_X>().raw_ptr) + (size_t)(N * b + 4 * h) * ROW_BYTES,
                                          4 * ROW_BYTES, s.semaphores()[0]);
                }
            }
            mk::wait(s.semaphores()[0], 0);
            float *parts = a2e_fd::last_page<Config, float>(s), *reds = a2e_fd::last_page<Config, float>(s, REDS);
            #pragma unroll 1
            for (int i = 0; i < N; i++) {
                float v[8], ss = 0.0f;
                values((i < 4 ? first : second) + (i % 4) * ROW_BYTES, at, v);
                #pragma unroll
                for (int k = 0; k < 8; k++) ss = __fmaf_rn(v[k], v[k], ss);
                parts[i * 256 + 32 * warp + lane] = ss;
            }
            a2e_fv::sync_all();
            if (lane < N) {
                float p[32];
                #pragma unroll
                for (int k = 0; k < 32; k++) p[k] = parts[lane * 256 + 32 * warp + k];
                reds[lane * 8 + warp] = a2e_fd::tree32(p);
            }
            a2e_fv::sync_all();
            #pragma unroll 1
            for (int i = 0; i < N; i++) {
                float total = reds[i * 8];
                #pragma unroll
                for (int k = 1; k < 8; k++) total = __fadd_rn(total, reds[i * 8 + k]);
                const float inv = rsqrtf(__fmaf_rn(total, 1.0f / a2e_fd::WIDTH, 1e-05f));
                const size_t place = (size_t)(N * b + i) * a2e_fd::WIDTH + at;
                float v[8], y[8];
                values((i < 4 ? first : second) + (i % 4) * ROW_BYTES, at, v);
                #pragma unroll
                for (int k = 0; k < 8; k++) y[k] = __fmul_rn(__fmul_rn(v[k], inv), w[k]);
                const uint4 a16 = a2e_fd::pack_halves8(y);
                *reinterpret_cast<uint4 *>(reinterpret_cast<__half *>(g.template gls<DST_A>().raw_ptr) + place) = a16;
                if constexpr (KIND == a2e_fd::ROWS_SEED) {
                    float *x = g.template gls<DST_B>().raw_ptr + place;
                    *reinterpret_cast<float4 *>(x) = make_float4(v[0], v[1], v[2], v[3]);
                    *reinterpret_cast<float4 *>(x + 4) = make_float4(v[4], v[5], v[6], v[7]);
                }
                if constexpr (KIND == a2e_fd::ROWS_LAST) {
                    const float code = g.template gls<SRC_S>().raw_ptr[0];
                    float h[8];
                    a2e_fd::halves8(&a16, h);
                    #pragma unroll
                    for (int k = 0; k < 8; k++) h[k] = __fmul_rn(h[k], code);
                    *reinterpret_cast<uint2 *>(reinterpret_cast<uint8_t *>(g.template gls<DST_B>().raw_ptr) + place) = a2e_fd::pack_e4m3x8(h);
                }
            }
            a2e_fv::sync_all();
            if (leader) {
                s.page_finish(s.lid_to_pid(4));
                s.page_finish(s.lid_to_pid(5));
                all_barrier_arrive<Config>(g, inst);
                s.page_finish(s.lid_to_pid(a2e_fd::LAST));
            }
        }
    };
};

template <typename Config, typename Globals, int SRC_X, int SRC_W, int SRC_S, int DST>
struct A2eFdNormCodeRows {
    static_assert(Config::NUM_CONSUMER_WARPS == 8 && Config::NUM_PAGES == 7);
    static constexpr int ROW_BYTES = a2e_fd::WIDTH * 2, PARTS = 16384, REDS = PARTS + 2 * 256 * 4;
    using controller = a2e_fd::one_semaphore<Config, Globals>;
    using loader = a2e_fd::pass_loader<Config, Globals>;
    using launcher = a2e_fd::pass_launcher<Config, Globals>;
    using storer = a2e_fd::no_storer<Config, Globals>;
    struct consumer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const auto &inst = s.instruction();
            const int b = inst.indices[0], warp = mk::warpid(), lane = mk::laneid(), at = 8 * (32 * warp + lane);
            const bool leader = warp == 0 && mk::warp::elect_leader();
            uint8_t *page = a2e_fd::last_page<Config, uint8_t>(s);
            float *parts = reinterpret_cast<float *>(page + PARTS), *reds = reinterpret_cast<float *>(page + REDS);
            float w[8];
            a2e_fd::halves8(reinterpret_cast<const __half *>(g.template gls<SRC_W>().raw_ptr) + at, w);
            if (leader) {
                s.page_wait(s.lid_to_pid(a2e_fd::LAST));
                a2e_fv::reuse_wait<Config>(g, inst);
                all_input_barrier_wait<Config>(g, inst);
                mk::tma::expect_bytes(s.semaphores()[0], 2 * ROW_BYTES);
                a2e_fv::bulk_load(page, reinterpret_cast<const uint8_t *>(g.template gls<SRC_X>().raw_ptr) + (size_t)2 * b * ROW_BYTES, 2 * ROW_BYTES, s.semaphores()[0]);
            }
            mk::wait(s.semaphores()[0], 0);
            float v[2][8];
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                a2e_fd::halves8(page + r * ROW_BYTES + 2 * at, v[r]);
                float ss = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; i++) ss = __fmaf_rn(v[r][i], v[r][i], ss);
                parts[r * 256 + 32 * warp + lane] = ss;
            }
            a2e_fv::sync_all();
            if (lane < 2) {
                float p[32];
                #pragma unroll
                for (int k = 0; k < 32; k++) p[k] = parts[lane * 256 + 32 * warp + k];
                reds[lane * 8 + warp] = a2e_fd::tree32(p);
            }
            a2e_fv::sync_all();
            const float code = __fdiv_rn(1.0f, g.template gls<SRC_S>().raw_ptr[inst.indices[1]]);
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                float total = reds[r * 8];
                #pragma unroll
                for (int k = 1; k < 8; k++) total = __fadd_rn(total, reds[r * 8 + k]);
                const float inv = rsqrtf(__fmaf_rn(total, 1.0f / a2e_fd::WIDTH, 1e-05f));
                float y[8];
                #pragma unroll
                for (int i = 0; i < 8; i++) y[i] = __fmul_rn(a2e_fv::r16(__fmul_rn(a2e_fv::r16(__fmul_rn(v[r][i], inv)), w[i])), code);
                *reinterpret_cast<uint2 *>(reinterpret_cast<uint8_t *>(g.template gls<DST>().raw_ptr) + (size_t)(2 * b + r) * a2e_fd::WIDTH + at) = a2e_fd::pack_e4m3x8(y);
            }
            a2e_fv::sync_all();
            if (leader) {
                all_barrier_arrive<Config>(g, inst);
                s.page_finish(s.lid_to_pid(a2e_fd::LAST));
            }
        }
    };
};

template <typename Config, typename Globals, int SRC_X, int SRC_S, int DST>
struct A2eFdQuantRows {
    static_assert(Config::NUM_CONSUMER_WARPS == 8);
    using controller = a2e_fd::one_semaphore<Config, Globals>;
    using launcher = a2e_fd::pass_launcher<Config, Globals>;
    using storer = a2e_fd::no_storer<Config, Globals>;
    struct loader {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (mk::warp::elect_leader())
                #pragma unroll
                for (int i = 1; i < a2e_fd::LAST; i++) {
                    s.page_wait(s.lid_to_pid(i));
                    s.page_finish(s.lid_to_pid(i));
                }
        }
    };
    struct consumer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const auto &inst = s.instruction();
            const int b = inst.indices[0], t = 32 * mk::warpid() + mk::laneid();
            const bool leader = mk::warpid() == 0 && mk::warp::elect_leader();
            auto &x = g.template gls<SRC_X>();
            const int cols = x.cols(), chunks = cols / 8;
            const float scale = g.template gls<SRC_S>().raw_ptr[inst.indices[1]];
            const uint8_t *page[2] = {reinterpret_cast<const uint8_t *>(s.pages[s.lid_to_pid(0)].ptr()), a2e_fd::last_page<Config, uint8_t>(s)};
            if (leader) {
                s.page_wait(s.lid_to_pid(a2e_fd::LAST));
                s.page_wait(s.lid_to_pid(0));
                a2e_fv::reuse_wait<Config>(g, inst);
                all_input_barrier_wait<Config>(g, inst);
                mk::tma::expect_bytes(s.semaphores()[0], 4 * cols);
                #pragma unroll
                for (int r = 0; r < 2; r++)
                    a2e_fv::bulk_load(const_cast<uint8_t *>(page[r]), reinterpret_cast<const __half *>(x.raw_ptr) + (size_t)(2 * b + r) * cols, 2 * cols, s.semaphores()[0]);
            }
            mk::wait(s.semaphores()[0], 0);
            uint8_t *out = reinterpret_cast<uint8_t *>(g.template gls<DST>().raw_ptr) + (size_t)2 * b * cols;
            for (int c = t; c < chunks; c += 256)
                #pragma unroll
                for (int r = 0; r < 2; r++) {
                    float v[8];
                    a2e_fd::halves8(page[r] + 16 * c, v);
                    #pragma unroll
                    for (int i = 0; i < 8; i++) v[i] = __fmul_rn(v[i], scale);
                    *reinterpret_cast<uint2 *>(out + (size_t)r * cols + 8 * c) = a2e_fd::pack_e4m3x8(v);
                }
            a2e_fv::sync_all();
            if (leader) {
                all_barrier_arrive<Config>(g, inst);
                s.page_finish(s.lid_to_pid(0));
                s.page_finish(s.lid_to_pid(a2e_fd::LAST));
            }
        }
    };
};

template <typename Config, typename Globals, bool WHOLE, int SRC_A, int SRC_C, int DST_F, int DST_B>
struct A2eFdCoeffQuarter {
    static_assert(Config::CLUSTER_SIZE == 1 && Config::NUM_PAGES == 7);
    static constexpr int STEPS = a2e_fd::WIDTH / 64 / a2e_fd::QUARTERS, ROUNDS = WHOLE ? a2e_fd::QUARTERS : 1;
    static constexpr int W_IN = 0, X_IN = ROUNDS, DONE = 2 * ROUNDS, ACC = 3 * ROUNDS, SEM_COUNT = ACC + 1;
    static constexpr uint32_t IDESC = 0x08080010;
    using w_st = mk::st<__half, 128, 128>;
    using x_st = mk::st<__half, a2e_fv::ROWS, 64 * STEPS>;
    using acc_tt = mk::tt<float, 128, a2e_fv::ROWS>;
    static_assert(sizeof(w_st) == Config::PAGE_SIZE && sizeof(x_st) == Config::PAGE_SIZE && STEPS == 8);
    __device__ static __forceinline__ w_st &w_tile(state_t<Config> &s, int i) { return s.pages[s.lid_to_pid(i)].template as<w_st>(0); }
    __device__ static __forceinline__ x_st &x_tile(state_t<Config> &s) { return s.pages[s.lid_to_pid(4)].template as<x_st>(0); }
    template <typename T> __device__ static __forceinline__ uint32_t shared(T &t) { return static_cast<uint32_t>(__cvta_generic_to_shared(&t)); }

    struct controller {
        __device__ __forceinline__ static int lid_release_order(const Globals &g, state_t<Config> &s, int query) { return query; }
        __device__ __forceinline__ static int init_semaphores(const Globals &g, state_t<Config> &s) {
            if (mk::laneid() < SEM_COUNT) mk::init_semaphore(s.semaphores()[mk::laneid()], 1);
            return SEM_COUNT;
        }
    };
    struct loader {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (!mk::warp::elect_leader()) return;
            const auto &inst = s.instruction();
            const int j = inst.indices[0];
            s.page_wait(s.lid_to_pid(a2e_fd::LAST));
            #pragma unroll
            for (int round = 0; round < ROUNDS; round++) {
                const int quarter = WHOLE ? round : inst.indices[1];
                if (round > 0) mk::wait(s.semaphores()[DONE + round - 1], 0);
                mk::tma::expect_bytes(s.semaphores()[W_IN + round], 4 * sizeof(w_st));
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    if (round == 0) s.page_wait(s.lid_to_pid(i));
                    mk::tma::load_async_evict_first(w_tile(s, i), g.template gls<SRC_C>(), {0, inst.indices[2], j, 4 * quarter + i}, s.semaphores()[W_IN + round]);
                }
                if (round == 0) {
                    s.page_wait(s.lid_to_pid(4));
                    s.page_wait(s.lid_to_pid(5));
                    s.page_finish(s.lid_to_pid(5));
                    all_input_barrier_wait<Config>(g, inst);
                }
                mk::tma::expect_bytes(s.semaphores()[X_IN + round], sizeof(x_st));
                mk::tma::load_async(x_tile(s), g.template gls<SRC_A>(), {0, 0, 0, quarter}, s.semaphores()[X_IN + round]);
            }
        }
    };
    struct launcher {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (!mk::warp::elect_leader()) return;
            s.tensor_wait();
            const uint32_t acc = s.tensor_alloc.template allocate<acc_tt>(0).addr;
            #pragma unroll
            for (int round = 0; round < ROUNDS; round++) {
                mk::wait(s.semaphores()[W_IN + round], 0);
                mk::wait(s.semaphores()[X_IN + round], 0);
                #pragma unroll
                for (int i = 0; i < STEPS; i++) {
                    uint64_t a = a2e_fv::smem_desc(shared(w_tile(s, i / 2)) + (i % 2) * 16384, 16, 1024, 2), b = a2e_fv::smem_desc(shared(x_tile(s)) + i * 4096, 16, 1024, 2);
                    #pragma unroll
                    for (int ki = 0; ki < 4; ki++) {
                        asm volatile("{.reg .pred p; setp.ne.u32 p, %4, 0; tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5, %5, %5, %5}, p;}"
                                     :: "r"(acc), "l"(a), "l"(b), "r"(IDESC), "r"((round > 0 || i > 0 || ki > 0) ? 1u : 0u), "r"(0u) : "memory");
                        a += 2;
                        b += 2;
                    }
                }
                if (round + 1 < ROUNDS) mk::tensor_commit<1>(s.semaphores()[DONE + round]);
            }
            mk::tensor_commit<1>(s.semaphores()[ACC]);
            #pragma unroll
            for (int p = 0; p < 5; p++) mk::tensor_commit<1>(s.page_sem(s.lid_to_pid(p)));
        }
    };
    using storer = a2e_fd::no_storer<Config, Globals>;
    struct consumer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (mk::warpgroup::groupid() != 0) return;
            const auto &inst = s.instruction();
            const int j = inst.indices[0], k = inst.indices[1], d = mk::warpgroup::laneid();
            const bool leader = mk::warpid() == 0 && mk::warp::elect_leader();
            if (leader) a2e_fv::reuse_wait<Config>(g, inst);
            float acc[32];
            mk::wait(s.semaphores()[ACC], 0);
            asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");
            a2e_fv::tmem_ld32(acc, s.tensor_alloc.template allocate<acc_tt>(0).addr + ((mk::warpgroup::warpid() * 32) << 16));
            mk::tensor_load_wait();
            asm volatile("{tcgen05.fence::before_thread_sync;}" ::: "memory");
            a2e_fv::sync_group(0);
            if (leader) s.tensor_finish();
            if constexpr (WHOLE) {
                auto &out = g.template gls<DST_F>();
                __half *o = reinterpret_cast<__half *>(out.raw_ptr) + j * 128 + d;
                const size_t width = out.cols();
                #pragma unroll
                for (int r = 0; r < 32; r++) o[r * width] = __float2half_rn(acc[r]);
            } else if (j < 2) {
                float *out = reinterpret_cast<float *>(g.template gls<DST_F>().raw_ptr) + (size_t)k * a2e_fv::ROWS * 256 + j * 128 + d;
                #pragma unroll
                for (int r = 0; r < 32; r++) out[r * 256] = acc[r];
            } else {
                float *out = reinterpret_cast<float *>(g.template gls<DST_B>().raw_ptr) + ((size_t)k * 256 + (j - 2) * 128 + d) * a2e_fv::ROWS;
                #pragma unroll
                for (int q = 0; q < 8; q++) *reinterpret_cast<float4 *>(out + 4 * q) = make_float4(acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3]);
            }
            a2e_fv::sync_group(0);
            if (leader) {
                all_barrier_arrive<Config>(g, inst);
                s.page_finish(s.lid_to_pid(a2e_fd::LAST));
            }
        }
    };
};

template <typename Config, typename Globals, int SRC_A, int SRC_F, int SRC_BASE, int SRC_S, int DST>
struct A2eFdConvInRows {
    static_assert(Config::NUM_CONSUMER_WARPS == 8 && Config::NUM_PAGES == 7);
    static constexpr int N = 8, ROW_BYTES = 2 * a2e_fd::WIDTH, QUARTER = N * 256 * 4;
    static_assert(5 * ROW_BYTES <= Config::PAGE_SIZE && a2e_fd::QUARTERS * QUARTER <= Config::PAGE_SIZE);
    using controller = a2e_fd::one_semaphore<Config, Globals>;
    using loader = a2e_fd::pass_first<Config, Globals, 4>;
    using launcher = a2e_fd::pass_launcher<Config, Globals>;
    using storer = a2e_fd::no_storer<Config, Globals>;
    __device__ static __forceinline__ uint8_t *page(state_t<Config> &s, int lid) { return reinterpret_cast<uint8_t *>(s.pages[s.lid_to_pid(lid)].ptr()); }
    struct consumer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const auto &inst = s.instruction();
            const int b = inst.indices[0], t = 32 * mk::warpid() + mk::laneid(), at = 8 * t, group = t / 2;
            const bool leader = mk::warpid() == 0 && mk::warp::elect_leader();
            const float *base = g.template gls<SRC_BASE>().raw_ptr + inst.indices[2] * 4 * a2e_fd::WIDTH + at;
            float b0[8], b1[8];
            {
                const float4 a0 = *reinterpret_cast<const float4 *>(base), a1 = *reinterpret_cast<const float4 *>(base + 4);
                const float4 c0 = *reinterpret_cast<const float4 *>(base + a2e_fd::WIDTH), c1 = *reinterpret_cast<const float4 *>(base + a2e_fd::WIDTH + 4);
                b0[0] = a0.x; b0[1] = a0.y; b0[2] = a0.z; b0[3] = a0.w; b0[4] = a1.x; b0[5] = a1.y; b0[6] = a1.z; b0[7] = a1.w;
                b1[0] = c0.x; b1[1] = c0.y; b1[2] = c0.z; b1[3] = c0.w; b1[4] = c1.x; b1[5] = c1.y; b1[6] = c1.z; b1[7] = c1.w;
            }
            const float scale = g.template gls<SRC_S>().raw_ptr[inst.indices[1]];
            if (leader) {
                s.page_wait(s.lid_to_pid(4));
                s.page_wait(s.lid_to_pid(5));
                s.page_wait(s.lid_to_pid(a2e_fd::LAST));
                a2e_fv::reuse_wait<Config>(g, inst);
                all_input_barrier_wait<Config>(g, inst);
                const int before = b > 0 ? 1 : 0;
                const __half *a = reinterpret_cast<const __half *>(g.template gls<SRC_A>().raw_ptr) + (size_t)N * b * a2e_fd::WIDTH;
                mk::tma::expect_bytes(s.semaphores()[0], (4 + before) * ROW_BYTES + 5 * ROW_BYTES + a2e_fd::QUARTERS * QUARTER);
                a2e_fv::bulk_load(page(s, 4) + (1 - before) * ROW_BYTES, a - before * a2e_fd::WIDTH, (4 + before) * ROW_BYTES, s.semaphores()[0]);
                a2e_fv::bulk_load(page(s, 5), a + 3 * a2e_fd::WIDTH, 5 * ROW_BYTES, s.semaphores()[0]);
                #pragma unroll
                for (int k = 0; k < a2e_fd::QUARTERS; k++)
                    a2e_fv::bulk_load(page(s, a2e_fd::LAST) + k * QUARTER, g.template gls<SRC_F>().raw_ptr + ((size_t)k * a2e_fv::ROWS + N * b) * 256, QUARTER, s.semaphores()[0]);
            }
            mk::wait(s.semaphores()[0], 0);
            const float *sums = reinterpret_cast<const float *>(page(s, a2e_fd::LAST));
            uint8_t *out = reinterpret_cast<uint8_t *>(g.template gls<DST>().raw_ptr) + (size_t)N * b * a2e_fd::WIDTH + at;

            const uint8_t *const first = page(s, 4), *const second = page(s, 5);
            #pragma unroll 1
            for (int i = 0; i < N; i++) {
                float c[2];
                #pragma unroll
                for (int tap = 0; tap < 2; tap++) {
                    float sum = sums[i * 256 + tap * 128 + group];
                    #pragma unroll
                    for (int k = 1; k < a2e_fd::QUARTERS; k++) sum = __fadd_rn(sum, sums[k * (N * 256) + i * 256 + tap * 128 + group]);
                    c[tap] = a2e_fv::r16(sum);
                }
                float x[8], xp[8], y[8];
                const uint8_t *const here = i > 3 ? second + (i - 3) * ROW_BYTES : first + (i + 1) * ROW_BYTES;
                a2e_fd::halves8(here + 2 * at, x);
                const bool has_prev = (N * b + i > 0);
                if (has_prev) a2e_fd::halves8(here - ROW_BYTES + 2 * at, xp);
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    float v = __fmul_rn(__fadd_rn(b0[k], c[0]), x[k]);
                    if (has_prev) v = __fmaf_rn(__fadd_rn(b1[k], c[1]), xp[k], v);
                    y[k] = __fmul_rn(v, scale);
                }
                *reinterpret_cast<uint2 *>(out + i * a2e_fd::WIDTH) = a2e_fd::pack_e4m3x8(y);
            }
            a2e_fv::sync_all();
            if (leader) {
                s.page_finish(s.lid_to_pid(4));
                s.page_finish(s.lid_to_pid(5));
                all_barrier_arrive<Config>(g, inst);
                s.page_finish(s.lid_to_pid(a2e_fd::LAST));
            }
        }
    };
};

template <typename Config, typename Globals, int NA, int SRC_X, int SRC_W, typename Epi>
struct A2eFdGemv {
    using G = a2e_fv::Gemv<Config, NA, false>;
    static constexpr int EXTRA = G::SEM_COUNT;
    __device__ __forceinline__ static int iters(const Globals &g) { return g.template gls<SRC_X>().cols() / G::Kb; }
    __device__ __forceinline__ static void sync(int group) {
        if constexpr (NA == 2) a2e_fv::sync_all();
        else a2e_fv::sync_group(group);
    }
    struct controller {
        __device__ __forceinline__ static int lid_release_order(const Globals &g, state_t<Config> &s, int query) { return G::release_order(iters(g), query); }
        __device__ __forceinline__ static int init_semaphores(const Globals &g, state_t<Config> &s) {
            if (mk::laneid() <= EXTRA) mk::init_semaphore(s.semaphores()[mk::laneid()], 1);
            return EXTRA + 1;
        }
    };
    struct loader {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (!mk::warp::elect_leader()) return;
            const auto &inst = s.instruction();
            G::template load<SRC_X, SRC_W>(g, s, Epi::layer(inst), [&](int a) { return Epi::block(inst, a); }, iters(g));
        }
    };
    struct launcher {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (mk::warp::elect_leader()) G::launch(g, s, iters(g));
        }
    };
    using storer = a2e_fd::no_storer<Config, Globals>;
    struct consumer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const int a = mk::warpgroup::groupid();
            if (a >= NA) return;
            const auto &inst = s.instruction();
            const bool leader = mk::warpid() == 0 && mk::warp::elect_leader();
            if (leader) {
                a2e_fv::reuse_wait<Config>(g, inst);
                if (Epi::EARLY_INPUTS) barrier_range_wait<Config>(g, inst, 0, inst.num_src_input_barriers - 1);
            }
            sync(a);
            typename Epi::Pre pre;
            Epi::template prefetch<Config, Globals>(g, s, inst, pre, a, leader, s.semaphores()[EXTRA], G::scratch(s));
            float acc[32];
            G::accumulators(s, acc, a);
            sync(a);
            if (leader) s.tensor_finish();
            Epi::template epilogue<Config, Globals>(g, s, inst, pre, acc, a, s.semaphores()[EXTRA], G::scratch(s));
            sync(a);
            if (leader) {
                all_barrier_arrive<Config>(g, inst);
                s.page_finish(s.lid_to_pid(G::XPAGE));
            }
        }
    };
};

namespace a2e_fd {

__device__ static __forceinline__ void head_norm(float (&y)[32], float weight, float *scr) {
    const int d = mk::warpgroup::laneid(), wq = d / 32, lane = d % 32, group = mk::warpgroup::groupid();
    #pragma unroll
    for (int q = 0; q < 8; q++)
        *reinterpret_cast<float4 *>(scr + d * 32 + 4 * q) = make_float4(__fmul_rn(y[4 * q], y[4 * q]), __fmul_rn(y[4 * q + 1], y[4 * q + 1]),
                                                                     __fmul_rn(y[4 * q + 2], y[4 * q + 2]), __fmul_rn(y[4 * q + 3], y[4 * q + 3]));
    a2e_fv::sync_group(group);
    {
        float p[32];
        #pragma unroll
        for (int k = 0; k < 32; k++) p[k] = scr[(32 * wq + k) * 32 + lane];
        scr[(32 * wq) * 32 + lane] = tree32(p);
    }
    a2e_fv::sync_group(group);
    if (wq == 0) {
        const float total = __fadd_rn(__fadd_rn(__fadd_rn(scr[lane], scr[32 * 32 + lane]), scr[64 * 32 + lane]), scr[96 * 32 + lane]);
        scr[lane] = rsqrtf(__fmaf_rn(total, 1.0f / DIM, 1e-05f));
    }
    a2e_fv::sync_group(group);
    #pragma unroll
    for (int q = 0; q < 8; q++) {
        const float4 inv = *reinterpret_cast<const float4 *>(scr + 4 * q);
        y[4 * q] = __fmul_rn(__fmul_rn(y[4 * q], inv.x), weight);
        y[4 * q + 1] = __fmul_rn(__fmul_rn(y[4 * q + 1], inv.y), weight);
        y[4 * q + 2] = __fmul_rn(__fmul_rn(y[4 * q + 2], inv.z), weight);
        y[4 * q + 3] = __fmul_rn(__fmul_rn(y[4 * q + 3], inv.w), weight);
    }
    a2e_fv::sync_group(group);
}

template <typename GL>
__device__ static __forceinline__ void rope_rows(a2e_fv::Rope &rope, const GL &table, int first) {
    const float *t = table.raw_ptr + (size_t)first * DIM + mk::warpgroup::laneid() % 64;
    #pragma unroll
    for (int r = 0; r < 32; r++) {
        rope.cs[r] = t[r * DIM];
        rope.sn[r] = t[r * DIM + 64];
    }
}

__device__ static __forceinline__ void linear16(const float (&acc)[32], float scale, float (&y)[32]) {
    #pragma unroll
    for (int r = 0; r < 32; r++) y[r] = a2e_fv::r16(__fmul_rn(acc[r], scale));
}

}

template <int SRC_TABLE, int SRC_INTS, int SRC_S, int SRC_NORM, int DST_Q>
struct A2eFdQEpi {
    static constexpr bool EARLY_INPUTS = false;
    __device__ __forceinline__ static int block(const instruction_t &inst, int a) { return inst.indices[0]; }
    __device__ __forceinline__ static int layer(const instruction_t &inst) { return inst.indices[1]; }
    struct Pre { a2e_fv::Rope rope; float scale, weight; };
    template <typename Config, typename Globals>
    __device__ __forceinline__ static void prefetch(const Globals &g, state_t<Config> &s, const instruction_t &inst, Pre &pre, int a, bool leader, mk::semaphore &sem, void *scratch) {
        pre.scale = g.template gls<SRC_S>().raw_ptr[3 * inst.indices[1]];
        pre.weight = g.template gls<SRC_NORM>().raw_ptr[inst.indices[1] * a2e_fd::DIM + mk::warpgroup::laneid()];
        a2e_fd::rope_rows(pre.rope, g.template gls<SRC_TABLE>(), g.template gls<SRC_INTS>().raw_ptr[0]);
    }
    template <typename Config, typename Globals>
    __device__ __forceinline__ static void epilogue(const Globals &g, state_t<Config> &s, const instruction_t &inst, const Pre &pre, const float (&acc)[32], int a, mk::semaphore &sem, void *scratch) {
        float y[32], rot[32];
        a2e_fd::linear16(acc, pre.scale, y);
        a2e_fd::head_norm(y, pre.weight, reinterpret_cast<float *>(scratch));
        pre.rope.rotate(y, rot, reinterpret_cast<float *>(scratch));
        __half *q = reinterpret_cast<__half *>(g.template gls<DST_Q>().raw_ptr) + inst.indices[0] * a2e_fd::DIM + mk::warpgroup::laneid();
        #pragma unroll
        for (int r = 0; r < 32; r++) q[r * a2e_fd::WIDTH] = __float2half_rn(rot[r]);
    }
};

template <bool CONTEXT, int SRC_TABLE, int SRC_INTS, int SRC_S, int SRC_NORM, int DST_K, int DST_V, int DST_MARK>
struct A2eFdKvEpi {
    static constexpr bool EARLY_INPUTS = false;
    __device__ __forceinline__ static int block(const instruction_t &inst, int a) {
        return CONTEXT ? 16 * inst.indices[1] + inst.indices[0] + 8 * a : 16 + inst.indices[0] + 8 * a;
    }
    __device__ __forceinline__ static int layer(const instruction_t &inst) { return CONTEXT ? 0 : inst.indices[1]; }
    struct Pre { a2e_fv::Rope rope; float scale, encode, weight; int row, rows; };
    template <typename Config, typename Globals>
    __device__ __forceinline__ static void prefetch(const Globals &g, state_t<Config> &s, const instruction_t &inst, Pre &pre, int a, bool leader, mk::semaphore &sem, void *scratch) {
        const int layer = inst.indices[1], *ints = g.template gls<SRC_INTS>().raw_ptr;
        const float *sc = g.template gls<SRC_S>().raw_ptr;
        pre.row = ints[CONTEXT ? 1 : 0];
        pre.rows = CONTEXT ? ints[2] : 32;
        pre.scale = CONTEXT ? sc[0] : sc[3 * layer];
        pre.encode = CONTEXT ? sc[1 + g.template gls<DST_K>().batch() * a + layer] : sc[3 * layer + 1 + a];
        if (a == 0) {
            pre.weight = g.template gls<SRC_NORM>().raw_ptr[layer * a2e_fd::DIM + mk::warpgroup::laneid()];
            a2e_fd::rope_rows(pre.rope, g.template gls<SRC_TABLE>(), pre.row);
        }
    }
    template <typename Config, typename Globals>
    __device__ __forceinline__ static void epilogue(const Globals &g, state_t<Config> &s, const instruction_t &inst, const Pre &pre, const float (&acc)[32], int a, mk::semaphore &sem, void *scratch) {
        const int head = inst.indices[0], layer = inst.indices[1], d = mk::warpgroup::laneid();
        float y[32], rot[32];
        a2e_fd::linear16(acc, pre.scale, y);
        if (a == 0) {
            a2e_fd::head_norm(y, pre.weight, reinterpret_cast<float *>(scratch));
            pre.rope.rotate(y, rot, reinterpret_cast<float *>(scratch));
        }
        auto &plane = a == 0 ? g.template gls<DST_K>() : g.template gls<DST_V>();
        const size_t capacity = 2 * plane.rows();
        uint8_t *codes = reinterpret_cast<uint8_t *>(plane.raw_ptr) + (((size_t)layer * a2e_fv::KV_HEADS + head) * capacity + pre.row) * a2e_fd::DIM + d;
        #pragma unroll
        for (int r = 0; r < 32; r++)
            if (r < pre.rows) codes[r * a2e_fd::DIM] = a2e_fv::e4m3(__fmul_rn(a == 0 ? rot[r] : y[r], pre.encode));
        if constexpr (CONTEXT)
            if (a == 0 && d == 0) g.template gls<DST_MARK>().raw_ptr[layer * a2e_fv::KV_HEADS + head] = 1.0f;
    }
};

template <int SRC_S, int SRC_BEHIND, int SRC_BASE, int DST_X>
struct A2eFdConvOutEpi {
    static constexpr bool EARLY_INPUTS = true;
    static constexpr int COEFF = 8192;
    __device__ __forceinline__ static int block(const instruction_t &inst, int a) { return inst.indices[0]; }
    __device__ __forceinline__ static int layer(const instruction_t &inst) { return inst.indices[1]; }
    struct Pre { float x[32], scale, b0, b1; };
    template <typename Config, typename Globals>
    __device__ __forceinline__ static void prefetch(const Globals &g, state_t<Config> &s, const instruction_t &inst, Pre &pre, int a, bool leader, mk::semaphore &sem, void *scratch) {
        const int c = inst.indices[0], ch = c * 128 + mk::warpgroup::laneid();
        if (leader) {
            mk::tma::expect_bytes(sem, 2 * a2e_fd::QUARTERS * 1024);
            #pragma unroll
            for (int tap = 0; tap < 2; tap++)
                #pragma unroll
                for (int k = 0; k < a2e_fd::QUARTERS; k++)
                    a2e_fv::bulk_load(reinterpret_cast<uint8_t *>(scratch) + (tap * a2e_fd::QUARTERS + k) * 1024,
                                      g.template gls<SRC_BEHIND>().raw_ptr + ((size_t)k * 256 + tap * 128 + 8 * c) * a2e_fv::ROWS, 1024, sem);
        }
        const float *x = g.template gls<DST_X>().raw_ptr + ch, *base = g.template gls<SRC_BASE>().raw_ptr + (4 * inst.indices[2] + 2) * a2e_fd::WIDTH + ch;
        #pragma unroll
        for (int r = 0; r < 32; r++) pre.x[r] = __ldcg(x + r * a2e_fd::WIDTH);
        pre.b0 = base[0];
        pre.b1 = base[a2e_fd::WIDTH];
        pre.scale = g.template gls<SRC_S>().raw_ptr[inst.indices[1]];
    }
    template <typename Config, typename Globals>
    __device__ __forceinline__ static void epilogue(const Globals &g, state_t<Config> &s, const instruction_t &inst, const Pre &pre, const float (&acc)[32], int a, mk::semaphore &sem, void *scratch) {
        const int d = mk::warpgroup::laneid(), group = d / 16, place = d % 16;
        const float *sums = reinterpret_cast<const float *>(scratch);
        float *coeff = reinterpret_cast<float *>(scratch) + COEFF / 4;
        mk::wait(sem, 0);
        #pragma unroll
        for (int tap = 0; tap < 2; tap++)
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                const int at = group * 32 + 2 * place + i;
                float sum = sums[tap * a2e_fd::QUARTERS * 256 + at];
                #pragma unroll
                for (int k = 1; k < a2e_fd::QUARTERS; k++) sum = __fadd_rn(sum, sums[(tap * a2e_fd::QUARTERS + k) * 256 + at]);
                coeff[tap * 256 + at] = a2e_fv::r16(sum);
            }
        a2e_fv::sync_group(a);
        float y[32], c0[32], c1[32];
        a2e_fd::linear16(acc, pre.scale, y);
        #pragma unroll
        for (int q = 0; q < 8; q++) {
            const float4 u = *reinterpret_cast<const float4 *>(coeff + group * 32 + 4 * q), w = *reinterpret_cast<const float4 *>(coeff + 256 + group * 32 + 4 * q);
            c0[4 * q] = u.x; c0[4 * q + 1] = u.y; c0[4 * q + 2] = u.z; c0[4 * q + 3] = u.w;
            c1[4 * q] = w.x; c1[4 * q + 1] = w.y; c1[4 * q + 2] = w.z; c1[4 * q + 3] = w.w;
        }
        float *x = g.template gls<DST_X>().raw_ptr + inst.indices[0] * 128 + d;
        #pragma unroll
        for (int r = 0; r < 32; r++) {
            float v = __fmul_rn(__fadd_rn(pre.b0, c0[r]), y[r]);
            if (r > 0) v = __fmaf_rn(__fadd_rn(pre.b1, c1[r]), y[r - 1], v);
            x[r * a2e_fd::WIDTH] = __fadd_rn(v, pre.x[r]);
        }
    }
};

template <typename Config, typename Globals, int SRC_X, int SRC_W, int SRC_S, int SRC_COUNT, int DST_M>
struct A2eFdGateStream {
    static_assert(Config::CLUSTER_SIZE == 1 && Config::NUM_PAGES == 7 && Config::NUM_CONSUMER_WARPS == 8);
    static constexpr int STEPS = a2e_fd::WIDTH / 128, RING = 8, XPAGE = 4, SETS = 2, TAKEN = 32, AHEAD = 16;
    static constexpr int ARR = 0, FIN = RING, X_IN = 2 * RING, ACC_FULL = X_IN + 1, ACC_FREE = ACC_FULL + SETS, SEM_COUNT = ACC_FREE + SETS;
    static constexpr int UP = 128 * a2e_fv::ROWS * 2, PAIRS = SETS * UP;
    using w_st = mk::st<a2e_fv::fp8, 128, 128>;
    using x_st = mk::st<a2e_fv::fp8, a2e_fv::ROWS, 128>;
    using d_tt = mk::tt<float, 128, a2e_fv::ROWS>;
    __device__ static __forceinline__ mk::semaphore &sem(state_t<Config> &s, int i) { return s.semaphores()[i]; }
    __device__ static __forceinline__ w_st &w_tile(state_t<Config> &s, int slot) { return s.pages[s.lid_to_pid(slot / 2)].template as<w_st>((slot % 2) * sizeof(w_st)); }
    __device__ static __forceinline__ x_st &x_tile(state_t<Config> &s, int i) { return s.pages[s.lid_to_pid(XPAGE + i / 8)].template as<x_st>((i % 8) * sizeof(x_st)); }

    struct controller {
        __device__ __forceinline__ static int lid_release_order(const Globals &g, state_t<Config> &s, int query) { return query; }
        __device__ __forceinline__ static int init_semaphores(const Globals &g, state_t<Config> &s) {
            const int lane = mk::laneid();
            if (lane < SEM_COUNT) mk::init_semaphore(sem(s, lane), lane >= ACC_FREE ? Config::NUM_CONSUMER_WARPS : 1);
            return SEM_COUNT;
        }
    };
    struct loader {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (!mk::warp::elect_leader()) return;
            const auto &inst = s.instruction();
            auto &w_gl = g.template gls<SRC_W>();
            auto &x_gl = g.template gls<SRC_X>();
            int *next = g.template gls<SRC_COUNT>().raw_ptr + inst.indices[1], *taken = a2e_fd::last_page<Config, int>(s, PAIRS);
            const int total = w_gl.rows() / 256, layer = inst.indices[2];
            auto rows = [&]() {
                all_input_barrier_wait<Config>(g, inst);
                s.page_wait(s.lid_to_pid(XPAGE));
                s.page_wait(s.lid_to_pid(XPAGE + 1));
                mk::tma::expect_bytes(sem(s, X_IN), STEPS * sizeof(x_st));
                for (int t = 0; t < STEPS; t++) mk::tma::load_async(x_tile(s, t), x_gl, {0, 0, 0, t}, sem(s, X_IN));
            };
            s.page_wait(s.lid_to_pid(a2e_fd::LAST));
            int n = 0;
            for (int c = 0; ; c++) {
                const int pair = atomicAdd(next, 1);
                taken[c % TAKEN] = pair < total ? pair : -1;
                if (pair >= total) break;
                for (;;) {
                    const int fetch = atomicAdd(next + 1, 1);
                    if (fetch > pair + AHEAD || fetch >= total) {
                        atomicSub(next + 1, 1);
                        break;
                    }
                    a2e_fd::fetch_block(w_gl, layer, fetch);
                    a2e_fd::fetch_block(w_gl, layer, fetch + total);
                }
                for (int i = 0; i < STEPS; i++)
                    for (int a = 0; a < 2; a++, n++) {
                        const int slot = n % RING;
                        if (n == RING) rows();
                        if (n < RING) {
                            if (n % 2 == 0) s.page_wait(s.lid_to_pid(n / 2));
                        } else {
                            mk::wait(sem(s, FIN + slot), ((n / RING) - 1) & 1);
                        }
                        mk::tma::expect_bytes(sem(s, ARR + slot), sizeof(w_st));
                        mk::tma::load_async_evict_first(w_tile(s, slot), w_gl, {0, layer, pair + a * total, i}, sem(s, ARR + slot));
                    }
            }
            if (n < RING) {
                #pragma unroll
                for (int p = 0; p < XPAGE; p++) s.page_wait(s.lid_to_pid(p));
                rows();
            } else {
                mk::wait(sem(s, FIN + n % RING), ((n / RING) - 1) & 1);
            }
            mk::arrive(sem(s, ARR + n % RING));
        }
    };
    struct launcher {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (!mk::warp::elect_leader()) return;
            const int *taken = a2e_fd::last_page<Config, int>(s, PAIRS);
            s.tensor_wait();
            mk::wait(sem(s, X_IN), 0);
            int n = 0;
            for (int c = 0; ; c++) {
                const int set = c % SETS;
                mk::wait(sem(s, ARR + n % RING), (n / RING) & 1);
                if (c >= SETS) mk::wait(sem(s, ACC_FREE + set), ((c / SETS) - 1) & 1);
                if (taken[c % TAKEN] < 0) {
                    mk::arrive(sem(s, ACC_FULL + set));
                    break;
                }
                for (int i = 0; i < STEPS; i++)
                    for (int a = 0; a < 2; a++, n++) {
                        const int slot = n % RING;
                        if (i + a > 0) mk::wait(sem(s, ARR + slot), (n / RING) & 1);
                        d_tt d = s.tensor_alloc.template allocate<d_tt>(a2e_fv::ROWS * (2 * set + a));
                        if (i == 0) mk::mm_ABt(d, w_tile(s, slot), x_tile(s, i));
                        else        mk::mma_ABt(d, w_tile(s, slot), x_tile(s, i));
                        mk::tensor_commit<1>(sem(s, FIN + slot));
                    }
                mk::tensor_commit<1>(sem(s, ACC_FULL + set));
            }
            #pragma unroll
            for (int p = 0; p < a2e_fd::LAST; p++) mk::tensor_commit<1>(s.page_sem(s.lid_to_pid(p)));
        }
    };
    using storer = a2e_fd::no_storer<Config, Globals>;
    struct consumer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const int a = mk::warpgroup::groupid(), d = mk::warpgroup::laneid(), lane = mk::laneid();
            const auto &inst = s.instruction();
            const bool leader = mk::warpid() == 0 && mk::warp::elect_leader();
            if (leader) a2e_fv::reuse_wait<Config>(g, inst);
            const float *sc = g.template gls<SRC_S>().raw_ptr + 2 * inst.indices[2];
            const float scale = sc[0], code = sc[1];
            const int *taken = a2e_fd::last_page<Config, int>(s, PAIRS);
            const uint32_t acc = s.tensor_alloc.template allocate<d_tt>(0).addr + ((mk::warpgroup::warpid() * 32) << 16);
            uint8_t *m = reinterpret_cast<uint8_t *>(g.template gls<DST_M>().raw_ptr) + d;
            const size_t inner = g.template gls<DST_M>().cols();
            for (int c = 0; ; c++) {
                const int set = c % SETS;
                mk::wait(sem(s, ACC_FULL + set), (c / SETS) & 1);
                const int pair = taken[c % TAKEN];
                if (pair < 0) break;
                float v[32], y[32];
                asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");
                a2e_fv::tmem_ld32(v, acc + a2e_fv::ROWS * (2 * set + a));
                mk::tensor_load_wait();
                asm volatile("{tcgen05.fence::before_thread_sync;}" ::: "memory");
                __syncwarp();
                if (lane == 0) mk::arrive(sem(s, ACC_FREE + set));
                a2e_fd::linear16(v, scale, y);
                __half *up = a2e_fd::last_page<Config, __half>(s, set * UP) + d * a2e_fv::ROWS;
                if (a == 1)
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const float y8[8] = {y[8 * q], y[8 * q + 1], y[8 * q + 2], y[8 * q + 3], y[8 * q + 4], y[8 * q + 5], y[8 * q + 6], y[8 * q + 7]};
                        *reinterpret_cast<uint4 *>(up + 8 * q) = a2e_fd::pack_halves8(y8);
                    }
                a2e_fv::sync_all();
                if (a == 0)
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        float u[8];
                        a2e_fd::halves8(up + 8 * q, u);
                        #pragma unroll
                        for (int e = 0; e < 8; e++) {
                            const float gate = y[8 * q + e];
                            m[(size_t)(8 * q + e) * inner + pair * 128] = a2e_fv::e4m3(__fmul_rn(__fmul_rn(__fdiv_rn(gate, __fadd_rn(1.0f, __expf(-gate))), u[e]), code));
                        }
                    }
            }
            a2e_fv::sync_all();
            if (leader) {
                all_barrier_arrive<Config>(g, inst);
                s.tensor_finish();
                s.page_finish(s.lid_to_pid(a2e_fd::LAST));
            }
        }
    };
};

template <typename Config, typename Globals, int SRC_W, int SRC_COUNT, int DST>
struct A2eFdFetchPairs {
    using controller = a2e_fd::one_semaphore<Config, Globals>;
    using loader = a2e_fd::pass_loader<Config, Globals>;
    using launcher = a2e_fd::pass_launcher<Config, Globals>;
    using storer = a2e_fd::no_storer<Config, Globals>;
    struct consumer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (!(mk::warpid() == 0 && mk::warp::elect_leader())) return;
            const auto &inst = s.instruction();
            auto &w = g.template gls<SRC_W>();
            int *fetched = g.template gls<SRC_COUNT>().raw_ptr + inst.indices[1] + 1;
            const int total = w.rows() / 256;
            for (int k = 0; k < inst.indices[2]; k++) {
                const int pair = atomicAdd(fetched, 1);
                if (pair >= total) {
                    atomicSub(fetched, 1);
                    break;
                }
                a2e_fd::fetch_block(w, inst.indices[3], pair);
                a2e_fd::fetch_block(w, inst.indices[3], pair + total);
            }
            s.page_wait(s.lid_to_pid(a2e_fd::LAST));
            all_barrier_arrive<Config>(g, inst);
            s.page_finish(s.lid_to_pid(a2e_fd::LAST));
        }
    };
};

template <typename Config, typename Globals, int SRC, int DST>
struct A2eFdIdle {
    using controller = a2e_fd::one_semaphore<Config, Globals>;
    using loader = a2e_fd::pass_loader<Config, Globals>;
    using launcher = a2e_fd::pass_launcher<Config, Globals>;
    using storer = a2e_fd::no_storer<Config, Globals>;
    struct consumer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (!(mk::warpid() == 0 && mk::warp::elect_leader())) return;
            s.page_wait(s.lid_to_pid(a2e_fd::LAST));
            all_barrier_arrive<Config>(g, s.instruction());
            s.page_finish(s.lid_to_pid(a2e_fd::LAST));
        }
    };
};

template <int SRC_S, int DST>
struct A2eFdLinearEpi {
    static constexpr bool EARLY_INPUTS = false;
    __device__ __forceinline__ static int block(const instruction_t &inst, int a) { return inst.indices[0]; }
    __device__ __forceinline__ static int layer(const instruction_t &inst) { return 0; }
    struct Pre { float scale; };
    template <typename Config, typename Globals>
    __device__ __forceinline__ static void prefetch(const Globals &g, state_t<Config> &s, const instruction_t &inst, Pre &pre, int a, bool leader, mk::semaphore &sem, void *scratch) {
        pre.scale = g.template gls<SRC_S>().raw_ptr[inst.indices[1]];
    }
    template <typename Config, typename Globals>
    __device__ __forceinline__ static void epilogue(const Globals &g, state_t<Config> &s, const instruction_t &inst, const Pre &pre, const float (&acc)[32], int a, mk::semaphore &sem, void *scratch) {
        auto &out = g.template gls<DST>();
        __half *o = reinterpret_cast<__half *>(out.raw_ptr) + inst.indices[0] * 128 + mk::warpgroup::laneid();
        const size_t width = out.cols();
        #pragma unroll
        for (int r = 0; r < 32; r++) o[r * width] = __float2half_rn(__fmul_rn(acc[r], pre.scale));
    }
};

template <typename Config, typename Globals, int SRC_X, int SRC_W, int SRC_A, int DST_A>
using A2eFdNorm = A2eFdNormRows<Config, Globals, a2e_fd::ROWS_F32, SRC_X, SRC_W, SRC_W, DST_A, DST_A>;
template <typename Config, typename Globals, int SRC_E, int SRC_INTS, int SRC_W, int SRC_X, int SRC_A, int DST_X, int DST_A>
using A2eFdNormSeed = A2eFdNormRows<Config, Globals, a2e_fd::ROWS_SEED, SRC_E, SRC_W, SRC_INTS, DST_A, DST_X>;
template <typename Config, typename Globals, int SRC_X, int SRC_W, int SRC_S, int SRC_A, int SRC_C, int DST_A, int DST_C>
using A2eFdNormLast = A2eFdNormRows<Config, Globals, a2e_fd::ROWS_LAST, SRC_X, SRC_W, SRC_S, DST_A, DST_C>;
template <typename Config, typename Globals, int SRC_X, int SRC_W, int SRC_S, int SRC_O, int DST_O>
using A2eFdNormCodes = A2eFdNormCodeRows<Config, Globals, SRC_X, SRC_W, SRC_S, DST_O>;
template <typename Config, typename Globals, int SRC_X, int SRC_S, int SRC_O, int DST_O>
using A2eFdQuant = A2eFdQuantRows<Config, Globals, SRC_X, SRC_S, DST_O>;
template <typename Config, typename Globals, int SRC_A, int SRC_C, int SRC_F, int SRC_B, int DST_F, int DST_B>
using A2eFdCoeff = A2eFdCoeffQuarter<Config, Globals, false, SRC_A, SRC_C, DST_F, DST_B>;
template <typename Config, typename Globals, int SRC_A, int SRC_C, int SRC_O, int DST_O>
using A2eFdProject = A2eFdCoeffQuarter<Config, Globals, true, SRC_A, SRC_C, DST_O, DST_O>;
template <typename Config, typename Globals, int SRC_A, int SRC_F, int SRC_BASE, int SRC_S, int SRC_O, int DST_O>
using A2eFdConvIn = A2eFdConvInRows<Config, Globals, SRC_A, SRC_F, SRC_BASE, SRC_S, DST_O>;

template <typename Config, typename Globals, int SRC_X, int SRC_W, int SRC_TABLE, int SRC_INTS, int SRC_S, int SRC_QN, int SRC_KN, int SRC_Q, int SRC_K, int SRC_V,
          int DST_Q, int DST_K, int DST_V>
using A2eFdQ = A2eFdGemv<Config, Globals, 1, SRC_X, SRC_W, A2eFdQEpi<SRC_TABLE, SRC_INTS, SRC_S, SRC_QN, DST_Q>>;
template <typename Config, typename Globals, int SRC_X, int SRC_W, int SRC_TABLE, int SRC_INTS, int SRC_S, int SRC_QN, int SRC_KN, int SRC_Q, int SRC_K, int SRC_V,
          int DST_Q, int DST_K, int DST_V>
using A2eFdKv = A2eFdGemv<Config, Globals, 2, SRC_X, SRC_W, A2eFdKvEpi<false, SRC_TABLE, SRC_INTS, SRC_S, SRC_KN, DST_K, DST_V, DST_V>>;

template <typename Config, typename Globals, int SRC_X, int SRC_W, int SRC_TABLE, int SRC_INTS, int SRC_S, int SRC_KN, int SRC_K, int SRC_V, int SRC_MARK,
          int DST_K, int DST_V, int DST_MARK>
using A2eFdContextKv = A2eFdGemv<Config, Globals, 2, SRC_X, SRC_W, A2eFdKvEpi<true, SRC_TABLE, SRC_INTS, SRC_S, SRC_KN, DST_K, DST_V, DST_MARK>>;
template <typename Config, typename Globals, int SRC_A, int SRC_W, int SRC_S, int SRC_BEHIND, int SRC_BASE, int SRC_X, int DST_X>
using A2eFdConvOut = A2eFdGemv<Config, Globals, 1, SRC_A, SRC_W, A2eFdConvOutEpi<SRC_S, SRC_BEHIND, SRC_BASE, DST_X>>;
template <typename Config, typename Globals, int SRC_A, int SRC_W, int SRC_S, int SRC_COUNT, int SRC_M, int DST_M>
using A2eFdGateTake = A2eFdGateStream<Config, Globals, SRC_A, SRC_W, SRC_S, SRC_COUNT, DST_M>;
template <typename Config, typename Globals, int SRC_W, int SRC_COUNT, int SRC_O, int DST_O>
using A2eFdFetch = A2eFdFetchPairs<Config, Globals, SRC_W, SRC_COUNT, DST_O>;
template <typename Config, typename Globals, int SRC_A, int SRC_W, int SRC_S, int SRC_O, int DST_O>
using A2eFdLinear = A2eFdGemv<Config, Globals, 1, SRC_A, SRC_W, A2eFdLinearEpi<SRC_S, DST_O>>;

template <typename Config, typename Globals, int SRC_Q, int SRC_K, int SRC_V, int SRC_INTS, int SRC_S, int SRC_WN, int SRC_MARK, int SRC_P, int DST_P>
using A2eFdAttentionLate = A2eFvAttention<Config, Globals, 1, false, 1, 1, SRC_Q, SRC_K, SRC_V, SRC_INTS, SRC_S, SRC_WN, SRC_P, DST_P>;
template <typename Config, typename Globals, int SRC_Q, int SRC_K, int SRC_V, int SRC_INTS, int SRC_S, int SRC_WN, int SRC_MARK, int SRC_P, int SRC_A, int DST_A>
using A2eFdAttentionEarly = A2eFvAttention<Config, Globals, 0, false, 1, 1, SRC_Q, SRC_K, SRC_V, SRC_INTS, SRC_S, SRC_WN, SRC_P, DST_A>;

}
