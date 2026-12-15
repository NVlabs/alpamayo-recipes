// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// a2e_fp8/qkv.cuh: the action head's q, k and v projection (A2eFp8Qkv): a 128-row tile and four head pairs an
// instruction, RoPE on q and k, and E4M3 codes of q, k and v as its outputs.
//
// This file is generated and is not edited by hand; its code carries no comments. Its code is in namespace
// megakernel and names PTX instructions and CUDA facilities through megakernel_primitives.cuh (namespace mk).
#pragma once

#include "megakernel_runtime.cuh"
#include "megakernel_primitives.cuh"
#include <cuda_fp16.h>

namespace megakernel {

template <typename Config, typename Globals, int SRC_X, int SRC_W, int SRC_S, int SRC_ROPE, int SRC_Q, int SRC_K,
          int SRC_V, int DST_Q, int DST_K, int DST_V>
struct A2eFp8Qkv {
    static_assert(Config::CLUSTER_SIZE == 1, "A2eFp8Qkv is a single-CTA instruction");
    static_assert(Config::NUM_PAGES == 7);

    static constexpr int Mb = 128;
    static constexpr int Hd = 128;
    static constexpr int Nb = 2 * Hd;
    static constexpr int Kb = 128;
    static constexpr int KSTEPS = 4;
    static constexpr int PAIRS = 2;
    static constexpr int SLOTS = 3;
    static constexpr int STEPS = PAIRS * KSTEPS;
    static constexpr int Q_HEADS = 16;
    static constexpr int K_HEADS = 8;

    using a_st_t = mk::st<__nv_fp8_e4m3, Mb, Kb>;
    using b_st_t = mk::st<__nv_fp8_e4m3, Nb, Kb>;
    using o_st_t = mk::st<__nv_fp8_e4m3, Mb, Hd>;
    using d_tt_t = mk::tt<float, Mb, Nb>;

    static constexpr int A_LID0 = 0, B_LID0 = 2, T_LID = 5, TAB_LID = 6;

    static constexpr int SEM_A = 0;
    static constexpr int SEM_B_ARR = 1;
    static constexpr int SEM_B_FREE = SEM_B_ARR + SLOTS;
    static constexpr int SEM_ACC = SEM_B_FREE + SLOTS;
    static constexpr int SEM_STAGED = SEM_ACC + PAIRS;
    static constexpr int SEM_T_READY = SEM_STAGED + PAIRS;
    static constexpr int SEM_COUNT = SEM_T_READY + 1;
    static_assert(SEM_COUNT <= Config::DYNAMIC_SEMAPHORES);

    __device__ static inline mk::semaphore &sem(state_t<Config> &s, int i) { return s.semaphores()[i]; }

    __device__ static inline int slot_pid(state_t<Config> &s, int j) {
        const int p0 = s.lid_to_pid(B_LID0), p1 = s.lid_to_pid(B_LID0 + 1), p2 = s.lid_to_pid(B_LID0 + 2);
        return j == 0 ? p0 : (j == 1 ? p1 : p2);
    }
    __device__ static inline a_st_t &a_st(state_t<Config> &s, int k) { return s.pages[s.lid_to_pid(A_LID0 + k / 2)].template as<a_st_t>((k % 2) * sizeof(a_st_t)); }
    __device__ static inline b_st_t &b_st(state_t<Config> &s, int j) { return s.pages[slot_pid(s, j)].template as<b_st_t>(0); }
    __device__ static inline o_st_t &o_st(state_t<Config> &s, int t, int w) {
        return s.pages[t == 0 ? s.lid_to_pid(T_LID) : s.lid_to_pid(A_LID0)].template as<o_st_t>(w * sizeof(o_st_t));
    }
    __device__ static inline int pair_of(const instruction_t &inst, int t) { return PAIRS * inst.indices[1] + t; }

    struct controller {

        __device__ __forceinline__ static int lid_release_order(const Globals &g, state_t<Config> &s, int query) {
            constexpr int order[7] = {B_LID0, B_LID0 + 1, B_LID0 + 2, A_LID0 + 1, TAB_LID, T_LID, A_LID0};
            return order[query];
        }
        __device__ __forceinline__ static int init_semaphores(const Globals &g, state_t<Config> &s) {
            const int lane = mk::laneid();
            const bool per_wg = lane >= SEM_STAGED && lane < SEM_STAGED + PAIRS;
            if (lane < SEM_COUNT) mk::init_semaphore(s.semaphores()[lane], per_wg ? 2 : 1);
            return SEM_COUNT;
        }
    };

    struct loader {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const auto &instruction = s.instruction();
            const int row_tile = instruction.indices[0];
            const int layer = instruction.indices[2];
            auto &x_gl = g.template gls<SRC_X>();
            auto &w_gl = g.template gls<SRC_W>();
            if (!mk::warp::elect_leader()) return;
            auto load_b = [&](int st) {
                const int j = st % SLOTS;
                if (st < SLOTS) s.page_wait(slot_pid(s, j));
                else            mk::wait(sem(s, SEM_B_FREE + j), ((st / SLOTS) - 1) & 1);
                mk::tma::expect_bytes(sem(s, SEM_B_ARR + j), sizeof(b_st_t));
                mk::tma::load_async(b_st(s, j), w_gl, {0, layer, pair_of(instruction, st / KSTEPS) * KSTEPS + st % KSTEPS, 0}, sem(s, SEM_B_ARR + j));
            };

            #pragma unroll 1
            for (int st = 0; st < SLOTS; st++) load_b(st);
            s.page_wait(s.lid_to_pid(A_LID0));
            s.page_wait(s.lid_to_pid(A_LID0 + 1));
            all_input_barrier_wait<Config>(g, instruction);
            mk::tma::expect_bytes(sem(s, SEM_A), KSTEPS * sizeof(a_st_t));
            #pragma unroll
            for (int k = 0; k < KSTEPS; k++) mk::tma::load_async(a_st(s, k), x_gl, {0, 0, row_tile, k}, sem(s, SEM_A));
            #pragma unroll 1
            for (int st = SLOTS; st < STEPS; st++) load_b(st);

            #pragma unroll
            for (int j = 0; j < SLOTS; j++) {
                const int last = j + ((STEPS - 1 - j) / SLOTS) * SLOTS;
                mk::wait(sem(s, SEM_B_FREE + j), (last / SLOTS) & 1);
                s.page_finish(slot_pid(s, j));
            }
            s.page_finish(s.lid_to_pid(A_LID0 + 1));
            s.page_wait(s.lid_to_pid(TAB_LID));
            s.page_finish(s.lid_to_pid(TAB_LID));
        }
    };

    struct launcher {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (!mk::warp::elect_leader()) return;
            s.tensor_wait();
            mk::wait(sem(s, SEM_A), 0);
            #pragma unroll
            for (int t = 0; t < PAIRS; t++) {
                d_tt_t d_tt = s.tensor_alloc.template allocate<d_tt_t>(t * Nb);
                #pragma unroll
                for (int k = 0; k < KSTEPS; k++) {
                    const int st = KSTEPS * t + k, j = st % SLOTS;
                    mk::wait(sem(s, SEM_B_ARR + j), (st / SLOTS) & 1);
                    if (k == 0) mk::mm_ABt (d_tt, a_st(s, k), b_st(s, j), sem(s, SEM_B_FREE + j));
                    else        mk::mma_ABt(d_tt, a_st(s, k), b_st(s, j), sem(s, SEM_B_FREE + j));
                }
                mk::tensor_commit<1>(sem(s, SEM_ACC + t));
            }
        }
    };

    struct consumer {
        using consumer_group = mk::group<Config::NUM_CONSUMER_WARPS>;

        __device__ static inline uint32_t e4m3x4(float a, float b, float c, float d) {
            unsigned short lo, hi;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
            return ((uint32_t)hi << 16) | lo;
        }

        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const auto &instruction = s.instruction();
            const int row_tile = instruction.indices[0];
            const int layer = instruction.indices[2];
            const int w = mk::warpgroup::groupid();
            const int row = mk::warpgroup::laneid();
            const float *sc = g.template gls<SRC_S>().raw_ptr + 4 * layer;
            const float *tab = g.template gls<SRC_ROPE>().raw_ptr + (row_tile * Mb + row) % 64;
            #pragma unroll 1
            for (int t = 0; t < PAIRS; t++) {
                const int head = 2 * pair_of(instruction, t) + w;
                const float scale = sc[0];
                const float enc = head < Q_HEADS ? sc[1] : (head < Q_HEADS + K_HEADS ? sc[2] : sc[3]);
                const uint32_t addr = s.tensor_alloc.template allocate<d_tt_t>(t * Nb).addr + ((mk::warpgroup::warpid() * 32) << 16) + w * Hd;
                mk::wait(sem(s, SEM_ACC + t), 0);
                asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");
                float v[Hd];
                #pragma unroll
                for (int c = 0; c < Hd; c += 32) {
                    asm volatile("{tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                                 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];}"
                        : "=f"(v[c+0]), "=f"(v[c+1]), "=f"(v[c+2]), "=f"(v[c+3]), "=f"(v[c+4]), "=f"(v[c+5]), "=f"(v[c+6]), "=f"(v[c+7]),
                          "=f"(v[c+8]), "=f"(v[c+9]), "=f"(v[c+10]), "=f"(v[c+11]), "=f"(v[c+12]), "=f"(v[c+13]), "=f"(v[c+14]), "=f"(v[c+15]),
                          "=f"(v[c+16]), "=f"(v[c+17]), "=f"(v[c+18]), "=f"(v[c+19]), "=f"(v[c+20]), "=f"(v[c+21]), "=f"(v[c+22]), "=f"(v[c+23]),
                          "=f"(v[c+24]), "=f"(v[c+25]), "=f"(v[c+26]), "=f"(v[c+27]), "=f"(v[c+28]), "=f"(v[c+29]), "=f"(v[c+30]), "=f"(v[c+31])
                        : "r"(addr + c));
                }
                mk::tensor_load_wait();
                if (t == PAIRS - 1) {
                    consumer_group::sync(4);
                    if (consumer_group::elect_leader()) s.tensor_finish();
                }

                uint32_t word[Hd / 4];
                if (head < Q_HEADS + K_HEADS) {
                    float lo[Hd / 2], hi[Hd / 2];
                    #pragma unroll
                    for (int k = 0; k < Hd / 2; k++) {
                        const float c = __ldg(tab + k * 64), sn = __ldg(tab + (Hd / 2 + k) * 64);
                        const float a = __fmul_rn(v[k], scale), bb = __fmul_rn(v[Hd / 2 + k], scale);
                        lo[k] = __fmul_rn(__fsub_rn(__fmul_rn(a, c), __fmul_rn(bb, sn)), enc);
                        hi[k] = __fmul_rn(__fadd_rn(__fmul_rn(bb, c), __fmul_rn(a, sn)), enc);
                    }
                    #pragma unroll
                    for (int j = 0; j < Hd / 8; j++) {
                        word[j] = e4m3x4(lo[4 * j], lo[4 * j + 1], lo[4 * j + 2], lo[4 * j + 3]);
                        word[Hd / 8 + j] = e4m3x4(hi[4 * j], hi[4 * j + 1], hi[4 * j + 2], hi[4 * j + 3]);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < Hd / 4; j++) {
                        const float2 f01 = __half22float2(__floats2half2_rn(v[4 * j] * scale, v[4 * j + 1] * scale));
                        const float2 f23 = __half22float2(__floats2half2_rn(v[4 * j + 2] * scale, v[4 * j + 3] * scale));
                        word[j] = e4m3x4(f01.x * enc, f01.y * enc, f23.x * enc, f23.y * enc);
                    }
                }

                if (t == 0) mk::wait(sem(s, SEM_T_READY), 0);
                const uint32_t base = __cvta_generic_to_shared(&o_st(s, t, w).data[0]) + row * Hd;
                #pragma unroll
                for (int q = 0; q < Hd / 16; q++) {
                    uint32_t a = base + q * 16;
                    a ^= ((a & 0x380) >> 7) << 4;
                    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(word[4 * q]), "r"(word[4 * q + 1]), "r"(word[4 * q + 2]), "r"(word[4 * q + 3]));
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mk::warpgroup::sync(w + 1);
                if (mk::warpgroup::elect_leader()) mk::arrive(sem(s, SEM_STAGED + t));
            }
        }
    };

    struct storer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (!mk::warp::elect_leader()) return;
            const auto &instruction = s.instruction();
            const int row_tile = instruction.indices[0];
            const int layer = instruction.indices[2];
            s.page_wait(s.lid_to_pid(T_LID));
            mk::arrive(sem(s, SEM_T_READY));
            all_reuse_barrier_wait<Config>(g, instruction);
            #pragma unroll 1
            for (int t = 0; t < PAIRS; t++) {
                mk::wait(sem(s, SEM_STAGED + t), 0);
                #pragma unroll
                for (int w = 0; w < 2; w++) {
                    const int head = 2 * pair_of(instruction, t) + w;
                    if (head < Q_HEADS)
                        mk::tma::store_async(g.template gls<DST_Q>(), o_st(s, t, w), {0, 0, row_tile, head});
                    else if (head < Q_HEADS + K_HEADS)
                        mk::tma::store_async(g.template gls<DST_K>(), o_st(s, t, w), {layer, head - Q_HEADS, row_tile, 0});
                    else
                        mk::tma::store_async(g.template gls<DST_V>(), o_st(s, t, w), {layer, head - Q_HEADS - K_HEADS, row_tile, 0});
                }
                mk::tma::store_async_read_wait();
                s.page_finish(t == 0 ? s.lid_to_pid(T_LID) : s.lid_to_pid(A_LID0));
            }
            mk::tma::store_async_wait();
            all_barrier_arrive<Config>(g, instruction);
        }
    };
};

}
