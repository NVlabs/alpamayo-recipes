// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// a2e_fp8/fc1.cuh: the action head's fc1 (A2eFp8Fc1): E4M3(relu(x @ W1^T * s0)^2 * s1), an instruction per row tile and
// 256 columns.
//
// This file is generated and is not edited by hand; its code carries no comments. Its code is in namespace
// megakernel and names PTX instructions and CUDA facilities through megakernel_primitives.cuh (namespace mk).
#pragma once

#include "megakernel_runtime.cuh"
#include "megakernel_primitives.cuh"

namespace megakernel {

template <typename Config, typename Globals, int SRC_X, int SRC_W, int SRC_S, int SRC_H, int DST_H>
struct A2eFp8Fc1 {
    static_assert(Config::CLUSTER_SIZE == 1, "A2eFp8Fc1 is a single-CTA instruction");

    static constexpr int Mb = 128;
    static constexpr int Nb = 256;
    static constexpr int Hb = 128;
    static constexpr int Kb = 128;
    static constexpr int STAGES = 3;

    using a_st_t = mk::st<__nv_fp8_e4m3, Mb, Kb>;
    using b_st_t = mk::st<__nv_fp8_e4m3, Nb, Kb>;
    using o_st_t = mk::st<__nv_fp8_e4m3, Mb, Hb>;
    using d_tt_t = mk::tt<float, Mb, Nb>;

    static constexpr int A01_LID = STAGES, A2_LID = STAGES + 1, T_LID = STAGES + 2, SPARE_LID = STAGES + 3;
    static constexpr int NUM_USED_PAGES = STAGES + 4;
    static_assert(NUM_USED_PAGES == Config::NUM_PAGES);

    __device__ static inline mk::semaphore &inputs_arrived (state_t<Config> &s, int stage) { return s.semaphores()[stage]; }
    __device__ static inline mk::semaphore &inputs_finished(state_t<Config> &s, int stage) { return s.semaphores()[STAGES + stage]; }
    __device__ static inline mk::semaphore &outputs_arrived(state_t<Config> &s)            { return s.semaphores()[2 * STAGES]; }
    __device__ static inline mk::semaphore &t_page_arrived(state_t<Config> &s)             { return s.semaphores()[2 * STAGES + 1]; }
    __device__ static inline mk::semaphore &out_staged(state_t<Config> &s)                 { return s.semaphores()[2 * STAGES + 2]; }

    __device__ static inline int a_lid(int stage) { return stage < 2 ? A01_LID : A2_LID; }
    __device__ static inline int b_lid(int stage) { return stage; }
    __device__ static inline a_st_t &a_st(state_t<Config> &s, int stage) { return s.pages[s.lid_to_pid(a_lid(stage))].template as<a_st_t>((stage % 2) * sizeof(a_st_t)); }
    __device__ static inline b_st_t &b_st(state_t<Config> &s, int stage) { return s.pages[s.lid_to_pid(b_lid(stage))].template as<b_st_t>(0); }
    __device__ static inline o_st_t &o_st(state_t<Config> &s, int w)     { return s.pages[s.lid_to_pid(w == 0 ? T_LID : A2_LID)].template as<o_st_t>(0); }

    __device__ static inline int num_iters(const Globals &g) { return g.template gls<SRC_X>().cols() / Kb; }

    struct controller {

        __device__ __forceinline__ static int lid_release_order(const Globals &g, state_t<Config> &s, int query) {
            constexpr int order[NUM_USED_PAGES] = {0, 1, A01_LID, 2, SPARE_LID, A2_LID, T_LID};
            return order[query];
        }
        __device__ __forceinline__ static int init_semaphores(const Globals &g, state_t<Config> &s) {
            const int lane = mk::laneid();
            if (lane < 2 * STAGES + 3) mk::init_semaphore(s.semaphores()[lane], lane == 2 * STAGES + 2 ? 2 : 1);
            return 2 * STAGES + 3;
        }
    };

    struct loader {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const auto &instruction = s.instruction();
            const int row_tile = instruction.indices[0];
            const int col_tile = instruction.indices[1];
            const int layer = instruction.indices[2];
            auto &x_gl = g.template gls<SRC_X>();
            auto &w_gl = g.template gls<SRC_W>();
            const int iters = num_iters(g);
            if (mk::warp::elect_leader()) {

                #pragma unroll 1
                for (int i = 0; i < STAGES; i++) {
                    s.page_wait(s.lid_to_pid(b_lid(i)));
                    mk::tma::expect_bytes(inputs_arrived(s, i), sizeof(a_st_t) + sizeof(b_st_t));
                    mk::tma::load_async(b_st(s, i), w_gl, {0, layer, col_tile * iters + i, 0}, inputs_arrived(s, i));
                }
                all_input_barrier_wait<Config>(g, instruction);
                #pragma unroll 1
                for (int i = 0; i < iters; i++) {
                    const int stage = i % STAGES;
                    if (i < STAGES) {
                        if (stage != 1) s.page_wait(s.lid_to_pid(a_lid(stage)));
                    } else {
                        mk::wait(inputs_finished(s, stage), ((i / STAGES) - 1) & 1);
                        mk::tma::expect_bytes(inputs_arrived(s, stage), sizeof(a_st_t) + sizeof(b_st_t));
                        mk::tma::load_async(b_st(s, stage), w_gl, {0, layer, col_tile * iters + i, 0}, inputs_arrived(s, stage));
                    }
                    mk::tma::load_async(a_st(s, stage), x_gl, {0, 0, row_tile, i}, inputs_arrived(s, stage));
                }

                s.page_wait(s.lid_to_pid(T_LID));
                mk::arrive(t_page_arrived(s));

                #pragma unroll
                for (int stage = 0; stage < STAGES; stage++) {
                    const int uses = (iters - stage + STAGES - 1) / STAGES;
                    mk::wait(inputs_finished(s, stage), (uses - 1) & 1);
                    s.page_finish(s.lid_to_pid(b_lid(stage)));
                    if (stage == 1) s.page_finish(s.lid_to_pid(A01_LID));
                }
                s.page_wait(s.lid_to_pid(SPARE_LID));
                s.page_finish(s.lid_to_pid(SPARE_LID));
            }
        }
    };

    struct launcher {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const int iters = num_iters(g);
            if (mk::warp::elect_leader()) {
                d_tt_t d_tt = s.tensor_alloc.template allocate<d_tt_t>(0);
                s.tensor_wait();
                #pragma unroll 1
                for (int i = 0; i < iters; i++) {
                    const int stage = i % STAGES;
                    mk::wait(inputs_arrived(s, stage), (i / STAGES) & 1);
                    if (i == 0) mk::mm_ABt (d_tt, a_st(s, stage), b_st(s, stage), inputs_finished(s, stage));
                    else        mk::mma_ABt(d_tt, a_st(s, stage), b_st(s, stage), inputs_finished(s, stage));
                }
                mk::tensor_commit<1>(outputs_arrived(s));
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
            const int w = mk::warpgroup::groupid();
            const int row = mk::warpgroup::laneid();
            const float *sc = g.template gls<SRC_S>().raw_ptr + 2 * instruction.indices[2];
            const float in_scale = sc[0], out_scale = sc[1];

            d_tt_t d_tt = s.tensor_alloc.template allocate<d_tt_t>(0);
            const uint32_t addr = d_tt.addr + ((mk::warpgroup::warpid() * 32) << 16) + w * Hb;
            mk::wait(outputs_arrived(s), 0);
            asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");

            float v[Hb];
            #pragma unroll
            for (int c = 0; c < Hb; c += 32) {
                asm volatile("{tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                             "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];}"
                    : "=f"(v[c+0]), "=f"(v[c+1]), "=f"(v[c+2]), "=f"(v[c+3]), "=f"(v[c+4]), "=f"(v[c+5]), "=f"(v[c+6]), "=f"(v[c+7]),
                      "=f"(v[c+8]), "=f"(v[c+9]), "=f"(v[c+10]), "=f"(v[c+11]), "=f"(v[c+12]), "=f"(v[c+13]), "=f"(v[c+14]), "=f"(v[c+15]),
                      "=f"(v[c+16]), "=f"(v[c+17]), "=f"(v[c+18]), "=f"(v[c+19]), "=f"(v[c+20]), "=f"(v[c+21]), "=f"(v[c+22]), "=f"(v[c+23]),
                      "=f"(v[c+24]), "=f"(v[c+25]), "=f"(v[c+26]), "=f"(v[c+27]), "=f"(v[c+28]), "=f"(v[c+29]), "=f"(v[c+30]), "=f"(v[c+31])
                    : "r"(addr + c));
            }
            mk::tensor_load_wait();
            consumer_group::sync(4);
            if (consumer_group::elect_leader()) s.tensor_finish();

            uint32_t word[Hb / 4];
            const float comb = in_scale * in_scale * out_scale;
            #pragma unroll
            for (int j = 0; j < Hb / 4; j++) {
                float x[4];
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float t = fmaxf(v[4 * j + e], 0.0f);
                    x[e] = t * t * comb;
                }
                word[j] = e4m3x4(x[0], x[1], x[2], x[3]);
            }

            mk::wait(t_page_arrived(s), 0);
            const uint32_t base = __cvta_generic_to_shared(&o_st(s, w).data[0]) + row * Hb;
            #pragma unroll
            for (int q = 0; q < Hb / 16; q++) {
                uint32_t a = base + q * 16;
                a ^= ((a & 0x380) >> 7) << 4;
                asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(word[4 * q]), "r"(word[4 * q + 1]), "r"(word[4 * q + 2]), "r"(word[4 * q + 3]));
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mk::warpgroup::sync(w + 1);
            if (mk::warpgroup::elect_leader()) {
                mk::arrive(out_staged(s));
            }
        }
    };

    struct storer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (!mk::warp::elect_leader()) return;
            const auto &instruction = s.instruction();
            const int row_tile = instruction.indices[0];
            const int col_tile = instruction.indices[1];
            all_reuse_barrier_wait<Config>(g, instruction);
            mk::wait(out_staged(s), 0);
            #pragma unroll
            for (int w = 0; w < 2; w++) mk::tma::store_async(g.template gls<DST_H>(), o_st(s, w), {0, 0, row_tile, 2 * col_tile + w});
            mk::tma::store_async_read_wait();
            s.page_finish(s.lid_to_pid(A2_LID));
            s.page_finish(s.lid_to_pid(T_LID));
            mk::tma::store_async_wait();
            all_barrier_arrive<Config>(g, instruction);
        }
    };
};

}
