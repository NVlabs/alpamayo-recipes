// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// a2e_fp8/gemm_residual.cuh: the action head's output and fc2 projections with the residual add (A2eFp8GemmResidual): r
// += A @ W^T * s, an instruction per row tile and column tile.
//
// This file is generated and is not edited by hand; its code carries no comments. Its code is in namespace
// megakernel and names PTX instructions and CUDA facilities through megakernel_primitives.cuh (namespace mk).
#pragma once

#include "megakernel_runtime.cuh"
#include "megakernel_primitives.cuh"
#include <cuda_fp16.h>

namespace megakernel {

template <typename Config, typename Globals, int SRC_A, int SRC_W, int SRC_S, int SRC_R, int DST_R, int KB = 256, int NB = 64>
struct A2eFp8GemmResidual {
    static_assert(Config::CLUSTER_SIZE == 1, "A2eFp8GemmResidual is a single-CTA instruction");
    static_assert(KB == 128 || KB == 256);
    static_assert(NB == 64 || (NB == 128 && KB == 256));

    static constexpr int Mb = 128;
    static constexpr int Nb = NB;
    static constexpr int Bb = 64;
    static constexpr int BOXES = Nb / Bb;
    static constexpr int Vb = Nb / 2;
    static constexpr int Kb = KB;
    static constexpr int PPS = Kb / 128;
    static constexpr int STAGES = PPS == 1 ? 4 : 3;

    using a_st_t = mk::st<__nv_fp8_e4m3, Mb, Kb>;
    using b_st_t = mk::st<__nv_fp8_e4m3, Nb, Kb>;
    using o_st_t = mk::st<__half, Mb, Bb>;
    using d_tt_t = mk::tt<float, Mb, Nb>;

    static constexpr int O_LID = STAGES * PPS;
    static constexpr int NUM_USED_PAGES = STAGES * PPS + 1;
    static_assert(NUM_USED_PAGES <= Config::NUM_PAGES);
    static_assert(PPS == 2 || sizeof(a_st_t) + sizeof(b_st_t) <= Config::PAGE_SIZE);

    __device__ static inline mk::semaphore &inputs_arrived (state_t<Config> &s, int stage) { return s.semaphores()[stage]; }
    __device__ static inline mk::semaphore &inputs_finished(state_t<Config> &s, int stage) { return s.semaphores()[STAGES + stage]; }
    __device__ static inline mk::semaphore &outputs_arrived(state_t<Config> &s)            { return s.semaphores()[2 * STAGES]; }
    __device__ static inline mk::semaphore &residual_arrived(state_t<Config> &s)           { return s.semaphores()[2 * STAGES + 1]; }
    __device__ static inline mk::semaphore &outputs_staged(state_t<Config> &s)             { return s.semaphores()[2 * STAGES + 2]; }

    __device__ static inline a_st_t &a_st(state_t<Config> &s, int stage) { return s.pages[s.lid_to_pid(stage * PPS)].template as<a_st_t>(0); }
    __device__ static inline b_st_t &b_st(state_t<Config> &s, int stage) {
        if constexpr (PPS == 1) return s.pages[s.lid_to_pid(stage)].template as<b_st_t>(sizeof(a_st_t));
        else                    return s.pages[s.lid_to_pid(stage * PPS + 1)].template as<b_st_t>(0);
    }
    __device__ static inline o_st_t &o_st(state_t<Config> &s, int box)   { return s.pages[s.lid_to_pid(O_LID)].template as<o_st_t>(box * sizeof(o_st_t)); }

    __device__ static inline int num_iters(const Globals &g) { return g.template gls<SRC_A>().cols() / Kb; }

    struct controller {
        __device__ __forceinline__ static int lid_release_order(const Globals &g, state_t<Config> &s, int query) { return query; }
        __device__ __forceinline__ static int init_semaphores(const Globals &g, state_t<Config> &s) {
            const int lane = mk::laneid();
            if (lane < 2 * STAGES + 3) mk::init_semaphore(s.semaphores()[lane], 1);
            return 2 * STAGES + 3;
        }
    };

    struct loader {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const auto &instruction = s.instruction();
            const int row_tile = instruction.indices[0];
            const int col_tile = instruction.indices[1];
            const int layer = instruction.indices[2];
            auto &a_gl = g.template gls<SRC_A>();
            auto &w_gl = g.template gls<SRC_W>();
            auto &r_gl = g.template gls<SRC_R>();
            const int iters = num_iters(g);
            if (mk::warp::elect_leader()) {

                const int early = min(STAGES, iters);

                #pragma unroll 1
                for (int i = 0; i < early; i++) {
                    #pragma unroll
                    for (int p = 0; p < PPS; p++) s.page_wait(s.lid_to_pid(i * PPS + p));
                    mk::tma::expect_bytes(inputs_arrived(s, i), sizeof(a_st_t) + sizeof(b_st_t));
                    mk::tma::load_async(b_st(s, i), w_gl, {0, layer, col_tile * iters + i, 0}, inputs_arrived(s, i));
                }
                all_input_barrier_wait<Config>(g, instruction);
                #pragma unroll 1
                for (int i = 0; i < iters + STAGES; i++) {
                    const int stage = i % STAGES;
                    if (i == STAGES) {
                        s.page_wait(s.lid_to_pid(O_LID));
                        mk::tma::expect_bytes(residual_arrived(s), BOXES * sizeof(o_st_t));
                        #pragma unroll
                        for (int b = 0; b < BOXES; b++)
                            mk::tma::load_async(o_st(s, b), r_gl, {0, 0, row_tile, BOXES * col_tile + b}, residual_arrived(s));
                    }
                    if (i >= STAGES) {
                        mk::wait(inputs_finished(s, stage), ((i / STAGES) - 1) & 1);
                    } else if (i >= early) {
                        #pragma unroll
                        for (int p = 0; p < PPS; p++) s.page_wait(s.lid_to_pid(stage * PPS + p));
                    }
                    if (i < iters) {
                        if (i >= early) {
                            mk::tma::expect_bytes(inputs_arrived(s, stage), sizeof(a_st_t) + sizeof(b_st_t));
                            mk::tma::load_async(b_st(s, stage), w_gl, {0, layer, col_tile * iters + i, 0}, inputs_arrived(s, stage));
                        }
                        mk::tma::load_async(a_st(s, stage), a_gl, {0, 0, row_tile, i}, inputs_arrived(s, stage));
                    } else {
                        #pragma unroll
                        for (int p = 0; p < PPS; p++) s.page_finish(s.lid_to_pid(stage * PPS + p));
                    }
                }
            } else if (mk::warp::elect_leader_from_active()) {
                #pragma unroll
                for (int i = NUM_USED_PAGES; i < Config::NUM_PAGES; i++) {
                    s.page_wait(s.lid_to_pid(i));
                    s.page_finish(s.lid_to_pid(i));
                }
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
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const auto &instruction = s.instruction();
            const float scale = g.template gls<SRC_S>().raw_ptr[instruction.indices[2]];
            using consumer_group = mk::group<Config::NUM_CONSUMER_WARPS>;
            const int w = mk::warpgroup::groupid();
            const int row = mk::warpgroup::laneid();
            d_tt_t d_tt = s.tensor_alloc.template allocate<d_tt_t>(0);
            const uint32_t addr = d_tt.addr + ((mk::warpgroup::warpid() * 32) << 16) + w * Vb;

            mk::wait(outputs_arrived(s), 0);
            mk::wait(residual_arrived(s), 0);
            asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");

            float v[Vb];
            #pragma unroll
            for (int c = 0; c < Vb; c += 32) {
                asm volatile("{tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                             "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];}"
                    : "=f"(v[c+0]), "=f"(v[c+1]), "=f"(v[c+2]), "=f"(v[c+3]), "=f"(v[c+4]), "=f"(v[c+5]), "=f"(v[c+6]), "=f"(v[c+7]),
                      "=f"(v[c+8]), "=f"(v[c+9]), "=f"(v[c+10]), "=f"(v[c+11]), "=f"(v[c+12]), "=f"(v[c+13]), "=f"(v[c+14]), "=f"(v[c+15]),
                      "=f"(v[c+16]), "=f"(v[c+17]), "=f"(v[c+18]), "=f"(v[c+19]), "=f"(v[c+20]), "=f"(v[c+21]), "=f"(v[c+22]), "=f"(v[c+23]),
                      "=f"(v[c+24]), "=f"(v[c+25]), "=f"(v[c+26]), "=f"(v[c+27]), "=f"(v[c+28]), "=f"(v[c+29]), "=f"(v[c+30]), "=f"(v[c+31])
                    : "r"(addr + c));
            }

            const uint32_t row_base = __cvta_generic_to_shared(&o_st(s, BOXES == 1 ? 0 : w).data[0]) + row * 128 + (BOXES == 1 ? w * 64 : 0);
            uint32_t a[Vb / 8];
            uint4 r[Vb / 8];
            #pragma unroll
            for (int q = 0; q < Vb / 8; q++) {
                a[q] = row_base + q * 16;
                a[q] ^= ((a[q] & 0x380) >> 7) << 4;
                asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(r[q].x), "=r"(r[q].y), "=r"(r[q].z), "=r"(r[q].w) : "r"(a[q]));
            }
            mk::tensor_load_wait();
            #pragma unroll
            for (int q = 0; q < Vb / 8; q++) {
                const half2 *res2 = reinterpret_cast<const half2 *>(&r[q]);
                alignas(16) half2 o2[4];
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    o2[j] = __hadd2(__floats2half2_rn(v[8 * q + 2 * j] * scale, v[8 * q + 2 * j + 1] * scale), res2[j]);
                const uint4 out = *reinterpret_cast<const uint4 *>(o2);
                asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(a[q]), "r"(out.x), "r"(out.y), "r"(out.z), "r"(out.w));
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            consumer_group::sync(4);
            if (consumer_group::elect_leader()) {
                s.tensor_finish();
                mk::arrive(outputs_staged(s));
            }
        }
    };

    struct storer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (!mk::warp::elect_leader()) return;
            const auto &instruction = s.instruction();
            const int row_tile = instruction.indices[0];
            const int col_tile = instruction.indices[1];
            auto &r_gl = g.template gls<DST_R>();
            all_reuse_barrier_wait<Config>(g, instruction);
            mk::wait(outputs_staged(s), 0);
            #pragma unroll
            for (int b = 0; b < BOXES; b++) mk::tma::store_async(r_gl, o_st(s, b), {0, 0, row_tile, BOXES * col_tile + b});
            mk::tma::store_async_read_wait();
            s.page_finish(s.lid_to_pid(O_LID));
            mk::tma::store_async_wait();
            all_barrier_arrive<Config>(g, instruction);
        }
    };
};

}
