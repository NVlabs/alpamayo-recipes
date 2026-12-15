// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// a2e_fp8_draft/select.cuh: what follows the head in a draft: the merge of the SMs' best tokens of each row
// (A2eFdScores) and the selector's walk over the block (A2eFdWalk).
//
// This file is generated and is not edited by hand; its code carries no comments. Its code is in namespace
// megakernel and names PTX instructions and CUDA facilities through megakernel_primitives.cuh (namespace mk).
#pragma once

#include "megakernel_runtime.cuh"
#include "a2e_fp8_draft/head.cuh"

namespace megakernel {

template <typename Config, typename Globals, int SMS, int SRC_T, int SRC_P, int SRC_A, int SRC_PRE, int SRC_SUC, int SRC_NEXT, int DST_C, int DST_K>
struct A2eFdSelectScores {
    static_assert(Config::NUM_PAGES == 7 && Config::NUM_CONSUMER_WARPS == 8 && SMS <= 24);
    static constexpr int ROWS = a2e_fd::ROWS, TOP = a2e_fd::TOP, RANK = a2e_fd::RANK, STEPS = ROWS - 1, LAST = 6;
    static constexpr int TOPS_IN = 0, P_IN = 1, ROWS_IN = 2, SEM_COUNT = ROWS_IN + 2;
    static constexpr int LIST = ROWS * TOP * 8, PER_PAGE = 8, ROW_BYTES = RANK * 2, SLOT = 2 * TOP * ROW_BYTES;
    static constexpr int CAND = 0, UNARY = CAND + ROWS * TOP * 4;
    static constexpr int SCS = 0, OUT = SCS + TOP * TOP * 8;
    static constexpr int ANCHOR = 16384;
    static_assert(TOP * TOP * 32 * 4 <= Config::PAGE_SIZE && 2 * SLOT <= Config::PAGE_SIZE);
    __device__ static __forceinline__ mk::semaphore &sem(state_t<Config> &s, int i) { return s.semaphores()[i]; }
    template <typename T> __device__ static __forceinline__ T *page(state_t<Config> &s, int lid, int offset = 0) {
        return reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(s.pages[s.lid_to_pid(lid)].ptr()) + offset);
    }

    struct controller {
        __device__ __forceinline__ static int lid_release_order(const Globals &g, state_t<Config> &s, int query) { return query; }
        __device__ __forceinline__ static int init_semaphores(const Globals &g, state_t<Config> &s) {
            const int lane = mk::laneid();
            if (lane < SEM_COUNT) mk::init_semaphore(sem(s, lane), 1);
            return SEM_COUNT;
        }
    };
    struct loader {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) { }
    };
    struct launcher {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (mk::warp::elect_leader()) {
                s.tensor_wait();
                s.tensor_finish();
            }
        }
    };
    struct storer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) { }
    };
    struct consumer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const auto &inst = s.instruction();
            const int j = inst.indices[0], apart = inst.indices[1];
            const int warp = mk::warpid(), lane = mk::laneid(), t = 32 * warp + lane;
            const bool leader = warp == 0 && mk::warp::elect_leader();
            const __half *pre = reinterpret_cast<const __half *>(g.template gls<SRC_PRE>().raw_ptr);
            const __half *suc = reinterpret_cast<const __half *>(g.template gls<SRC_SUC>().raw_ptr);
            if (leader) {
                #pragma unroll
                for (int p = 0; p <= LAST; p++) s.page_wait(s.lid_to_pid(p));

                const int anchor = g.template gls<SRC_A>().raw_ptr[3];
                mk::tma::expect_bytes(sem(s, P_IN), ROW_BYTES + STEPS * ROW_BYTES);
                a2e_fv::bulk_load(page<uint8_t>(s, LAST, ANCHOR), pre + (size_t)anchor * RANK, ROW_BYTES, sem(s, P_IN));
                all_input_barrier_wait<Config>(g, inst);
                if (j == 0)
                    #pragma unroll
                    for (int i = 0; i < a2e_fd::COUNTERS; i++) g.template gls<SRC_NEXT>().raw_ptr[i] = 0;
                a2e_fv::bulk_load(page<uint8_t>(s, LAST), reinterpret_cast<const __half *>(g.template gls<SRC_P>().raw_ptr) + RANK, STEPS * ROW_BYTES, sem(s, P_IN));
                mk::tma::expect_bytes(sem(s, TOPS_IN), SMS * LIST);
                const uint8_t *tops = reinterpret_cast<const uint8_t *>(g.template gls<SRC_T>().raw_ptr);
                #pragma unroll
                for (int p = 0; p * PER_PAGE < SMS; p++) {
                    const int lists = SMS - p * PER_PAGE < PER_PAGE ? SMS - p * PER_PAGE : PER_PAGE;
                    a2e_fv::bulk_load(page<uint8_t>(s, p), tops + p * PER_PAGE * LIST, lists * LIST, sem(s, TOPS_IN));
                }
            }
            mk::wait(sem(s, TOPS_IN), 0);

            a2e_fd::TopList top;
            top.load(page<a2e_fd::key_t>(s, warp / PER_PAGE, (warp % PER_PAGE) * LIST + lane * TOP * 8));
            for (int i = warp + 8; i < SMS; i += 8) {
                a2e_fd::TopList other;
                other.load(page<a2e_fd::key_t>(s, i / PER_PAGE, (i % PER_PAGE) * LIST + lane * TOP * 8));
                top.take(other);
            }
            a2e_fd::merge_warps(top, page<a2e_fd::key_t>(s, 4));
            int *cand = page<int>(s, 5, CAND);
            float *unary = page<float>(s, 5, UNARY);
            if (warp == 0) {
                #pragma unroll
                for (int e = 0; e < TOP; e++) {
                    cand[lane * TOP + e] = a2e_fd::key_row(top.k[e]);
                    unary[lane * TOP + e] = a2e_fd::key_logit(top.k[e]);
                }
            }
            a2e_fv::sync_all();

            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const int st = j + h * apart;
                if (warp == 6 + h && st < STEPS) {
                    if (lane == 0) mk::tma::expect_bytes(sem(s, ROWS_IN + h), (st > 0 ? 2 : 1) * TOP * ROW_BYTES);
                    __syncwarp();
                    uint8_t *to = page<uint8_t>(s, 0, h * SLOT) + lane * ROW_BYTES;
                    if (lane < TOP)  a2e_fv::bulk_load(to, suc + (size_t)cand[(st + 1) * TOP + lane] * RANK, ROW_BYTES, sem(s, ROWS_IN + h));
                    else if (st > 0) a2e_fv::bulk_load(to, pre + (size_t)cand[st * TOP + lane - TOP] * RANK, ROW_BYTES, sem(s, ROWS_IN + h));
                }
            }
            mk::wait(sem(s, P_IN), 0);
            float *red = page<float>(s, 1);
            a2e_fd::key_t *scs = page<a2e_fd::key_t>(s, 2, SCS);
            int *out = page<int>(s, 2, OUT);
            #pragma unroll 1
            for (int h = 0; h < 2; h++) {
                const int st = j + h * apart;
                if (st >= STEPS) break;
                mk::wait(sem(s, ROWS_IN + h), 0);
                const __half *rows = page<__half>(s, 0, h * SLOT), *proj = page<__half>(s, LAST) + st * RANK;

                float ph[2][8];
                #pragma unroll
                for (int c = 0; c < 2; c++) {
                    const __half *prow = st == 0 ? page<__half>(s, LAST, ANCHOR) : rows + (TOP + 2 * warp + c) * RANK;
                    #pragma unroll
                    for (int k = 0; k < 8; k++) ph[c][k] = __fmul_rn(__half2float(prow[lane + 32 * k]), __half2float(proj[lane + 32 * k]));
                }
                #pragma unroll 1
                for (int e = 0; e < TOP; e++) {
                    float sv[8];
                    #pragma unroll
                    for (int k = 0; k < 8; k++) sv[k] = __half2float(rows[e * RANK + lane + 32 * k]);
                    #pragma unroll
                    for (int c = 0; c < 2; c++) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 8; k++) dot = __fmaf_rn(ph[c][k], sv[k], dot);
                        red[((2 * warp + c) * TOP + e) * 32 + lane] = dot;
                    }
                }
                a2e_fv::sync_all();
                {
                    const int e = t % TOP;
                    float v[32];
                    #pragma unroll
                    for (int k = 0; k < 32; k++) v[k] = red[t * 32 + k];
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1)
                        #pragma unroll
                        for (int k = 0; k < o; k++) v[k] = __fadd_rn(v[k], v[k + o]);

                    const a2e_fd::key_t k = a2e_fd::key(__fadd_rn(unary[(st + 1) * TOP + e], v[0]), cand[(st + 1) * TOP + e]);
                    scs[t] = (k & 0xffffffff00000000ull) | ((k & 0x0fffffffull) << 4) | e;
                }
                a2e_fv::sync_all();
                if (t < TOP) {
                    a2e_fd::TopList all;
                    all.load(scs + t * TOP);
                    a2e_fd::key_t best = all.k[0];
                    #pragma unroll
                    for (int k = 1; k < TOP; k++) best = max(best, all.k[k]);
                    const int at = (int)(best & 15);
                    out[h * 2 * TOP + t] = at;
                    out[h * 2 * TOP + TOP + t] = cand[(st + 1) * TOP + at];
                }
                a2e_fv::sync_all();
            }
            if (leader) a2e_fv::reuse_wait<Config>(g, inst);
            a2e_fv::sync_all();
            if (t < TOP) {
                int *choice = g.template gls<DST_C>().raw_ptr, *pick = g.template gls<DST_K>().raw_ptr;
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int st = j + h * apart;
                    if (st < STEPS) {
                        choice[st * TOP + t] = out[h * 2 * TOP + t];
                        pick[st * TOP + t] = out[h * 2 * TOP + TOP + t];
                    }
                }
            }
            a2e_fv::sync_all();
            if (leader) {
                all_barrier_arrive<Config>(g, inst);
                #pragma unroll
                for (int p = 0; p <= LAST; p++) s.page_finish(s.lid_to_pid(p));
            }
        }
    };
};

template <typename Config, typename Globals, int SRC_C, int SRC_K, int DST>
struct A2eFdSelectWalk {
    static constexpr int ROWS = a2e_fd::ROWS, TOP = a2e_fd::TOP, STEPS = ROWS - 1, LAST = 6, TABLE = ROWS * TOP * 4;
    struct controller {
        __device__ __forceinline__ static int lid_release_order(const Globals &g, state_t<Config> &s, int query) { return query; }
        __device__ __forceinline__ static int init_semaphores(const Globals &g, state_t<Config> &s) {
            if (mk::laneid() == 0) mk::init_semaphore(s.semaphores()[0], 1);
            return 1;
        }
    };
    struct loader {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (mk::warp::elect_leader())
                #pragma unroll
                for (int p = 0; p < LAST; p++) {
                    s.page_wait(s.lid_to_pid(p));
                    s.page_finish(s.lid_to_pid(p));
                }
        }
    };
    struct launcher {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (mk::warp::elect_leader()) {
                s.tensor_wait();
                s.tensor_finish();
            }
        }
    };
    struct storer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) { }
    };
    struct consumer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (mk::warpid() != 0) return;
            const auto &inst = s.instruction();
            const int lane = mk::laneid();
            const bool leader = mk::warp::elect_leader();
            int *table = reinterpret_cast<int *>(s.pages[s.lid_to_pid(LAST)].ptr());
            if (leader) {
                s.page_wait(s.lid_to_pid(LAST));
                all_input_barrier_wait<Config>(g, inst);
                mk::tma::expect_bytes(s.semaphores()[0], 2 * TABLE);
                a2e_fv::bulk_load(table, g.template gls<SRC_C>().raw_ptr, TABLE, s.semaphores()[0]);
                a2e_fv::bulk_load(table + ROWS * TOP, g.template gls<SRC_K>().raw_ptr, TABLE, s.semaphores()[0]);
            }
            mk::wait(s.semaphores()[0], 0);
            int *tokens = table + 2 * ROWS * TOP;
            if (lane == 0) {
                int previous = 0;
                #pragma unroll 1
                for (int st = 0; st < STEPS; st++) {
                    tokens[st] = table[ROWS * TOP + st * TOP + previous];
                    previous = table[st * TOP + previous];
                }
                a2e_fv::reuse_wait<Config>(g, inst);
            }
            __syncwarp();
            if (lane < STEPS) g.template gls<DST>().raw_ptr[lane] = tokens[lane];
            __syncwarp();
            if (leader) {
                all_barrier_arrive<Config>(g, inst);
                s.page_finish(s.lid_to_pid(LAST));
            }
        }
    };
};

template <typename Config, typename Globals, int SRC_T, int SRC_P, int SRC_A, int SRC_PRE, int SRC_SUC, int SRC_NEXT, int SRC_C, int SRC_K, int DST_C, int DST_K>
using A2eFdScores = A2eFdSelectScores<Config, Globals, 20, SRC_T, SRC_P, SRC_A, SRC_PRE, SRC_SUC, SRC_NEXT, DST_C, DST_K>;
template <typename Config, typename Globals, int SRC_C, int SRC_K, int SRC_O, int DST_O>
using A2eFdWalk = A2eFdSelectWalk<Config, Globals, SRC_C, SRC_K, DST_O>;

}
