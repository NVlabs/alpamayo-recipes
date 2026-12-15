// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// a2e_fp8_draft/head.cuh: the language model's head over a block's rows (A2eFdHead), an instruction per SM: the 16 best
// logits of each row, kept as 64-bit keys, and no logit written. block_head.cu runs it alone, the draft megakernels
// after the drafter's layers.
//
// This file is generated and is not edited by hand; its code carries no comments. Its code is in namespace
// megakernel and names PTX instructions and CUDA facilities through megakernel_primitives.cuh (namespace mk).
#pragma once

#include "megakernel_runtime.cuh"
#include "megakernel_primitives.cuh"
#include <cuda_fp16.h>
#include "a2e_fp8_verify/attention.cuh"

namespace megakernel {

namespace a2e_fd {

static constexpr int ROWS = 32, HIDDEN = 2048, TOP = 16, RANK = 256;
static constexpr int COUNTERS = 16;
using fp8 = __nv_fp8_e4m3;
using key_t = unsigned long long;

__device__ static __forceinline__ key_t key(float logit, int row) {
    const uint32_t u = __float_as_uint(logit);
    return ((key_t)(u ^ (((int)u >> 31) | 0x80000000u)) << 32) | (uint32_t)~row;
}
__device__ static __forceinline__ float key_logit(key_t k) {
    const uint32_t u = (uint32_t)(k >> 32);
    return __uint_as_float(u ^ ((u >> 31) ? 0x80000000u : 0xffffffffu));
}
__device__ static __forceinline__ int key_row(key_t k) { return (int)~(uint32_t)k; }

struct TopList {
    key_t k[TOP];
    __device__ __forceinline__ void clear() {
        #pragma unroll
        for (int e = 0; e < TOP; e++) k[e] = 0;
    }
    __device__ __forceinline__ void order(int a, int b) {
        const key_t hi = max(k[a], k[b]), lo = min(k[a], k[b]);
        k[a] = hi;
        k[b] = lo;
    }

    __device__ __forceinline__ void clean(int size) {
        #pragma unroll
        for (int d = size / 2; d > 0; d /= 2)
            #pragma unroll
            for (int e = 0; e < TOP; e++)
                if ((e / d) % 2 == 0) order(e, e + d);
    }
    __device__ __forceinline__ void sort() {
        #pragma unroll
        for (int size = 2; size <= TOP; size *= 2) {
            #pragma unroll
            for (int e = 0; e < TOP; e++)
                if ((e % size) < size / 2) order(e, e - e % size + size - 1 - e % size);
            clean(size / 2);
        }
    }
    __device__ __forceinline__ void take(const TopList &other) {
        #pragma unroll
        for (int e = 0; e < TOP; e++) k[e] = max(k[e], other.k[TOP - 1 - e]);
        clean(TOP);
    }
    __device__ __forceinline__ void load(const key_t *p) {
        #pragma unroll
        for (int q = 0; q < TOP / 2; q++) {
            const ulonglong2 two = *reinterpret_cast<const ulonglong2 *>(p + 2 * q);
            k[2 * q] = two.x;
            k[2 * q + 1] = two.y;
        }
    }
    __device__ __forceinline__ void store(key_t *p) const {
        #pragma unroll
        for (int q = 0; q < TOP / 2; q++) *reinterpret_cast<ulonglong2 *>(p + 2 * q) = make_ulonglong2(k[2 * q], k[2 * q + 1]);
    }
};

__device__ static __forceinline__ void merge_warps(TopList &top, key_t *keys) {
    const int warp = mk::warpid();
    key_t *mine = keys + (mk::laneid() * 8 + warp) * TOP;
    top.store(mine);
    a2e_fv::sync_all();
    #pragma unroll
    for (int step = 1; step < 8; step *= 2) {
        if (warp % (2 * step) == 0) {
            TopList other;
            other.load(mine + step * TOP);
            top.take(other);
            if (step < 4) top.store(mine);
        }
        a2e_fv::sync_all();
    }
}

}

template <typename Config, typename Globals, int SRC_X, int SRC_W, int SRC_S, int SRC_N, int SRC_NEXT, int DST_T>
struct A2eFdHeadTop {
    static_assert(Config::CLUSTER_SIZE == 1 && Config::NUM_PAGES == 7 && Config::NUM_CONSUMER_WARPS == 8);
    static constexpr int STEPS = a2e_fd::HIDDEN / 128, RING = 8, XPAGE = 4, LAST = 6, ACCS = 2, PER_PAGE = 7, TAKEN = 32;
    static constexpr int ARR = 0, FIN = RING, X_IN = 2 * RING, ACC_FULL = X_IN + 1, ACC_FREE = ACC_FULL + ACCS, SEM_COUNT = ACC_FREE + ACCS;
    static constexpr uint32_t IDESC = 0x04200010;

    static constexpr int SCRATCH = 12288, BLOCKS = SCRATCH + a2e_fd::ROWS * 128 * 4;
    using w_st = mk::st<a2e_fd::fp8, 128, 128>;
    using x_st = mk::st<a2e_fd::fp8, a2e_fd::ROWS, 128>;
    using acc_tt = mk::tt<float, 128, 64>;
    __device__ static __forceinline__ mk::semaphore &sem(state_t<Config> &s, int i) { return s.semaphores()[i]; }
    __device__ static __forceinline__ w_st &w_tile(state_t<Config> &s, int slot) {
        return s.pages[s.lid_to_pid(slot / 2)].template as<w_st>((slot % 2) * sizeof(w_st));
    }
    __device__ static __forceinline__ x_st &x_tile(state_t<Config> &s, int i) {
        return s.pages[s.lid_to_pid(XPAGE + i / PER_PAGE)].template as<x_st>((i % PER_PAGE) * sizeof(x_st));
    }
    template <typename T> __device__ static __forceinline__ T *last(state_t<Config> &s, int offset) {
        return reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(s.pages[s.lid_to_pid(LAST)].ptr()) + offset);
    }
    template <typename T> __device__ static __forceinline__ uint32_t shared(T &t) { return static_cast<uint32_t>(__cvta_generic_to_shared(&t)); }

    struct controller {

        __device__ __forceinline__ static int lid_release_order(const Globals &g, state_t<Config> &s, int query) {
            return query < LAST - 1 ? query + 1 : query == LAST - 1 ? 0 : LAST;
        }
        __device__ __forceinline__ static int init_semaphores(const Globals &g, state_t<Config> &s) {
            const int lane = mk::laneid();
            if (lane < SEM_COUNT) mk::init_semaphore(sem(s, lane), lane >= ACC_FREE ? 2 : 1);
            return SEM_COUNT;
        }
    };
    struct loader {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (!mk::warp::elect_leader()) return;
            const auto &inst = s.instruction();
            auto &w_gl = g.template gls<SRC_W>();
            auto &x_gl = g.template gls<SRC_X>();
            int *next = g.template gls<SRC_NEXT>().raw_ptr, *taken = last<int>(s, BLOCKS);
            const int total = w_gl.rows() / 128;
            s.page_wait(s.lid_to_pid(LAST));
            int n = 0;
            int block = atomicAdd(next, 1);
            if (block < total) {
                const uint8_t *p = reinterpret_cast<const uint8_t *>(w_gl.raw_ptr) + (size_t)block * 128 * a2e_fd::HIDDEN;
                asm volatile("{cp.async.bulk.prefetch.L2.global [%0], %1;}" :: "l"(p), "r"(128 * a2e_fd::HIDDEN) : "memory");
            }
            for (int c = 0; ; c++) {
                taken[c % TAKEN] = block < total ? block : -1;
                if (block >= total) break;
                const int next_block = atomicAdd(next, 1);
                if (next_block < total) {
                    const uint8_t *p = reinterpret_cast<const uint8_t *>(w_gl.raw_ptr) + (size_t)next_block * 128 * a2e_fd::HIDDEN;
                    asm volatile("{cp.async.bulk.prefetch.L2.global [%0], %1;}" :: "l"(p), "r"(128 * a2e_fd::HIDDEN) : "memory");
                }
                for (int i = 0; i < STEPS; i++, n++) {
                    const int slot = n % RING;
                    if (n == RING) {
                        all_input_barrier_wait<Config>(g, inst);
                        s.page_wait(s.lid_to_pid(XPAGE));
                        s.page_wait(s.lid_to_pid(XPAGE + 1));
                        mk::tma::expect_bytes(sem(s, X_IN), STEPS * sizeof(x_st));
                        for (int t = 0; t < STEPS; t++) mk::tma::load_async(x_tile(s, t), x_gl, {0, 0, 0, t}, sem(s, X_IN));
                    }
                    if (n < RING) {
                        if (n % 2 == 0) s.page_wait(s.lid_to_pid(n / 2));
                    } else {
                        mk::wait(sem(s, FIN + slot), ((n / RING) - 1) & 1);
                    }
                    mk::tma::expect_bytes(sem(s, ARR + slot), sizeof(w_st));
                    mk::tma::load_async_evict_first(w_tile(s, slot), w_gl, {0, 0, block, i}, sem(s, ARR + slot));
                }
                block = next_block;
            }

            if (n < RING) {
                all_input_barrier_wait<Config>(g, inst);
                #pragma unroll
                for (int p = 0; p < LAST; p++) s.page_wait(s.lid_to_pid(p));
                mk::tma::expect_bytes(sem(s, X_IN), STEPS * sizeof(x_st));
                for (int t = 0; t < STEPS; t++) mk::tma::load_async(x_tile(s, t), x_gl, {0, 0, 0, t}, sem(s, X_IN));
            } else {
                mk::wait(sem(s, FIN + n % RING), ((n / RING) - 1) & 1);
            }
            mk::arrive(sem(s, ARR + n % RING));
        }
    };
    struct launcher {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (!mk::warp::elect_leader()) return;
            const int *taken = last<int>(s, BLOCKS);
            s.tensor_wait();
            const uint32_t acc = s.tensor_alloc.template allocate<acc_tt>(0).addr;
            mk::wait(sem(s, X_IN), 0);
            int n = 0;
            for (int c = 0; ; c++) {
                const int a = c % ACCS;
                mk::wait(sem(s, ARR + n % RING), (n / RING) & 1);
                if (c >= ACCS) mk::wait(sem(s, ACC_FREE + a), ((c / ACCS) - 1) & 1);
                if (taken[c % TAKEN] < 0) {
                    mk::arrive(sem(s, ACC_FULL + a));
                    break;
                }
                for (int i = 0; i < STEPS; i++, n++) {
                    const int slot = n % RING;
                    if (i > 0) mk::wait(sem(s, ARR + slot), (n / RING) & 1);
                    a2e_fv::mma_k128(acc + 128 * a, a2e_fv::smem_desc(shared(x_tile(s, i)), 16, 1024, 2), a2e_fv::smem_desc(shared(w_tile(s, slot)), 16, 1024, 2),
                                     IDESC, 2, 2, i > 0);
                    mk::tensor_commit<1>(sem(s, FIN + slot));
                }
                mk::tensor_commit<1>(sem(s, ACC_FULL + a));
            }
            #pragma unroll
            for (int p = 1; p < LAST; p++) mk::tensor_commit<1>(s.page_sem(s.lid_to_pid(p)));
        }
    };
    struct storer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) { }
    };
    struct consumer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const int warp = mk::warpid(), lane = mk::laneid();
            const auto &inst = s.instruction();
            const bool leader = warp == 0 && mk::warp::elect_leader();
            if (leader) a2e_fv::reuse_wait<Config>(g, inst);
            const float scale = g.template gls<SRC_S>().raw_ptr[0];
            const int count = g.template gls<SRC_N>().raw_ptr[0];
            const uint32_t acc = s.tensor_alloc.template allocate<acc_tt>(0).addr + ((uint32_t)(warp * 32) << 16);
            float *scr = last<float>(s, SCRATCH);
            const int *taken = last<int>(s, BLOCKS);
            a2e_fd::TopList top;
            top.clear();
            for (int c = 0; ; c++) {
                if (warp < 2) {
                    const int a = c % ACCS;
                    mk::wait(sem(s, ACC_FULL + a), (c / ACCS) & 1);
                    if (taken[c % TAKEN] >= 0) {
                        float v[4][32];
                        asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");
                        #pragma unroll
                        for (int q = 0; q < 4; q++) a2e_fv::tmem_ld32(v[q], acc + 128 * a + 32 * q);
                        mk::tensor_load_wait();
                        __syncwarp();
                        if (lane == 0) mk::arrive(sem(s, ACC_FREE + a));
                        if (lane < 16) {
                            float *row = scr + (16 * warp + lane) * 128;
                            #pragma unroll
                            for (int q = 0; q < 4; q++)
                                #pragma unroll
                                for (int k = 0; k < 8; k++)
                                    *reinterpret_cast<float4 *>(row + 32 * q + 4 * k) = make_float4(v[q][4 * k], v[q][4 * k + 1], v[q][4 * k + 2], v[q][4 * k + 3]);
                        }
                    }
                }
                a2e_fv::sync_all();
                const int block = taken[c % TAKEN];
                if (block < 0) break;
                const int base = block * 128 + 16 * warp;
                a2e_fd::TopList fresh;
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    const float4 f = *reinterpret_cast<const float4 *>(scr + lane * 128 + 16 * warp + 4 * q);
                    const float x[4] = {f.x, f.y, f.z, f.w};
                    #pragma unroll
                    for (int e = 0; e < 4; e++) fresh.k[4 * q + e] = base + 4 * q + e < count ? a2e_fd::key(__fmul_rn(x[e], scale), base + 4 * q + e) : 0;
                }
                fresh.sort();
                top.take(fresh);
                a2e_fv::sync_all();
            }

            a2e_fd::merge_warps(top, reinterpret_cast<a2e_fd::key_t *>(s.pages[s.lid_to_pid(0)].ptr()));
            if (warp == 0)
                top.store(reinterpret_cast<a2e_fd::key_t *>(g.template gls<DST_T>().raw_ptr) + ((size_t)inst.indices[0] * a2e_fd::ROWS + lane) * a2e_fd::TOP);
            __syncwarp();
            if (leader) {
                all_barrier_arrive<Config>(g, inst);
                s.tensor_finish();
                s.page_finish(s.lid_to_pid(0));
                s.page_finish(s.lid_to_pid(LAST));
            }
        }
    };
};

template <typename Config, typename Globals, int SRC_X, int SRC_W, int SRC_S, int SRC_N, int SRC_NEXT, int SRC_T, int DST_T>
using A2eFdHead = A2eFdHeadTop<Config, Globals, SRC_X, SRC_W, SRC_S, SRC_N, SRC_NEXT, DST_T>;

}
