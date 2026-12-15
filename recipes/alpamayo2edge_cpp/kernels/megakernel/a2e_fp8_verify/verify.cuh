// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// a2e_fp8_verify/verify.cuh: the language model's verify pass over a block of 32 rows: the RMSNorms (A2eFvNorm,
// A2eFvNormTap) and the weight-streaming projections (Gemv) with their epilogues (A2eFvQ, A2eFvKv, A2eFvRes,
// A2eFvResFinal, A2eFvFc1), and the helpers that the head and draft instructions use too.
//
// This file is generated and is not edited by hand; its code carries no comments. Its code is in namespace
// megakernel and names PTX instructions and CUDA facilities through megakernel_primitives.cuh (namespace mk).
#pragma once

#include "megakernel_runtime.cuh"
#include "megakernel_primitives.cuh"
#include <cuda_fp8.h>

namespace megakernel {

namespace a2e_fv {

static constexpr int ROWS = 32, HIDDEN = 2048, HEAD_DIM = 128, Q_HEADS = 16, KV_HEADS = 8;

using fp8 = __nv_fp8_e4m3;

__device__ static __forceinline__ float r16(float x) { return __half2float(__float2half_rn(x)); }
__device__ static __forceinline__ uint8_t e4m3(float v) { return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3); }

__device__ static __forceinline__ void tmem_ld32(float (&v)[32], uint32_t addr) {
    asm volatile("{tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];}"
        : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]),
          "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]),
          "=f"(v[16]), "=f"(v[17]), "=f"(v[18]), "=f"(v[19]), "=f"(v[20]), "=f"(v[21]), "=f"(v[22]), "=f"(v[23]),
          "=f"(v[24]), "=f"(v[25]), "=f"(v[26]), "=f"(v[27]), "=f"(v[28]), "=f"(v[29]), "=f"(v[30]), "=f"(v[31])
        : "r"(addr));
}

__device__ static __forceinline__ void bulk_load(void *smem, const void *gmem, uint32_t bytes, mk::semaphore &bar) {
    asm volatile("{cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];}"
                 :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(smem))), "l"(gmem), "r"(bytes),
                    "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&bar))) : "memory");
}

template <typename Config, typename Globals>
__device__ static __forceinline__ void reuse_wait(const Globals &g, const instruction_t &inst) {
    for (int b = inst.num_src_input_barriers; b < inst.num_src_input_barriers + inst.num_src_reuse_barriers; b++) {
        int v;
        do {
            asm volatile("{ld.relaxed.gpu.global.u32 %0, [%1];}" : "=r"(v) : "l"(&g.barriers.raw_ptr[inst.src_barriers[b]]) : "memory");
        } while (v != inst.src_barrier_targets[b]);
    }
    asm volatile("{fence.acquire.gpu;}" ::: "memory");
}

__device__ static __forceinline__ void sync_all() { asm volatile("bar.sync 4, 256;" ::: "memory"); }
__device__ static __forceinline__ void sync_group(int group) { asm volatile("bar.sync %0, 128;" :: "r"(1 + group) : "memory"); }

template <typename Config, int NA_, bool TILE = true>
struct Gemv {
    static_assert(Config::CLUSTER_SIZE == 1 && Config::NUM_PAGES == 7 && (NA_ == 1 || NA_ == 2));
    static constexpr int NA = NA_, Kb = 128, STAGES = NA == 1 ? 4 : 3, WPAGES = (STAGES * NA + 1) / 2, XPAGE = 6, SCRATCH_OFFSET = 16384;
    using w_st = mk::st<fp8, 128, Kb>;
    using x_st = mk::st<fp8, ROWS, Kb>;
    using d_tt = mk::tt<float, 128, ROWS>;
    static_assert(sizeof(w_st) == 16384 && sizeof(x_st) == 4096 && STAGES * sizeof(x_st) <= SCRATCH_OFFSET && WPAGES <= XPAGE);

    static constexpr int SEM_COUNT = 2 * STAGES + 1;
    __device__ static __forceinline__ mk::semaphore &arrived (state_t<Config> &s, int st) { return s.semaphores()[st]; }
    __device__ static __forceinline__ mk::semaphore &finished(state_t<Config> &s, int st) { return s.semaphores()[STAGES + st]; }
    __device__ static __forceinline__ mk::semaphore &outputs (state_t<Config> &s) { return s.semaphores()[2 * STAGES]; }

    __device__ static __forceinline__ int slot_page(int slot) { return slot / 2; }
    __device__ static __forceinline__ w_st &w_tile(state_t<Config> &s, int st, int a) {
        const int slot = st * NA + a;
        return s.pages[s.lid_to_pid(slot_page(slot))].template as<w_st>((slot % 2) * sizeof(w_st));
    }
    __device__ static __forceinline__ x_st &x_tile(state_t<Config> &s, int st) {
        return s.pages[s.lid_to_pid(XPAGE)].template as<x_st>(st * sizeof(x_st));
    }
    __device__ static __forceinline__ void *scratch(state_t<Config> &s) {
        return reinterpret_cast<uint8_t *>(s.pages[s.lid_to_pid(XPAGE)].ptr()) + SCRATCH_OFFSET;
    }

    __device__ static __forceinline__ int page_last(int iters, int page) {
        int last = -1;
        for (int j = 0; j < STAGES; j++) {
            const int st = (iters - STAGES + j) % STAGES;
            if (slot_page(st * NA) == page || slot_page(st * NA + NA - 1) == page) last = j;
        }
        return last;
    }

    __device__ static __forceinline__ int release_order(int iters, int query) {
        int n = 0, page = XPAGE;
        #pragma unroll
        for (int p = WPAGES; p < XPAGE; p++, n++)
            if (n == query) page = p;
        #pragma unroll
        for (int j = 0; j < STAGES; j++)
            #pragma unroll
            for (int p = 0; p < WPAGES; p++)
                if (page_last(iters, p) == j) {
                    if (n == query) page = p;
                    n++;
                }
        return page;
    }

    template <typename Globals>
    __device__ static __forceinline__ bool inputs_ready(const Globals &g, const instruction_t &inst) {
        bool ready = true;
        for (int b = 0; b < inst.num_src_input_barriers; b++) {
            int v;
            asm volatile("{ld.relaxed.gpu.global.u32 %0, [%1];}" : "=r"(v) : "l"(&g.barriers.raw_ptr[inst.src_barriers[b]]) : "memory");
            ready = ready && v == inst.src_barrier_targets[b];
        }
        return ready;
    }

    template <typename F>
    __device__ static __forceinline__ void for_steps(int begin, int end, F &&f) {
        for (int base = begin - begin % STAGES; base < end; base += STAGES) {
            #pragma unroll
            for (int st = 0; st < STAGES; st++) {
                const int i = base + st;
                if (i >= begin && i < end) f(i, st);
            }
        }
    }

    template <typename GL>
    __device__ static __forceinline__ void prefetch_l2(const GL &gl, int slab, int row, int count) {
        const uint8_t *p = reinterpret_cast<const uint8_t *>(gl.raw_ptr) + ((size_t)slab * gl.rows() + row) * Kb;
        asm volatile("{cp.async.bulk.prefetch.L2.global [%0], %1;}" :: "l"(p), "r"(count * Kb) : "memory");
    }

    __device__ static __forceinline__ mk::coord<w_st> box(int layer, int block, int i, int iters) {
        if constexpr (TILE) return {0, layer, block * iters + i, 0};
        else                return {0, layer, block, i};
    }

    template <typename GL>
    __device__ static __forceinline__ void prefetch_rows(const GL &gl, int slab, int block, int iters) {
        const uint8_t *p = reinterpret_cast<const uint8_t *>(gl.raw_ptr) + ((size_t)slab * gl.rows() + (size_t)block * 128) * iters * Kb;
        asm volatile("{cp.async.bulk.prefetch.L2.global [%0], %1;}" :: "l"(p), "r"(128 * iters * Kb) : "memory");
    }

    template <int SRC_X, int SRC_W, typename Globals, typename Block>
    __device__ static __forceinline__ void load(const Globals &g, state_t<Config> &s, int layer, Block block, int iters) {
        auto &x_gl = g.template gls<SRC_X>();
        auto &w_gl = g.template gls<SRC_W>();
        constexpr int STAGE_BYTES = NA * sizeof(w_st) + sizeof(x_st);
        const int first = iters < STAGES ? iters : STAGES;
        if constexpr (TILE) {
            #pragma unroll
            for (int a = 0; a < NA; a++) prefetch_l2(w_gl, layer, block(a) * iters * Kb, first * Kb);
        }

        s.page_wait(s.lid_to_pid(XPAGE));
        #pragma unroll
        for (int st = 0; st < STAGES; st++) {
            if (st < first) {
                #pragma unroll
                for (int a = 0; a < NA; a++)
                    if ((st * NA + a) % 2 == 0) s.page_wait(s.lid_to_pid(slot_page(st * NA + a)));
                mk::tma::expect_bytes(arrived(s, st), STAGE_BYTES);
                #pragma unroll
                for (int a = 0; a < NA; a++) mk::tma::load_async_evict_first(w_tile(s, st, a), w_gl, box(layer, block(a), st, iters), arrived(s, st));
            }
        }
        if (!inputs_ready(g, s.instruction()) && (iters > first || !TILE)) {
            #pragma unroll
            for (int a = 0; a < NA; a++) {
                if constexpr (TILE) prefetch_l2(w_gl, layer, (block(a) * iters + first) * Kb, (iters - first) * Kb);
                else                prefetch_rows(w_gl, layer, block(a), iters);
            }
        }
        #pragma unroll
        for (int p = WPAGES; p < XPAGE; p++) {
            s.page_wait(s.lid_to_pid(p));
            s.page_finish(s.lid_to_pid(p));
        }
        all_input_barrier_wait<Config>(g, s.instruction());
        #pragma unroll
        for (int st = 0; st < STAGES; st++)
            if (st < first) mk::tma::load_async(x_tile(s, st), x_gl, {0, 0, 0, st}, arrived(s, st));
        for_steps(first, iters, [&](int i, int st) {
            mk::wait(finished(s, st), ((i / STAGES) - 1) & 1);
            mk::tma::expect_bytes(arrived(s, st), STAGE_BYTES);
            #pragma unroll
            for (int a = 0; a < NA; a++) mk::tma::load_async_evict_first(w_tile(s, st, a), w_gl, box(layer, block(a), i, iters), arrived(s, st));
            mk::tma::load_async(x_tile(s, st), x_gl, {0, 0, 0, i}, arrived(s, st));
        });
    }

    template <typename Globals>
    __device__ static __forceinline__ void launch(const Globals &g, state_t<Config> &s, int iters) {
        s.tensor_wait();
        for_steps(0, iters, [&](int i, int st) {
            mk::wait(arrived(s, st), (i / STAGES) & 1);
            #pragma unroll
            for (int a = 0; a < NA; a++) {
                d_tt d = s.tensor_alloc.template allocate<d_tt>(ROWS * a);
                if (i == 0) mk::mm_ABt(d, w_tile(s, st, a), x_tile(s, st));
                else        mk::mma_ABt(d, w_tile(s, st, a), x_tile(s, st));
            }
            if (i < iters - STAGES) {
                mk::tensor_commit<1>(finished(s, st));
            } else {
                const int j = i - (iters - STAGES);
                #pragma unroll
                for (int p = 0; p < WPAGES; p++)
                    if (page_last(iters, p) == j) mk::tensor_commit<1>(s.page_sem(s.lid_to_pid(p)));
            }
        });
        mk::tensor_commit<1>(outputs(s));
    }

    __device__ static __forceinline__ void accumulators(state_t<Config> &s, float (&v)[32], int a) {
        mk::wait(outputs(s), 0);
        asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");
        d_tt d = s.tensor_alloc.template allocate<d_tt>(0);
        tmem_ld32(v, d.addr + ((mk::warpgroup::warpid() * 32) << 16) + ROWS * a);
        mk::tensor_load_wait();
        asm volatile("{tcgen05.fence::before_thread_sync;}" ::: "memory");
    }
};

}

template <typename Config, typename Globals, bool TAP, int SRC_X, int SRC_G, int SRC_N, int SRC_WN, int DST_O, int DST_T>
struct A2eFvNormRows {
    static constexpr int NORM_ROWS = 2, ROW_BYTES = a2e_fv::HIDDEN * sizeof(__half), LAST = Config::NUM_PAGES - 1;
    static constexpr int PARTS = NORM_ROWS * ROW_BYTES, WARPS = PARTS + NORM_ROWS * 512 * sizeof(float), SUMS = WARPS + NORM_ROWS * 16 * sizeof(float);
    static_assert(Config::NUM_CONSUMER_WARPS == 8 && NORM_ROWS <= 8 && SUMS + NORM_ROWS * sizeof(float) <= Config::PAGE_SIZE);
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
                for (int i = 0; i < LAST; i++) {
                    s.page_wait(s.lid_to_pid(i));
                    s.page_finish(s.lid_to_pid(i));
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
            const auto &inst = s.instruction();
            const int b = inst.indices[0], L = inst.indices[1], warp = mk::warpid(), lane = mk::laneid();
            const bool leader = warp == 0 && mk::warp::elect_leader();
            const int at = 256 * warp + 4 * lane;

            const __half *gp = reinterpret_cast<const __half *>(g.template gls<SRC_G>().raw_ptr) + (size_t)L * a2e_fv::HIDDEN + at;
            const uint2 ga = *reinterpret_cast<const uint2 *>(gp), gb = *reinterpret_cast<const uint2 *>(gp + 128);
            const uint32_t gw[4] = {ga.x, ga.y, gb.x, gb.y};
            const float scale = g.template gls<SRC_N>().raw_ptr[L];
            const __half *x = reinterpret_cast<const __half *>(g.template gls<SRC_X>().raw_ptr) + (size_t)NORM_ROWS * b * a2e_fv::HIDDEN;
            uint8_t *page = reinterpret_cast<uint8_t *>(s.pages[s.lid_to_pid(LAST)].ptr());
            const __half *rows = reinterpret_cast<const __half *>(page);
            float *parts = reinterpret_cast<float *>(page + PARTS), *warps = reinterpret_cast<float *>(page + WARPS), *sums = reinterpret_cast<float *>(page + SUMS);
            if (leader) {
                s.page_wait(s.lid_to_pid(LAST));
                all_input_barrier_wait<Config>(g, inst);
                mk::tma::expect_bytes(s.semaphores()[0], NORM_ROWS * ROW_BYTES);
                a2e_fv::bulk_load(page, x, NORM_ROWS * ROW_BYTES, s.semaphores()[0]);
                if (inst.indices[3] >= 0) {
                    auto &wn = g.template gls<SRC_WN>();
                    const uint8_t *w = reinterpret_cast<const uint8_t *>(wn.raw_ptr) + ((size_t)L * wn.rows() + (size_t)inst.indices[3] * a2e_fv::HIDDEN) * 128;
                    asm volatile("{cp.async.bulk.prefetch.L2.global [%0], %1;}" :: "l"(w), "r"(a2e_fv::HIDDEN * 128) : "memory");
                }
            }
            mk::wait(s.semaphores()[0], 0);
            float v[NORM_ROWS][8];
            #pragma unroll
            for (int r = 0; r < NORM_ROWS; r++) {
                const uint2 a = *reinterpret_cast<const uint2 *>(rows + r * a2e_fv::HIDDEN + at), c = *reinterpret_cast<const uint2 *>(rows + r * a2e_fv::HIDDEN + at + 128);
                const uint32_t w[4] = {a.x, a.y, c.x, c.y};
                float sa = 0.0f, sb = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&w[i]));
                    v[r][2 * i] = f.x;
                    v[r][2 * i + 1] = f.y;
                }
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    sa = __fmaf_rn(v[r][i], v[r][i], sa);
                    sb = __fmaf_rn(v[r][4 + i], v[r][4 + i], sb);
                }
                parts[r * 512 + 64 * warp + lane] = sa;
                parts[r * 512 + 64 * warp + 32 + lane] = sb;
            }
            a2e_fv::sync_all();
            if (warp < NORM_ROWS) {
                if (lane < 16) {
                    float w[32];
                    #pragma unroll
                    for (int k = 0; k < 32; k++) w[k] = parts[warp * 512 + lane * 32 + k];
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1)
                        #pragma unroll
                        for (int k = 0; k < o; k++) w[k] = __fadd_rn(w[k], w[k + o]);
                    warps[warp * 16 + lane] = w[0];
                }
                __syncwarp();
                if (lane == 0) {
                    float w[16];
                    #pragma unroll
                    for (int k = 0; k < 16; k++) w[k] = warps[warp * 16 + k];
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1)
                        #pragma unroll
                        for (int k = 0; k < o; k++) w[k] = __fadd_rn(w[k], w[k + o]);
                    sums[warp] = w[0];
                }
            }
            if (leader) a2e_fv::reuse_wait<Config>(g, inst);
            a2e_fv::sync_all();
            uint8_t *out = reinterpret_cast<uint8_t *>(g.template gls<DST_O>().raw_ptr) + (size_t)NORM_ROWS * b * a2e_fv::HIDDEN + at;
            #pragma unroll
            for (int r = 0; r < NORM_ROWS; r++) {
                const float inv = rsqrtf(__fmaf_rn(sums[r], 0.00048828125f, 1e-06f));
                uint32_t w[2] = {0, 0};
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const float2 gm = __half22float2(*reinterpret_cast<const __half2 *>(&gw[i / 2]));
                    const float weighted = a2e_fv::r16(__fmul_rn(a2e_fv::r16(__fmul_rn(inv, v[r][i])), i % 2 ? gm.y : gm.x));
                    w[i / 4] |= (uint32_t)a2e_fv::e4m3(__fdiv_rn(weighted, scale)) << (8 * (i % 4));
                }
                *reinterpret_cast<uint32_t *>(out + r * a2e_fv::HIDDEN) = w[0];
                *reinterpret_cast<uint32_t *>(out + r * a2e_fv::HIDDEN + 128) = w[1];
            }
            if constexpr (TAP) {
                auto &tap = g.template gls<DST_T>();
                #pragma unroll
                for (int r = 0; r < NORM_ROWS; r++) {
                    __half *t = reinterpret_cast<__half *>(tap.raw_ptr) + (size_t)(NORM_ROWS * b + r) * tap.cols() + inst.indices[2] + at;
                    *reinterpret_cast<uint2 *>(t) = *reinterpret_cast<const uint2 *>(rows + r * a2e_fv::HIDDEN + at);
                    *reinterpret_cast<uint2 *>(t + 128) = *reinterpret_cast<const uint2 *>(rows + r * a2e_fv::HIDDEN + at + 128);
                }
            }
            a2e_fv::sync_all();
            if (leader) {
                all_barrier_arrive<Config>(g, inst);
                s.page_finish(s.lid_to_pid(LAST));
            }
        }
    };
};

template <typename Config, typename Globals, int NA, int SRC_X, int SRC_W, typename Epi>
struct A2eFvGemv {
    using G = a2e_fv::Gemv<Config, NA>;
    __device__ __forceinline__ static int iters(const Globals &g) { return g.template gls<SRC_X>().cols() / G::Kb; }
    __device__ __forceinline__ static void sync(int group) {
        if constexpr (NA == 2) a2e_fv::sync_all();
        else a2e_fv::sync_group(group);
    }

    struct controller {
        __device__ __forceinline__ static int lid_release_order(const Globals &g, state_t<Config> &s, int query) {
            return G::release_order(iters(g), query);
        }
        __device__ __forceinline__ static int init_semaphores(const Globals &g, state_t<Config> &s) {
            const int lane = mk::laneid();
            if (lane < G::SEM_COUNT) mk::init_semaphore(s.semaphores()[lane], 1);
            return G::SEM_COUNT;
        }
    };
    struct loader {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (!mk::warp::elect_leader()) return;
            const auto &inst = s.instruction();
            G::template load<SRC_X, SRC_W>(g, s, inst.indices[1], [&](int a) { return Epi::block(inst, a); }, iters(g));
        }
    };
    struct launcher {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (mk::warp::elect_leader()) G::launch(g, s, iters(g));
        }
    };
    struct storer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) { }
    };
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
            Epi::template prefetch<Globals>(g, inst, pre, a);
            float acc[32];
            G::accumulators(s, acc, a);
            sync(a);
            if (leader) s.tensor_finish();
            Epi::template epilogue<Globals>(g, inst, pre, acc, G::scratch(s), a);
            sync(a);
            if (leader) {
                all_barrier_arrive<Config>(g, inst);
                s.page_finish(s.lid_to_pid(G::XPAGE));
            }
        }
    };
};

namespace a2e_fv {

struct Rope {
    float cs[32], sn[32];
    template <typename GL>
    __device__ __forceinline__ void load(const GL &rope_gl) {
        const float *rope = rope_gl.raw_ptr + mk::warpgroup::laneid() % 64;
        #pragma unroll
        for (int r = 0; r < 32; r++) {
            cs[r] = rope[r * HEAD_DIM];
            sn[r] = rope[r * HEAD_DIM + 64];
        }
    }
    __device__ __forceinline__ void rotate(const float (&y)[32], float (&rot)[32], float *yt) const {
        const int d = mk::warpgroup::laneid();
        #pragma unroll
        for (int r = 0; r < 32; r++) yt[d * 32 + r] = y[r];
        sync_group(mk::warpgroup::groupid());
        #pragma unroll
        for (int r = 0; r < 32; r++) {
            const float other = yt[(d ^ 64) * 32 + r];
            rot[r] = d < 64 ? __fmaf_rn(y[r], cs[r], -__fmul_rn(other, sn[r])) : __fmaf_rn(y[r], cs[r], __fmul_rn(other, sn[r]));
        }
    }
};

}

template <int SRC_ROPE, int SRC_S, int DST_Q>
struct A2eFvQEpi {
    static constexpr bool EARLY_INPUTS = false;
    __device__ __forceinline__ static int block(const instruction_t &inst, int a) { return inst.indices[0]; }
    struct Pre { a2e_fv::Rope rope; float scale; };
    template <typename Globals>
    __device__ __forceinline__ static void prefetch(const Globals &g, const instruction_t &inst, Pre &pre, int a) {
        pre.scale = g.template gls<SRC_S>().raw_ptr[3 * inst.indices[1]];
        pre.rope.load(g.template gls<SRC_ROPE>());
    }
    template <typename Globals>
    __device__ __forceinline__ static void epilogue(const Globals &g, const instruction_t &inst, const Pre &pre, const float (&acc)[32], void *scratch, int a) {
        const int head = 2 * (inst.indices[0] >> 2) + (inst.indices[0] & 3);
        float y[32], rot[32];
        #pragma unroll
        for (int r = 0; r < 32; r++) y[r] = __fmul_rn(acc[r], pre.scale);
        pre.rope.rotate(y, rot, reinterpret_cast<float *>(scratch));
        __half *q = reinterpret_cast<__half *>(g.template gls<DST_Q>().raw_ptr) + head * a2e_fv::HEAD_DIM + mk::warpgroup::laneid();
        #pragma unroll
        for (int r = 0; r < 32; r++) q[r * a2e_fv::HIDDEN] = __float2half_rn(rot[r]);
    }
};

template <int SRC_ROPE, int SRC_ROW, int SRC_S, int DST_KV, int DST_VC>
struct A2eFvKvEpi {
    static constexpr bool EARLY_INPUTS = false;
    __device__ __forceinline__ static int block(const instruction_t &inst, int a) { return 4 * inst.indices[0] + 2 + a; }
    struct Pre { a2e_fv::Rope rope; float scale, encode; int row; };
    template <typename Globals>
    __device__ __forceinline__ static void prefetch(const Globals &g, const instruction_t &inst, Pre &pre, int a) {
        const float *s = g.template gls<SRC_S>().raw_ptr + 3 * inst.indices[1];
        pre.row = g.template gls<SRC_ROW>().raw_ptr[0];
        pre.scale = s[0];
        pre.encode = s[1 + a];
        if (a == 0) pre.rope.load(g.template gls<SRC_ROPE>());
    }
    template <typename Globals>
    __device__ __forceinline__ static void epilogue(const Globals &g, const instruction_t &inst, const Pre &pre, const float (&acc)[32], void *scratch, int a) {
        const int head = inst.indices[0], L = inst.indices[1], d = mk::warpgroup::laneid();
        auto &kv = g.template gls<DST_KV>();
        const size_t capacity = 2 * kv.rows(), plane = (size_t)a2e_fv::KV_HEADS * capacity * a2e_fv::HEAD_DIM;
        const size_t at = ((size_t)head * capacity + pre.row) * a2e_fv::HEAD_DIM + d;
        float y[32];
        #pragma unroll
        for (int r = 0; r < 32; r++) y[r] = __fmul_rn(acc[r], pre.scale);
        if (a == 0) {
            float rot[32];
            pre.rope.rotate(y, rot, reinterpret_cast<float *>(scratch));
            uint8_t *kcodes = reinterpret_cast<uint8_t *>(kv.raw_ptr) + 4 * (size_t)L * plane + at;
            #pragma unroll
            for (int r = 0; r < 32; r++) kcodes[r * a2e_fv::HEAD_DIM] = a2e_fv::e4m3(__fmul_rn(rot[r], pre.encode));
        } else {
            __half *vplane = reinterpret_cast<__half *>(reinterpret_cast<uint8_t *>(kv.raw_ptr) + (4 * (size_t)L + 2) * plane) + at;
            uint8_t *vcodes = reinterpret_cast<uint8_t *>(g.template gls<DST_VC>().raw_ptr) + (size_t)L * plane + at;
            #pragma unroll
            for (int r = 0; r < 32; r++) {
                vplane[r * a2e_fv::HEAD_DIM] = __float2half_rn(y[r]);
                vcodes[r * a2e_fv::HEAD_DIM] = a2e_fv::e4m3(__fmul_rn(y[r], pre.encode));
            }
        }
    }
};

template <bool FINAL, int SRC_S, int DST_X, int DST_F>
struct A2eFvResEpi {
    static constexpr bool EARLY_INPUTS = true;
    __device__ __forceinline__ static int block(const instruction_t &inst, int a) { return inst.indices[0]; }
    struct Pre { float x[32], scale; };
    template <typename Globals>
    __device__ __forceinline__ static void prefetch(const Globals &g, const instruction_t &inst, Pre &pre, int a) {
        const __half *x = reinterpret_cast<const __half *>(g.template gls<DST_X>().raw_ptr) + inst.indices[0] * 128 + mk::warpgroup::laneid();
        #pragma unroll
        for (int r = 0; r < 32; r++) pre.x[r] = __half2float(__ldcg(x + r * a2e_fv::HIDDEN));
        pre.scale = g.template gls<SRC_S>().raw_ptr[inst.indices[1]];
    }
    template <typename Globals>
    __device__ __forceinline__ static void epilogue(const Globals &g, const instruction_t &inst, const Pre &pre, const float (&acc)[32], void *scratch, int a) {
        const size_t at = inst.indices[0] * 128 + mk::warpgroup::laneid();
        __half *x = reinterpret_cast<__half *>(g.template gls<DST_X>().raw_ptr) + at;
        #pragma unroll
        for (int r = 0; r < 32; r++) {
            const float sum = __fadd_rn(pre.x[r], a2e_fv::r16(__fmul_rn(acc[r], pre.scale)));
            x[r * a2e_fv::HIDDEN] = __float2half_rn(sum);
            if constexpr (FINAL) g.template gls<DST_F>().raw_ptr[r * a2e_fv::HIDDEN + at] = sum;
        }
    }
};

template <int SRC_S, int DST_H>
struct A2eFvFc1Epi {
    static constexpr bool EARLY_INPUTS = false;
    __device__ __forceinline__ static int block(const instruction_t &inst, int a) { return inst.indices[0]; }
    struct Pre { float in, out; };
    template <typename Globals>
    __device__ __forceinline__ static void prefetch(const Globals &g, const instruction_t &inst, Pre &pre, int a) {
        const float *s = g.template gls<SRC_S>().raw_ptr + 2 * inst.indices[1];
        pre.in = s[0];
        pre.out = s[1];
    }
    template <typename Globals>
    __device__ __forceinline__ static void epilogue(const Globals &g, const instruction_t &inst, const Pre &pre, const float (&acc)[32], void *scratch, int a) {
        auto &hg = g.template gls<DST_H>();
        uint8_t *h = reinterpret_cast<uint8_t *>(hg.raw_ptr) + inst.indices[0] * 128 + mk::warpgroup::laneid();
        const size_t width = hg.cols();
        #pragma unroll
        for (int r = 0; r < 32; r++) {
            const float e = __fmul_rn(acc[r], pre.in), relu = e > 0.0f ? e : 0.0f;
            h[r * width] = a2e_fv::e4m3(__fmul_rn(__fmul_rn(relu, relu), pre.out));
        }
    }
};

template <typename Config, typename Globals, int SRC_X, int SRC_G, int SRC_N, int SRC_WN, int SRC_O, int DST_O>
using A2eFvNorm = A2eFvNormRows<Config, Globals, false, SRC_X, SRC_G, SRC_N, SRC_WN, DST_O, DST_O>;
template <typename Config, typename Globals, int SRC_X, int SRC_G, int SRC_N, int SRC_WN, int SRC_O, int SRC_T, int DST_O, int DST_T>
using A2eFvNormTap = A2eFvNormRows<Config, Globals, true, SRC_X, SRC_G, SRC_N, SRC_WN, DST_O, DST_T>;
template <typename Config, typename Globals, int SRC_X, int SRC_W, int SRC_ROPE, int SRC_ROW, int SRC_S, int SRC_Q, int SRC_KV, int SRC_VC,
          int DST_Q, int DST_KV, int DST_VC>
using A2eFvQ = A2eFvGemv<Config, Globals, 1, SRC_X, SRC_W, A2eFvQEpi<SRC_ROPE, SRC_S, DST_Q>>;
template <typename Config, typename Globals, int SRC_X, int SRC_W, int SRC_ROPE, int SRC_ROW, int SRC_S, int SRC_Q, int SRC_KV, int SRC_VC,
          int DST_Q, int DST_KV, int DST_VC>
using A2eFvKv = A2eFvGemv<Config, Globals, 2, SRC_X, SRC_W, A2eFvKvEpi<SRC_ROPE, SRC_ROW, SRC_S, DST_KV, DST_VC>>;
template <typename Config, typename Globals, int SRC_A, int SRC_W, int SRC_S, int SRC_X, int DST_X>
using A2eFvRes = A2eFvGemv<Config, Globals, 1, SRC_A, SRC_W, A2eFvResEpi<false, SRC_S, DST_X, DST_X>>;
template <typename Config, typename Globals, int SRC_A, int SRC_W, int SRC_S, int SRC_X, int SRC_F, int DST_X, int DST_F>
using A2eFvResFinal = A2eFvGemv<Config, Globals, 1, SRC_A, SRC_W, A2eFvResEpi<true, SRC_S, DST_X, DST_F>>;
template <typename Config, typename Globals, int SRC_X, int SRC_W, int SRC_S, int SRC_H, int DST_H>
using A2eFvFc1 = A2eFvGemv<Config, Globals, 1, SRC_X, SRC_W, A2eFvFc1Epi<SRC_S, DST_H>>;

}
