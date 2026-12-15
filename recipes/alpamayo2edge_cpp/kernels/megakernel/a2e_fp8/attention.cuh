// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// a2e_fp8/attention.cuh: the action head's attention (A2eFp8Attention): a candidate's 64 rows and two query heads over
// the language model's cache and then the candidate's own rows, an instruction per candidate and KV head.
//
// This file is generated and is not edited by hand; its code carries no comments. Its code is in namespace
// megakernel and names PTX instructions and CUDA facilities through megakernel_primitives.cuh (namespace mk).
#pragma once

#include "megakernel_runtime.cuh"
#include "megakernel_primitives.cuh"
#include <cuda_fp16.h>

namespace megakernel {

template <typename Config, typename Globals, int SRC_Q, int SRC_KV, int SRC_VC, int SRC_OK, int SRC_OV, int SRC_PLEN,
          int SRC_S, int SRC_O, int DST_O>
struct A2eFp8Attention {
    static_assert(Config::CLUSTER_SIZE == 1, "A2eFp8Attention is a single-CTA instruction");
    static_assert(Config::NUM_CONSUMER_WARPS == 8, "two consumer warpgroups");

    static constexpr int Mb = 128;
    static constexpr int Nb = 128;
    static constexpr int Ob = 64;
    static constexpr int Db = 128;
    static constexpr int STAGES = 3;
    static constexpr int LOADER_V = 2;
    static constexpr float V_SCALE = 0.0625f;
    static constexpr float P_OFFSET = 6.0f;
    static constexpr float MAX_SLACK = 8.75f - P_OFFSET;

    using q_st_t     = mk::st<__nv_fp8_e4m3, Mb, Db>;
    using kv_st_t    = mk::st<__nv_fp8_e4m3, Nb, Db>;
    using own_st_t   = mk::st<__nv_fp8_e4m3, Ob, Db>;
    using box_t      = mk::st<__nv_fp8_e4m3, 64, Db>;
    using s_tt_t     = mk::tt<float, Mb, Nb>;
    using o_tt_t     = mk::tt<float, Mb, Db>;

    static constexpr int Q_LID = 0;
    __device__ static inline int k_lid(int st) { return 1 + st; }
    __device__ static inline int v_lid(int st) { return 1 + STAGES + st; }
    static constexpr int NUM_USED_PAGES = 1 + 2 * STAGES;

    static constexpr int BUFFERS = 2;
    __device__ static inline int s_col(int b) { return b * Nb; }
    __device__ static inline int p_col(int st) { return BUFFERS * Nb + st * (Nb / 4); }
    static constexpr int O_COL = 384;
    static_assert(BUFFERS * Nb + STAGES * (Nb / 4) <= O_COL && O_COL + Db <= 512);

    static constexpr int SEM_Q = 0;
    static constexpr int SEM_K_ARR = 1;
    static constexpr int SEM_V_ARR = SEM_K_ARR + STAGES;
    static constexpr int SEM_S_ARR = SEM_V_ARR + STAGES;
    static constexpr int SEM_P_RDY = SEM_S_ARR + STAGES;
    static constexpr int SEM_PV_DONE = SEM_P_RDY + STAGES;
    static constexpr int SEM_S_HELD = SEM_PV_DONE + STAGES;
    static constexpr int SEM_O_DONE = SEM_S_HELD + 1;
    static constexpr int SEM_OUT = SEM_O_DONE + 1;
    static constexpr int SEM_COUNT = SEM_OUT + 1;
    static_assert(SEM_COUNT <= Config::DYNAMIC_SEMAPHORES);

    __device__ static inline mk::semaphore &sem(state_t<Config> &s, int i) { return s.semaphores()[i]; }
    __device__ static inline q_st_t &q_st(state_t<Config> &s)            { return s.pages[s.lid_to_pid(Q_LID)].template as<q_st_t>(); }
    __device__ static inline kv_st_t &k_st(state_t<Config> &s, int st)   { return s.pages[s.lid_to_pid(k_lid(st))].template as<kv_st_t>(); }
    __device__ static inline kv_st_t &v_st(state_t<Config> &s, int st)   { return s.pages[s.lid_to_pid(v_lid(st))].template as<kv_st_t>(); }
    __device__ static inline own_st_t &k_own(state_t<Config> &s, int st) { return s.pages[s.lid_to_pid(k_lid(st))].template as<own_st_t>(); }
    __device__ static inline own_st_t &v_own(state_t<Config> &s, int st) { return s.pages[s.lid_to_pid(v_lid(st))].template as<own_st_t>(); }
    __device__ static inline q_st_t &out_st(state_t<Config> &s)          { return s.pages[s.lid_to_pid(v_lid(0))].template as<q_st_t>(); }

    __device__ static inline box_t &box(q_st_t &t, int j) { return *reinterpret_cast<box_t *>(reinterpret_cast<char *>(&t) + j * sizeof(box_t)); }

    __device__ static inline uint64_t smem_desc(const void *tile, uint32_t lbo) {
        return (uint64_t)((__cvta_generic_to_shared(tile) & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) |
               ((uint64_t)(1024 >> 4) << 32) | (1ull << 46) | (2ull << 61);
    }
    __device__ static inline uint32_t idesc(int n, bool b_mn_major) {
        return (1u << 4) | (b_mn_major ? (1u << 16) : 0u) | ((uint32_t)(n >> 3) << 17) | ((uint32_t)(128 >> 4) << 24);
    }

    template <int ROWS>
    __device__ static inline void mma_s(uint32_t d, const q_st_t &q, const void *k) {
        const uint64_t a = smem_desc(&q, 16), b = smem_desc(k, 16);
        #pragma unroll
        for (int c = 0; c < Db / 32; c++) {
            asm volatile("{.reg .pred p; setp.ne.b32 p, %4, 0;\n"
                         "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;}"
                         :: "r"(d), "l"(a + c * 2), "l"(b + c * 2), "r"(idesc(ROWS, false)), "r"(c));
        }
    }

    template <int KEYS>
    __device__ static inline void mma_pv(uint32_t d, uint32_t p, const void *v, bool accumulate) {
        const uint64_t b = smem_desc(v, KEYS * 128);
        #pragma unroll
        for (int c = 0; c < KEYS / 32; c++) {
            asm volatile("{.reg .pred p; setp.ne.b32 p, %4, 0;\n"
                         "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, p;}"
                         :: "r"(d), "r"(p + c * 8), "l"(b + c * (32 * 128 / 16)), "r"(idesc(Db, true)), "r"((accumulate || c > 0) ? 1 : 0));
        }
    }

    __device__ static inline int prefix_len(const Globals &g) { return g.template gls<SRC_PLEN>().raw_ptr[0]; }
    __device__ static inline int prefix_tiles(const Globals &g) { return (prefix_len(g) + Nb - 1) / Nb; }
    __device__ static inline int num_tiles(const Globals &g) { return prefix_tiles(g) + 1; }

    __device__ static inline void single_input_barrier_wait(const Globals &g, const instruction_t &inst, int idx) {
        if (idx < inst.num_src_input_barriers)
            barrier_wait<Config>(&g.barriers.raw_ptr[inst.src_barriers[idx]], inst.src_barrier_targets[idx]);
    }

    __device__ static inline void wait_tested(mk::semaphore &sm, int parity) {
        uint32_t done;
        asm volatile("{.reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;}"
                     : "=r"(done) : "r"((uint32_t)__cvta_generic_to_shared(&sm)), "r"(parity) : "memory");
        if (!done) mk::wait(sm, parity);
    }

    struct controller {

        __device__ __forceinline__ static int lid_release_order(const Globals &g, state_t<Config> &s, int query) {
            static_assert(Config::NUM_PAGES == 7 && STAGES == 3);
            constexpr int order[7] = {1, 2, 3, 0, 5, 6, 4};
            return order[query];
        }
        __device__ __forceinline__ static int init_semaphores(const Globals &g, state_t<Config> &s) {
            const int lane = mk::laneid();
            const bool per_warp = (lane >= SEM_P_RDY && lane < SEM_P_RDY + STAGES) || lane == SEM_S_HELD;
            if (lane < SEM_COUNT) mk::init_semaphore(s.semaphores()[lane], per_warp ? Config::NUM_CONSUMER_WARPS : 1);
            return SEM_COUNT;
        }
    };

    struct loader {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const auto &instruction = s.instruction();
            const int c = instruction.indices[0], kvh = instruction.indices[1], layer = instruction.indices[2];
            auto &q_gl = g.template gls<SRC_Q>();
            auto &kv_gl = g.template gls<SRC_KV>();
            auto &ok_gl = g.template gls<SRC_OK>();
            auto &vc_gl = g.template gls<SRC_VC>();
            const int tiles = num_tiles(g);
            const int lane = mk::laneid();
            if (lane == 0) {
                auto load_k = [&](int i) {
                    const int st = i % STAGES;
                    if (i < STAGES) s.page_wait(s.lid_to_pid(k_lid(st)));
                    else            mk::wait(sem(s, SEM_S_ARR + st), ((i / STAGES) - 1) & 1);
                    if (i == tiles - 1) {
                        mk::tma::expect_bytes(sem(s, SEM_K_ARR + st), sizeof(own_st_t));
                        mk::tma::load_async(k_own(s, st), ok_gl, {layer, kvh, c, 0}, sem(s, SEM_K_ARR + st));
                    } else {
                        mk::tma::expect_bytes(sem(s, SEM_K_ARR + st), sizeof(kv_st_t));
                        mk::tma::load_async(k_st(s, st), kv_gl, {4 * layer, kvh, i, 0}, sem(s, SEM_K_ARR + st));
                    }
                };
                const int early = min(STAGES, tiles - 1);

                #pragma unroll 1
                for (int i = 0; i < early; i++) load_k(i);

                #pragma unroll 1
                for (int j = 0; j < min(LOADER_V, early); j++) {
                    s.page_wait(s.lid_to_pid(v_lid(j)));
                    mk::tma::expect_bytes(sem(s, SEM_V_ARR + j), sizeof(kv_st_t));
                    mk::tma::load_async(v_st(s, j), vc_gl, {layer, kvh, j, 0}, sem(s, SEM_V_ARR + j));
                }
                single_input_barrier_wait(g, instruction, 2);
                s.page_wait(s.lid_to_pid(Q_LID));
                mk::tma::expect_bytes(sem(s, SEM_Q), sizeof(q_st_t));
                #pragma unroll
                for (int j = 0; j < 2; j++) mk::tma::load_async(box(q_st(s), j), q_gl, {0, 0, c, 2 * kvh + j}, sem(s, SEM_Q));
                #pragma unroll 1
                for (int i = early; i < tiles - 1; i++) load_k(i);
                single_input_barrier_wait(g, instruction, 0);
                load_k(tiles - 1);
                #pragma unroll 1
                for (int i = tiles; i < tiles + STAGES; i++) {
                    const int st = i % STAGES;
                    if (i >= STAGES) mk::wait(sem(s, SEM_S_ARR + st), ((i / STAGES) - 1) & 1);
                    else             s.page_wait(s.lid_to_pid(k_lid(st)));
                    s.page_finish(s.lid_to_pid(k_lid(st)));
                }
                s.page_finish(s.lid_to_pid(Q_LID));
            }
        }
    };

    struct launcher {
        template <int B> using index = std::integral_constant<int, B>;
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const int tiles = num_tiles(g);

            if (!mk::warp::elect_leader()) return;
            o_tt_t o_tt = s.tensor_alloc.template allocate<o_tt_t>(O_COL);
            auto issue_s = [&](int i, auto stc, auto bfc) {
                constexpr int st = decltype(stc)::value, bf = decltype(bfc)::value;
                mk::wait(sem(s, SEM_K_ARR + st), (i / STAGES) & 1);
                const uint32_t d = s.tensor_alloc.template allocate<s_tt_t>(s_col(bf)).addr;
                if (i == tiles - 1) mma_s<Ob>(d, q_st(s), &k_own(s, st));
                else                mma_s<Nb>(d, q_st(s), &k_st(s, st));
                mk::tensor_commit<1>(sem(s, SEM_S_ARR + st));
            };

            auto step = [&](int t, auto stc, auto bfc) {
                constexpr int st = decltype(stc)::value;
                mk::wait(sem(s, SEM_P_RDY + st), (t / STAGES) & 1);
                asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");
                if (t + STAGES < tiles) issue_s(t + STAGES, stc, bfc);
                mk::wait(sem(s, SEM_V_ARR + st), (t / STAGES) & 1);
                const uint32_t p = s.tensor_alloc.template allocate<s_tt_t>(p_col(st)).addr;
                if (t == tiles - 1) mma_pv<Ob>(o_tt.addr, p, &v_own(s, st), t > 0);
                else                mma_pv<Nb>(o_tt.addr, p, &v_st(s, st), t > 0);
                mk::tensor_commit<1>(sem(s, SEM_PV_DONE + st));
            };
            s.tensor_wait();
            mk::wait(sem(s, SEM_Q), 0);
            issue_s(0, index<0>{}, index<0>{});
            if (tiles > 1) issue_s(1, index<1>{}, index<1>{});
            if (tiles > 2) {
                mk::wait(sem(s, SEM_S_HELD), 0);
                asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");
                issue_s(2, index<2>{}, index<0>{});
            }
            for (int t = 0; t < tiles; t += 2 * STAGES) {
                step(t, index<0>{}, index<1>{});
                if (t + 1 < tiles) step(t + 1, index<1>{}, index<0>{});
                if (t + 2 < tiles) step(t + 2, index<2>{}, index<1>{});
                if (t + 3 < tiles) step(t + 3, index<0>{}, index<0>{});
                if (t + 4 < tiles) step(t + 4, index<1>{}, index<1>{});
                if (t + 5 < tiles) step(t + 5, index<2>{}, index<0>{});
            }
            mk::tensor_commit<1>(sem(s, SEM_O_DONE));
        }
    };

    struct consumer {
        using consumer_group = mk::group<Config::NUM_CONSUMER_WARPS>;

        template <int SPLIT>
        __device__ static inline void ld16x2_32(float (&v)[32], uint32_t addr) {
            asm volatile("{tcgen05.ld.sync.aligned.16x32bx2.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                         "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32], %33;}"
                : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]),
                  "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]),
                  "=f"(v[16]), "=f"(v[17]), "=f"(v[18]), "=f"(v[19]), "=f"(v[20]), "=f"(v[21]), "=f"(v[22]), "=f"(v[23]),
                  "=f"(v[24]), "=f"(v[25]), "=f"(v[26]), "=f"(v[27]), "=f"(v[28]), "=f"(v[29]), "=f"(v[30]), "=f"(v[31])
                : "r"(addr), "n"(SPLIT));
        }

        template <int SPLIT>
        __device__ static inline void ld16x2_32_max(float (&v)[32], float &m, uint32_t addr) {
            asm volatile("{tcgen05.ld.red.sync.aligned.16x32bx2.x32.max.f32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                         "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33], %34;}"
                : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]),
                  "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]),
                  "=f"(v[16]), "=f"(v[17]), "=f"(v[18]), "=f"(v[19]), "=f"(v[20]), "=f"(v[21]), "=f"(v[22]), "=f"(v[23]),
                  "=f"(v[24]), "=f"(v[25]), "=f"(v[26]), "=f"(v[27]), "=f"(v[28]), "=f"(v[29]), "=f"(v[30]), "=f"(v[31]), "=f"(m)
                : "r"(addr), "n"(SPLIT));
        }
        template <int SPLIT>
        __device__ static inline void st16x2_16(const uint32_t (&w)[16], uint32_t addr) {
            asm volatile("{tcgen05.st.sync.aligned.16x32bx2.x16.b32 [%0], %1, {%2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17};}"
                :: "r"(addr), "n"(SPLIT), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(w[4]), "r"(w[5]), "r"(w[6]), "r"(w[7]),
                   "r"(w[8]), "r"(w[9]), "r"(w[10]), "r"(w[11]), "r"(w[12]), "r"(w[13]), "r"(w[14]), "r"(w[15]));
        }
        template <int SPLIT>
        __device__ static inline void st16x2_8(const uint32_t (&w)[8], uint32_t addr) {
            asm volatile("{tcgen05.st.sync.aligned.16x32bx2.x8.b32 [%0], %1, {%2, %3, %4, %5, %6, %7, %8, %9};}"
                :: "r"(addr), "n"(SPLIT), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(w[4]), "r"(w[5]), "r"(w[6]), "r"(w[7]));
        }
        template <int SPLIT>
        __device__ static inline void st16x2_32f(const float (&v)[32], uint32_t addr) {
            asm volatile("{tcgen05.st.sync.aligned.16x32bx2.x32.b32 [%0], %1, {%2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, "
                         "%18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33};}"
                :: "r"(addr), "n"(SPLIT), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]),
                   "f"(v[8]), "f"(v[9]), "f"(v[10]), "f"(v[11]), "f"(v[12]), "f"(v[13]), "f"(v[14]), "f"(v[15]),
                   "f"(v[16]), "f"(v[17]), "f"(v[18]), "f"(v[19]), "f"(v[20]), "f"(v[21]), "f"(v[22]), "f"(v[23]),
                   "f"(v[24]), "f"(v[25]), "f"(v[26]), "f"(v[27]), "f"(v[28]), "f"(v[29]), "f"(v[30]), "f"(v[31]));
        }
        __device__ static inline uint32_t e4m3x4(float a, float b, float c, float d) {
            unsigned short lo, hi;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
            return ((uint32_t)hi << 16) | lo;
        }

        template <int n>
        __device__ static inline void load_s(float (&v)[n], uint32_t addr) {
            if constexpr (n == 64) {
                ld16x2_32<64>(*reinterpret_cast<float (*)[32]>(&v[0]), addr);
                ld16x2_32<64>(*reinterpret_cast<float (*)[32]>(&v[32]), addr + 32);
            } else {
                ld16x2_32<32>(*reinterpret_cast<float (*)[32]>(&v[0]), addr);
            }
            mk::tensor_load_wait();
        }

        template <int n>
        __device__ static inline float half_max(const float (&v)[n]) {
            constexpr int CHAINS = 8;
            float mc[CHAINS];
            #pragma unroll
            for (int c = 0; c < CHAINS; c++) mc[c] = fmaxf(v[c], v[c + CHAINS]);
            #pragma unroll
            for (int k = 2 * CHAINS; k < n; k += 2 * CHAINS)
                #pragma unroll
                for (int c = 0; c < CHAINS; c++) mc[c] = fmaxf(mc[c], fmaxf(v[k + c], v[k + CHAINS + c]));
            float m = mc[0];
            #pragma unroll
            for (int c = 1; c < CHAINS; c++) m = fmaxf(m, mc[c]);
            return m;
        }

        template <int n>
        __device__ static inline void mask(float (&v)[n], int valid) {
            if (valid < n) {
                #pragma unroll
                for (int k = 0; k < n; k++)
                    if (k >= valid) v[k] = mk::neg_infinity();
            }
        }

        struct head_t { float bias, acc_scale; bool rescale; };
        __device__ static inline void head(int i, float m_half, float m_other, float scale_log2, float &row_max, head_t &h) {
            const float m_tile = fmaxf(m_half, m_other) * scale_log2;

            h.acc_scale = 1.0f;
            h.rescale = false;
            if (i == 0) {
                row_max = m_tile;
            } else {
                if (m_tile > row_max + MAX_SLACK) {
                    h.acc_scale = exp2f(row_max - m_tile);
                    row_max = m_tile;
                }
                h.rescale = __any_sync(0xffffffff, h.acc_scale < 1.0f);
            }
            h.bias = P_OFFSET - row_max;
        }

        __device__ static inline float other_half(uint32_t, float v) {
            return __shfl_xor_sync(0xffffffffu, v, 16);
        }

        __device__ static inline void held(state_t<Config> &s) {
            asm volatile("{tcgen05.fence::before_thread_sync;}" ::: "memory");
            __syncwarp();
            if (mk::laneid() == 0) mk::arrive(sem(s, SEM_S_HELD));
        }

        __device__ static inline void slot_wait(state_t<Config> &s, int i) {
            if (i >= STAGES) mk::wait(sem(s, SEM_PV_DONE + i % STAGES), ((i / STAGES) - 1) & 1);
        }

        template <bool NEXT>
        __device__ static inline void ptile(state_t<Config> &s, int i, int P, int half, uint32_t lane_base, uint32_t x, float scale_log2,
                                            float (&vc)[Nb / 2], float (&vn)[Nb / 2], head_t &h,
                                            float &row_max, float &row_sum) {
            constexpr int n = Nb / 2, CHAINS = 8;
            const int b = i % STAGES;
            const uint32_t p_addr = s.tensor_alloc.template allocate<s_tt_t>(p_col(b)).addr + lane_base;
            const float bias = h.bias, acc_scale = h.acc_scale;
            const bool rescale = h.rescale;
            uint32_t w[n / 4];
            float sc[CHAINS] = {};
            auto exp4 = [&](int k) {
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    vc[k + j] = exp2f(fmaf(vc[k + j], scale_log2, bias));
                    sc[(k + j) % CHAINS] += vc[k + j];
                }
                w[k / 4] = e4m3x4(vc[k], vc[k + 1], vc[k + 2], vc[k + 3]);
            };
            auto exps = [&](int k0) {
                #pragma unroll
                for (int k = k0; k < k0 + n / 2; k += 4) exp4(k);
            };
            exps(0);
            float mx[2];
            if constexpr (NEXT) {
                const int bn = (i + 1) % STAGES;
                wait_tested(sem(s, SEM_S_ARR + bn), ((i + 1) / STAGES) & 1);
                asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");
                const uint32_t a = s.tensor_alloc.template allocate<s_tt_t>(s_col((i + 1) % BUFFERS)).addr + lane_base;
                ld16x2_32_max<64>(*reinterpret_cast<float (*)[32]>(&vn[0]), mx[0], a);
                ld16x2_32_max<64>(*reinterpret_cast<float (*)[32]>(&vn[32]), mx[1], a + 32);
            }
            if constexpr (NEXT) {
                constexpr int E = 12;
                #pragma unroll
                for (int k = n / 2; k < n / 2 + E; k += 4) exp4(k);
                mk::tensor_load_wait();
                #pragma unroll
                for (int k = 0; k < n; k++) asm volatile("" : "+f"(vn[k]));
                asm volatile("" : "+f"(mx[0])); asm volatile("" : "+f"(mx[1]));
                const int valid = P - (i + 1) * Nb - half * n;
                float mn = fmaxf(mx[0], mx[1]);
                if (valid < n) {
                    mask<n>(vn, valid);
                    mn = half_max<n>(vn);
                }
                const float mo = other_half(x, mn);
                #pragma unroll
                for (int k = n / 2 + E; k < n; k += 4) exp4(k);
                head(i + 1, mn, mo, scale_log2, row_max, h);
            } else {
                exps(n / 2);
            }
            float sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < CHAINS; c++) sum += sc[c];
            row_sum = row_sum * acc_scale + sum;
            if constexpr (!NEXT) slot_wait(s, i);
            st16x2_16<16>(w, p_addr);
            mk::tensor_store_wait();
            if (rescale) {
                mk::wait(sem(s, SEM_PV_DONE + (i - 1) % STAGES), ((i - 1) / STAGES) & 1);
                asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");
                scale_o(s.tensor_alloc.template allocate<o_tt_t>(O_COL).addr + lane_base, acc_scale);
            }
            asm volatile("{tcgen05.fence::before_thread_sync;}" ::: "memory");
            __syncwarp();
            if (mk::laneid() == 0) mk::arrive(sem(s, SEM_P_RDY + b));
        }

        __device__ static inline void scale_o(uint32_t addr, float f) {
            #pragma unroll
            for (int c = 0; c < Db / 2; c += 32) {
                float v[32];
                ld16x2_32<Db / 2>(v, addr + c);
                mk::tensor_load_wait();
                #pragma unroll
                for (int k = 0; k < 32; k++) v[k] *= f;
                st16x2_32f<Db / 2>(v, addr + c);
            }
            mk::tensor_store_wait();
        }

        __device__ static inline void own_tile(state_t<Config> &s, int i, uint32_t lane_base, float scale_log2,
                                               float &row_max, float &row_sum) {
            constexpr int n = Ob / 2, CHAINS = 8;
            const int b = i % STAGES;
            const uint32_t p_addr = s.tensor_alloc.template allocate<s_tt_t>(p_col(b)).addr + lane_base;
            float v[n];
            load_s<n>(v, s.tensor_alloc.template allocate<s_tt_t>(s_col(i % BUFFERS)).addr + lane_base);
            const float mh = half_max<n>(v);
            const float m_tile = fmaxf(mh, __shfl_xor_sync(0xffffffff, mh, 16)) * scale_log2;
            float acc_scale = 1.0f;
            if (m_tile > row_max + MAX_SLACK) {
                acc_scale = exp2f(row_max - m_tile);
                row_max = m_tile;
            }
            const bool rescale = __any_sync(0xffffffff, acc_scale < 1.0f);
            const float bias = P_OFFSET - row_max;
            uint32_t w[n / 4];
            float sc[CHAINS] = {};
            #pragma unroll
            for (int k = 0; k < n; k += 4) {
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    v[k + j] = exp2f(fmaf(v[k + j], scale_log2, bias));
                    sc[(k + j) % CHAINS] += v[k + j];
                }
                w[k / 4] = e4m3x4(v[k], v[k + 1], v[k + 2], v[k + 3]);
            }
            float sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < CHAINS; c++) sum += sc[c];
            row_sum = row_sum * acc_scale + sum;
            slot_wait(s, i);
            st16x2_8<8>(w, p_addr);
            mk::tensor_store_wait();
            if (rescale) {
                mk::wait(sem(s, SEM_PV_DONE + (i - 1) % STAGES), ((i - 1) / STAGES) & 1);
                asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");
                scale_o(s.tensor_alloc.template allocate<o_tt_t>(O_COL).addr + lane_base, acc_scale);
            }
            asm volatile("{tcgen05.fence::before_thread_sync;}" ::: "memory");
            __syncwarp();
            if (mk::laneid() == 0) mk::arrive(sem(s, SEM_P_RDY + b));
        }

        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const auto &instruction = s.instruction();
            const int layer = instruction.indices[2];
            const int w = mk::warpgroup::groupid();
            const int tiles = num_tiles(g);
            const int P = prefix_len(g);
            const float *sc = g.template gls<SRC_S>().raw_ptr + 2 * layer;
            const float scale_log2 = sc[0] * 1.4426950408889634f, out_scale = sc[1];

            const int half = mk::laneid() / 16;
            const int row = 32 * mk::warpgroup::warpid() + 16 * w + mk::laneid() % 16;
            const uint32_t lane_base = (32 * mk::warpgroup::warpid() + 16 * w) << 16;
            float row_max = mk::neg_infinity();
            float row_sum = 0.0f;
            {
                float va[Nb / 2], vb[Nb / 2];
                head_t h;

                static_assert(sizeof(kv_st_t) + Config::NUM_CONSUMER_WARPS * 128 <= Config::PAGE_SIZE && Config::DYNAMIC_SHARED_MEMORY_ALIGN % 128 == 0);
                const uint32_t x = (uint32_t)__cvta_generic_to_shared(&v_st(s, 0)) + sizeof(kv_st_t) + 128 * mk::warpid() + 4 * mk::laneid();
                mk::wait(sem(s, SEM_S_ARR + 0), 0);
                asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");
                load_s<Nb / 2>(va, s.tensor_alloc.template allocate<s_tt_t>(s_col(0)).addr + lane_base);
                held(s);
                mask<Nb / 2>(va, P - half * (Nb / 2));
                const float ma = half_max<Nb / 2>(va);
                head(0, ma, __shfl_xor_sync(0xffffffff, ma, 16), scale_log2, row_max, h);
                const int last = tiles - 2;
                for (int i = 0;; i += 2) {
                    if (i == last) { ptile<false>(s, i, P, half, lane_base, x, scale_log2, va, vb, h, row_max, row_sum); break; }
                    ptile<true>(s, i, P, half, lane_base, x, scale_log2, va, vb, h, row_max, row_sum);
                    if (i + 1 == last) { ptile<false>(s, i + 1, P, half, lane_base, x, scale_log2, vb, va, h, row_max, row_sum); break; }
                    ptile<true>(s, i + 1, P, half, lane_base, x, scale_log2, vb, va, h, row_max, row_sum);
                }
            }
            {
                const int i = tiles - 1;
                mk::wait(sem(s, SEM_S_ARR + i % STAGES), (i / STAGES) & 1);
                asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");
                own_tile(s, i, lane_base, scale_log2, row_max, row_sum);
            }
            mk::wait(sem(s, SEM_O_DONE), 0);
            asm volatile("{tcgen05.fence::after_thread_sync;}" ::: "memory");

            const float l = row_sum + __shfl_xor_sync(0xffffffff, row_sum, 16);
            const float f = (l > 0.0f ? __frcp_rn(l) : 0.0f) * V_SCALE;
            const uint32_t o_addr = s.tensor_alloc.template allocate<o_tt_t>(O_COL).addr + lane_base;
            q_st_t &o_st = out_st(s);
            const uint32_t row_base = __cvta_generic_to_shared(&o_st.data[0]) + row * Db + half * (Db / 2);
            #pragma unroll 1
            for (int cc = 0; cc < Db / 2; cc += 32) {
                float x[32];
                ld16x2_32<Db / 2>(x, o_addr + cc);
                mk::tensor_load_wait();
                #pragma unroll
                for (int q = 0; q < 2; q++) {
                    uint32_t wd[4];
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int base_e = 16 * q + 4 * j;
                        const float2 y01 = __half22float2(__floats2half2_rn(x[base_e] * f, x[base_e + 1] * f));
                        const float2 y23 = __half22float2(__floats2half2_rn(x[base_e + 2] * f, x[base_e + 3] * f));
                        wd[j] = e4m3x4(y01.x * out_scale, y01.y * out_scale, y23.x * out_scale, y23.y * out_scale);
                    }
                    uint32_t a = row_base + cc + q * 16;
                    a ^= ((a & 0x380) >> 7) << 4;
                    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(wd[0]), "r"(wd[1]), "r"(wd[2]), "r"(wd[3]));
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("{tcgen05.fence::before_thread_sync;}" ::: "memory");
            consumer_group::sync(4);
            if (consumer_group::elect_leader()) {
                s.tensor_finish();
                mk::arrive(sem(s, SEM_OUT));
            }
        }
    };

    struct storer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const auto &instruction = s.instruction();
            const int c = instruction.indices[0], kvh = instruction.indices[1], layer = instruction.indices[2];
            auto &vc_gl = g.template gls<SRC_VC>();
            auto &ov_gl = g.template gls<SRC_OV>();
            const int tiles = num_tiles(g);
            if (!mk::warp::elect_leader()) return;
            auto load_v = [&](int j) {
                const int st = j % STAGES;
                if (j < STAGES) s.page_wait(s.lid_to_pid(v_lid(st)));
                else            mk::wait(sem(s, SEM_PV_DONE + st), ((j / STAGES) - 1) & 1);
                if (j == tiles - 1) {
                    mk::tma::expect_bytes(sem(s, SEM_V_ARR + st), sizeof(own_st_t));
                    mk::tma::load_async(v_own(s, st), ov_gl, {layer, kvh, c, 0}, sem(s, SEM_V_ARR + st));
                } else {
                    mk::tma::expect_bytes(sem(s, SEM_V_ARR + st), sizeof(kv_st_t));
                    mk::tma::load_async(v_st(s, st), vc_gl, {layer, kvh, j, 0}, sem(s, SEM_V_ARR + st));
                }
            };
            const int early = min(STAGES, tiles - 1);
            #pragma unroll 1
            for (int j = min(LOADER_V, early); j < tiles - 1; j++) load_v(j);
            single_input_barrier_wait(g, instruction, 1);
            load_v(tiles - 1);
            #pragma unroll 1
            for (int j = tiles; j < tiles + STAGES; j++) {
                const int st = j % STAGES;
                if (j >= STAGES) mk::wait(sem(s, SEM_PV_DONE + st), ((j / STAGES) - 1) & 1);
                else             s.page_wait(s.lid_to_pid(v_lid(st)));
                if (st != 0) s.page_finish(s.lid_to_pid(v_lid(st)));
            }

            all_reuse_barrier_wait<Config>(g, instruction);
            mk::wait(sem(s, SEM_OUT), 0);
            auto &o_gl = g.template gls<DST_O>();
            #pragma unroll
            for (int j = 0; j < 2; j++) mk::tma::store_async(o_gl, box(out_st(s), j), {0, 0, c, 2 * kvh + j});
            mk::tma::store_async_read_wait();
            s.page_finish(s.lid_to_pid(v_lid(0)));
            mk::tma::store_async_wait();
            all_barrier_arrive<Config>(g, instruction);
        }
    };
};

}
