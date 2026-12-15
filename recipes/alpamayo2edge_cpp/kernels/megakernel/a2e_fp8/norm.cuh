// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// a2e_fp8/norm.cuh: the action head's RMSNorm (A2eFp8Norm): the fp16 residual rows to E4M3 codes for the next
// projection, 32 rows an instruction.
//
// This file is generated and is not edited by hand; its code carries no comments. Its code is in namespace
// megakernel and names PTX instructions and CUDA facilities through megakernel_primitives.cuh (namespace mk).
#pragma once

#include "megakernel_runtime.cuh"
#include "megakernel_primitives.cuh"
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace megakernel {

template <typename Config, typename Globals, int SRC_R, int SRC_G, int SRC_S, int SRC_OUT, int DST_OUT>
struct A2eFp8Norm {
    static constexpr int ROWS = 32;
    static constexpr int WIDTH = 512;
    static constexpr int ROWS_PER_WARP = ROWS / Config::NUM_CONSUMER_WARPS;

    struct controller {
        __device__ __forceinline__ static int lid_release_order(const Globals &g, state_t<Config> &s, int query) { return query; }
        __device__ __forceinline__ static int init_semaphores(const Globals &g, state_t<Config> &s) { return 0; }
    };

    struct loader {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (mk::warp::elect_leader()) {
                #pragma unroll
                for (int i = 0; i < Config::NUM_PAGES; i++) {
                    s.page_wait(s.lid_to_pid(i));
                    s.page_finish(s.lid_to_pid(i));
                }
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

    struct consumer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            const auto &instruction = s.instruction();
            const int row0 = instruction.indices[0] * ROWS;
            const int layer = instruction.indices[1];
            const int lane = mk::laneid();
            const uint4 *r4 = reinterpret_cast<const uint4 *>(g.template gls<SRC_R>().raw_ptr);
            const uint4 *g4 = reinterpret_cast<const uint4 *>(g.template gls<SRC_G>().raw_ptr + layer * WIDTH);
            uint4 *out4 = reinterpret_cast<uint4 *>(g.template gls<DST_OUT>().raw_ptr);

            const uint4 w0 = g4[2 * lane], w1 = g4[2 * lane + 1];
            const float scale = g.template gls<SRC_S>().raw_ptr[layer];
            if (mk::warpid() == 0 && mk::warp::elect_leader()) {
                all_input_barrier_wait<Config>(g, instruction);
                all_reuse_barrier_wait<Config>(g, instruction);
            }
            mk::group<Config::NUM_CONSUMER_WARPS>::sync(4);
            const int first_row = row0 + mk::warpid() * ROWS_PER_WARP;
            uint4 x[ROWS_PER_WARP][2];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; r++) {
                x[r][0] = __ldcg(&r4[(first_row + r) * (WIDTH / 8) + 2 * lane]);
                x[r][1] = __ldcg(&r4[(first_row + r) * (WIDTH / 8) + 2 * lane + 1]);
            }
            const half2 *wh2_0 = reinterpret_cast<const half2 *>(&w0), *wh2_1 = reinterpret_cast<const half2 *>(&w1);
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; r++) {
                const half2 *xh2_0 = reinterpret_cast<const half2 *>(&x[r][0]), *xh2_1 = reinterpret_cast<const half2 *>(&x[r][1]);
                float v[16], ss = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const float2 f2 = __half22float2(i < 4 ? xh2_0[i] : xh2_1[i - 4]);
                    v[2 * i] = f2.x;
                    v[2 * i + 1] = f2.y;
                    ss = fmaf(f2.x, f2.x, ss);
                    ss = fmaf(f2.y, f2.y, ss);
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
                const float rrms = rsqrtf(ss * (1.0f / WIDTH) + 1e-5f);
                alignas(16) uint16_t codes2[8];
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    const half2 n2 = __hmul2(__floats2half2_rn(v[2 * i] * rrms, v[2 * i + 1] * rrms), i < 4 ? wh2_0[i] : wh2_1[i - 4]);
                    const float2 y2 = __half22float2(n2);
                    codes2[i] = __nv_cvt_float2_to_fp8x2(make_float2(y2.x * scale, y2.y * scale), __NV_SATFINITE, __NV_E4M3);
                }
                out4[(first_row + r) * (WIDTH / 16) + lane] = *reinterpret_cast<const uint4 *>(codes2);
            }
            mk::group<Config::NUM_CONSUMER_WARPS>::sync(4);
            if (mk::warpid() == 0 && mk::warp::elect_leader()) {
                all_barrier_arrive<Config>(g, instruction);
            }
        }
    };

    struct storer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) { }
    };
};

}
