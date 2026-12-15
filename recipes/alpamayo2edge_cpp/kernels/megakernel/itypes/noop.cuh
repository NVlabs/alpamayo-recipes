// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2025 HazyResearch
// SPDX-License-Identifier: Apache-2.0 AND MIT

// itypes/noop.cuh: the instruction type that does nothing (Noop): an SM's queue that is shorter than the longest ends
// with it.
//
// Modified from MegaKittens (github.com/HazyResearch/Megakernels, branch mk-v2-llama, commit
// ebf5bc0bebada6708d9ade080389898d863d7890): csrc/itypes/noop.cuh, with changes for DRIVE AGX Thor. The MegaKittens
// code in this file is under MegaKittens' MIT License, whose terms the recipe's NOTICE file gives.
//
// This file is generated and is not edited by hand; its code carries no comments. Its code is in namespace
// megakernel and names PTX instructions and CUDA facilities through megakernel_primitives.cuh (namespace mk).
#pragma once

#include "megakernel_runtime.cuh"
#include "megakernel_primitives.cuh"

namespace megakernel {

template <typename Config, typename Globals>
struct Noop {
    struct controller {
        __device__ __forceinline__ static int lid_release_order(const Globals &g, state_t<Config> &s, int query) {
            return query;
        }
        __device__ __forceinline__ static int init_semaphores(const Globals &g, state_t<Config> &s) {
            return 0;
        }
    };

    struct loader {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            if (mk::laneid() < Config::NUM_PAGES) {
                int pid = s.lid_to_pid(mk::laneid());
                s.page_wait(pid);
                s.page_finish(pid);
            }
        }
    };

    struct launcher {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {
            s.tensor_wait();
            if (mk::warp::elect_leader()) s.tensor_finish();
        }
    };

    struct consumer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {}
    };

    struct storer {
        __device__ __forceinline__ static void run(const Globals &g, state_t<Config> &s) {}
    };
};

}
