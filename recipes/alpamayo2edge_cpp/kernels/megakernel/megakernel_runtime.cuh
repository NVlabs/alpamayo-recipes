// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2025 HazyResearch
// SPDX-License-Identifier: Apache-2.0 AND MIT

// megakernel_runtime.cuh: the persistent kernel that every megakernel source beside this file launches: the loops of
// its controller, loader, launcher, consumers and storer, the barrier waits between instructions, and the dispatch of
// an instruction's parts to its type.
//
// Modified from MegaKittens (github.com/HazyResearch/Megakernels, branch mk-v2-llama, commit
// ebf5bc0bebada6708d9ade080389898d863d7890): csrc/megakittens.cuh, csrc/schema.cuh, csrc/utils.cuh, csrc/controller.cuh
// and csrc/workers.cuh, inlined into one file, with changes for DRIVE AGX Thor. The MegaKittens code in this file is
// under MegaKittens' MIT License, whose terms the recipe's NOTICE file gives.
//
// This file is generated and is not edited by hand; its code carries no comments. Its code is in namespace
// megakernel and names PTX instructions and CUDA facilities through megakernel_primitives.cuh (namespace mk).
#pragma once

#include "megakernel_primitives.cuh"

namespace megakernel {

enum WorkerType {
    page_manager = 0,
    semaphore_manager = 1,
    loader = 2,
    launcher = 3,
    consumer = 4,
    storer = 5,
    late_inputs = 6
};

template <typename IType>
concept MegakernelIType = requires {
    typename IType::controller;
    typename IType::loader;
    typename IType::launcher;
    typename IType::consumer;
    typename IType::storer;
};

struct instruction_t {
    static constexpr int MAX_SRC_TENSORS = 16;
    static constexpr int MAX_DST_TENSORS = 8;
    static constexpr int MAX_INDICES = 16;
    static constexpr int MAX_SRC_BARRIERS = 16;
    static constexpr int MAX_DST_BARRIERS = 8;

    int icode;
    uint8_t src_tensors[MAX_SRC_TENSORS];
    uint8_t dst_tensors[MAX_DST_TENSORS];
    int indices[MAX_INDICES];
    uint32_t src_barriers[MAX_SRC_BARRIERS];
    int src_barrier_targets[MAX_SRC_BARRIERS];
    uint8_t num_src_input_barriers;
    uint8_t num_src_reuse_barriers;
    uint8_t num_dst_input_barriers;
    uint8_t num_dst_reuse_barriers;
    uint32_t dst_barriers[MAX_DST_BARRIERS];
};
static_assert(sizeof(instruction_t) == 256);

struct default_config {
    static constexpr bool GLOBAL_WORK_QUEUE = false;

    static constexpr bool CONTROLLER_INPUT_WAIT = false;

    static constexpr bool BARRIER_RELEASE_ONCE = false;

    static constexpr int INSTRUCTION_PIPE_STAGES = 2;
    static constexpr int CLUSTER_SIZE = 1;
    static constexpr int MIN_BLOCKS_PER_SM = 1;
    static_assert(INSTRUCTION_PIPE_STAGES == 2 && MIN_BLOCKS_PER_SM == 1);
    static_assert(CLUSTER_SIZE == 1);

    static constexpr int NUM_CONSUMER_WARPS = 8;
    static constexpr int NUM_WARPS = 4 + NUM_CONSUMER_WARPS;
    static constexpr int NUM_THREADS = NUM_WARPS * mk::WARP_THREADS;
    static constexpr int CONSUMER_REGISTERS = 224;
    static constexpr int NON_CONSUMER_REGISTERS = 56;

    static constexpr int DYNAMIC_SEMAPHORES = 32;
    static_assert(DYNAMIC_SEMAPHORES <= 32);

    static constexpr int PAGE_SIZE = 32768;
    static constexpr int STATIC_SHARED_MEMORY_BASE = 512 + INSTRUCTION_PIPE_STAGES*(sizeof(instruction_t) + 128 + DYNAMIC_SEMAPHORES*8);
    static constexpr int DYNAMIC_SHARED_MEMORY_ALIGN = 1024;
    static constexpr int NUM_PAGES = (mk::MAX_SHARED_MEMORY - STATIC_SHARED_MEMORY_BASE - DYNAMIC_SHARED_MEMORY_ALIGN) / PAGE_SIZE;
    static_assert(NUM_PAGES >= 1 && NUM_PAGES <= 32);
    static constexpr int DYNAMIC_SHARED_MEMORY = NUM_PAGES * PAGE_SIZE + DYNAMIC_SHARED_MEMORY_ALIGN;
    static constexpr int SCRATCH_BYTES = (mk::MAX_SHARED_MEMORY - STATIC_SHARED_MEMORY_BASE - DYNAMIC_SHARED_MEMORY) / INSTRUCTION_PIPE_STAGES;
    static constexpr int STATIC_SHARED_MEMORY = STATIC_SHARED_MEMORY_BASE + INSTRUCTION_PIPE_STAGES*SCRATCH_BYTES;

    static constexpr int SPIN_LOOP_SLEEP_NS = 20;
};

template <typename Config>
struct __align__(128) instruction_state_t {
    instruction_t instruction;
    int pid_order[Config::NUM_PAGES];
    int _padding[((Config::NUM_PAGES + 31) & ~31) - Config::NUM_PAGES];
    mk::semaphore semaphores[Config::DYNAMIC_SEMAPHORES];
    int scratch[Config::SCRATCH_BYTES/sizeof(int)];
};

template <typename Config>
struct page_t {
    int data[Config::PAGE_SIZE/sizeof(int)];
    __device__ __forceinline__ void *ptr(int byte_offset = 0) {
        return reinterpret_cast<void *>(reinterpret_cast<uint64_t>(&data[0])+byte_offset);
    }
    __device__ __forceinline__ const void *ptr(int byte_offset = 0) const {
        return reinterpret_cast<const void *>(reinterpret_cast<uint64_t>(&data[0])+byte_offset);
    }
    template <typename T>
    __device__ __forceinline__ T &as(int byte_offset = 0) {
        static_assert(sizeof(T) <= Config::PAGE_SIZE, "T exceeds page size");
        return *reinterpret_cast<T*>(reinterpret_cast<uint64_t>(&data[0]) + byte_offset);
    }
    template <typename T>
    __device__ __forceinline__ const T &as(int byte_offset = 0) const {
        static_assert(sizeof(T) <= Config::PAGE_SIZE, "T exceeds page size");
        return *reinterpret_cast<const T*>(reinterpret_cast<uint64_t>(&data[0]) + byte_offset);
    }
};

template <typename Config>
struct state_t {
    uint32_t iter;
    uint32_t stage;

    mk::clc::handle (&clc_handle)[Config::INSTRUCTION_PIPE_STAGES];
    mk::semaphore (&clc_arrived)[Config::INSTRUCTION_PIPE_STAGES];

    instruction_state_t<Config> (&instruction_states)[Config::INSTRUCTION_PIPE_STAGES];
    mk::semaphore (&instruction_arrived)[Config::INSTRUCTION_PIPE_STAGES];
    mk::semaphore (&instruction_finished)[Config::INSTRUCTION_PIPE_STAGES];

    page_t<Config> (&pages)[Config::NUM_PAGES];
    mk::semaphore (&page_finished)[Config::NUM_PAGES];

    mk::semaphore &tensor_finished;
    mk::tensor_allocator<1, Config::CLUSTER_SIZE> &tensor_alloc;

    mk::semaphore (&tmem_half)[2];

    __device__ __forceinline__ const instruction_t &instruction() const {
        return instruction_states[stage].instruction;
    }
    __device__ __forceinline__ const int (&pid_order() const)[Config::NUM_PAGES] {
        return instruction_states[stage].pid_order;
    }
    __device__ __forceinline__ mk::semaphore (&semaphores())[Config::DYNAMIC_SEMAPHORES] {
        return instruction_states[stage].semaphores;
    }
    __device__ __forceinline__ const mk::semaphore (&semaphores() const)[Config::DYNAMIC_SEMAPHORES] {
        return instruction_states[stage].semaphores;
    }
    __device__ __forceinline__ void *scratch() const {
        return reinterpret_cast<void *>(&instruction_states[stage].scratch[0]);
    }
    __device__ __forceinline__ int lid_to_pid(int lid) {
        return pid_order()[lid];
    }
    __device__ __forceinline__ void page_wait(int pid) {
        mk::wait(page_finished[pid], iter&0b1);
    }
    __device__ __forceinline__ void page_finish(int pid) {
        mk::arrive(page_finished[pid]);
    }

    __device__ __forceinline__ mk::semaphore &page_sem(int pid) {
        return page_finished[pid];
    }

    __device__ __forceinline__ void tensor_wait() {
        if constexpr (Config::CLUSTER_SIZE == 1) {
            mk::wait(tensor_finished, iter&0b1);
        } else {
            cta_wait(tensor_finished);
        }
    }
    __device__ __forceinline__ void tensor_finish() {
        if constexpr (Config::CLUSTER_SIZE == 1) {
            mk::arrive(tensor_finished);
        } else {
            #pragma unroll
            for (int cta = 0; cta < Config::CLUSTER_SIZE; cta++) cta_arrive(tensor_finished, cta);
        }
    }
    __device__ __forceinline__ void half_wait(int h) {
        cta_wait(tmem_half[h]);
    }
    __device__ __forceinline__ void half_release(int h) {
        cta_arrive(tmem_half[h], 0);
    }
    __device__ __forceinline__ void half_pass(int h) {
        half_wait(h);
        mk::arrive(tmem_half[h], Config::CLUSTER_SIZE);
    }

    __device__ __forceinline__ void cta_wait(mk::semaphore &sem) {
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sem));
        uint32_t done = 0;
        while (!done)
            asm volatile("{.reg .pred p;\n"
                         "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                         "selp.u32 %0, 1, 0, p;}" : "=r"(done) : "r"(addr), "r"(iter & 1) : "memory");
    }
    __device__ __forceinline__ void cta_arrive(mk::semaphore &sem, int cta) {
        const uint32_t local = static_cast<uint32_t>(__cvta_generic_to_shared(&sem));
        uint32_t remote;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"(cta));
        asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(remote) : "memory");
    }
};

}

namespace megakernel {

template <typename Op, typename... Args>
concept LateInputs = requires (Args &...args) { Op::controller::late_inputs(args...); };

#pragma nv_diag_suppress 940
template <MegakernelIType Op, WorkerType worker_type, typename T, typename... Args>
__device__ __forceinline__ static T dispatch_instruction(Args &...args) {
    if constexpr      (worker_type == WorkerType::page_manager)      return Op::controller::lid_release_order(args...);
    else if constexpr (worker_type == WorkerType::semaphore_manager) return Op::controller::init_semaphores(args...);
    else if constexpr (worker_type == WorkerType::loader)            return Op::loader::run(args...);
    else if constexpr (worker_type == WorkerType::launcher)          return Op::launcher::run(args...);
    else if constexpr (worker_type == WorkerType::consumer)          return Op::consumer::run(args...);
    else if constexpr (worker_type == WorkerType::storer)            return Op::storer::run(args...);
    else if constexpr (worker_type == WorkerType::late_inputs) {
        if constexpr (LateInputs<Op, Args...>) return T(Op::controller::late_inputs(args...));
        return T();
    }
    else static_assert(sizeof(T) == 9999, "Invalid WorkerType");
}

template <typename Config>
__device__ __forceinline__ static void nanosleep() {
    static_assert(Config::SPIN_LOOP_SLEEP_NS <= 1000000, "nanosleep duration exceeds 1ms");
    asm volatile("{nanosleep.u32 %0;}" :: "r"(Config::SPIN_LOOP_SLEEP_NS));
}

template <typename Config>
__device__ __forceinline__ void barrier_wait(int* barrier_addr, const int target) {
    int barrier_val;
    do {
        asm volatile("{ld.relaxed.gpu.global.u32 %0, [%1];}"
            : "=r"(barrier_val) : "l"(barrier_addr) : "memory");
    } while (barrier_val != target);
    asm volatile("{fence.acquire.gpu;}" ::: "memory");
}

template <typename Config>
__device__ __forceinline__ void barrier_arrive(int* barrier_addr, const int val) {
    asm volatile("{red.release.gpu.global.add.u32 [%0], %1;}"
        :: "l"(barrier_addr), "r"(val) : "memory");
}

template <typename Config, typename Globals>
__device__ __forceinline__ void barrier_range_wait(const Globals &g, const instruction_t &inst, int begin, int end) {
    constexpr int BATCH = 4;
    for (int b = begin; b < end; b += BATCH) {
        int vals[BATCH];
        #pragma unroll
        for (int i = 0; i < BATCH; i++)
            if (b + i < end)
                asm volatile("{ld.relaxed.gpu.global.u32 %0, [%1];}"
                    : "=r"(vals[i]) : "l"(&g.barriers.raw_ptr[inst.src_barriers[b + i]]) : "memory");
        #pragma unroll
        for (int i = 0; i < BATCH; i++) {
            if (b + i < end && vals[i] != inst.src_barrier_targets[b + i]) {
                int *addr = &g.barriers.raw_ptr[inst.src_barriers[b + i]];
                do {
                    asm volatile("{ld.relaxed.gpu.global.u32 %0, [%1];}" : "=r"(vals[i]) : "l"(addr) : "memory");
                } while (vals[i] != inst.src_barrier_targets[b + i]);
            }
        }
    }
    asm volatile("{fence.acquire.gpu;}" ::: "memory");
}

template <typename Config>
__device__ __forceinline__ mk::semaphore &controller_inputs_semaphore(const instruction_t &inst) {
    const auto &state = reinterpret_cast<const instruction_state_t<Config> &>(inst);
    return const_cast<mk::semaphore &>(state.semaphores[Config::DYNAMIC_SEMAPHORES - 1]);
}

template <typename Config, typename Globals>
__device__ __forceinline__ void all_input_barrier_wait(const Globals &g, const instruction_t &inst) {
    if constexpr (Config::CONTROLLER_INPUT_WAIT)
        mk::wait(controller_inputs_semaphore<Config>(inst), 0);
    else
        barrier_range_wait<Config>(g, inst, 0, inst.num_src_input_barriers);
}

template <typename Config, typename Globals>
__device__ __forceinline__ void all_reuse_barrier_wait(const Globals &g, const instruction_t &inst) {
    barrier_range_wait<Config>(g, inst, inst.num_src_input_barriers, inst.num_src_input_barriers + inst.num_src_reuse_barriers);
}

template <typename Config>
__device__ __forceinline__ void barrier_release_fence() {
    if constexpr (Config::BARRIER_RELEASE_ONCE)
        asm volatile("{fence.release.gpu;}" ::: "memory");
}

template <typename Config>
__device__ __forceinline__ void barrier_arrive_fenced(int* barrier_addr) {
    if constexpr (Config::BARRIER_RELEASE_ONCE)
        asm volatile("{red.relaxed.gpu.global.add.u32 [%0], %1;}" :: "l"(barrier_addr), "r"(1) : "memory");
    else
        barrier_arrive<Config>(barrier_addr, 1);
}

template <typename Config, typename Globals>
__device__ __forceinline__ void all_input_barrier_arrive(const Globals &g, const instruction_t &inst) {
    barrier_release_fence<Config>();
    for (int i = 0; i < inst.num_dst_input_barriers; i++)
        barrier_arrive_fenced<Config>(&g.barriers.raw_ptr[inst.dst_barriers[i]]);
}

template <typename Config, typename Globals>
__device__ __forceinline__ void all_reuse_barrier_arrive(const Globals &g, const instruction_t &inst) {
    barrier_release_fence<Config>();
    for (int i = inst.num_dst_input_barriers; i < inst.num_dst_input_barriers + inst.num_dst_reuse_barriers; i++)
        barrier_arrive_fenced<Config>(&g.barriers.raw_ptr[inst.dst_barriers[i]]);
}

template <typename Config, typename Globals>
__device__ __forceinline__ void all_barrier_arrive(const Globals &g, const instruction_t &inst) {
    barrier_release_fence<Config>();
    for (int i = 0; i < inst.num_dst_input_barriers + inst.num_dst_reuse_barriers; i++)
        barrier_arrive_fenced<Config>(&g.barriers.raw_ptr[inst.dst_barriers[i]]);
}

}

namespace megakernel {

template <typename Config, typename Globals>
__device__ __forceinline__ void controller_loop(const Globals &g, megakernel::state_t<Config> &s) {
    const int cta_rank = ::mk::cluster_ctarank();
    const int lane_id = ::mk::laneid();

    int num_semaphores[Config::INSTRUCTION_PIPE_STAGES];
    auto stage_count = [&](int stage) {
        int count = 0;
        #pragma unroll
        for (int i = 0; i < Config::INSTRUCTION_PIPE_STAGES; i++)
            if (i == stage) count = num_semaphores[i];
        return count;
    };
    auto set_stage_count = [&](int stage, int count) {
        #pragma unroll
        for (int i = 0; i < Config::INSTRUCTION_PIPE_STAGES; i++)
            if (i == stage) num_semaphores[i] = count;
    };
    int last_stage = -1;

    constexpr bool PER_SM_QUEUE = !Config::GLOBAL_WORK_QUEUE;

    for (s.iter = 0, s.stage = 0; true; ++s.iter) {
        int next0 = 0, next1 = 0;
        if constexpr (PER_SM_QUEUE) {
            if ((int)s.iter < g.instructions.depth()) {
                const int *src = &g.instructions[{(int)s.iter, (int)blockIdx.x, 0}];
                next0 = src[lane_id];
                next1 = src[lane_id + 32];
            }
        }

        if (s.iter >= Config::INSTRUCTION_PIPE_STAGES) {
            const int phasebit = ((s.iter - Config::INSTRUCTION_PIPE_STAGES) / Config::INSTRUCTION_PIPE_STAGES) & 0b1;
            mk::wait(s.instruction_finished[s.stage], phasebit);
            if (lane_id < stage_count(s.stage) || (Config::CONTROLLER_INPUT_WAIT && lane_id == Config::DYNAMIC_SEMAPHORES - 1))
                invalidate_semaphore(s.instruction_states[s.stage].semaphores[lane_id]);
            mk::warp::sync();
        }

        int *inst_src;
        if constexpr (Config::GLOBAL_WORK_QUEUE) {
            int instruction_index;
            if (s.iter == 0) {
                instruction_index = blockIdx.x;
            } else {
                const int phasebit = ((s.iter - 1) / Config::INSTRUCTION_PIPE_STAGES) & 0b1;
                if (mk::warp::elect_leader()) {
                    if (cta_rank == 0) mk::clc::schedule(s.clc_handle[s.stage], s.clc_arrived[s.stage]);
                    mk::tma::expect_bytes(s.clc_arrived[s.stage], sizeof(s.clc_handle[s.stage]));
                }
                mk::wait(s.clc_arrived[s.stage], phasebit);
                auto schedule = mk::clc::query(s.clc_handle[s.stage]);
                if (!schedule.success) instruction_index = 0x7FFFFFFF;
                else                   instruction_index = schedule.x + cta_rank;
            }
            if (instruction_index >= g.instructions.rows()) {
                if (mk::warp::elect_leader()) {
                    s.instruction_states[s.stage].instruction.icode = -1;
                    mk::tensor_commit<Config::CLUSTER_SIZE>(s.instruction_arrived[s.stage]);
                }
                break;
            }
            inst_src = &g.instructions[{instruction_index, 0}];
        } else {
            if ((int)s.iter >= g.instructions.depth()) {
                if (mk::warp::elect_leader()) {
                    s.instruction_states[s.stage].instruction.icode = -1;
                    mk::tensor_commit<Config::CLUSTER_SIZE>(s.instruction_arrived[s.stage]);
                }
                break;
            }
            inst_src = &g.instructions[{(int)s.iter, (int)blockIdx.x, 0}];
        }
        static_assert(sizeof(instruction_t)/sizeof(int) == 64);
        unsigned char *inst_bytes = reinterpret_cast<unsigned char*>(&s.instruction_states[s.stage].instruction);
        if constexpr (PER_SM_QUEUE) {
            memcpy(inst_bytes + size_t(lane_id + 0) * sizeof(int), &next0, sizeof(int));
            memcpy(inst_bytes + size_t(lane_id + 32) * sizeof(int), &next1, sizeof(int));
        } else {
            const int w0 = inst_src[lane_id + 0];
            const int w1 = inst_src[lane_id + 32];
            memcpy(inst_bytes + size_t(lane_id + 0) * sizeof(int), &w0, sizeof(int));
            memcpy(inst_bytes + size_t(lane_id + 32) * sizeof(int), &w1, sizeof(int));
        }
        mk::warp::sync();

        if (s.iter == 0) {
            if (lane_id < Config::NUM_PAGES)
                s.instruction_states[s.stage].pid_order[lane_id] = lane_id;
        } else {
            const int last_icode = s.instruction_states[last_stage].instruction.icode;
            if (lane_id < Config::NUM_PAGES) {
                const uint32_t current_stage = s.stage;
                s.stage = last_stage;
                const int lid = dispatch_instruction<WorkerType::page_manager, int, Config, Globals>(last_icode, g, s, lane_id);
                s.stage = current_stage;
                s.instruction_states[s.stage].pid_order[lane_id] = s.instruction_states[last_stage].pid_order[lid];
            }
        }

        const int icode = s.instruction_states[s.stage].instruction.icode;
        set_stage_count(s.stage, dispatch_instruction<WorkerType::semaphore_manager, int, Config, Globals>(icode, g, s));
        if constexpr (Config::CONTROLLER_INPUT_WAIT) {
            if (stage_count(s.stage) >= Config::DYNAMIC_SEMAPHORES) asm volatile("{trap;\n}");
            if (lane_id == 0) mk::init_semaphore(s.instruction_states[s.stage].semaphores[Config::DYNAMIC_SEMAPHORES - 1], 1);
        }
        asm volatile("{fence.proxy.async.shared::cta;\n}" ::: "memory");

        mk::warp::sync();
        if (mk::warp::elect_leader()) {
            const uint32_t local = static_cast<uint32_t>(__cvta_generic_to_shared(&s.instruction_arrived[s.stage]));
            #pragma unroll
            for (int cta = 0; cta < Config::CLUSTER_SIZE; cta++) {
                uint32_t remote;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"(cta));
                asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(remote) : "memory");
            }
        }

        if constexpr (Config::CONTROLLER_INPUT_WAIT) {
            const int late = dispatch_instruction<WorkerType::late_inputs, int, Config, Globals>(icode, g, s);
            if (mk::warp::elect_leader()) {
                const instruction_t &inst = s.instruction_states[s.stage].instruction;
                barrier_range_wait<Config>(g, inst, 0, inst.num_src_input_barriers - late);
                mk::arrive(s.instruction_states[s.stage].semaphores[Config::DYNAMIC_SEMAPHORES - 1]);
            }
            mk::warp::sync();
        }

        last_stage = s.stage;
        s.stage = mk::ring_advance<Config::INSTRUCTION_PIPE_STAGES>(s.stage);
    }
}

}

namespace megakernel {

#define MAKE_WORKER(name)                                                                        \
template <typename Config, typename Globals>                                                     \
__device__ __forceinline__ void name##_loop(const Globals &g, megakernel::state_t<Config> &s) { \
    for (s.iter = 0, s.stage = 0; true; ++s.iter) {                                              \
        const int phasebit = (s.iter / Config::INSTRUCTION_PIPE_STAGES) & 0b1;                   \
        mk::wait(s.instruction_arrived[s.stage], phasebit);                                 \
        const int icode = s.instruction_states[s.stage].instruction.icode;                       \
        if (icode == -1) break;                                                                  \
        dispatch_instruction<WorkerType::name, void, Config, Globals>(icode, g, s);              \
        mk::warp::sync();                                                                   \
        if (mk::warp::elect_leader())                                                       \
            mk::arrive(s.instruction_finished[s.stage]);                                    \
        s.stage = mk::ring_advance<Config::INSTRUCTION_PIPE_STAGES>(s.stage);               \
    }                                                                                            \
}

MAKE_WORKER(loader)
MAKE_WORKER(launcher)
MAKE_WORKER(consumer)
MAKE_WORKER(storer)

}

namespace megakernel {

template <typename Config, typename Globals>
__global__ __launch_bounds__(Config::NUM_THREADS, Config::MIN_BLOCKS_PER_SM)
void kernel(const __grid_constant__ Globals g) {
    static_assert(Config::CLUSTER_SIZE == 1, "this runtime supports only single-CTA launches");

    __shared__ alignas(128) instruction_state_t<Config> instruction_states[Config::INSTRUCTION_PIPE_STAGES];
    __shared__ mk::clc::handle clc_handle[Config::INSTRUCTION_PIPE_STAGES];
    __shared__ mk::semaphore clc_arrived[Config::INSTRUCTION_PIPE_STAGES];
    __shared__ mk::semaphore instruction_arrived[Config::INSTRUCTION_PIPE_STAGES];
    __shared__ mk::semaphore instruction_finished[Config::INSTRUCTION_PIPE_STAGES];
    __shared__ mk::semaphore page_finished[Config::NUM_PAGES];
    __shared__ mk::semaphore tensor_finished;
    __shared__ mk::semaphore tmem_half[2];
    extern __shared__ int __shm[];
    page_t<Config> (&pages)[Config::NUM_PAGES] = *reinterpret_cast<page_t<Config>(*)[Config::NUM_PAGES]>(
            reinterpret_cast<void *>(((uint64_t)&__shm[0] + 1023) & ~(uint64_t)1023));

    mk::tensor_allocator<1, Config::CLUSTER_SIZE> tensor_alloc;

    state_t<Config> s{0, 0, clc_handle, clc_arrived,
                      instruction_states, instruction_arrived, instruction_finished,
                      pages, page_finished, tensor_finished, tensor_alloc, tmem_half};

    if (threadIdx.x < Config::INSTRUCTION_PIPE_STAGES) {
        init_semaphore(instruction_arrived[threadIdx.x], Config::CLUSTER_SIZE);
    } else if (threadIdx.x < Config::INSTRUCTION_PIPE_STAGES*2) {
        init_semaphore(instruction_finished[threadIdx.x - Config::INSTRUCTION_PIPE_STAGES], Config::NUM_WARPS - 1);
    } else if (threadIdx.x < Config::INSTRUCTION_PIPE_STAGES*3) {
        init_semaphore(clc_arrived[threadIdx.x - Config::INSTRUCTION_PIPE_STAGES*2], 1);
    } else if (threadIdx.x < Config::INSTRUCTION_PIPE_STAGES*3 + Config::NUM_PAGES) {
        init_semaphore(page_finished[threadIdx.x - Config::INSTRUCTION_PIPE_STAGES*3], 1);
        arrive(page_finished[threadIdx.x - Config::INSTRUCTION_PIPE_STAGES*3], 1);
    } else if (threadIdx.x < Config::INSTRUCTION_PIPE_STAGES*3 + Config::NUM_PAGES + 1) {

        init_semaphore(tensor_finished, Config::CLUSTER_SIZE);
        arrive(tensor_finished, Config::CLUSTER_SIZE);
    } else if (threadIdx.x < Config::INSTRUCTION_PIPE_STAGES*3 + Config::NUM_PAGES + 3) {

        const int h = threadIdx.x - (Config::INSTRUCTION_PIPE_STAGES*3 + Config::NUM_PAGES + 1);
        init_semaphore(tmem_half[h], Config::CLUSTER_SIZE);
        arrive(tmem_half[h], Config::CLUSTER_SIZE);
    }
    if constexpr (Config::CLUSTER_SIZE > 1) mk::cluster::sync();
    else __syncthreads();
    mk::pdl::wait();

    if (mk::warpid() < Config::NUM_CONSUMER_WARPS) {
        mk::warpgroup::increase_registers<Config::CONSUMER_REGISTERS>();
        consumer_loop<Config, Globals>(g, s);
    } else {
        mk::warpgroup::decrease_registers<Config::NON_CONSUMER_REGISTERS>();
        switch (mk::warpgroup::warpid()) {
            case 0:
                controller_loop<Config, Globals>(g, s);
                break;
            case 1:
                loader_loop<Config, Globals>(g, s);
                break;
            case 2:
                launcher_loop<Config, Globals>(g, s);
                break;
            case 3:
                storer_loop<Config, Globals>(g, s);
                break;
            default:
                asm volatile("{trap;\n}");
        }
    }

    if constexpr (Config::CLUSTER_SIZE > 1) mk::cluster::sync();
    else __syncthreads();
}

}
