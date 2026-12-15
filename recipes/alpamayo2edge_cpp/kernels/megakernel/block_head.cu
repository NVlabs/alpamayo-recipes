// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// block_head.cu: a megakernel, one persistent CUDA kernel for a whole stage, for DRIVE AGX Thor (20 SMs).
//
// The head over a verify block: the 16 best logits of each of the block's 32 rows and their tokens, over the head's
// E4M3 matrix. An instruction per SM takes 128-token blocks of the matrix as its SM gets free and keeps each row's 16
// best of them, so the launch reads the matrix and writes 20 x 32 x 16 candidates (`top`, as keys); no logit is written.
// A logit is the same bits as the head kernel's (kernels/decode/head.cu).
//
// One block per SM stays for the whole launch and runs its queue of instructions: an instruction is one tile of one of
// the operations above, and it waits on barrier counters for the instructions that write what it reads. The launch is
// 20 instructions on 0 barriers.
//
//     int prepare_megakernel_block_head()                                    once, before the first launch
//     int launch_megakernel_block_head(void* const* tensors, void* stream)   0, or a CUDA error code
//
// tensors: the device addresses of these tensors, each contiguous, in this order (name, element type, shape):
//
//     0  x8      E4M3         [32, 2048]
//     1  head    E4M3         [135168, 2048]
//     2  s_head  fp32         [1]
//     3  count   int32        [1]
//     4  taken   int32        [16]
//     5  top     64-bit keys  [20, 32, 16]
//
// Build: the recipe's Makefile compiles this file into the engine's library with
//
//     nvcc -c -Xcompiler=-fPIC -O3 -std=c++20 --use_fast_math --extended-lambda --expt-relaxed-constexpr -DNDEBUG
//          -diag-suppress=177,2361 -gencode=arch=compute_110a,code=sm_110a -I kernels/megakernel block_head.cu
//
// This file is generated and is not edited by hand; its code carries no comments. It holds the program, in two parts:
//   1. its configuration, the kernel's argument and the dispatch from an instruction's code to its type, as MegaKittens
//      generated them;
//   2. the SMs' instruction queues and the launch (host).
// The code that the program runs is in headers beside this file, which the megakernel sources share: the persistent
// kernel in megakernel_runtime.cuh and the instruction types in itypes/noop.cuh, a2e_fp8_draft/head.cuh,
// a2e_fp8_verify/attention.cuh and a2e_fp8_verify/verify.cuh. They name PTX instructions and CUDA facilities through
// megakernel_primitives.cuh (namespace mk), and nothing else is included besides the CUDA toolkit's headers. The
// headers' code is in namespace megakernel and this program's in namespace megakernel_block_head: every megakernel
// source defines MKConfig, MKGlobals and the dispatch for its own program, and the engine's library holds all of them.
//
// Part 1 is adapted from the code that MegaKittens (github.com/HazyResearch/Megakernels, branch mk-v2-llama, commit
// ebf5bc0bebada6708d9ade080389898d863d7890) generates for a program in megakittens/dispatcher.py. The recipe's NOTICE
// file gives MegaKittens' license terms.

#include "megakernel_runtime.cuh"
#include "itypes/noop.cuh"
#include "a2e_fp8_draft/head.cuh"

// ---------------------------------------------------------------------------------------------------------------------
// 1. The program.

namespace megakernel_block_head {

using namespace megakernel;

struct MKConfig : default_config {
    static constexpr int CLUSTER_SIZE = 1;
    static constexpr bool CONTROLLER_INPUT_WAIT = true;
    static constexpr bool BARRIER_RELEASE_ONCE = true;
};

struct MKGlobals {
    mk::gl<int, 1, -1, -1, -1> instructions;
    mk::gl<int, 1, 1, -1, -1> barriers;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 32, 128>> tensor_0;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 128, 128>> tensor_1;
    mk::gl<float, -1, -1, -1, -1> tensor_2;
    mk::gl<int, -1, -1, -1, -1> tensor_3;
    mk::gl<int, -1, -1, -1, -1> tensor_4;
    mk::gl<double, -1, -1, -1, -1> tensor_5;
    template <int I> __device__ __forceinline__ auto& gls() const {
        if constexpr (I == 0) return tensor_0;
        else if constexpr (I == 1) return tensor_1;
        else if constexpr (I == 2) return tensor_2;
        else if constexpr (I == 3) return tensor_3;
        else if constexpr (I == 4) return tensor_4;
        else if constexpr (I == 5) return tensor_5;
    }
};

template <WorkerType worker_type, typename T, typename Config, typename Globals, typename... Args>
__device__ __forceinline__ static T dispatch_instruction(const int icode, Args &...args) {
    int ic = icode;
    if (ic == 0) return megakernel::dispatch_instruction<Noop<MKConfig, MKGlobals>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 1) return megakernel::dispatch_instruction<A2eFdHead<MKConfig, MKGlobals, 0,1,2,3,4,5,5>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    asm volatile("{trap;\n}");
    return T();
}

}

// ---------------------------------------------------------------------------------------------------------------------
// 2. The SMs' instruction queues and the launch (host).

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstring>

namespace {

using megakernel::instruction_t;
using megakernel_block_head::MKConfig;
using megakernel_block_head::MKGlobals;

constexpr int SMS = 20;
constexpr int WAVES = 1;
constexpr int TENSORS = 6;
constexpr int BARRIERS = 0;
static_assert(MKConfig::NUM_THREADS == 384 && MKConfig::DYNAMIC_SHARED_MEMORY == 230400);

const int ARGUMENT[TENSORS] = {0, 1, 2, 3, 4, 5};
struct address_t { size_t offset; int slot; };
struct dim_t { size_t offset; size_t value; };
struct map_t {
    size_t offset;
    int slot;
    CUtensorMapDataType type;
    int rank;
    cuuint64_t shape[5], stride[4];
    cuuint32_t box[5];
    CUtensorMapSwizzle swizzle;
};
template <typename Maps, int j> constexpr size_t descriptor() {
    if constexpr (j == 0) return 0;
    else return offsetof(Maps, more) + descriptor<decltype(Maps::more), j - 1>();
}
#define AT(member) offsetof(MKGlobals, member)
#define DIM(member, dim) (AT(member) + offsetof(decltype(MKGlobals::member), dim##_))
#define MAP(member, j) (AT(member) + offsetof(decltype(MKGlobals::member), maps) + descriptor<decltype(decltype(MKGlobals::member)::maps), j>())
const address_t ADDRESSES[] = {
    {AT(instructions), 0}, {AT(barriers), 1}, {AT(tensor_0), 2}, {AT(tensor_1), 3}, {AT(tensor_2), 4}, {AT(tensor_3), 5}, {AT(tensor_4), 6}, {AT(tensor_5), 7}
};
const dim_t DIMS[] = {
    {DIM(instructions, depth), 1}, {DIM(instructions, rows), 20}, {DIM(instructions, cols), 64}, {DIM(barriers, rows), 1},
    {DIM(barriers, cols), 1}, {DIM(tensor_0, batch), 1}, {DIM(tensor_0, depth), 1}, {DIM(tensor_0, rows), 32},
    {DIM(tensor_0, cols), 2048}, {DIM(tensor_1, batch), 1}, {DIM(tensor_1, depth), 1}, {DIM(tensor_1, rows), 135168},
    {DIM(tensor_1, cols), 2048}, {DIM(tensor_2, batch), 1}, {DIM(tensor_2, depth), 1}, {DIM(tensor_2, rows), 1},
    {DIM(tensor_2, cols), 1}, {DIM(tensor_3, batch), 1}, {DIM(tensor_3, depth), 1}, {DIM(tensor_3, rows), 1},
    {DIM(tensor_3, cols), 1}, {DIM(tensor_4, batch), 1}, {DIM(tensor_4, depth), 1}, {DIM(tensor_4, rows), 1},
    {DIM(tensor_4, cols), 16}, {DIM(tensor_5, batch), 1}, {DIM(tensor_5, depth), 20}, {DIM(tensor_5, rows), 32},
    {DIM(tensor_5, cols), 16}
};
const map_t MAPS[] = {
    {MAP(tensor_0, 0), 2, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 32, 16, 1, 1}, {2048, 128, 65536, 65536}, {128, 32, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_1, 0), 3, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 135168, 16, 1, 1}, {2048, 128, 276824064, 276824064}, {128, 128, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B}
};
#undef AT
#undef DIM
#undef MAP

const instruction_t QUEUES[WAVES][SMS] = {
    {
        {1, {0, 1, 2, 3, 4, 5}, {5}, {}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {1}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {2}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {3}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {4}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {5}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {6}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {7}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {8}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {9}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {10}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {11}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {12}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {13}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {14}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {15}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {16}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {17}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {18}, {}, {}, 0, 0, 0, 0, {}},
        {1, {0, 1, 2, 3, 4, 5}, {5}, {19}, {}, {}, 0, 0, 0, 0, {}},
    },
};

struct {
    instruction_t* queues = nullptr;
    int* barriers = nullptr;
    bool packed = false;
    void* packed_for[TENSORS];
    alignas(MKGlobals) unsigned char globals[sizeof(MKGlobals)];
} state;

__global__ void zero(int* __restrict__ counters, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) counters[i] = 0;
}

int prepare() {
    if (state.queues) return 0;
    int device = 0, sms = 0;
    if (cudaError_t e = cudaGetDevice(&device)) return e;
    if (cudaError_t e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device)) return e;
    if (sms != SMS) return cudaErrorInvalidConfiguration;
    instruction_t* queues = nullptr;
    int* barriers = nullptr;
    cudaError_t e = cudaMalloc(&queues, sizeof QUEUES);
    if (!e) e = cudaMemcpy(queues, QUEUES, sizeof QUEUES, cudaMemcpyHostToDevice);
    if (!e) e = cudaMalloc(&barriers, sizeof(int) * (BARRIERS ? BARRIERS : 1));
    if (!e) e = cudaFuncSetAttribute(megakernel::kernel<MKConfig, MKGlobals>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     MKConfig::DYNAMIC_SHARED_MEMORY);
    if (e) {
        cudaFree(queues);
        cudaFree(barriers);
        return e;
    }
    state.queues = queues;
    state.barriers = barriers;
    return 0;
}

int pack(void* const* tensors) {
    state.packed = false;
    void* slots[2 + TENSORS] = {state.queues, state.barriers};
    for (int i = 0; i < TENSORS; i++) slots[2 + i] = tensors[ARGUMENT[i]];
    std::memset(state.globals, 0, sizeof state.globals);
    for (const address_t& a : ADDRESSES) std::memcpy(state.globals + a.offset, &slots[a.slot], sizeof(void*));
    for (const dim_t& d : DIMS) std::memcpy(state.globals + d.offset, &d.value, sizeof d.value);
    const cuuint32_t steps[5] = {1, 1, 1, 1, 1};
    for (const map_t& m : MAPS)
        if (CUresult e = cuTensorMapEncodeTiled(reinterpret_cast<CUtensorMap*>(state.globals + m.offset), m.type, m.rank, slots[m.slot], m.shape, m.stride,
                                                m.box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, m.swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)) return e;
    std::memcpy(state.packed_for, tensors, sizeof state.packed_for);
    state.packed = true;
    return 0;
}

}

extern "C" int prepare_megakernel_block_head() { return prepare(); }

extern "C" int launch_megakernel_block_head(void* const* tensors, void* stream) {
    if (int e = prepare()) return e;
    if (!state.packed || std::memcmp(state.packed_for, tensors, sizeof state.packed_for))
        if (int e = pack(tensors)) return e;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (BARRIERS > 0) {
        zero<<<(BARRIERS + 255) / 256, 256, 0, s>>>(state.barriers, BARRIERS);
        if (cudaError_t e = cudaGetLastError()) return e;
    }
    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config = {};
    config.gridDim = SMS;
    config.blockDim = MKConfig::NUM_THREADS;
    config.dynamicSmemBytes = MKConfig::DYNAMIC_SHARED_MEMORY;
    config.stream = s;
    config.attrs = attribute;
    config.numAttrs = 1;
    void* arguments[1] = {state.globals};
    return cudaLaunchKernelExC(&config, (const void*)megakernel::kernel<MKConfig, MKGlobals>, arguments);
}
