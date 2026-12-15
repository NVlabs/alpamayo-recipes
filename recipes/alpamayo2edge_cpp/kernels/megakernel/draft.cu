// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// draft.cu: a megakernel, one persistent CUDA kernel for a whole stage, for DRIVE AGX Thor (20 SMs).
//
// A draft: a block of the drafter (its layers, the language model's head over the block's rows, the choice of each
// row's candidates and the selector's walk), on the drafter's E4M3 weights and cache.
//
//     per layer (x: the fp32 residual stream of the block's 32 rows)
//       a   = norm(x)                           the first layer's norm also writes x: the anchor's embedding, then the mask's
//       c   = a @ conv^T                        the two convolutions' coefficients
//       a8  = conv_in(a, c)
//       q, k, v = qkv(a8)                       q with norm and RoPE; the block's k and v into the cache
//       o8  = attention(q, cache)
//       x  += conv_out(o(o8), c)
//       a   = norm(x);  c = a @ conv^T;  a8 = conv_in(a, c)
//       x  += conv_out(down(gate(gate_up(a8))), c)
//     out = norm(x);  x8 = E4M3(out / head scale);  projected = out @ projection^T
//     top = each row's 16 best logits of x8 @ head^T   every SM keeps its own 16 best of a row; no logit is written
//     choice, pick = a row's best candidate after each candidate of the row before, and its place in the row's 16
//     chosen = the selector's walk through choice and pick, from the anchor to the last row
//
// A layer's weights are its part of a tensor that holds every layer's, the layers along the first dimension (norms, conv
// and base: a layer's two sublayers one after the other), so one instruction type serves every layer. The norms and the
// convolution in front of a sublayer take eight rows an instruction and run on the last four SMs, the GEMMs on the
// other sixteen. choice and pick are sixteen instructions of two rows each, one an SM, and the walk is one instruction.
// In front of each c the sixteen run an instruction that does nothing: an SM's queue shorter than the longest ends in
// empty instructions, about a microsecond each, and the launch ends with the last of them.
//
// One block per SM stays for the whole launch and runs its queue of instructions: an instruction is one tile of one of
// the operations above, and it waits on barrier counters for the instructions that write what it reads. The launch is
// 943 instructions on 457 barriers.
//
//     int prepare_megakernel_draft()                                    once, before the first launch
//     int launch_megakernel_draft(void* const* tensors, void* stream)   0, or a CUDA error code
//
// tensors: the device addresses of these tensors, each contiguous, in this order (name, element type, shape):
//
//      0  emb          fp16         [135168, 2048]
//      1  ints         int32        [5]
//      2  table        fp32         [6656, 128]
//      3  x            fp32         [32, 2048]
//      4  a            fp16         [32, 2048]
//      5  front        fp32         [4, 32, 256]
//      6  behind       fp32         [4, 256, 32]
//      7  a8           E4M3         [32, 2048]
//      8  q            fp16         [32, 2048]
//      9  k            E4M3         [5, 8, 3328, 256]
//     10  v            E4M3         [5, 8, 3328, 256]
//     11  part         fp32         [8, 65, 128]
//     12  o8           E4M3         [32, 2048]
//     13  m8           E4M3         [32, 9216]
//     14  out          fp16         [32, 2048]
//     15  x8           E4M3         [32, 2048]
//     16  projected    fp16         [32, 256]
//     17  top          64-bit keys  [20, 32, 16]
//     18  taken        int32        [16]
//     19  chosen       int32        [32]
//     20  choice       int32        [32, 16]
//     21  pick         int32        [32, 16]
//     22  mark         fp32         [5, 8]
//     23  head         E4M3         [135168, 2048]
//     24  s_head       fp32         [1]
//     25  count        int32        [1]
//     26  head_code    fp32         [1]
//     27  projection   fp16         [256, 2048]
//     28  predecessor  fp16         [135168, 256]
//     29  successor    fp16         [135168, 256]
//     30  s_att        fp32         [5, 4]
//     31  s_qkv        fp32         [5, 3]
//     32  norm         fp32         [2048]
//     33  scrap        int32        [32]
//     34  norms        fp32         [10, 2048]
//     35  conv         fp16         [10, 512, 2048]
//     36  base         fp32         [10, 2, 2, 2048]
//     37  q_norms      fp32         [5, 128]
//     38  k_norms      fp32         [5, 128]
//     39  qkv          E4M3         [5, 4096, 2048]
//     40  o            E4M3         [5, 2048, 2048]
//     41  gate_up      E4M3         [5, 18432, 2048]
//     42  down         E4M3         [5, 2048, 9216]
//     43  s_in         fp32         [10]
//     44  s_o          fp32         [5]
//     45  s_gate       fp32         [5, 2]
//     46  s_down       fp32         [5]
//
// Build: the recipe's Makefile compiles this file into the engine's library with
//
//     nvcc -c -Xcompiler=-fPIC -O3 -std=c++20 --use_fast_math --extended-lambda --expt-relaxed-constexpr -DNDEBUG
//          -diag-suppress=177,2361 -gencode=arch=compute_110a,code=sm_110a -I kernels/megakernel draft.cu
//
// This file is generated and is not edited by hand; its code carries no comments. It holds the program, in two parts:
//   1. its configuration, the kernel's argument and the dispatch from an instruction's code to its type, as MegaKittens
//      generated them;
//   2. the SMs' instruction queues and the launch (host).
// The code that the program runs is in headers beside this file, which the megakernel sources share: the persistent
// kernel in megakernel_runtime.cuh and the instruction types in itypes/noop.cuh, a2e_fp8_draft/layer.cuh,
// a2e_fp8_verify/attention.cuh, a2e_fp8_verify/verify.cuh, a2e_fp8_draft/head.cuh and a2e_fp8_draft/select.cuh. They
// name PTX instructions and CUDA facilities through megakernel_primitives.cuh (namespace mk), and nothing else is
// included besides the CUDA toolkit's headers. The headers' code is in namespace megakernel and this program's in
// namespace megakernel_draft: every megakernel source defines MKConfig, MKGlobals and the dispatch for its own program,
// and the engine's library holds all of them.
//
// Part 1 is adapted from the code that MegaKittens (github.com/HazyResearch/Megakernels, branch mk-v2-llama, commit
// ebf5bc0bebada6708d9ade080389898d863d7890) generates for a program in megakittens/dispatcher.py. The recipe's NOTICE
// file gives MegaKittens' license terms.

#include "megakernel_runtime.cuh"
#include "itypes/noop.cuh"
#include "a2e_fp8_draft/layer.cuh"
#include "a2e_fp8_draft/head.cuh"
#include "a2e_fp8_draft/select.cuh"

// ---------------------------------------------------------------------------------------------------------------------
// 1. The program.

namespace megakernel_draft {

using namespace megakernel;

struct MKConfig : default_config {
    static constexpr int CLUSTER_SIZE = 1;
    static constexpr bool CONTROLLER_INPUT_WAIT = true;
};

struct MKGlobals {
    mk::gl<int, 1, -1, -1, -1> instructions;
    mk::gl<int, 1, 1, -1, -1> barriers;
    mk::gl<int, -1, -1, -1, -1> tensor_0;
    mk::gl<float, -1, -1, -1, -1> tensor_1;
    mk::gl<__half, -1, -1, -1, -1> tensor_2;
    mk::gl<int, -1, -1, -1, -1> tensor_3;
    mk::gl<float, -1, -1, -1, -1> tensor_4;
    mk::gl<__half, -1, -1, -1, -1, mk::st<__half, 32, 512>> tensor_5;
    mk::gl<int, -1, -1, -1, -1> tensor_6;
    mk::gl<__half, -1, -1, -1, -1, mk::st<__half, 128, 128>> tensor_7;
    mk::gl<float, -1, -1, -1, -1> tensor_8;
    mk::gl<float, -1, -1, -1, -1> tensor_9;
    mk::gl<float, -1, -1, -1, -1> tensor_10;
    mk::gl<float, -1, -1, -1, -1> tensor_11;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 32, 128>> tensor_12;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 128, 128>> tensor_13;
    mk::gl<float, -1, -1, -1, -1> tensor_14;
    mk::gl<float, -1, -1, -1, -1> tensor_15;
    mk::gl<float, -1, -1, -1, -1> tensor_16;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 64, 128>> tensor_17;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 64, 128>> tensor_18;
    mk::gl<float, -1, -1, -1, -1> tensor_19;
    mk::gl<__half, -1, -1, -1, -1> tensor_20;
    mk::gl<float, -1, -1, -1, -1> tensor_21;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 128, 128>> tensor_22;
    mk::gl<float, -1, -1, -1, -1> tensor_23;
    mk::gl<float, -1, -1, -1, -1> tensor_24;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 32, 128>> tensor_25;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 128, 128>> tensor_26;
    mk::gl<float, -1, -1, -1, -1> tensor_27;
    mk::gl<float, -1, -1, -1, -1> tensor_28;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 32, 128>> tensor_29;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 128, 128>> tensor_30;
    mk::gl<float, -1, -1, -1, -1> tensor_31;
    mk::gl<float, -1, -1, -1, -1> tensor_32;
    mk::gl<float, -1, -1, -1, -1> tensor_33;
    mk::gl<__half, -1, -1, -1, -1, mk::st<__half, 32, 512>> tensor_34;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 32, 128>> tensor_35;
    mk::gl<__half, -1, -1, -1, -1, mk::st<__half, 128, 128>> tensor_36;
    mk::gl<__half, -1, -1, -1, -1> tensor_37;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 128, 128>> tensor_38;
    mk::gl<float, -1, -1, -1, -1> tensor_39;
    mk::gl<int, -1, -1, -1, -1> tensor_40;
    mk::gl<double, -1, -1, -1, -1> tensor_41;
    mk::gl<__half, -1, -1, -1, -1> tensor_42;
    mk::gl<__half, -1, -1, -1, -1> tensor_43;
    mk::gl<int, -1, -1, -1, -1> tensor_44;
    mk::gl<int, -1, -1, -1, -1> tensor_45;
    mk::gl<int, -1, -1, -1, -1> tensor_46;
    template <int I> __device__ __forceinline__ auto& gls() const {
        if constexpr (I == 0) return tensor_0;
        else if constexpr (I == 1) return tensor_1;
        else if constexpr (I == 2) return tensor_2;
        else if constexpr (I == 3) return tensor_3;
        else if constexpr (I == 4) return tensor_4;
        else if constexpr (I == 5) return tensor_5;
        else if constexpr (I == 6) return tensor_6;
        else if constexpr (I == 7) return tensor_7;
        else if constexpr (I == 8) return tensor_8;
        else if constexpr (I == 9) return tensor_9;
        else if constexpr (I == 10) return tensor_10;
        else if constexpr (I == 11) return tensor_11;
        else if constexpr (I == 12) return tensor_12;
        else if constexpr (I == 13) return tensor_13;
        else if constexpr (I == 14) return tensor_14;
        else if constexpr (I == 15) return tensor_15;
        else if constexpr (I == 16) return tensor_16;
        else if constexpr (I == 17) return tensor_17;
        else if constexpr (I == 18) return tensor_18;
        else if constexpr (I == 19) return tensor_19;
        else if constexpr (I == 20) return tensor_20;
        else if constexpr (I == 21) return tensor_21;
        else if constexpr (I == 22) return tensor_22;
        else if constexpr (I == 23) return tensor_23;
        else if constexpr (I == 24) return tensor_24;
        else if constexpr (I == 25) return tensor_25;
        else if constexpr (I == 26) return tensor_26;
        else if constexpr (I == 27) return tensor_27;
        else if constexpr (I == 28) return tensor_28;
        else if constexpr (I == 29) return tensor_29;
        else if constexpr (I == 30) return tensor_30;
        else if constexpr (I == 31) return tensor_31;
        else if constexpr (I == 32) return tensor_32;
        else if constexpr (I == 33) return tensor_33;
        else if constexpr (I == 34) return tensor_34;
        else if constexpr (I == 35) return tensor_35;
        else if constexpr (I == 36) return tensor_36;
        else if constexpr (I == 37) return tensor_37;
        else if constexpr (I == 38) return tensor_38;
        else if constexpr (I == 39) return tensor_39;
        else if constexpr (I == 40) return tensor_40;
        else if constexpr (I == 41) return tensor_41;
        else if constexpr (I == 42) return tensor_42;
        else if constexpr (I == 43) return tensor_43;
        else if constexpr (I == 44) return tensor_44;
        else if constexpr (I == 45) return tensor_45;
        else if constexpr (I == 46) return tensor_46;
    }
};

template <WorkerType worker_type, typename T, typename Config, typename Globals, typename... Args>
__device__ __forceinline__ static T dispatch_instruction(const int icode, Args &...args) {
    int ic = icode;
    if (ic == 0) return megakernel::dispatch_instruction<Noop<MKConfig, MKGlobals>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 1) return megakernel::dispatch_instruction<A2eFdNormSeed<MKConfig, MKGlobals, 2,3,1,4,5,4,5>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 2) return megakernel::dispatch_instruction<A2eFdIdle<MKConfig, MKGlobals, 6,6>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 3) return megakernel::dispatch_instruction<A2eFdCoeff<MKConfig, MKGlobals, 5,7,8,9,8,9>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 4) return megakernel::dispatch_instruction<A2eFdConvIn<MKConfig, MKGlobals, 5,8,10,11,12,12>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 5) return megakernel::dispatch_instruction<A2eFdQ<MKConfig, MKGlobals, 12,13,19,3,14,15,16,20,17,18,20,17,18>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 6) return megakernel::dispatch_instruction<A2eFdKv<MKConfig, MKGlobals, 12,13,19,3,14,15,16,20,17,18,20,17,18>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 7) return megakernel::dispatch_instruction<A2eFdAttentionLate<MKConfig, MKGlobals, 20,17,18,3,21,22,23,24,24>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 8) return megakernel::dispatch_instruction<A2eFdAttentionEarly<MKConfig, MKGlobals, 20,17,18,3,21,22,23,24,25,25>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 9) return megakernel::dispatch_instruction<A2eFdFetch<MKConfig, MKGlobals, 26,0,6,6>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 10) return megakernel::dispatch_instruction<A2eFdConvOut<MKConfig, MKGlobals, 25,22,27,9,10,4,4>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 11) return megakernel::dispatch_instruction<A2eFdNorm<MKConfig, MKGlobals, 4,1,5,5>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 12) return megakernel::dispatch_instruction<A2eFdGateTake<MKConfig, MKGlobals, 12,26,28,0,29,29>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 13) return megakernel::dispatch_instruction<A2eFdConvOut<MKConfig, MKGlobals, 29,30,31,9,10,4,4>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 14) return megakernel::dispatch_instruction<A2eFdNormLast<MKConfig, MKGlobals, 4,32,33,34,35,34,35>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 15) return megakernel::dispatch_instruction<A2eFdProject<MKConfig, MKGlobals, 34,36,37,37>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 16) return megakernel::dispatch_instruction<A2eFdHead<MKConfig, MKGlobals, 35,38,39,40,0,41,41>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 17) return megakernel::dispatch_instruction<A2eFdScores<MKConfig, MKGlobals, 41,37,3,42,43,0,44,45,44,45>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 18) return megakernel::dispatch_instruction<A2eFdWalk<MKConfig, MKGlobals, 44,45,46,46>, worker_type, T>(args...);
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
using megakernel_draft::MKConfig;
using megakernel_draft::MKGlobals;

constexpr int SMS = 20;
constexpr int WAVES = 49;
constexpr int TENSORS = 47;
constexpr int BARRIERS = 457;
static_assert(MKConfig::NUM_THREADS == 384 && MKConfig::DYNAMIC_SHARED_MEMORY == 230400);

const int ARGUMENT[TENSORS] = {18, 34, 0, 1, 3, 4, 33, 35, 5, 6, 36, 43, 7, 39, 31, 37, 38, 9, 10, 2, 8, 30, 40, 22, 11, 12, 41, 44, 45, 13, 42, 46, 32, 26, 14, 15, 27, 16, 23, 24, 25, 17, 28, 29, 20, 21, 19};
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
    {AT(instructions), 0}, {AT(barriers), 1}, {AT(tensor_0), 2}, {AT(tensor_1), 3}, {AT(tensor_2), 4}, {AT(tensor_3), 5}, {AT(tensor_4), 6}, {AT(tensor_5), 7},
    {AT(tensor_6), 8}, {AT(tensor_7), 9}, {AT(tensor_8), 10}, {AT(tensor_9), 11}, {AT(tensor_10), 12}, {AT(tensor_11), 13}, {AT(tensor_12), 14}, {AT(tensor_13), 15},
    {AT(tensor_14), 16}, {AT(tensor_15), 17}, {AT(tensor_16), 18}, {AT(tensor_17), 19}, {AT(tensor_18), 20}, {AT(tensor_19), 21}, {AT(tensor_20), 22}, {AT(tensor_21), 23},
    {AT(tensor_22), 24}, {AT(tensor_23), 25}, {AT(tensor_24), 26}, {AT(tensor_25), 27}, {AT(tensor_26), 28}, {AT(tensor_27), 29}, {AT(tensor_28), 30}, {AT(tensor_29), 31},
    {AT(tensor_30), 32}, {AT(tensor_31), 33}, {AT(tensor_32), 34}, {AT(tensor_33), 35}, {AT(tensor_34), 36}, {AT(tensor_35), 37}, {AT(tensor_36), 38}, {AT(tensor_37), 39},
    {AT(tensor_38), 40}, {AT(tensor_39), 41}, {AT(tensor_40), 42}, {AT(tensor_41), 43}, {AT(tensor_42), 44}, {AT(tensor_43), 45}, {AT(tensor_44), 46}, {AT(tensor_45), 47},
    {AT(tensor_46), 48}
};
const dim_t DIMS[] = {
    {DIM(instructions, depth), 49}, {DIM(instructions, rows), 20}, {DIM(instructions, cols), 64}, {DIM(barriers, rows), 1},
    {DIM(barriers, cols), 457}, {DIM(tensor_0, batch), 1}, {DIM(tensor_0, depth), 1}, {DIM(tensor_0, rows), 1},
    {DIM(tensor_0, cols), 16}, {DIM(tensor_1, batch), 1}, {DIM(tensor_1, depth), 1}, {DIM(tensor_1, rows), 10},
    {DIM(tensor_1, cols), 2048}, {DIM(tensor_2, batch), 1}, {DIM(tensor_2, depth), 1}, {DIM(tensor_2, rows), 135168},
    {DIM(tensor_2, cols), 2048}, {DIM(tensor_3, batch), 1}, {DIM(tensor_3, depth), 1}, {DIM(tensor_3, rows), 1},
    {DIM(tensor_3, cols), 5}, {DIM(tensor_4, batch), 1}, {DIM(tensor_4, depth), 1}, {DIM(tensor_4, rows), 32},
    {DIM(tensor_4, cols), 2048}, {DIM(tensor_5, batch), 1}, {DIM(tensor_5, depth), 1}, {DIM(tensor_5, rows), 32},
    {DIM(tensor_5, cols), 2048}, {DIM(tensor_6, batch), 1}, {DIM(tensor_6, depth), 1}, {DIM(tensor_6, rows), 1},
    {DIM(tensor_6, cols), 32}, {DIM(tensor_7, batch), 1}, {DIM(tensor_7, depth), 10}, {DIM(tensor_7, rows), 512},
    {DIM(tensor_7, cols), 2048}, {DIM(tensor_8, batch), 1}, {DIM(tensor_8, depth), 4}, {DIM(tensor_8, rows), 32},
    {DIM(tensor_8, cols), 256}, {DIM(tensor_9, batch), 1}, {DIM(tensor_9, depth), 4}, {DIM(tensor_9, rows), 256},
    {DIM(tensor_9, cols), 32}, {DIM(tensor_10, batch), 10}, {DIM(tensor_10, depth), 2}, {DIM(tensor_10, rows), 2},
    {DIM(tensor_10, cols), 2048}, {DIM(tensor_11, batch), 1}, {DIM(tensor_11, depth), 1}, {DIM(tensor_11, rows), 1},
    {DIM(tensor_11, cols), 10}, {DIM(tensor_12, batch), 1}, {DIM(tensor_12, depth), 1}, {DIM(tensor_12, rows), 32},
    {DIM(tensor_12, cols), 2048}, {DIM(tensor_13, batch), 1}, {DIM(tensor_13, depth), 5}, {DIM(tensor_13, rows), 4096},
    {DIM(tensor_13, cols), 2048}, {DIM(tensor_14, batch), 1}, {DIM(tensor_14, depth), 1}, {DIM(tensor_14, rows), 5},
    {DIM(tensor_14, cols), 3}, {DIM(tensor_15, batch), 1}, {DIM(tensor_15, depth), 1}, {DIM(tensor_15, rows), 5},
    {DIM(tensor_15, cols), 128}, {DIM(tensor_16, batch), 1}, {DIM(tensor_16, depth), 1}, {DIM(tensor_16, rows), 5},
    {DIM(tensor_16, cols), 128}, {DIM(tensor_17, batch), 5}, {DIM(tensor_17, depth), 8}, {DIM(tensor_17, rows), 3328},
    {DIM(tensor_17, cols), 256}, {DIM(tensor_18, batch), 5}, {DIM(tensor_18, depth), 8}, {DIM(tensor_18, rows), 3328},
    {DIM(tensor_18, cols), 256}, {DIM(tensor_19, batch), 1}, {DIM(tensor_19, depth), 1}, {DIM(tensor_19, rows), 6656},
    {DIM(tensor_19, cols), 128}, {DIM(tensor_20, batch), 1}, {DIM(tensor_20, depth), 1}, {DIM(tensor_20, rows), 32},
    {DIM(tensor_20, cols), 2048}, {DIM(tensor_21, batch), 1}, {DIM(tensor_21, depth), 1}, {DIM(tensor_21, rows), 5},
    {DIM(tensor_21, cols), 4}, {DIM(tensor_22, batch), 1}, {DIM(tensor_22, depth), 5}, {DIM(tensor_22, rows), 2048},
    {DIM(tensor_22, cols), 2048}, {DIM(tensor_23, batch), 1}, {DIM(tensor_23, depth), 1}, {DIM(tensor_23, rows), 5},
    {DIM(tensor_23, cols), 8}, {DIM(tensor_24, batch), 1}, {DIM(tensor_24, depth), 8}, {DIM(tensor_24, rows), 65},
    {DIM(tensor_24, cols), 128}, {DIM(tensor_25, batch), 1}, {DIM(tensor_25, depth), 1}, {DIM(tensor_25, rows), 32},
    {DIM(tensor_25, cols), 2048}, {DIM(tensor_26, batch), 1}, {DIM(tensor_26, depth), 5}, {DIM(tensor_26, rows), 18432},
    {DIM(tensor_26, cols), 2048}, {DIM(tensor_27, batch), 1}, {DIM(tensor_27, depth), 1}, {DIM(tensor_27, rows), 1},
    {DIM(tensor_27, cols), 5}, {DIM(tensor_28, batch), 1}, {DIM(tensor_28, depth), 1}, {DIM(tensor_28, rows), 5},
    {DIM(tensor_28, cols), 2}, {DIM(tensor_29, batch), 1}, {DIM(tensor_29, depth), 1}, {DIM(tensor_29, rows), 32},
    {DIM(tensor_29, cols), 9216}, {DIM(tensor_30, batch), 1}, {DIM(tensor_30, depth), 5}, {DIM(tensor_30, rows), 2048},
    {DIM(tensor_30, cols), 9216}, {DIM(tensor_31, batch), 1}, {DIM(tensor_31, depth), 1}, {DIM(tensor_31, rows), 1},
    {DIM(tensor_31, cols), 5}, {DIM(tensor_32, batch), 1}, {DIM(tensor_32, depth), 1}, {DIM(tensor_32, rows), 1},
    {DIM(tensor_32, cols), 2048}, {DIM(tensor_33, batch), 1}, {DIM(tensor_33, depth), 1}, {DIM(tensor_33, rows), 1},
    {DIM(tensor_33, cols), 1}, {DIM(tensor_34, batch), 1}, {DIM(tensor_34, depth), 1}, {DIM(tensor_34, rows), 32},
    {DIM(tensor_34, cols), 2048}, {DIM(tensor_35, batch), 1}, {DIM(tensor_35, depth), 1}, {DIM(tensor_35, rows), 32},
    {DIM(tensor_35, cols), 2048}, {DIM(tensor_36, batch), 1}, {DIM(tensor_36, depth), 1}, {DIM(tensor_36, rows), 256},
    {DIM(tensor_36, cols), 2048}, {DIM(tensor_37, batch), 1}, {DIM(tensor_37, depth), 1}, {DIM(tensor_37, rows), 32},
    {DIM(tensor_37, cols), 256}, {DIM(tensor_38, batch), 1}, {DIM(tensor_38, depth), 1}, {DIM(tensor_38, rows), 135168},
    {DIM(tensor_38, cols), 2048}, {DIM(tensor_39, batch), 1}, {DIM(tensor_39, depth), 1}, {DIM(tensor_39, rows), 1},
    {DIM(tensor_39, cols), 1}, {DIM(tensor_40, batch), 1}, {DIM(tensor_40, depth), 1}, {DIM(tensor_40, rows), 1},
    {DIM(tensor_40, cols), 1}, {DIM(tensor_41, batch), 1}, {DIM(tensor_41, depth), 20}, {DIM(tensor_41, rows), 32},
    {DIM(tensor_41, cols), 16}, {DIM(tensor_42, batch), 1}, {DIM(tensor_42, depth), 1}, {DIM(tensor_42, rows), 135168},
    {DIM(tensor_42, cols), 256}, {DIM(tensor_43, batch), 1}, {DIM(tensor_43, depth), 1}, {DIM(tensor_43, rows), 135168},
    {DIM(tensor_43, cols), 256}, {DIM(tensor_44, batch), 1}, {DIM(tensor_44, depth), 1}, {DIM(tensor_44, rows), 32},
    {DIM(tensor_44, cols), 16}, {DIM(tensor_45, batch), 1}, {DIM(tensor_45, depth), 1}, {DIM(tensor_45, rows), 32},
    {DIM(tensor_45, cols), 16}, {DIM(tensor_46, batch), 1}, {DIM(tensor_46, depth), 1}, {DIM(tensor_46, rows), 1},
    {DIM(tensor_46, cols), 32}
};
const map_t MAPS[] = {
    {MAP(tensor_5, 0), 7, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 5, {64, 32, 32, 1, 1}, {4096, 128, 131072, 131072}, {64, 32, 8, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_7, 0), 9, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 5, {64, 512, 32, 10, 1}, {4096, 128, 2097152, 20971520}, {64, 128, 2, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_12, 0), 14, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 32, 16, 1, 1}, {2048, 128, 65536, 65536}, {128, 32, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_13, 0), 15, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 4096, 16, 5, 1}, {2048, 128, 8388608, 41943040}, {128, 128, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_17, 0), 19, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 3328, 2, 8, 5}, {256, 128, 851968, 6815744}, {128, 64, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_18, 0), 20, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 3328, 2, 8, 5}, {256, 128, 851968, 6815744}, {128, 64, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_22, 0), 24, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 2048, 16, 5, 1}, {2048, 128, 4194304, 20971520}, {128, 128, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_25, 0), 27, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 32, 16, 1, 1}, {2048, 128, 65536, 65536}, {128, 32, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_26, 0), 28, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 18432, 16, 5, 1}, {2048, 128, 37748736, 188743680}, {128, 128, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_29, 0), 31, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 32, 72, 1, 1}, {9216, 128, 294912, 294912}, {128, 32, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_30, 0), 32, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 2048, 72, 5, 1}, {9216, 128, 18874368, 94371840}, {128, 128, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_34, 0), 36, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 5, {64, 32, 32, 1, 1}, {4096, 128, 131072, 131072}, {64, 32, 8, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_35, 0), 37, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 32, 16, 1, 1}, {2048, 128, 65536, 65536}, {128, 32, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_36, 0), 38, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 5, {64, 256, 32, 1, 1}, {4096, 128, 1048576, 1048576}, {64, 128, 2, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_38, 0), 40, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 135168, 16, 1, 1}, {2048, 128, 276824064, 276824064}, {128, 128, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B}
};
#undef AT
#undef DIM
#undef MAP

const instruction_t QUEUES[WAVES][SMS] = {
    {
        {2, {6}, {6}, {}, {}, {}, 0, 0, 0, 1, {328}},
        {2, {6}, {6}, {1}, {}, {}, 0, 0, 0, 1, {328}},
        {2, {6}, {6}, {2}, {}, {}, 0, 0, 0, 1, {328}},
        {2, {6}, {6}, {3}, {}, {}, 0, 0, 0, 1, {328}},
        {2, {6}, {6}, {4}, {}, {}, 0, 0, 0, 1, {328}},
        {2, {6}, {6}, {5}, {}, {}, 0, 0, 0, 1, {328}},
        {2, {6}, {6}, {6}, {}, {}, 0, 0, 0, 1, {328}},
        {2, {6}, {6}, {7}, {}, {}, 0, 0, 0, 1, {328}},
        {2, {6}, {6}, {8}, {}, {}, 0, 0, 0, 1, {328}},
        {2, {6}, {6}, {9}, {}, {}, 0, 0, 0, 1, {328}},
        {2, {6}, {6}, {10}, {}, {}, 0, 0, 0, 1, {328}},
        {2, {6}, {6}, {11}, {}, {}, 0, 0, 0, 1, {328}},
        {2, {6}, {6}, {12}, {}, {}, 0, 0, 0, 1, {328}},
        {2, {6}, {6}, {13}, {}, {}, 0, 0, 0, 1, {328}},
        {2, {6}, {6}, {14}, {}, {}, 0, 0, 0, 1, {328}},
        {2, {6}, {6}, {15}, {}, {}, 0, 0, 0, 1, {328}},
        {1, {2, 3, 1, 4, 5}, {4, 5}, {}, {}, {}, 0, 0, 1, 1, {0, 329}},
        {1, {2, 3, 1, 4, 5}, {4, 5}, {1}, {}, {}, 0, 0, 1, 1, {0, 329}},
        {1, {2, 3, 1, 4, 5}, {4, 5}, {2}, {}, {}, 0, 0, 1, 1, {0, 329}},
        {1, {2, 3, 1, 4, 5}, {4, 5}, {3}, {}, {}, 0, 0, 1, 1, {0, 329}},
    },
    {
        {3, {5, 7, 8, 9}, {8, 9}, {}, {}, {4}, 1, 0, 1, 1, {1, 331}},
        {3, {5, 7, 8, 9}, {8, 9}, {1}, {}, {4}, 1, 0, 1, 1, {1, 331}},
        {3, {5, 7, 8, 9}, {8, 9}, {2}, {}, {4}, 1, 0, 1, 1, {28, 331}},
        {3, {5, 7, 8, 9}, {8, 9}, {3}, {}, {4}, 1, 0, 1, 1, {28, 331}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 1}, {}, {4}, 1, 0, 1, 1, {1, 331}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 1}, {}, {4}, 1, 0, 1, 1, {1, 331}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 1}, {}, {4}, 1, 0, 1, 1, {28, 331}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 1}, {}, {4}, 1, 0, 1, 1, {28, 331}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 2}, {}, {4}, 1, 0, 1, 1, {1, 331}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 2}, {}, {4}, 1, 0, 1, 1, {1, 331}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 2}, {}, {4}, 1, 0, 1, 1, {28, 331}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 2}, {}, {4}, 1, 0, 1, 1, {28, 331}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 3}, {}, {4}, 1, 0, 1, 1, {1, 331}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 3}, {}, {4}, 1, 0, 1, 1, {1, 331}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 3}, {}, {4}, 1, 0, 1, 1, {28, 331}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 3}, {}, {4}, 1, 0, 1, 1, {28, 331}},
        {4, {5, 8, 10, 11, 12}, {12}, {}, {0, 1}, {4, 8}, 2, 0, 1, 2, {2, 331, 333}},
        {4, {5, 8, 10, 11, 12}, {12}, {1}, {0, 1}, {4, 8}, 2, 0, 1, 2, {2, 331, 333}},
        {4, {5, 8, 10, 11, 12}, {12}, {2}, {0, 1}, {4, 8}, 2, 0, 1, 2, {2, 331, 333}},
        {4, {5, 8, 10, 11, 12}, {12}, {3}, {0, 1}, {4, 8}, 2, 0, 1, 2, {2, 331, 333}},
    },
    {
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {}, {2}, {4}, 1, 0, 1, 1, {3, 335}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {1}, {2}, {4}, 1, 0, 1, 1, {3, 335}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {2}, {2}, {4}, 1, 0, 1, 1, {4, 335}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {3}, {2}, {4}, 1, 0, 1, 1, {4, 335}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {4}, {2}, {4}, 1, 0, 1, 1, {5, 335}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {5}, {2}, {4}, 1, 0, 1, 1, {5, 335}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {6}, {2}, {4}, 1, 0, 1, 1, {6, 335}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {7}, {2}, {4}, 1, 0, 1, 1, {6, 335}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {8}, {2}, {4}, 1, 0, 1, 1, {7, 335}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {9}, {2}, {4}, 1, 0, 1, 1, {7, 335}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {10}, {2}, {4}, 1, 0, 1, 1, {8, 335}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {11}, {2}, {4}, 1, 0, 1, 1, {8, 335}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {12}, {2}, {4}, 1, 0, 1, 1, {9, 335}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {13}, {2}, {4}, 1, 0, 1, 1, {9, 335}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {14}, {2}, {4}, 1, 0, 1, 1, {10, 335}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {15}, {2}, {4}, 1, 0, 1, 1, {10, 335}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {0, 0, 1}, {2}, {4}, 1, 0, 1, 1, {11, 335}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {1, 0, 1}, {2}, {4}, 1, 0, 1, 1, {12, 335}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {2, 0, 1}, {2}, {4}, 1, 0, 1, 1, {13, 335}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {3, 0, 1}, {2}, {4}, 1, 0, 1, 1, {14, 335}},
    },
    {
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {0, 0, 0, -1}, {3, 11}, {2, 1}, 2, 0, 1, 1, {19, 342}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {1, 0, 0, -1}, {4, 12}, {2, 1}, 2, 0, 1, 1, {20, 343}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {2, 0, 0, -1}, {5, 13}, {2, 1}, 2, 0, 1, 1, {21, 344}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {3, 0, 0, -1}, {6, 14}, {2, 1}, 2, 0, 1, 1, {22, 345}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {4, 0, 0, -1}, {7, 15}, {2, 1}, 2, 0, 1, 1, {23, 346}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {5, 0, 0, -1}, {8, 16}, {2, 1}, 2, 0, 1, 1, {24, 347}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {6, 0, 0, -1}, {9, 17}, {2, 1}, 2, 0, 1, 1, {25, 348}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {7, 0, 0, -1}, {10, 18}, {2, 1}, 2, 0, 1, 1, {26, 349}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {0, 0, 0, -1}, {3, 11, 19}, {2, 1, 1}, 3, 0, 1, 2, {27, 342, 350}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {1, 0, 0, -1}, {4, 12, 20}, {2, 1, 1}, 3, 0, 1, 2, {27, 343, 351}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {2, 0, 0, -1}, {5, 13, 21}, {2, 1, 1}, 3, 0, 1, 2, {27, 344, 352}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {3, 0, 0, -1}, {6, 14, 22}, {2, 1, 1}, 3, 0, 1, 2, {27, 345, 353}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {4, 0, 0, -1}, {7, 15, 23}, {2, 1, 1}, 3, 0, 1, 2, {27, 346, 354}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {5, 0, 0, -1}, {8, 16, 24}, {2, 1, 1}, 3, 0, 1, 2, {27, 347, 355}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {6, 0, 0, -1}, {9, 17, 25}, {2, 1, 1}, 3, 0, 1, 2, {27, 348, 356}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {7, 0, 0, -1}, {10, 18, 26}, {2, 1, 1}, 3, 0, 1, 2, {27, 349, 357}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {4, 0, 1}, {2}, {4}, 1, 0, 1, 1, {15, 335}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {5, 0, 1}, {2}, {4}, 1, 0, 1, 1, {16, 335}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {6, 0, 1}, {2}, {4}, 1, 0, 1, 1, {17, 335}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {7, 0, 1}, {2}, {4}, 1, 0, 1, 1, {18, 335}},
    },
    {
        {10, {25, 22, 27, 9, 10, 4}, {4}, {}, {0, 28, 27, 329}, {4, 8, 8, 4}, 3, 1, 2, 1, {29, 35, 334}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {1}, {0, 28, 27, 329}, {4, 8, 8, 4}, 3, 1, 2, 1, {29, 36, 334}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {2}, {0, 28, 27, 329}, {4, 8, 8, 4}, 3, 1, 2, 1, {29, 37, 334}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {3}, {0, 28, 27, 329}, {4, 8, 8, 4}, 3, 1, 2, 1, {29, 38, 334}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {4}, {0, 28, 27, 329}, {4, 8, 8, 4}, 3, 1, 2, 1, {29, 39, 334}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {5}, {0, 28, 27, 329}, {4, 8, 8, 4}, 3, 1, 2, 1, {29, 40, 334}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {6}, {0, 28, 27, 329}, {4, 8, 8, 4}, 3, 1, 2, 1, {29, 41, 334}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {7}, {0, 28, 27, 329}, {4, 8, 8, 4}, 3, 1, 2, 1, {29, 42, 334}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {8}, {0, 28, 27, 329}, {4, 8, 8, 4}, 3, 1, 2, 1, {29, 43, 334}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {9}, {0, 28, 27, 329}, {4, 8, 8, 4}, 3, 1, 2, 1, {29, 44, 334}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {10}, {0, 28, 27, 329}, {4, 8, 8, 4}, 3, 1, 2, 1, {29, 45, 334}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {11}, {0, 28, 27, 329}, {4, 8, 8, 4}, 3, 1, 2, 1, {29, 46, 334}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {12}, {0, 28, 27, 329}, {4, 8, 8, 4}, 3, 1, 2, 1, {29, 47, 334}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {13}, {0, 28, 27, 329}, {4, 8, 8, 4}, 3, 1, 2, 1, {29, 48, 334}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {14}, {0, 28, 27, 329}, {4, 8, 8, 4}, 3, 1, 2, 1, {29, 49, 334}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {15}, {0, 28, 27, 329}, {4, 8, 8, 4}, 3, 1, 2, 1, {29, 50, 334}},
        {9, {26, 0, 6}, {6}, {0, 1, 2}, {328}, {16}, 0, 1, 0, 1, {330}},
        {9, {26, 0, 6}, {6}, {1, 1, 2}, {328}, {16}, 0, 1, 0, 1, {330}},
        {9, {26, 0, 6}, {6}, {2, 1, 2}, {328}, {16}, 0, 1, 0, 1, {330}},
        {9, {26, 0, 6}, {6}, {3, 1, 2}, {328}, {16}, 0, 1, 0, 1, {330}},
    },
    {
        {2, {6}, {6}, {}, {332}, {4}, 0, 1, 0, 1, {338}},
        {2, {6}, {6}, {1}, {332}, {4}, 0, 1, 0, 1, {338}},
        {2, {6}, {6}, {2}, {332}, {4}, 0, 1, 0, 1, {338}},
        {2, {6}, {6}, {3}, {332}, {4}, 0, 1, 0, 1, {338}},
        {2, {6}, {6}, {4}, {332}, {4}, 0, 1, 0, 1, {338}},
        {2, {6}, {6}, {5}, {332}, {4}, 0, 1, 0, 1, {338}},
        {2, {6}, {6}, {6}, {332}, {4}, 0, 1, 0, 1, {338}},
        {2, {6}, {6}, {7}, {332}, {4}, 0, 1, 0, 1, {338}},
        {2, {6}, {6}, {8}, {332}, {4}, 0, 1, 0, 1, {338}},
        {2, {6}, {6}, {9}, {332}, {4}, 0, 1, 0, 1, {338}},
        {2, {6}, {6}, {10}, {332}, {4}, 0, 1, 0, 1, {338}},
        {2, {6}, {6}, {11}, {332}, {4}, 0, 1, 0, 1, {338}},
        {2, {6}, {6}, {12}, {332}, {4}, 0, 1, 0, 1, {338}},
        {2, {6}, {6}, {13}, {332}, {4}, 0, 1, 0, 1, {338}},
        {2, {6}, {6}, {14}, {332}, {4}, 0, 1, 0, 1, {338}},
        {2, {6}, {6}, {15}, {332}, {4}, 0, 1, 0, 1, {338}},
        {9, {26, 0, 6}, {6}, {0, 1, 2}, {330}, {4}, 0, 1, 0, 1, {332}},
        {9, {26, 0, 6}, {6}, {1, 1, 2}, {330}, {4}, 0, 1, 0, 1, {332}},
        {9, {26, 0, 6}, {6}, {2, 1, 2}, {330}, {4}, 0, 1, 0, 1, {332}},
        {9, {26, 0, 6}, {6}, {3, 1, 2}, {330}, {4}, 0, 1, 0, 1, {332}},
    },
    {
        {3, {5, 7, 8, 9}, {8, 9}, {0, 0, 1}, {30, 333}, {4, 4}, 1, 1, 1, 1, {31, 337}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 0, 1}, {30, 333}, {4, 4}, 1, 1, 1, 1, {31, 337}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 0, 1}, {30, 334}, {4, 16}, 1, 1, 1, 1, {34, 337}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 0, 1}, {30, 334}, {4, 16}, 1, 1, 1, 1, {34, 337}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 1, 1}, {30, 333}, {4, 4}, 1, 1, 1, 1, {31, 337}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 1, 1}, {30, 333}, {4, 4}, 1, 1, 1, 1, {31, 337}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 1, 1}, {30, 334}, {4, 16}, 1, 1, 1, 1, {34, 337}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 1, 1}, {30, 334}, {4, 16}, 1, 1, 1, 1, {34, 337}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 2, 1}, {30, 333}, {4, 4}, 1, 1, 1, 1, {31, 337}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 2, 1}, {30, 333}, {4, 4}, 1, 1, 1, 1, {31, 337}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 2, 1}, {30, 334}, {4, 16}, 1, 1, 1, 1, {34, 337}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 2, 1}, {30, 334}, {4, 16}, 1, 1, 1, 1, {34, 337}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 3, 1}, {30, 333}, {4, 4}, 1, 1, 1, 1, {31, 337}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 3, 1}, {30, 333}, {4, 4}, 1, 1, 1, 1, {31, 337}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 3, 1}, {30, 334}, {4, 16}, 1, 1, 1, 1, {34, 337}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 3, 1}, {30, 334}, {4, 16}, 1, 1, 1, 1, {34, 337}},
        {11, {4, 1, 5}, {5}, {0, 1}, {29, 331}, {16, 20}, 1, 1, 1, 1, {30, 336}},
        {11, {4, 1, 5}, {5}, {1, 1}, {29, 331}, {16, 20}, 1, 1, 1, 1, {30, 336}},
        {11, {4, 1, 5}, {5}, {2, 1}, {29, 331}, {16, 20}, 1, 1, 1, 1, {30, 336}},
        {11, {4, 1, 5}, {5}, {3, 1}, {29, 331}, {16, 20}, 1, 1, 1, 1, {30, 336}},
    },
    {
        {12, {12, 26, 28, 0, 29}, {29}, {0, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {1, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {2, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {3, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {4, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {5, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {6, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {7, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {8, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {9, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {10, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {11, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {12, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {13, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {14, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {15, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {4, {5, 8, 10, 11, 12}, {12}, {0, 1, 1}, {30, 31, 335}, {4, 8, 24}, 2, 1, 1, 2, {32, 337, 339}},
        {4, {5, 8, 10, 11, 12}, {12}, {1, 1, 1}, {30, 31, 335}, {4, 8, 24}, 2, 1, 1, 2, {32, 337, 339}},
        {4, {5, 8, 10, 11, 12}, {12}, {2, 1, 1}, {30, 31, 335}, {4, 8, 24}, 2, 1, 1, 2, {32, 337, 339}},
        {4, {5, 8, 10, 11, 12}, {12}, {3, 1, 1}, {30, 31, 335}, {4, 8, 24}, 2, 1, 1, 2, {32, 337, 339}},
    },
    {
        {13, {29, 30, 31, 9, 10, 4}, {4}, {0, 0, 1}, {35, 34, 33, 336}, {1, 8, 20, 4}, 3, 1, 2, 1, {51, 81, 340}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {1, 0, 1}, {36, 34, 33, 336}, {1, 8, 20, 4}, 3, 1, 2, 1, {51, 82, 340}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {2, 0, 1}, {37, 34, 33, 336}, {1, 8, 20, 4}, 3, 1, 2, 1, {51, 83, 340}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {3, 0, 1}, {38, 34, 33, 336}, {1, 8, 20, 4}, 3, 1, 2, 1, {51, 84, 340}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {4, 0, 1}, {39, 34, 33, 336}, {1, 8, 20, 4}, 3, 1, 2, 1, {51, 85, 340}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {5, 0, 1}, {40, 34, 33, 336}, {1, 8, 20, 4}, 3, 1, 2, 1, {51, 86, 340}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {6, 0, 1}, {41, 34, 33, 336}, {1, 8, 20, 4}, 3, 1, 2, 1, {51, 87, 340}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {7, 0, 1}, {42, 34, 33, 336}, {1, 8, 20, 4}, 3, 1, 2, 1, {51, 88, 340}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {8, 0, 1}, {43, 34, 33, 336}, {1, 8, 20, 4}, 3, 1, 2, 1, {51, 89, 340}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {9, 0, 1}, {44, 34, 33, 336}, {1, 8, 20, 4}, 3, 1, 2, 1, {51, 90, 340}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {10, 0, 1}, {45, 34, 33, 336}, {1, 8, 20, 4}, 3, 1, 2, 1, {51, 91, 340}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {11, 0, 1}, {46, 34, 33, 336}, {1, 8, 20, 4}, 3, 1, 2, 1, {51, 92, 340}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {12, 0, 1}, {47, 34, 33, 336}, {1, 8, 20, 4}, 3, 1, 2, 1, {51, 93, 340}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {13, 0, 1}, {48, 34, 33, 336}, {1, 8, 20, 4}, 3, 1, 2, 1, {51, 94, 340}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {14, 0, 1}, {49, 34, 33, 336}, {1, 8, 20, 4}, 3, 1, 2, 1, {51, 95, 340}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {15, 0, 1}, {50, 34, 33, 336}, {1, 8, 20, 4}, 3, 1, 2, 1, {51, 96, 340}},
        {12, {12, 26, 28, 0, 29}, {29}, {16, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {17, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {18, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
        {12, {12, 26, 28, 0, 29}, {29}, {19, 1}, {32}, {4}, 1, 0, 1, 1, {33, 341}},
    },
    {
        {2, {6}, {6}, {}, {338}, {16}, 0, 1, 0, 1, {358}},
        {2, {6}, {6}, {1}, {338}, {16}, 0, 1, 0, 1, {358}},
        {2, {6}, {6}, {2}, {338}, {16}, 0, 1, 0, 1, {358}},
        {2, {6}, {6}, {3}, {338}, {16}, 0, 1, 0, 1, {358}},
        {2, {6}, {6}, {4}, {338}, {16}, 0, 1, 0, 1, {358}},
        {2, {6}, {6}, {5}, {338}, {16}, 0, 1, 0, 1, {358}},
        {2, {6}, {6}, {6}, {338}, {16}, 0, 1, 0, 1, {358}},
        {2, {6}, {6}, {7}, {338}, {16}, 0, 1, 0, 1, {358}},
        {2, {6}, {6}, {8}, {338}, {16}, 0, 1, 0, 1, {358}},
        {2, {6}, {6}, {9}, {338}, {16}, 0, 1, 0, 1, {358}},
        {2, {6}, {6}, {10}, {338}, {16}, 0, 1, 0, 1, {358}},
        {2, {6}, {6}, {11}, {338}, {16}, 0, 1, 0, 1, {358}},
        {2, {6}, {6}, {12}, {338}, {16}, 0, 1, 0, 1, {358}},
        {2, {6}, {6}, {13}, {338}, {16}, 0, 1, 0, 1, {358}},
        {2, {6}, {6}, {14}, {338}, {16}, 0, 1, 0, 1, {358}},
        {2, {6}, {6}, {15}, {338}, {16}, 0, 1, 0, 1, {358}},
        {11, {4, 1, 5}, {5}, {0, 2}, {51, 337}, {16, 20}, 1, 1, 1, 1, {52, 359}},
        {11, {4, 1, 5}, {5}, {1, 2}, {51, 337}, {16, 20}, 1, 1, 1, 1, {52, 359}},
        {11, {4, 1, 5}, {5}, {2, 2}, {51, 337}, {16, 20}, 1, 1, 1, 1, {52, 359}},
        {11, {4, 1, 5}, {5}, {3, 2}, {51, 337}, {16, 20}, 1, 1, 1, 1, {52, 359}},
    },
    {
        {3, {5, 7, 8, 9}, {8, 9}, {0, 0, 2}, {52, 339}, {4, 4}, 1, 1, 1, 1, {53, 361}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 0, 2}, {52, 339}, {4, 4}, 1, 1, 1, 1, {53, 361}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 0, 2}, {52, 340}, {4, 16}, 1, 1, 1, 1, {80, 361}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 0, 2}, {52, 340}, {4, 16}, 1, 1, 1, 1, {80, 361}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 1, 2}, {52, 339}, {4, 4}, 1, 1, 1, 1, {53, 361}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 1, 2}, {52, 339}, {4, 4}, 1, 1, 1, 1, {53, 361}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 1, 2}, {52, 340}, {4, 16}, 1, 1, 1, 1, {80, 361}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 1, 2}, {52, 340}, {4, 16}, 1, 1, 1, 1, {80, 361}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 2, 2}, {52, 339}, {4, 4}, 1, 1, 1, 1, {53, 361}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 2, 2}, {52, 339}, {4, 4}, 1, 1, 1, 1, {53, 361}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 2, 2}, {52, 340}, {4, 16}, 1, 1, 1, 1, {80, 361}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 2, 2}, {52, 340}, {4, 16}, 1, 1, 1, 1, {80, 361}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 3, 2}, {52, 339}, {4, 4}, 1, 1, 1, 1, {53, 361}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 3, 2}, {52, 339}, {4, 4}, 1, 1, 1, 1, {53, 361}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 3, 2}, {52, 340}, {4, 16}, 1, 1, 1, 1, {80, 361}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 3, 2}, {52, 340}, {4, 16}, 1, 1, 1, 1, {80, 361}},
        {4, {5, 8, 10, 11, 12}, {12}, {0, 2, 2}, {52, 53, 341}, {4, 8, 20}, 2, 1, 1, 2, {54, 361, 363}},
        {4, {5, 8, 10, 11, 12}, {12}, {1, 2, 2}, {52, 53, 341}, {4, 8, 20}, 2, 1, 1, 2, {54, 361, 363}},
        {4, {5, 8, 10, 11, 12}, {12}, {2, 2, 2}, {52, 53, 341}, {4, 8, 20}, 2, 1, 1, 2, {54, 361, 363}},
        {4, {5, 8, 10, 11, 12}, {12}, {3, 2, 2}, {52, 53, 341}, {4, 8, 20}, 2, 1, 1, 2, {54, 361, 363}},
    },
    {
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {0, 1}, {54, 342}, {4, 2}, 1, 1, 1, 1, {55, 365}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {1, 1}, {54, 342}, {4, 2}, 1, 1, 1, 1, {55, 365}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {2, 1}, {54, 343}, {4, 2}, 1, 1, 1, 1, {56, 365}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {3, 1}, {54, 343}, {4, 2}, 1, 1, 1, 1, {56, 365}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {4, 1}, {54, 344}, {4, 2}, 1, 1, 1, 1, {57, 365}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {5, 1}, {54, 344}, {4, 2}, 1, 1, 1, 1, {57, 365}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {6, 1}, {54, 345}, {4, 2}, 1, 1, 1, 1, {58, 365}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {7, 1}, {54, 345}, {4, 2}, 1, 1, 1, 1, {58, 365}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {8, 1}, {54, 346}, {4, 2}, 1, 1, 1, 1, {59, 365}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {9, 1}, {54, 346}, {4, 2}, 1, 1, 1, 1, {59, 365}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {10, 1}, {54, 347}, {4, 2}, 1, 1, 1, 1, {60, 365}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {11, 1}, {54, 347}, {4, 2}, 1, 1, 1, 1, {60, 365}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {12, 1}, {54, 348}, {4, 2}, 1, 1, 1, 1, {61, 365}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {13, 1}, {54, 348}, {4, 2}, 1, 1, 1, 1, {61, 365}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {14, 1}, {54, 349}, {4, 2}, 1, 1, 1, 1, {62, 365}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {15, 1}, {54, 349}, {4, 2}, 1, 1, 1, 1, {62, 365}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {0, 1, 1}, {54}, {4}, 1, 0, 1, 1, {63, 365}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {1, 1, 1}, {54}, {4}, 1, 0, 1, 1, {64, 365}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {2, 1, 1}, {54}, {4}, 1, 0, 1, 1, {65, 365}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {3, 1, 1}, {54}, {4}, 1, 0, 1, 1, {66, 365}},
    },
    {
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {0, 1, 0, -1}, {55, 63, 350}, {2, 1, 1}, 2, 1, 1, 1, {71, 372}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {1, 1, 0, -1}, {56, 64, 351}, {2, 1, 1}, 2, 1, 1, 1, {72, 373}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {2, 1, 0, -1}, {57, 65, 352}, {2, 1, 1}, 2, 1, 1, 1, {73, 374}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {3, 1, 0, -1}, {58, 66, 353}, {2, 1, 1}, 2, 1, 1, 1, {74, 375}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {4, 1, 0, -1}, {59, 67, 354}, {2, 1, 1}, 2, 1, 1, 1, {75, 376}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {5, 1, 0, -1}, {60, 68, 355}, {2, 1, 1}, 2, 1, 1, 1, {76, 377}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {6, 1, 0, -1}, {61, 69, 356}, {2, 1, 1}, 2, 1, 1, 1, {77, 378}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {7, 1, 0, -1}, {62, 70, 357}, {2, 1, 1}, 2, 1, 1, 1, {78, 379}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {0, 1, 0, -1}, {55, 63, 71, 334}, {2, 1, 1, 16}, 3, 1, 1, 2, {79, 372, 380}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {1, 1, 0, -1}, {56, 64, 72, 334}, {2, 1, 1, 16}, 3, 1, 1, 2, {79, 373, 381}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {2, 1, 0, -1}, {57, 65, 73, 334}, {2, 1, 1, 16}, 3, 1, 1, 2, {79, 374, 382}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {3, 1, 0, -1}, {58, 66, 74, 334}, {2, 1, 1, 16}, 3, 1, 1, 2, {79, 375, 383}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {4, 1, 0, -1}, {59, 67, 75, 334}, {2, 1, 1, 16}, 3, 1, 1, 2, {79, 376, 384}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {5, 1, 0, -1}, {60, 68, 76, 334}, {2, 1, 1, 16}, 3, 1, 1, 2, {79, 377, 385}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {6, 1, 0, -1}, {61, 69, 77, 334}, {2, 1, 1, 16}, 3, 1, 1, 2, {79, 378, 386}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {7, 1, 0, -1}, {62, 70, 78, 334}, {2, 1, 1, 16}, 3, 1, 1, 2, {79, 379, 387}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {4, 1, 1}, {54}, {4}, 1, 0, 1, 1, {67, 365}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {5, 1, 1}, {54}, {4}, 1, 0, 1, 1, {68, 365}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {6, 1, 1}, {54}, {4}, 1, 0, 1, 1, {69, 365}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {7, 1, 1}, {54}, {4}, 1, 0, 1, 1, {70, 365}},
    },
    {
        {10, {25, 22, 27, 9, 10, 4}, {4}, {0, 1, 2}, {81, 80, 79, 359}, {1, 8, 8, 4}, 3, 1, 2, 1, {97, 103, 364}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {1, 1, 2}, {82, 80, 79, 359}, {1, 8, 8, 4}, 3, 1, 2, 1, {97, 104, 364}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {2, 1, 2}, {83, 80, 79, 359}, {1, 8, 8, 4}, 3, 1, 2, 1, {97, 105, 364}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {3, 1, 2}, {84, 80, 79, 359}, {1, 8, 8, 4}, 3, 1, 2, 1, {97, 106, 364}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {4, 1, 2}, {85, 80, 79, 359}, {1, 8, 8, 4}, 3, 1, 2, 1, {97, 107, 364}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {5, 1, 2}, {86, 80, 79, 359}, {1, 8, 8, 4}, 3, 1, 2, 1, {97, 108, 364}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {6, 1, 2}, {87, 80, 79, 359}, {1, 8, 8, 4}, 3, 1, 2, 1, {97, 109, 364}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {7, 1, 2}, {88, 80, 79, 359}, {1, 8, 8, 4}, 3, 1, 2, 1, {97, 110, 364}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {8, 1, 2}, {89, 80, 79, 359}, {1, 8, 8, 4}, 3, 1, 2, 1, {97, 111, 364}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {9, 1, 2}, {90, 80, 79, 359}, {1, 8, 8, 4}, 3, 1, 2, 1, {97, 112, 364}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {10, 1, 2}, {91, 80, 79, 359}, {1, 8, 8, 4}, 3, 1, 2, 1, {97, 113, 364}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {11, 1, 2}, {92, 80, 79, 359}, {1, 8, 8, 4}, 3, 1, 2, 1, {97, 114, 364}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {12, 1, 2}, {93, 80, 79, 359}, {1, 8, 8, 4}, 3, 1, 2, 1, {97, 115, 364}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {13, 1, 2}, {94, 80, 79, 359}, {1, 8, 8, 4}, 3, 1, 2, 1, {97, 116, 364}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {14, 1, 2}, {95, 80, 79, 359}, {1, 8, 8, 4}, 3, 1, 2, 1, {97, 117, 364}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {15, 1, 2}, {96, 80, 79, 359}, {1, 8, 8, 4}, 3, 1, 2, 1, {97, 118, 364}},
        {9, {26, 0, 6}, {6}, {0, 3, 2, 1}, {358}, {16}, 0, 1, 0, 1, {360}},
        {9, {26, 0, 6}, {6}, {1, 3, 2, 1}, {358}, {16}, 0, 1, 0, 1, {360}},
        {9, {26, 0, 6}, {6}, {2, 3, 2, 1}, {358}, {16}, 0, 1, 0, 1, {360}},
        {9, {26, 0, 6}, {6}, {3, 3, 2, 1}, {358}, {16}, 0, 1, 0, 1, {360}},
    },
    {
        {2, {6}, {6}, {}, {362}, {4}, 0, 1, 0, 1, {368}},
        {2, {6}, {6}, {1}, {362}, {4}, 0, 1, 0, 1, {368}},
        {2, {6}, {6}, {2}, {362}, {4}, 0, 1, 0, 1, {368}},
        {2, {6}, {6}, {3}, {362}, {4}, 0, 1, 0, 1, {368}},
        {2, {6}, {6}, {4}, {362}, {4}, 0, 1, 0, 1, {368}},
        {2, {6}, {6}, {5}, {362}, {4}, 0, 1, 0, 1, {368}},
        {2, {6}, {6}, {6}, {362}, {4}, 0, 1, 0, 1, {368}},
        {2, {6}, {6}, {7}, {362}, {4}, 0, 1, 0, 1, {368}},
        {2, {6}, {6}, {8}, {362}, {4}, 0, 1, 0, 1, {368}},
        {2, {6}, {6}, {9}, {362}, {4}, 0, 1, 0, 1, {368}},
        {2, {6}, {6}, {10}, {362}, {4}, 0, 1, 0, 1, {368}},
        {2, {6}, {6}, {11}, {362}, {4}, 0, 1, 0, 1, {368}},
        {2, {6}, {6}, {12}, {362}, {4}, 0, 1, 0, 1, {368}},
        {2, {6}, {6}, {13}, {362}, {4}, 0, 1, 0, 1, {368}},
        {2, {6}, {6}, {14}, {362}, {4}, 0, 1, 0, 1, {368}},
        {2, {6}, {6}, {15}, {362}, {4}, 0, 1, 0, 1, {368}},
        {9, {26, 0, 6}, {6}, {0, 3, 2, 1}, {360}, {4}, 0, 1, 0, 1, {362}},
        {9, {26, 0, 6}, {6}, {1, 3, 2, 1}, {360}, {4}, 0, 1, 0, 1, {362}},
        {9, {26, 0, 6}, {6}, {2, 3, 2, 1}, {360}, {4}, 0, 1, 0, 1, {362}},
        {9, {26, 0, 6}, {6}, {3, 3, 2, 1}, {360}, {4}, 0, 1, 0, 1, {362}},
    },
    {
        {3, {5, 7, 8, 9}, {8, 9}, {0, 0, 3}, {98, 363}, {4, 4}, 1, 1, 1, 1, {99, 367}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 0, 3}, {98, 363}, {4, 4}, 1, 1, 1, 1, {99, 367}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 0, 3}, {98, 364}, {4, 16}, 1, 1, 1, 1, {102, 367}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 0, 3}, {98, 364}, {4, 16}, 1, 1, 1, 1, {102, 367}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 1, 3}, {98, 363}, {4, 4}, 1, 1, 1, 1, {99, 367}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 1, 3}, {98, 363}, {4, 4}, 1, 1, 1, 1, {99, 367}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 1, 3}, {98, 364}, {4, 16}, 1, 1, 1, 1, {102, 367}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 1, 3}, {98, 364}, {4, 16}, 1, 1, 1, 1, {102, 367}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 2, 3}, {98, 363}, {4, 4}, 1, 1, 1, 1, {99, 367}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 2, 3}, {98, 363}, {4, 4}, 1, 1, 1, 1, {99, 367}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 2, 3}, {98, 364}, {4, 16}, 1, 1, 1, 1, {102, 367}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 2, 3}, {98, 364}, {4, 16}, 1, 1, 1, 1, {102, 367}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 3, 3}, {98, 363}, {4, 4}, 1, 1, 1, 1, {99, 367}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 3, 3}, {98, 363}, {4, 4}, 1, 1, 1, 1, {99, 367}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 3, 3}, {98, 364}, {4, 16}, 1, 1, 1, 1, {102, 367}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 3, 3}, {98, 364}, {4, 16}, 1, 1, 1, 1, {102, 367}},
        {11, {4, 1, 5}, {5}, {0, 3}, {97, 361}, {16, 20}, 1, 1, 1, 1, {98, 366}},
        {11, {4, 1, 5}, {5}, {1, 3}, {97, 361}, {16, 20}, 1, 1, 1, 1, {98, 366}},
        {11, {4, 1, 5}, {5}, {2, 3}, {97, 361}, {16, 20}, 1, 1, 1, 1, {98, 366}},
        {11, {4, 1, 5}, {5}, {3, 3}, {97, 361}, {16, 20}, 1, 1, 1, 1, {98, 366}},
    },
    {
        {12, {12, 26, 28, 0, 29}, {29}, {0, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {1, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {2, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {3, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {4, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {5, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {6, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {7, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {8, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {9, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {10, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {11, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {12, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {13, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {14, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {15, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {4, {5, 8, 10, 11, 12}, {12}, {0, 3, 3}, {98, 99, 365}, {4, 8, 24}, 2, 1, 1, 2, {100, 367, 369}},
        {4, {5, 8, 10, 11, 12}, {12}, {1, 3, 3}, {98, 99, 365}, {4, 8, 24}, 2, 1, 1, 2, {100, 367, 369}},
        {4, {5, 8, 10, 11, 12}, {12}, {2, 3, 3}, {98, 99, 365}, {4, 8, 24}, 2, 1, 1, 2, {100, 367, 369}},
        {4, {5, 8, 10, 11, 12}, {12}, {3, 3, 3}, {98, 99, 365}, {4, 8, 24}, 2, 1, 1, 2, {100, 367, 369}},
    },
    {
        {13, {29, 30, 31, 9, 10, 4}, {4}, {0, 1, 3}, {103, 102, 101, 366}, {1, 8, 20, 4}, 3, 1, 2, 1, {119, 149, 370}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {1, 1, 3}, {104, 102, 101, 366}, {1, 8, 20, 4}, 3, 1, 2, 1, {119, 150, 370}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {2, 1, 3}, {105, 102, 101, 366}, {1, 8, 20, 4}, 3, 1, 2, 1, {119, 151, 370}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {3, 1, 3}, {106, 102, 101, 366}, {1, 8, 20, 4}, 3, 1, 2, 1, {119, 152, 370}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {4, 1, 3}, {107, 102, 101, 366}, {1, 8, 20, 4}, 3, 1, 2, 1, {119, 153, 370}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {5, 1, 3}, {108, 102, 101, 366}, {1, 8, 20, 4}, 3, 1, 2, 1, {119, 154, 370}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {6, 1, 3}, {109, 102, 101, 366}, {1, 8, 20, 4}, 3, 1, 2, 1, {119, 155, 370}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {7, 1, 3}, {110, 102, 101, 366}, {1, 8, 20, 4}, 3, 1, 2, 1, {119, 156, 370}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {8, 1, 3}, {111, 102, 101, 366}, {1, 8, 20, 4}, 3, 1, 2, 1, {119, 157, 370}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {9, 1, 3}, {112, 102, 101, 366}, {1, 8, 20, 4}, 3, 1, 2, 1, {119, 158, 370}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {10, 1, 3}, {113, 102, 101, 366}, {1, 8, 20, 4}, 3, 1, 2, 1, {119, 159, 370}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {11, 1, 3}, {114, 102, 101, 366}, {1, 8, 20, 4}, 3, 1, 2, 1, {119, 160, 370}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {12, 1, 3}, {115, 102, 101, 366}, {1, 8, 20, 4}, 3, 1, 2, 1, {119, 161, 370}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {13, 1, 3}, {116, 102, 101, 366}, {1, 8, 20, 4}, 3, 1, 2, 1, {119, 162, 370}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {14, 1, 3}, {117, 102, 101, 366}, {1, 8, 20, 4}, 3, 1, 2, 1, {119, 163, 370}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {15, 1, 3}, {118, 102, 101, 366}, {1, 8, 20, 4}, 3, 1, 2, 1, {119, 164, 370}},
        {12, {12, 26, 28, 0, 29}, {29}, {16, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {17, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {18, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
        {12, {12, 26, 28, 0, 29}, {29}, {19, 3, 1}, {100, 340}, {4, 16}, 1, 1, 1, 1, {101, 371}},
    },
    {
        {2, {6}, {6}, {}, {368}, {16}, 0, 1, 0, 1, {388}},
        {2, {6}, {6}, {1}, {368}, {16}, 0, 1, 0, 1, {388}},
        {2, {6}, {6}, {2}, {368}, {16}, 0, 1, 0, 1, {388}},
        {2, {6}, {6}, {3}, {368}, {16}, 0, 1, 0, 1, {388}},
        {2, {6}, {6}, {4}, {368}, {16}, 0, 1, 0, 1, {388}},
        {2, {6}, {6}, {5}, {368}, {16}, 0, 1, 0, 1, {388}},
        {2, {6}, {6}, {6}, {368}, {16}, 0, 1, 0, 1, {388}},
        {2, {6}, {6}, {7}, {368}, {16}, 0, 1, 0, 1, {388}},
        {2, {6}, {6}, {8}, {368}, {16}, 0, 1, 0, 1, {388}},
        {2, {6}, {6}, {9}, {368}, {16}, 0, 1, 0, 1, {388}},
        {2, {6}, {6}, {10}, {368}, {16}, 0, 1, 0, 1, {388}},
        {2, {6}, {6}, {11}, {368}, {16}, 0, 1, 0, 1, {388}},
        {2, {6}, {6}, {12}, {368}, {16}, 0, 1, 0, 1, {388}},
        {2, {6}, {6}, {13}, {368}, {16}, 0, 1, 0, 1, {388}},
        {2, {6}, {6}, {14}, {368}, {16}, 0, 1, 0, 1, {388}},
        {2, {6}, {6}, {15}, {368}, {16}, 0, 1, 0, 1, {388}},
        {11, {4, 1, 5}, {5}, {0, 4}, {119, 367}, {16, 20}, 1, 1, 1, 1, {120, 389}},
        {11, {4, 1, 5}, {5}, {1, 4}, {119, 367}, {16, 20}, 1, 1, 1, 1, {120, 389}},
        {11, {4, 1, 5}, {5}, {2, 4}, {119, 367}, {16, 20}, 1, 1, 1, 1, {120, 389}},
        {11, {4, 1, 5}, {5}, {3, 4}, {119, 367}, {16, 20}, 1, 1, 1, 1, {120, 389}},
    },
    {
        {3, {5, 7, 8, 9}, {8, 9}, {0, 0, 4}, {120, 369}, {4, 4}, 1, 1, 1, 1, {121, 391}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 0, 4}, {120, 369}, {4, 4}, 1, 1, 1, 1, {121, 391}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 0, 4}, {120, 370}, {4, 16}, 1, 1, 1, 1, {148, 391}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 0, 4}, {120, 370}, {4, 16}, 1, 1, 1, 1, {148, 391}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 1, 4}, {120, 369}, {4, 4}, 1, 1, 1, 1, {121, 391}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 1, 4}, {120, 369}, {4, 4}, 1, 1, 1, 1, {121, 391}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 1, 4}, {120, 370}, {4, 16}, 1, 1, 1, 1, {148, 391}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 1, 4}, {120, 370}, {4, 16}, 1, 1, 1, 1, {148, 391}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 2, 4}, {120, 369}, {4, 4}, 1, 1, 1, 1, {121, 391}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 2, 4}, {120, 369}, {4, 4}, 1, 1, 1, 1, {121, 391}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 2, 4}, {120, 370}, {4, 16}, 1, 1, 1, 1, {148, 391}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 2, 4}, {120, 370}, {4, 16}, 1, 1, 1, 1, {148, 391}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 3, 4}, {120, 369}, {4, 4}, 1, 1, 1, 1, {121, 391}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 3, 4}, {120, 369}, {4, 4}, 1, 1, 1, 1, {121, 391}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 3, 4}, {120, 370}, {4, 16}, 1, 1, 1, 1, {148, 391}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 3, 4}, {120, 370}, {4, 16}, 1, 1, 1, 1, {148, 391}},
        {4, {5, 8, 10, 11, 12}, {12}, {0, 4, 4}, {120, 121, 371}, {4, 8, 20}, 2, 1, 1, 2, {122, 391, 393}},
        {4, {5, 8, 10, 11, 12}, {12}, {1, 4, 4}, {120, 121, 371}, {4, 8, 20}, 2, 1, 1, 2, {122, 391, 393}},
        {4, {5, 8, 10, 11, 12}, {12}, {2, 4, 4}, {120, 121, 371}, {4, 8, 20}, 2, 1, 1, 2, {122, 391, 393}},
        {4, {5, 8, 10, 11, 12}, {12}, {3, 4, 4}, {120, 121, 371}, {4, 8, 20}, 2, 1, 1, 2, {122, 391, 393}},
    },
    {
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {0, 2}, {122, 372}, {4, 2}, 1, 1, 1, 1, {123, 395}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {1, 2}, {122, 372}, {4, 2}, 1, 1, 1, 1, {123, 395}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {2, 2}, {122, 373}, {4, 2}, 1, 1, 1, 1, {124, 395}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {3, 2}, {122, 373}, {4, 2}, 1, 1, 1, 1, {124, 395}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {4, 2}, {122, 374}, {4, 2}, 1, 1, 1, 1, {125, 395}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {5, 2}, {122, 374}, {4, 2}, 1, 1, 1, 1, {125, 395}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {6, 2}, {122, 375}, {4, 2}, 1, 1, 1, 1, {126, 395}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {7, 2}, {122, 375}, {4, 2}, 1, 1, 1, 1, {126, 395}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {8, 2}, {122, 376}, {4, 2}, 1, 1, 1, 1, {127, 395}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {9, 2}, {122, 376}, {4, 2}, 1, 1, 1, 1, {127, 395}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {10, 2}, {122, 377}, {4, 2}, 1, 1, 1, 1, {128, 395}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {11, 2}, {122, 377}, {4, 2}, 1, 1, 1, 1, {128, 395}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {12, 2}, {122, 378}, {4, 2}, 1, 1, 1, 1, {129, 395}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {13, 2}, {122, 378}, {4, 2}, 1, 1, 1, 1, {129, 395}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {14, 2}, {122, 379}, {4, 2}, 1, 1, 1, 1, {130, 395}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {15, 2}, {122, 379}, {4, 2}, 1, 1, 1, 1, {130, 395}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {0, 2, 1}, {122}, {4}, 1, 0, 1, 1, {131, 395}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {1, 2, 1}, {122}, {4}, 1, 0, 1, 1, {132, 395}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {2, 2, 1}, {122}, {4}, 1, 0, 1, 1, {133, 395}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {3, 2, 1}, {122}, {4}, 1, 0, 1, 1, {134, 395}},
    },
    {
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {0, 2, 0, -1}, {123, 131, 380}, {2, 1, 1}, 2, 1, 1, 1, {139, 402}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {1, 2, 0, -1}, {124, 132, 381}, {2, 1, 1}, 2, 1, 1, 1, {140, 403}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {2, 2, 0, -1}, {125, 133, 382}, {2, 1, 1}, 2, 1, 1, 1, {141, 404}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {3, 2, 0, -1}, {126, 134, 383}, {2, 1, 1}, 2, 1, 1, 1, {142, 405}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {4, 2, 0, -1}, {127, 135, 384}, {2, 1, 1}, 2, 1, 1, 1, {143, 406}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {5, 2, 0, -1}, {128, 136, 385}, {2, 1, 1}, 2, 1, 1, 1, {144, 407}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {6, 2, 0, -1}, {129, 137, 386}, {2, 1, 1}, 2, 1, 1, 1, {145, 408}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {7, 2, 0, -1}, {130, 138, 387}, {2, 1, 1}, 2, 1, 1, 1, {146, 409}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {0, 2, 0, -1}, {123, 131, 139, 364}, {2, 1, 1, 16}, 3, 1, 1, 2, {147, 402, 410}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {1, 2, 0, -1}, {124, 132, 140, 364}, {2, 1, 1, 16}, 3, 1, 1, 2, {147, 403, 411}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {2, 2, 0, -1}, {125, 133, 141, 364}, {2, 1, 1, 16}, 3, 1, 1, 2, {147, 404, 412}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {3, 2, 0, -1}, {126, 134, 142, 364}, {2, 1, 1, 16}, 3, 1, 1, 2, {147, 405, 413}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {4, 2, 0, -1}, {127, 135, 143, 364}, {2, 1, 1, 16}, 3, 1, 1, 2, {147, 406, 414}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {5, 2, 0, -1}, {128, 136, 144, 364}, {2, 1, 1, 16}, 3, 1, 1, 2, {147, 407, 415}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {6, 2, 0, -1}, {129, 137, 145, 364}, {2, 1, 1, 16}, 3, 1, 1, 2, {147, 408, 416}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {7, 2, 0, -1}, {130, 138, 146, 364}, {2, 1, 1, 16}, 3, 1, 1, 2, {147, 409, 417}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {4, 2, 1}, {122}, {4}, 1, 0, 1, 1, {135, 395}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {5, 2, 1}, {122}, {4}, 1, 0, 1, 1, {136, 395}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {6, 2, 1}, {122}, {4}, 1, 0, 1, 1, {137, 395}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {7, 2, 1}, {122}, {4}, 1, 0, 1, 1, {138, 395}},
    },
    {
        {10, {25, 22, 27, 9, 10, 4}, {4}, {0, 2, 4}, {149, 148, 147, 389}, {1, 8, 8, 4}, 3, 1, 2, 1, {165, 171, 394}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {1, 2, 4}, {150, 148, 147, 389}, {1, 8, 8, 4}, 3, 1, 2, 1, {165, 172, 394}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {2, 2, 4}, {151, 148, 147, 389}, {1, 8, 8, 4}, 3, 1, 2, 1, {165, 173, 394}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {3, 2, 4}, {152, 148, 147, 389}, {1, 8, 8, 4}, 3, 1, 2, 1, {165, 174, 394}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {4, 2, 4}, {153, 148, 147, 389}, {1, 8, 8, 4}, 3, 1, 2, 1, {165, 175, 394}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {5, 2, 4}, {154, 148, 147, 389}, {1, 8, 8, 4}, 3, 1, 2, 1, {165, 176, 394}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {6, 2, 4}, {155, 148, 147, 389}, {1, 8, 8, 4}, 3, 1, 2, 1, {165, 177, 394}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {7, 2, 4}, {156, 148, 147, 389}, {1, 8, 8, 4}, 3, 1, 2, 1, {165, 178, 394}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {8, 2, 4}, {157, 148, 147, 389}, {1, 8, 8, 4}, 3, 1, 2, 1, {165, 179, 394}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {9, 2, 4}, {158, 148, 147, 389}, {1, 8, 8, 4}, 3, 1, 2, 1, {165, 180, 394}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {10, 2, 4}, {159, 148, 147, 389}, {1, 8, 8, 4}, 3, 1, 2, 1, {165, 181, 394}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {11, 2, 4}, {160, 148, 147, 389}, {1, 8, 8, 4}, 3, 1, 2, 1, {165, 182, 394}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {12, 2, 4}, {161, 148, 147, 389}, {1, 8, 8, 4}, 3, 1, 2, 1, {165, 183, 394}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {13, 2, 4}, {162, 148, 147, 389}, {1, 8, 8, 4}, 3, 1, 2, 1, {165, 184, 394}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {14, 2, 4}, {163, 148, 147, 389}, {1, 8, 8, 4}, 3, 1, 2, 1, {165, 185, 394}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {15, 2, 4}, {164, 148, 147, 389}, {1, 8, 8, 4}, 3, 1, 2, 1, {165, 186, 394}},
        {9, {26, 0, 6}, {6}, {0, 5, 2, 2}, {388}, {16}, 0, 1, 0, 1, {390}},
        {9, {26, 0, 6}, {6}, {1, 5, 2, 2}, {388}, {16}, 0, 1, 0, 1, {390}},
        {9, {26, 0, 6}, {6}, {2, 5, 2, 2}, {388}, {16}, 0, 1, 0, 1, {390}},
        {9, {26, 0, 6}, {6}, {3, 5, 2, 2}, {388}, {16}, 0, 1, 0, 1, {390}},
    },
    {
        {2, {6}, {6}, {}, {392}, {4}, 0, 1, 0, 1, {398}},
        {2, {6}, {6}, {1}, {392}, {4}, 0, 1, 0, 1, {398}},
        {2, {6}, {6}, {2}, {392}, {4}, 0, 1, 0, 1, {398}},
        {2, {6}, {6}, {3}, {392}, {4}, 0, 1, 0, 1, {398}},
        {2, {6}, {6}, {4}, {392}, {4}, 0, 1, 0, 1, {398}},
        {2, {6}, {6}, {5}, {392}, {4}, 0, 1, 0, 1, {398}},
        {2, {6}, {6}, {6}, {392}, {4}, 0, 1, 0, 1, {398}},
        {2, {6}, {6}, {7}, {392}, {4}, 0, 1, 0, 1, {398}},
        {2, {6}, {6}, {8}, {392}, {4}, 0, 1, 0, 1, {398}},
        {2, {6}, {6}, {9}, {392}, {4}, 0, 1, 0, 1, {398}},
        {2, {6}, {6}, {10}, {392}, {4}, 0, 1, 0, 1, {398}},
        {2, {6}, {6}, {11}, {392}, {4}, 0, 1, 0, 1, {398}},
        {2, {6}, {6}, {12}, {392}, {4}, 0, 1, 0, 1, {398}},
        {2, {6}, {6}, {13}, {392}, {4}, 0, 1, 0, 1, {398}},
        {2, {6}, {6}, {14}, {392}, {4}, 0, 1, 0, 1, {398}},
        {2, {6}, {6}, {15}, {392}, {4}, 0, 1, 0, 1, {398}},
        {9, {26, 0, 6}, {6}, {0, 5, 2, 2}, {390}, {4}, 0, 1, 0, 1, {392}},
        {9, {26, 0, 6}, {6}, {1, 5, 2, 2}, {390}, {4}, 0, 1, 0, 1, {392}},
        {9, {26, 0, 6}, {6}, {2, 5, 2, 2}, {390}, {4}, 0, 1, 0, 1, {392}},
        {9, {26, 0, 6}, {6}, {3, 5, 2, 2}, {390}, {4}, 0, 1, 0, 1, {392}},
    },
    {
        {3, {5, 7, 8, 9}, {8, 9}, {0, 0, 5}, {166, 393}, {4, 4}, 1, 1, 1, 1, {167, 397}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 0, 5}, {166, 393}, {4, 4}, 1, 1, 1, 1, {167, 397}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 0, 5}, {166, 394}, {4, 16}, 1, 1, 1, 1, {170, 397}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 0, 5}, {166, 394}, {4, 16}, 1, 1, 1, 1, {170, 397}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 1, 5}, {166, 393}, {4, 4}, 1, 1, 1, 1, {167, 397}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 1, 5}, {166, 393}, {4, 4}, 1, 1, 1, 1, {167, 397}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 1, 5}, {166, 394}, {4, 16}, 1, 1, 1, 1, {170, 397}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 1, 5}, {166, 394}, {4, 16}, 1, 1, 1, 1, {170, 397}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 2, 5}, {166, 393}, {4, 4}, 1, 1, 1, 1, {167, 397}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 2, 5}, {166, 393}, {4, 4}, 1, 1, 1, 1, {167, 397}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 2, 5}, {166, 394}, {4, 16}, 1, 1, 1, 1, {170, 397}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 2, 5}, {166, 394}, {4, 16}, 1, 1, 1, 1, {170, 397}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 3, 5}, {166, 393}, {4, 4}, 1, 1, 1, 1, {167, 397}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 3, 5}, {166, 393}, {4, 4}, 1, 1, 1, 1, {167, 397}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 3, 5}, {166, 394}, {4, 16}, 1, 1, 1, 1, {170, 397}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 3, 5}, {166, 394}, {4, 16}, 1, 1, 1, 1, {170, 397}},
        {11, {4, 1, 5}, {5}, {0, 5}, {165, 391}, {16, 20}, 1, 1, 1, 1, {166, 396}},
        {11, {4, 1, 5}, {5}, {1, 5}, {165, 391}, {16, 20}, 1, 1, 1, 1, {166, 396}},
        {11, {4, 1, 5}, {5}, {2, 5}, {165, 391}, {16, 20}, 1, 1, 1, 1, {166, 396}},
        {11, {4, 1, 5}, {5}, {3, 5}, {165, 391}, {16, 20}, 1, 1, 1, 1, {166, 396}},
    },
    {
        {12, {12, 26, 28, 0, 29}, {29}, {0, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {1, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {2, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {3, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {4, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {5, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {6, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {7, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {8, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {9, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {10, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {11, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {12, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {13, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {14, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {15, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {4, {5, 8, 10, 11, 12}, {12}, {0, 5, 5}, {166, 167, 395}, {4, 8, 24}, 2, 1, 1, 2, {168, 397, 399}},
        {4, {5, 8, 10, 11, 12}, {12}, {1, 5, 5}, {166, 167, 395}, {4, 8, 24}, 2, 1, 1, 2, {168, 397, 399}},
        {4, {5, 8, 10, 11, 12}, {12}, {2, 5, 5}, {166, 167, 395}, {4, 8, 24}, 2, 1, 1, 2, {168, 397, 399}},
        {4, {5, 8, 10, 11, 12}, {12}, {3, 5, 5}, {166, 167, 395}, {4, 8, 24}, 2, 1, 1, 2, {168, 397, 399}},
    },
    {
        {13, {29, 30, 31, 9, 10, 4}, {4}, {0, 2, 5}, {171, 170, 169, 396}, {1, 8, 20, 4}, 3, 1, 2, 1, {187, 217, 400}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {1, 2, 5}, {172, 170, 169, 396}, {1, 8, 20, 4}, 3, 1, 2, 1, {187, 218, 400}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {2, 2, 5}, {173, 170, 169, 396}, {1, 8, 20, 4}, 3, 1, 2, 1, {187, 219, 400}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {3, 2, 5}, {174, 170, 169, 396}, {1, 8, 20, 4}, 3, 1, 2, 1, {187, 220, 400}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {4, 2, 5}, {175, 170, 169, 396}, {1, 8, 20, 4}, 3, 1, 2, 1, {187, 221, 400}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {5, 2, 5}, {176, 170, 169, 396}, {1, 8, 20, 4}, 3, 1, 2, 1, {187, 222, 400}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {6, 2, 5}, {177, 170, 169, 396}, {1, 8, 20, 4}, 3, 1, 2, 1, {187, 223, 400}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {7, 2, 5}, {178, 170, 169, 396}, {1, 8, 20, 4}, 3, 1, 2, 1, {187, 224, 400}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {8, 2, 5}, {179, 170, 169, 396}, {1, 8, 20, 4}, 3, 1, 2, 1, {187, 225, 400}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {9, 2, 5}, {180, 170, 169, 396}, {1, 8, 20, 4}, 3, 1, 2, 1, {187, 226, 400}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {10, 2, 5}, {181, 170, 169, 396}, {1, 8, 20, 4}, 3, 1, 2, 1, {187, 227, 400}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {11, 2, 5}, {182, 170, 169, 396}, {1, 8, 20, 4}, 3, 1, 2, 1, {187, 228, 400}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {12, 2, 5}, {183, 170, 169, 396}, {1, 8, 20, 4}, 3, 1, 2, 1, {187, 229, 400}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {13, 2, 5}, {184, 170, 169, 396}, {1, 8, 20, 4}, 3, 1, 2, 1, {187, 230, 400}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {14, 2, 5}, {185, 170, 169, 396}, {1, 8, 20, 4}, 3, 1, 2, 1, {187, 231, 400}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {15, 2, 5}, {186, 170, 169, 396}, {1, 8, 20, 4}, 3, 1, 2, 1, {187, 232, 400}},
        {12, {12, 26, 28, 0, 29}, {29}, {16, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {17, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {18, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
        {12, {12, 26, 28, 0, 29}, {29}, {19, 5, 2}, {168, 370}, {4, 16}, 1, 1, 1, 1, {169, 401}},
    },
    {
        {2, {6}, {6}, {}, {398}, {16}, 0, 1, 0, 1, {418}},
        {2, {6}, {6}, {1}, {398}, {16}, 0, 1, 0, 1, {418}},
        {2, {6}, {6}, {2}, {398}, {16}, 0, 1, 0, 1, {418}},
        {2, {6}, {6}, {3}, {398}, {16}, 0, 1, 0, 1, {418}},
        {2, {6}, {6}, {4}, {398}, {16}, 0, 1, 0, 1, {418}},
        {2, {6}, {6}, {5}, {398}, {16}, 0, 1, 0, 1, {418}},
        {2, {6}, {6}, {6}, {398}, {16}, 0, 1, 0, 1, {418}},
        {2, {6}, {6}, {7}, {398}, {16}, 0, 1, 0, 1, {418}},
        {2, {6}, {6}, {8}, {398}, {16}, 0, 1, 0, 1, {418}},
        {2, {6}, {6}, {9}, {398}, {16}, 0, 1, 0, 1, {418}},
        {2, {6}, {6}, {10}, {398}, {16}, 0, 1, 0, 1, {418}},
        {2, {6}, {6}, {11}, {398}, {16}, 0, 1, 0, 1, {418}},
        {2, {6}, {6}, {12}, {398}, {16}, 0, 1, 0, 1, {418}},
        {2, {6}, {6}, {13}, {398}, {16}, 0, 1, 0, 1, {418}},
        {2, {6}, {6}, {14}, {398}, {16}, 0, 1, 0, 1, {418}},
        {2, {6}, {6}, {15}, {398}, {16}, 0, 1, 0, 1, {418}},
        {11, {4, 1, 5}, {5}, {0, 6}, {187, 397}, {16, 20}, 1, 1, 1, 1, {188, 419}},
        {11, {4, 1, 5}, {5}, {1, 6}, {187, 397}, {16, 20}, 1, 1, 1, 1, {188, 419}},
        {11, {4, 1, 5}, {5}, {2, 6}, {187, 397}, {16, 20}, 1, 1, 1, 1, {188, 419}},
        {11, {4, 1, 5}, {5}, {3, 6}, {187, 397}, {16, 20}, 1, 1, 1, 1, {188, 419}},
    },
    {
        {3, {5, 7, 8, 9}, {8, 9}, {0, 0, 6}, {188, 399}, {4, 4}, 1, 1, 1, 1, {189, 421}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 0, 6}, {188, 399}, {4, 4}, 1, 1, 1, 1, {189, 421}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 0, 6}, {188, 400}, {4, 16}, 1, 1, 1, 1, {216, 421}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 0, 6}, {188, 400}, {4, 16}, 1, 1, 1, 1, {216, 421}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 1, 6}, {188, 399}, {4, 4}, 1, 1, 1, 1, {189, 421}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 1, 6}, {188, 399}, {4, 4}, 1, 1, 1, 1, {189, 421}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 1, 6}, {188, 400}, {4, 16}, 1, 1, 1, 1, {216, 421}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 1, 6}, {188, 400}, {4, 16}, 1, 1, 1, 1, {216, 421}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 2, 6}, {188, 399}, {4, 4}, 1, 1, 1, 1, {189, 421}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 2, 6}, {188, 399}, {4, 4}, 1, 1, 1, 1, {189, 421}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 2, 6}, {188, 400}, {4, 16}, 1, 1, 1, 1, {216, 421}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 2, 6}, {188, 400}, {4, 16}, 1, 1, 1, 1, {216, 421}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 3, 6}, {188, 399}, {4, 4}, 1, 1, 1, 1, {189, 421}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 3, 6}, {188, 399}, {4, 4}, 1, 1, 1, 1, {189, 421}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 3, 6}, {188, 400}, {4, 16}, 1, 1, 1, 1, {216, 421}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 3, 6}, {188, 400}, {4, 16}, 1, 1, 1, 1, {216, 421}},
        {4, {5, 8, 10, 11, 12}, {12}, {0, 6, 6}, {188, 189, 401}, {4, 8, 20}, 2, 1, 1, 2, {190, 421, 423}},
        {4, {5, 8, 10, 11, 12}, {12}, {1, 6, 6}, {188, 189, 401}, {4, 8, 20}, 2, 1, 1, 2, {190, 421, 423}},
        {4, {5, 8, 10, 11, 12}, {12}, {2, 6, 6}, {188, 189, 401}, {4, 8, 20}, 2, 1, 1, 2, {190, 421, 423}},
        {4, {5, 8, 10, 11, 12}, {12}, {3, 6, 6}, {188, 189, 401}, {4, 8, 20}, 2, 1, 1, 2, {190, 421, 423}},
    },
    {
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {0, 3}, {190, 402}, {4, 2}, 1, 1, 1, 1, {191, 425}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {1, 3}, {190, 402}, {4, 2}, 1, 1, 1, 1, {191, 425}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {2, 3}, {190, 403}, {4, 2}, 1, 1, 1, 1, {192, 425}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {3, 3}, {190, 403}, {4, 2}, 1, 1, 1, 1, {192, 425}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {4, 3}, {190, 404}, {4, 2}, 1, 1, 1, 1, {193, 425}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {5, 3}, {190, 404}, {4, 2}, 1, 1, 1, 1, {193, 425}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {6, 3}, {190, 405}, {4, 2}, 1, 1, 1, 1, {194, 425}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {7, 3}, {190, 405}, {4, 2}, 1, 1, 1, 1, {194, 425}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {8, 3}, {190, 406}, {4, 2}, 1, 1, 1, 1, {195, 425}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {9, 3}, {190, 406}, {4, 2}, 1, 1, 1, 1, {195, 425}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {10, 3}, {190, 407}, {4, 2}, 1, 1, 1, 1, {196, 425}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {11, 3}, {190, 407}, {4, 2}, 1, 1, 1, 1, {196, 425}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {12, 3}, {190, 408}, {4, 2}, 1, 1, 1, 1, {197, 425}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {13, 3}, {190, 408}, {4, 2}, 1, 1, 1, 1, {197, 425}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {14, 3}, {190, 409}, {4, 2}, 1, 1, 1, 1, {198, 425}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {15, 3}, {190, 409}, {4, 2}, 1, 1, 1, 1, {198, 425}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {0, 3, 1}, {190}, {4}, 1, 0, 1, 1, {199, 425}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {1, 3, 1}, {190}, {4}, 1, 0, 1, 1, {200, 425}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {2, 3, 1}, {190}, {4}, 1, 0, 1, 1, {201, 425}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {3, 3, 1}, {190}, {4}, 1, 0, 1, 1, {202, 425}},
    },
    {
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {0, 3, 0, -1}, {191, 199, 410}, {2, 1, 1}, 2, 1, 1, 1, {207, 432}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {1, 3, 0, -1}, {192, 200, 411}, {2, 1, 1}, 2, 1, 1, 1, {208, 433}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {2, 3, 0, -1}, {193, 201, 412}, {2, 1, 1}, 2, 1, 1, 1, {209, 434}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {3, 3, 0, -1}, {194, 202, 413}, {2, 1, 1}, 2, 1, 1, 1, {210, 435}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {4, 3, 0, -1}, {195, 203, 414}, {2, 1, 1}, 2, 1, 1, 1, {211, 436}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {5, 3, 0, -1}, {196, 204, 415}, {2, 1, 1}, 2, 1, 1, 1, {212, 437}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {6, 3, 0, -1}, {197, 205, 416}, {2, 1, 1}, 2, 1, 1, 1, {213, 438}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {7, 3, 0, -1}, {198, 206, 417}, {2, 1, 1}, 2, 1, 1, 1, {214, 439}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {0, 3, 0, -1}, {191, 199, 207, 394}, {2, 1, 1, 16}, 3, 1, 1, 2, {215, 432, 440}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {1, 3, 0, -1}, {192, 200, 208, 394}, {2, 1, 1, 16}, 3, 1, 1, 2, {215, 433, 441}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {2, 3, 0, -1}, {193, 201, 209, 394}, {2, 1, 1, 16}, 3, 1, 1, 2, {215, 434, 442}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {3, 3, 0, -1}, {194, 202, 210, 394}, {2, 1, 1, 16}, 3, 1, 1, 2, {215, 435, 443}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {4, 3, 0, -1}, {195, 203, 211, 394}, {2, 1, 1, 16}, 3, 1, 1, 2, {215, 436, 444}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {5, 3, 0, -1}, {196, 204, 212, 394}, {2, 1, 1, 16}, 3, 1, 1, 2, {215, 437, 445}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {6, 3, 0, -1}, {197, 205, 213, 394}, {2, 1, 1, 16}, 3, 1, 1, 2, {215, 438, 446}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {7, 3, 0, -1}, {198, 206, 214, 394}, {2, 1, 1, 16}, 3, 1, 1, 2, {215, 439, 447}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {4, 3, 1}, {190}, {4}, 1, 0, 1, 1, {203, 425}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {5, 3, 1}, {190}, {4}, 1, 0, 1, 1, {204, 425}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {6, 3, 1}, {190}, {4}, 1, 0, 1, 1, {205, 425}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {7, 3, 1}, {190}, {4}, 1, 0, 1, 1, {206, 425}},
    },
    {
        {10, {25, 22, 27, 9, 10, 4}, {4}, {0, 3, 6}, {217, 216, 215, 419}, {1, 8, 8, 4}, 3, 1, 2, 1, {233, 239, 424}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {1, 3, 6}, {218, 216, 215, 419}, {1, 8, 8, 4}, 3, 1, 2, 1, {233, 240, 424}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {2, 3, 6}, {219, 216, 215, 419}, {1, 8, 8, 4}, 3, 1, 2, 1, {233, 241, 424}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {3, 3, 6}, {220, 216, 215, 419}, {1, 8, 8, 4}, 3, 1, 2, 1, {233, 242, 424}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {4, 3, 6}, {221, 216, 215, 419}, {1, 8, 8, 4}, 3, 1, 2, 1, {233, 243, 424}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {5, 3, 6}, {222, 216, 215, 419}, {1, 8, 8, 4}, 3, 1, 2, 1, {233, 244, 424}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {6, 3, 6}, {223, 216, 215, 419}, {1, 8, 8, 4}, 3, 1, 2, 1, {233, 245, 424}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {7, 3, 6}, {224, 216, 215, 419}, {1, 8, 8, 4}, 3, 1, 2, 1, {233, 246, 424}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {8, 3, 6}, {225, 216, 215, 419}, {1, 8, 8, 4}, 3, 1, 2, 1, {233, 247, 424}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {9, 3, 6}, {226, 216, 215, 419}, {1, 8, 8, 4}, 3, 1, 2, 1, {233, 248, 424}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {10, 3, 6}, {227, 216, 215, 419}, {1, 8, 8, 4}, 3, 1, 2, 1, {233, 249, 424}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {11, 3, 6}, {228, 216, 215, 419}, {1, 8, 8, 4}, 3, 1, 2, 1, {233, 250, 424}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {12, 3, 6}, {229, 216, 215, 419}, {1, 8, 8, 4}, 3, 1, 2, 1, {233, 251, 424}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {13, 3, 6}, {230, 216, 215, 419}, {1, 8, 8, 4}, 3, 1, 2, 1, {233, 252, 424}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {14, 3, 6}, {231, 216, 215, 419}, {1, 8, 8, 4}, 3, 1, 2, 1, {233, 253, 424}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {15, 3, 6}, {232, 216, 215, 419}, {1, 8, 8, 4}, 3, 1, 2, 1, {233, 254, 424}},
        {9, {26, 0, 6}, {6}, {0, 7, 2, 3}, {418}, {16}, 0, 1, 0, 1, {420}},
        {9, {26, 0, 6}, {6}, {1, 7, 2, 3}, {418}, {16}, 0, 1, 0, 1, {420}},
        {9, {26, 0, 6}, {6}, {2, 7, 2, 3}, {418}, {16}, 0, 1, 0, 1, {420}},
        {9, {26, 0, 6}, {6}, {3, 7, 2, 3}, {418}, {16}, 0, 1, 0, 1, {420}},
    },
    {
        {2, {6}, {6}, {}, {422}, {4}, 0, 1, 0, 1, {428}},
        {2, {6}, {6}, {1}, {422}, {4}, 0, 1, 0, 1, {428}},
        {2, {6}, {6}, {2}, {422}, {4}, 0, 1, 0, 1, {428}},
        {2, {6}, {6}, {3}, {422}, {4}, 0, 1, 0, 1, {428}},
        {2, {6}, {6}, {4}, {422}, {4}, 0, 1, 0, 1, {428}},
        {2, {6}, {6}, {5}, {422}, {4}, 0, 1, 0, 1, {428}},
        {2, {6}, {6}, {6}, {422}, {4}, 0, 1, 0, 1, {428}},
        {2, {6}, {6}, {7}, {422}, {4}, 0, 1, 0, 1, {428}},
        {2, {6}, {6}, {8}, {422}, {4}, 0, 1, 0, 1, {428}},
        {2, {6}, {6}, {9}, {422}, {4}, 0, 1, 0, 1, {428}},
        {2, {6}, {6}, {10}, {422}, {4}, 0, 1, 0, 1, {428}},
        {2, {6}, {6}, {11}, {422}, {4}, 0, 1, 0, 1, {428}},
        {2, {6}, {6}, {12}, {422}, {4}, 0, 1, 0, 1, {428}},
        {2, {6}, {6}, {13}, {422}, {4}, 0, 1, 0, 1, {428}},
        {2, {6}, {6}, {14}, {422}, {4}, 0, 1, 0, 1, {428}},
        {2, {6}, {6}, {15}, {422}, {4}, 0, 1, 0, 1, {428}},
        {9, {26, 0, 6}, {6}, {0, 7, 2, 3}, {420}, {4}, 0, 1, 0, 1, {422}},
        {9, {26, 0, 6}, {6}, {1, 7, 2, 3}, {420}, {4}, 0, 1, 0, 1, {422}},
        {9, {26, 0, 6}, {6}, {2, 7, 2, 3}, {420}, {4}, 0, 1, 0, 1, {422}},
        {9, {26, 0, 6}, {6}, {3, 7, 2, 3}, {420}, {4}, 0, 1, 0, 1, {422}},
    },
    {
        {3, {5, 7, 8, 9}, {8, 9}, {0, 0, 7}, {234, 423}, {4, 4}, 1, 1, 1, 1, {235, 427}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 0, 7}, {234, 423}, {4, 4}, 1, 1, 1, 1, {235, 427}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 0, 7}, {234, 424}, {4, 16}, 1, 1, 1, 1, {238, 427}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 0, 7}, {234, 424}, {4, 16}, 1, 1, 1, 1, {238, 427}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 1, 7}, {234, 423}, {4, 4}, 1, 1, 1, 1, {235, 427}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 1, 7}, {234, 423}, {4, 4}, 1, 1, 1, 1, {235, 427}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 1, 7}, {234, 424}, {4, 16}, 1, 1, 1, 1, {238, 427}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 1, 7}, {234, 424}, {4, 16}, 1, 1, 1, 1, {238, 427}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 2, 7}, {234, 423}, {4, 4}, 1, 1, 1, 1, {235, 427}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 2, 7}, {234, 423}, {4, 4}, 1, 1, 1, 1, {235, 427}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 2, 7}, {234, 424}, {4, 16}, 1, 1, 1, 1, {238, 427}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 2, 7}, {234, 424}, {4, 16}, 1, 1, 1, 1, {238, 427}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 3, 7}, {234, 423}, {4, 4}, 1, 1, 1, 1, {235, 427}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 3, 7}, {234, 423}, {4, 4}, 1, 1, 1, 1, {235, 427}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 3, 7}, {234, 424}, {4, 16}, 1, 1, 1, 1, {238, 427}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 3, 7}, {234, 424}, {4, 16}, 1, 1, 1, 1, {238, 427}},
        {11, {4, 1, 5}, {5}, {0, 7}, {233, 421}, {16, 20}, 1, 1, 1, 1, {234, 426}},
        {11, {4, 1, 5}, {5}, {1, 7}, {233, 421}, {16, 20}, 1, 1, 1, 1, {234, 426}},
        {11, {4, 1, 5}, {5}, {2, 7}, {233, 421}, {16, 20}, 1, 1, 1, 1, {234, 426}},
        {11, {4, 1, 5}, {5}, {3, 7}, {233, 421}, {16, 20}, 1, 1, 1, 1, {234, 426}},
    },
    {
        {12, {12, 26, 28, 0, 29}, {29}, {0, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {1, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {2, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {3, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {4, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {5, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {6, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {7, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {8, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {9, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {10, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {11, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {12, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {13, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {14, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {15, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {4, {5, 8, 10, 11, 12}, {12}, {0, 7, 7}, {234, 235, 425}, {4, 8, 24}, 2, 1, 1, 2, {236, 427, 429}},
        {4, {5, 8, 10, 11, 12}, {12}, {1, 7, 7}, {234, 235, 425}, {4, 8, 24}, 2, 1, 1, 2, {236, 427, 429}},
        {4, {5, 8, 10, 11, 12}, {12}, {2, 7, 7}, {234, 235, 425}, {4, 8, 24}, 2, 1, 1, 2, {236, 427, 429}},
        {4, {5, 8, 10, 11, 12}, {12}, {3, 7, 7}, {234, 235, 425}, {4, 8, 24}, 2, 1, 1, 2, {236, 427, 429}},
    },
    {
        {13, {29, 30, 31, 9, 10, 4}, {4}, {0, 3, 7}, {239, 238, 237, 426}, {1, 8, 20, 4}, 3, 1, 2, 1, {255, 285, 430}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {1, 3, 7}, {240, 238, 237, 426}, {1, 8, 20, 4}, 3, 1, 2, 1, {255, 286, 430}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {2, 3, 7}, {241, 238, 237, 426}, {1, 8, 20, 4}, 3, 1, 2, 1, {255, 287, 430}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {3, 3, 7}, {242, 238, 237, 426}, {1, 8, 20, 4}, 3, 1, 2, 1, {255, 288, 430}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {4, 3, 7}, {243, 238, 237, 426}, {1, 8, 20, 4}, 3, 1, 2, 1, {255, 289, 430}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {5, 3, 7}, {244, 238, 237, 426}, {1, 8, 20, 4}, 3, 1, 2, 1, {255, 290, 430}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {6, 3, 7}, {245, 238, 237, 426}, {1, 8, 20, 4}, 3, 1, 2, 1, {255, 291, 430}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {7, 3, 7}, {246, 238, 237, 426}, {1, 8, 20, 4}, 3, 1, 2, 1, {255, 292, 430}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {8, 3, 7}, {247, 238, 237, 426}, {1, 8, 20, 4}, 3, 1, 2, 1, {255, 293, 430}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {9, 3, 7}, {248, 238, 237, 426}, {1, 8, 20, 4}, 3, 1, 2, 1, {255, 294, 430}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {10, 3, 7}, {249, 238, 237, 426}, {1, 8, 20, 4}, 3, 1, 2, 1, {255, 295, 430}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {11, 3, 7}, {250, 238, 237, 426}, {1, 8, 20, 4}, 3, 1, 2, 1, {255, 296, 430}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {12, 3, 7}, {251, 238, 237, 426}, {1, 8, 20, 4}, 3, 1, 2, 1, {255, 297, 430}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {13, 3, 7}, {252, 238, 237, 426}, {1, 8, 20, 4}, 3, 1, 2, 1, {255, 298, 430}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {14, 3, 7}, {253, 238, 237, 426}, {1, 8, 20, 4}, 3, 1, 2, 1, {255, 299, 430}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {15, 3, 7}, {254, 238, 237, 426}, {1, 8, 20, 4}, 3, 1, 2, 1, {255, 300, 430}},
        {12, {12, 26, 28, 0, 29}, {29}, {16, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {17, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {18, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
        {12, {12, 26, 28, 0, 29}, {29}, {19, 7, 3}, {236, 400}, {4, 16}, 1, 1, 1, 1, {237, 431}},
    },
    {
        {2, {6}, {6}, {}, {428}, {16}, 0, 1, 0, 1, {448}},
        {2, {6}, {6}, {1}, {428}, {16}, 0, 1, 0, 1, {448}},
        {2, {6}, {6}, {2}, {428}, {16}, 0, 1, 0, 1, {448}},
        {2, {6}, {6}, {3}, {428}, {16}, 0, 1, 0, 1, {448}},
        {2, {6}, {6}, {4}, {428}, {16}, 0, 1, 0, 1, {448}},
        {2, {6}, {6}, {5}, {428}, {16}, 0, 1, 0, 1, {448}},
        {2, {6}, {6}, {6}, {428}, {16}, 0, 1, 0, 1, {448}},
        {2, {6}, {6}, {7}, {428}, {16}, 0, 1, 0, 1, {448}},
        {2, {6}, {6}, {8}, {428}, {16}, 0, 1, 0, 1, {448}},
        {2, {6}, {6}, {9}, {428}, {16}, 0, 1, 0, 1, {448}},
        {2, {6}, {6}, {10}, {428}, {16}, 0, 1, 0, 1, {448}},
        {2, {6}, {6}, {11}, {428}, {16}, 0, 1, 0, 1, {448}},
        {2, {6}, {6}, {12}, {428}, {16}, 0, 1, 0, 1, {448}},
        {2, {6}, {6}, {13}, {428}, {16}, 0, 1, 0, 1, {448}},
        {2, {6}, {6}, {14}, {428}, {16}, 0, 1, 0, 1, {448}},
        {2, {6}, {6}, {15}, {428}, {16}, 0, 1, 0, 1, {448}},
        {11, {4, 1, 5}, {5}, {0, 8}, {255, 427}, {16, 20}, 1, 1, 1, 1, {256, 449}},
        {11, {4, 1, 5}, {5}, {1, 8}, {255, 427}, {16, 20}, 1, 1, 1, 1, {256, 449}},
        {11, {4, 1, 5}, {5}, {2, 8}, {255, 427}, {16, 20}, 1, 1, 1, 1, {256, 449}},
        {11, {4, 1, 5}, {5}, {3, 8}, {255, 427}, {16, 20}, 1, 1, 1, 1, {256, 449}},
    },
    {
        {3, {5, 7, 8, 9}, {8, 9}, {0, 0, 8}, {256, 429}, {4, 4}, 1, 1, 1, 1, {257, 451}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 0, 8}, {256, 429}, {4, 4}, 1, 1, 1, 1, {257, 451}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 0, 8}, {256, 430}, {4, 16}, 1, 1, 1, 1, {284, 451}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 0, 8}, {256, 430}, {4, 16}, 1, 1, 1, 1, {284, 451}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 1, 8}, {256, 429}, {4, 4}, 1, 1, 1, 1, {257, 451}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 1, 8}, {256, 429}, {4, 4}, 1, 1, 1, 1, {257, 451}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 1, 8}, {256, 430}, {4, 16}, 1, 1, 1, 1, {284, 451}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 1, 8}, {256, 430}, {4, 16}, 1, 1, 1, 1, {284, 451}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 2, 8}, {256, 429}, {4, 4}, 1, 1, 1, 1, {257, 451}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 2, 8}, {256, 429}, {4, 4}, 1, 1, 1, 1, {257, 451}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 2, 8}, {256, 430}, {4, 16}, 1, 1, 1, 1, {284, 451}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 2, 8}, {256, 430}, {4, 16}, 1, 1, 1, 1, {284, 451}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 3, 8}, {256, 429}, {4, 4}, 1, 1, 1, 1, {257, 451}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 3, 8}, {256, 429}, {4, 4}, 1, 1, 1, 1, {257, 451}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 3, 8}, {256, 430}, {4, 16}, 1, 1, 1, 1, {284, 451}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 3, 8}, {256, 430}, {4, 16}, 1, 1, 1, 1, {284, 451}},
        {4, {5, 8, 10, 11, 12}, {12}, {0, 8, 8}, {256, 257, 431}, {4, 8, 20}, 2, 1, 1, 2, {258, 451, 453}},
        {4, {5, 8, 10, 11, 12}, {12}, {1, 8, 8}, {256, 257, 431}, {4, 8, 20}, 2, 1, 1, 2, {258, 451, 453}},
        {4, {5, 8, 10, 11, 12}, {12}, {2, 8, 8}, {256, 257, 431}, {4, 8, 20}, 2, 1, 1, 2, {258, 451, 453}},
        {4, {5, 8, 10, 11, 12}, {12}, {3, 8, 8}, {256, 257, 431}, {4, 8, 20}, 2, 1, 1, 2, {258, 451, 453}},
    },
    {
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {0, 4}, {258, 432}, {4, 2}, 1, 1, 1, 1, {259, 455}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {1, 4}, {258, 432}, {4, 2}, 1, 1, 1, 1, {259, 455}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {2, 4}, {258, 433}, {4, 2}, 1, 1, 1, 1, {260, 455}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {3, 4}, {258, 433}, {4, 2}, 1, 1, 1, 1, {260, 455}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {4, 4}, {258, 434}, {4, 2}, 1, 1, 1, 1, {261, 455}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {5, 4}, {258, 434}, {4, 2}, 1, 1, 1, 1, {261, 455}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {6, 4}, {258, 435}, {4, 2}, 1, 1, 1, 1, {262, 455}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {7, 4}, {258, 435}, {4, 2}, 1, 1, 1, 1, {262, 455}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {8, 4}, {258, 436}, {4, 2}, 1, 1, 1, 1, {263, 455}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {9, 4}, {258, 436}, {4, 2}, 1, 1, 1, 1, {263, 455}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {10, 4}, {258, 437}, {4, 2}, 1, 1, 1, 1, {264, 455}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {11, 4}, {258, 437}, {4, 2}, 1, 1, 1, 1, {264, 455}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {12, 4}, {258, 438}, {4, 2}, 1, 1, 1, 1, {265, 455}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {13, 4}, {258, 438}, {4, 2}, 1, 1, 1, 1, {265, 455}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {14, 4}, {258, 439}, {4, 2}, 1, 1, 1, 1, {266, 455}},
        {5, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {15, 4}, {258, 439}, {4, 2}, 1, 1, 1, 1, {266, 455}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {0, 4, 1}, {258}, {4}, 1, 0, 1, 1, {267, 455}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {1, 4, 1}, {258}, {4}, 1, 0, 1, 1, {268, 455}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {2, 4, 1}, {258}, {4}, 1, 0, 1, 1, {269, 455}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {3, 4, 1}, {258}, {4}, 1, 0, 1, 1, {270, 455}},
    },
    {
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {0, 4, 0, -1}, {259, 267, 440}, {2, 1, 1}, 2, 1, 1, 0, {275}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {1, 4, 0, -1}, {260, 268, 441}, {2, 1, 1}, 2, 1, 1, 0, {276}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {2, 4, 0, -1}, {261, 269, 442}, {2, 1, 1}, 2, 1, 1, 0, {277}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {3, 4, 0, -1}, {262, 270, 443}, {2, 1, 1}, 2, 1, 1, 0, {278}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {4, 4, 0, -1}, {263, 271, 444}, {2, 1, 1}, 2, 1, 1, 0, {279}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {5, 4, 0, -1}, {264, 272, 445}, {2, 1, 1}, 2, 1, 1, 0, {280}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {6, 4, 0, -1}, {265, 273, 446}, {2, 1, 1}, 2, 1, 1, 0, {281}},
        {7, {20, 17, 18, 3, 21, 22, 23, 24}, {24}, {7, 4, 0, -1}, {266, 274, 447}, {2, 1, 1}, 2, 1, 1, 0, {282}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {0, 4, 0, -1}, {259, 267, 275, 424}, {2, 1, 1, 16}, 3, 1, 1, 0, {283}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {1, 4, 0, -1}, {260, 268, 276, 424}, {2, 1, 1, 16}, 3, 1, 1, 0, {283}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {2, 4, 0, -1}, {261, 269, 277, 424}, {2, 1, 1, 16}, 3, 1, 1, 0, {283}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {3, 4, 0, -1}, {262, 270, 278, 424}, {2, 1, 1, 16}, 3, 1, 1, 0, {283}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {4, 4, 0, -1}, {263, 271, 279, 424}, {2, 1, 1, 16}, 3, 1, 1, 0, {283}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {5, 4, 0, -1}, {264, 272, 280, 424}, {2, 1, 1, 16}, 3, 1, 1, 0, {283}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {6, 4, 0, -1}, {265, 273, 281, 424}, {2, 1, 1, 16}, 3, 1, 1, 0, {283}},
        {8, {20, 17, 18, 3, 21, 22, 23, 24, 25}, {25}, {7, 4, 0, -1}, {266, 274, 282, 424}, {2, 1, 1, 16}, 3, 1, 1, 0, {283}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {4, 4, 1}, {258}, {4}, 1, 0, 1, 1, {271, 455}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {5, 4, 1}, {258}, {4}, 1, 0, 1, 1, {272, 455}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {6, 4, 1}, {258}, {4}, 1, 0, 1, 1, {273, 455}},
        {6, {12, 13, 19, 3, 14, 15, 16, 20, 17, 18}, {20, 17, 18}, {7, 4, 1}, {258}, {4}, 1, 0, 1, 1, {274, 455}},
    },
    {
        {10, {25, 22, 27, 9, 10, 4}, {4}, {0, 4, 8}, {285, 284, 283, 449}, {1, 8, 8, 4}, 3, 1, 2, 1, {301, 307, 454}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {1, 4, 8}, {286, 284, 283, 449}, {1, 8, 8, 4}, 3, 1, 2, 1, {301, 308, 454}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {2, 4, 8}, {287, 284, 283, 449}, {1, 8, 8, 4}, 3, 1, 2, 1, {301, 309, 454}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {3, 4, 8}, {288, 284, 283, 449}, {1, 8, 8, 4}, 3, 1, 2, 1, {301, 310, 454}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {4, 4, 8}, {289, 284, 283, 449}, {1, 8, 8, 4}, 3, 1, 2, 1, {301, 311, 454}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {5, 4, 8}, {290, 284, 283, 449}, {1, 8, 8, 4}, 3, 1, 2, 1, {301, 312, 454}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {6, 4, 8}, {291, 284, 283, 449}, {1, 8, 8, 4}, 3, 1, 2, 1, {301, 313, 454}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {7, 4, 8}, {292, 284, 283, 449}, {1, 8, 8, 4}, 3, 1, 2, 1, {301, 314, 454}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {8, 4, 8}, {293, 284, 283, 449}, {1, 8, 8, 4}, 3, 1, 2, 1, {301, 315, 454}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {9, 4, 8}, {294, 284, 283, 449}, {1, 8, 8, 4}, 3, 1, 2, 1, {301, 316, 454}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {10, 4, 8}, {295, 284, 283, 449}, {1, 8, 8, 4}, 3, 1, 2, 1, {301, 317, 454}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {11, 4, 8}, {296, 284, 283, 449}, {1, 8, 8, 4}, 3, 1, 2, 1, {301, 318, 454}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {12, 4, 8}, {297, 284, 283, 449}, {1, 8, 8, 4}, 3, 1, 2, 1, {301, 319, 454}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {13, 4, 8}, {298, 284, 283, 449}, {1, 8, 8, 4}, 3, 1, 2, 1, {301, 320, 454}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {14, 4, 8}, {299, 284, 283, 449}, {1, 8, 8, 4}, 3, 1, 2, 1, {301, 321, 454}},
        {10, {25, 22, 27, 9, 10, 4}, {4}, {15, 4, 8}, {300, 284, 283, 449}, {1, 8, 8, 4}, 3, 1, 2, 1, {301, 322, 454}},
        {9, {26, 0, 6}, {6}, {0, 9, 2, 4}, {448}, {16}, 0, 1, 0, 1, {450}},
        {9, {26, 0, 6}, {6}, {1, 9, 2, 4}, {448}, {16}, 0, 1, 0, 1, {450}},
        {9, {26, 0, 6}, {6}, {2, 9, 2, 4}, {448}, {16}, 0, 1, 0, 1, {450}},
        {9, {26, 0, 6}, {6}, {3, 9, 2, 4}, {448}, {16}, 0, 1, 0, 1, {450}},
    },
    {
        {2, {6}, {6}, {}, {452}, {4}, 0, 1, 0, 0, {}},
        {2, {6}, {6}, {1}, {452}, {4}, 0, 1, 0, 0, {}},
        {2, {6}, {6}, {2}, {452}, {4}, 0, 1, 0, 0, {}},
        {2, {6}, {6}, {3}, {452}, {4}, 0, 1, 0, 0, {}},
        {2, {6}, {6}, {4}, {452}, {4}, 0, 1, 0, 0, {}},
        {2, {6}, {6}, {5}, {452}, {4}, 0, 1, 0, 0, {}},
        {2, {6}, {6}, {6}, {452}, {4}, 0, 1, 0, 0, {}},
        {2, {6}, {6}, {7}, {452}, {4}, 0, 1, 0, 0, {}},
        {2, {6}, {6}, {8}, {452}, {4}, 0, 1, 0, 0, {}},
        {2, {6}, {6}, {9}, {452}, {4}, 0, 1, 0, 0, {}},
        {2, {6}, {6}, {10}, {452}, {4}, 0, 1, 0, 0, {}},
        {2, {6}, {6}, {11}, {452}, {4}, 0, 1, 0, 0, {}},
        {2, {6}, {6}, {12}, {452}, {4}, 0, 1, 0, 0, {}},
        {2, {6}, {6}, {13}, {452}, {4}, 0, 1, 0, 0, {}},
        {2, {6}, {6}, {14}, {452}, {4}, 0, 1, 0, 0, {}},
        {2, {6}, {6}, {15}, {452}, {4}, 0, 1, 0, 0, {}},
        {9, {26, 0, 6}, {6}, {0, 9, 2, 4}, {450}, {4}, 0, 1, 0, 1, {452}},
        {9, {26, 0, 6}, {6}, {1, 9, 2, 4}, {450}, {4}, 0, 1, 0, 1, {452}},
        {9, {26, 0, 6}, {6}, {2, 9, 2, 4}, {450}, {4}, 0, 1, 0, 1, {452}},
        {9, {26, 0, 6}, {6}, {3, 9, 2, 4}, {450}, {4}, 0, 1, 0, 1, {452}},
    },
    {
        {3, {5, 7, 8, 9}, {8, 9}, {0, 0, 9}, {302, 453}, {4, 4}, 1, 1, 1, 0, {303}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 0, 9}, {302, 453}, {4, 4}, 1, 1, 1, 0, {303}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 0, 9}, {302, 454}, {4, 16}, 1, 1, 1, 0, {306}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 0, 9}, {302, 454}, {4, 16}, 1, 1, 1, 0, {306}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 1, 9}, {302, 453}, {4, 4}, 1, 1, 1, 0, {303}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 1, 9}, {302, 453}, {4, 4}, 1, 1, 1, 0, {303}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 1, 9}, {302, 454}, {4, 16}, 1, 1, 1, 0, {306}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 1, 9}, {302, 454}, {4, 16}, 1, 1, 1, 0, {306}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 2, 9}, {302, 453}, {4, 4}, 1, 1, 1, 0, {303}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 2, 9}, {302, 453}, {4, 4}, 1, 1, 1, 0, {303}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 2, 9}, {302, 454}, {4, 16}, 1, 1, 1, 0, {306}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 2, 9}, {302, 454}, {4, 16}, 1, 1, 1, 0, {306}},
        {3, {5, 7, 8, 9}, {8, 9}, {0, 3, 9}, {302, 453}, {4, 4}, 1, 1, 1, 0, {303}},
        {3, {5, 7, 8, 9}, {8, 9}, {1, 3, 9}, {302, 453}, {4, 4}, 1, 1, 1, 0, {303}},
        {3, {5, 7, 8, 9}, {8, 9}, {2, 3, 9}, {302, 454}, {4, 16}, 1, 1, 1, 0, {306}},
        {3, {5, 7, 8, 9}, {8, 9}, {3, 3, 9}, {302, 454}, {4, 16}, 1, 1, 1, 0, {306}},
        {11, {4, 1, 5}, {5}, {0, 9}, {301, 451}, {16, 20}, 1, 1, 1, 1, {302, 456}},
        {11, {4, 1, 5}, {5}, {1, 9}, {301, 451}, {16, 20}, 1, 1, 1, 1, {302, 456}},
        {11, {4, 1, 5}, {5}, {2, 9}, {301, 451}, {16, 20}, 1, 1, 1, 1, {302, 456}},
        {11, {4, 1, 5}, {5}, {3, 9}, {301, 451}, {16, 20}, 1, 1, 1, 1, {302, 456}},
    },
    {
        {12, {12, 26, 28, 0, 29}, {29}, {0, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {1, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {2, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {3, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {4, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {5, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {6, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {7, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {8, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {9, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {10, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {11, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {12, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {13, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {14, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {15, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {4, {5, 8, 10, 11, 12}, {12}, {0, 9, 9}, {302, 303, 455}, {4, 8, 24}, 2, 1, 1, 0, {304}},
        {4, {5, 8, 10, 11, 12}, {12}, {1, 9, 9}, {302, 303, 455}, {4, 8, 24}, 2, 1, 1, 0, {304}},
        {4, {5, 8, 10, 11, 12}, {12}, {2, 9, 9}, {302, 303, 455}, {4, 8, 24}, 2, 1, 1, 0, {304}},
        {4, {5, 8, 10, 11, 12}, {12}, {3, 9, 9}, {302, 303, 455}, {4, 8, 24}, 2, 1, 1, 0, {304}},
    },
    {
        {13, {29, 30, 31, 9, 10, 4}, {4}, {0, 4, 9}, {307, 306, 305, 456}, {1, 8, 20, 4}, 3, 1, 1, 0, {323}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {1, 4, 9}, {308, 306, 305, 456}, {1, 8, 20, 4}, 3, 1, 1, 0, {323}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {2, 4, 9}, {309, 306, 305, 456}, {1, 8, 20, 4}, 3, 1, 1, 0, {323}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {3, 4, 9}, {310, 306, 305, 456}, {1, 8, 20, 4}, 3, 1, 1, 0, {323}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {4, 4, 9}, {311, 306, 305, 456}, {1, 8, 20, 4}, 3, 1, 1, 0, {323}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {5, 4, 9}, {312, 306, 305, 456}, {1, 8, 20, 4}, 3, 1, 1, 0, {323}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {6, 4, 9}, {313, 306, 305, 456}, {1, 8, 20, 4}, 3, 1, 1, 0, {323}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {7, 4, 9}, {314, 306, 305, 456}, {1, 8, 20, 4}, 3, 1, 1, 0, {323}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {8, 4, 9}, {315, 306, 305, 456}, {1, 8, 20, 4}, 3, 1, 1, 0, {323}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {9, 4, 9}, {316, 306, 305, 456}, {1, 8, 20, 4}, 3, 1, 1, 0, {323}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {10, 4, 9}, {317, 306, 305, 456}, {1, 8, 20, 4}, 3, 1, 1, 0, {323}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {11, 4, 9}, {318, 306, 305, 456}, {1, 8, 20, 4}, 3, 1, 1, 0, {323}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {12, 4, 9}, {319, 306, 305, 456}, {1, 8, 20, 4}, 3, 1, 1, 0, {323}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {13, 4, 9}, {320, 306, 305, 456}, {1, 8, 20, 4}, 3, 1, 1, 0, {323}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {14, 4, 9}, {321, 306, 305, 456}, {1, 8, 20, 4}, 3, 1, 1, 0, {323}},
        {13, {29, 30, 31, 9, 10, 4}, {4}, {15, 4, 9}, {322, 306, 305, 456}, {1, 8, 20, 4}, 3, 1, 1, 0, {323}},
        {12, {12, 26, 28, 0, 29}, {29}, {16, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {17, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {18, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
        {12, {12, 26, 28, 0, 29}, {29}, {19, 9, 4}, {304, 430}, {4, 16}, 1, 1, 1, 0, {305}},
    },
    {
        {16, {35, 38, 39, 40, 0, 41}, {41}, {}, {324}, {4}, 1, 0, 1, 0, {325}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {1}, {324}, {4}, 1, 0, 1, 0, {325}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {2}, {324}, {4}, 1, 0, 1, 0, {325}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {3}, {324}, {4}, 1, 0, 1, 0, {325}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {4}, {324}, {4}, 1, 0, 1, 0, {325}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {5}, {324}, {4}, 1, 0, 1, 0, {325}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {6}, {324}, {4}, 1, 0, 1, 0, {325}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {7}, {324}, {4}, 1, 0, 1, 0, {325}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {8}, {324}, {4}, 1, 0, 1, 0, {325}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {9}, {324}, {4}, 1, 0, 1, 0, {325}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {10}, {324}, {4}, 1, 0, 1, 0, {325}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {11}, {324}, {4}, 1, 0, 1, 0, {325}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {12}, {324}, {4}, 1, 0, 1, 0, {325}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {13}, {324}, {4}, 1, 0, 1, 0, {325}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {14}, {324}, {4}, 1, 0, 1, 0, {325}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {15}, {324}, {4}, 1, 0, 1, 0, {325}},
        {14, {4, 32, 33, 34, 35}, {34, 35}, {}, {323}, {16}, 1, 0, 1, 0, {324}},
        {14, {4, 32, 33, 34, 35}, {34, 35}, {1}, {323}, {16}, 1, 0, 1, 0, {324}},
        {14, {4, 32, 33, 34, 35}, {34, 35}, {2}, {323}, {16}, 1, 0, 1, 0, {324}},
        {14, {4, 32, 33, 34, 35}, {34, 35}, {3}, {323}, {16}, 1, 0, 1, 0, {324}},
    },
    {
        {17, {41, 37, 3, 42, 43, 0, 44, 45}, {44, 45}, {0, 16}, {326, 325}, {2, 20}, 2, 0, 1, 0, {327}},
        {17, {41, 37, 3, 42, 43, 0, 44, 45}, {44, 45}, {1, 16}, {326, 325}, {2, 20}, 2, 0, 1, 0, {327}},
        {17, {41, 37, 3, 42, 43, 0, 44, 45}, {44, 45}, {2, 16}, {326, 325}, {2, 20}, 2, 0, 1, 0, {327}},
        {17, {41, 37, 3, 42, 43, 0, 44, 45}, {44, 45}, {3, 16}, {326, 325}, {2, 20}, 2, 0, 1, 0, {327}},
        {17, {41, 37, 3, 42, 43, 0, 44, 45}, {44, 45}, {4, 16}, {326, 325}, {2, 20}, 2, 0, 1, 0, {327}},
        {17, {41, 37, 3, 42, 43, 0, 44, 45}, {44, 45}, {5, 16}, {326, 325}, {2, 20}, 2, 0, 1, 0, {327}},
        {17, {41, 37, 3, 42, 43, 0, 44, 45}, {44, 45}, {6, 16}, {326, 325}, {2, 20}, 2, 0, 1, 0, {327}},
        {17, {41, 37, 3, 42, 43, 0, 44, 45}, {44, 45}, {7, 16}, {326, 325}, {2, 20}, 2, 0, 1, 0, {327}},
        {17, {41, 37, 3, 42, 43, 0, 44, 45}, {44, 45}, {8, 16}, {326, 325}, {2, 20}, 2, 0, 1, 0, {327}},
        {17, {41, 37, 3, 42, 43, 0, 44, 45}, {44, 45}, {9, 16}, {326, 325}, {2, 20}, 2, 0, 1, 0, {327}},
        {17, {41, 37, 3, 42, 43, 0, 44, 45}, {44, 45}, {10, 16}, {326, 325}, {2, 20}, 2, 0, 1, 0, {327}},
        {17, {41, 37, 3, 42, 43, 0, 44, 45}, {44, 45}, {11, 16}, {326, 325}, {2, 20}, 2, 0, 1, 0, {327}},
        {17, {41, 37, 3, 42, 43, 0, 44, 45}, {44, 45}, {12, 16}, {326, 325}, {2, 20}, 2, 0, 1, 0, {327}},
        {17, {41, 37, 3, 42, 43, 0, 44, 45}, {44, 45}, {13, 16}, {326, 325}, {2, 20}, 2, 0, 1, 0, {327}},
        {17, {41, 37, 3, 42, 43, 0, 44, 45}, {44, 45}, {14, 16}, {326, 325}, {2, 20}, 2, 0, 1, 0, {327}},
        {17, {41, 37, 3, 42, 43, 0, 44, 45}, {44, 45}, {15, 16}, {326, 325}, {2, 20}, 2, 0, 1, 0, {327}},
        {15, {34, 36, 37}, {37}, {}, {324}, {4}, 1, 0, 1, 0, {326}},
        {15, {34, 36, 37}, {37}, {1}, {324}, {4}, 1, 0, 1, 0, {326}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {18}, {324}, {4}, 1, 0, 1, 0, {325}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {19}, {324}, {4}, 1, 0, 1, 0, {325}},
    },
    {
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {16}, {324}, {4}, 1, 0, 1, 0, {325}},
        {16, {35, 38, 39, 40, 0, 41}, {41}, {17}, {324}, {4}, 1, 0, 1, 0, {325}},
        {},
        {},
    },
    {
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {18, {44, 45, 46}, {46}, {}, {327}, {16}, 1, 0, 0, 0, {}},
        {},
        {},
        {},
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

extern "C" int prepare_megakernel_draft() { return prepare(); }

extern "C" int launch_megakernel_draft(void* const* tensors, void* stream) {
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
