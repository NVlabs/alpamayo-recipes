// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// draft_with_context.cu: a megakernel, one persistent CUDA kernel for a whole stage, for DRIVE AGX Thor (20 SMs).
//
// A draft: a block of the drafter (its layers, the language model's head over the block's rows, the choice of each
// row's candidates and the selector's walk), on the drafter's E4M3 weights and cache. Before the layers,
// the kept rows of the round before are projected into the drafter's context:
//
//     taps8 = quantize(taps);  h8 = norm(fc(taps8));  k, v = context_kv(h8)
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
// 1031 instructions on 508 barriers.
//
//     int prepare_megakernel_draft_with_context()                                    once, before the first launch
//     int launch_megakernel_draft_with_context(void* const* tensors, void* stream)   0, or a CUDA error code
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
//     47  taps         fp16         [32, 10240]
//     48  taps8        E4M3         [32, 10240]
//     49  h            fp16         [32, 2048]
//     50  h8           E4M3         [32, 2048]
//     51  fc           E4M3         [2048, 10240]
//     52  hidden_norm  fp16         [2048]
//     53  context_kv   E4M3         [10240, 2048]
//     54  s            fp32         [14]
//
// Build: the recipe's Makefile compiles this file into the engine's library with
//
//     nvcc -c -Xcompiler=-fPIC -O3 -std=c++20 --use_fast_math --extended-lambda --expt-relaxed-constexpr -DNDEBUG
//          -diag-suppress=177,2361 -gencode=arch=compute_110a,code=sm_110a -I kernels/megakernel draft_with_context.cu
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
// namespace megakernel_draft_with_context: every megakernel source defines MKConfig, MKGlobals and the dispatch for its
// own program, and the engine's library holds all of them.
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

namespace megakernel_draft_with_context {

using namespace megakernel;

struct MKConfig : default_config {
    static constexpr int CLUSTER_SIZE = 1;
    static constexpr bool CONTROLLER_INPUT_WAIT = true;
};

struct MKGlobals {
    mk::gl<int, 1, -1, -1, -1> instructions;
    mk::gl<int, 1, 1, -1, -1> barriers;
    mk::gl<float, -1, -1, -1, -1> tensor_0;
    mk::gl<__half, -1, -1, -1, -1> tensor_1;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 32, 128>> tensor_2;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 128, 128>> tensor_3;
    mk::gl<__half, -1, -1, -1, -1> tensor_4;
    mk::gl<__half, -1, -1, -1, -1> tensor_5;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 32, 128>> tensor_6;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 128, 128>> tensor_7;
    mk::gl<float, -1, -1, -1, -1> tensor_8;
    mk::gl<int, -1, -1, -1, -1> tensor_9;
    mk::gl<float, -1, -1, -1, -1> tensor_10;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 64, 128>> tensor_11;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 64, 128>> tensor_12;
    mk::gl<float, -1, -1, -1, -1> tensor_13;
    mk::gl<int, -1, -1, -1, -1> tensor_14;
    mk::gl<float, -1, -1, -1, -1> tensor_15;
    mk::gl<__half, -1, -1, -1, -1> tensor_16;
    mk::gl<float, -1, -1, -1, -1> tensor_17;
    mk::gl<__half, -1, -1, -1, -1, mk::st<__half, 32, 512>> tensor_18;
    mk::gl<int, -1, -1, -1, -1> tensor_19;
    mk::gl<__half, -1, -1, -1, -1, mk::st<__half, 128, 128>> tensor_20;
    mk::gl<float, -1, -1, -1, -1> tensor_21;
    mk::gl<float, -1, -1, -1, -1> tensor_22;
    mk::gl<float, -1, -1, -1, -1> tensor_23;
    mk::gl<float, -1, -1, -1, -1> tensor_24;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 32, 128>> tensor_25;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 128, 128>> tensor_26;
    mk::gl<float, -1, -1, -1, -1> tensor_27;
    mk::gl<float, -1, -1, -1, -1> tensor_28;
    mk::gl<__half, -1, -1, -1, -1> tensor_29;
    mk::gl<float, -1, -1, -1, -1> tensor_30;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 128, 128>> tensor_31;
    mk::gl<float, -1, -1, -1, -1> tensor_32;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 32, 128>> tensor_33;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 128, 128>> tensor_34;
    mk::gl<float, -1, -1, -1, -1> tensor_35;
    mk::gl<float, -1, -1, -1, -1> tensor_36;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 32, 128>> tensor_37;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 128, 128>> tensor_38;
    mk::gl<float, -1, -1, -1, -1> tensor_39;
    mk::gl<float, -1, -1, -1, -1> tensor_40;
    mk::gl<float, -1, -1, -1, -1> tensor_41;
    mk::gl<__half, -1, -1, -1, -1, mk::st<__half, 32, 512>> tensor_42;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 32, 128>> tensor_43;
    mk::gl<__half, -1, -1, -1, -1, mk::st<__half, 128, 128>> tensor_44;
    mk::gl<__half, -1, -1, -1, -1> tensor_45;
    mk::gl<__nv_fp8_e4m3, -1, -1, -1, -1, mk::st<__nv_fp8_e4m3, 128, 128>> tensor_46;
    mk::gl<float, -1, -1, -1, -1> tensor_47;
    mk::gl<int, -1, -1, -1, -1> tensor_48;
    mk::gl<double, -1, -1, -1, -1> tensor_49;
    mk::gl<__half, -1, -1, -1, -1> tensor_50;
    mk::gl<__half, -1, -1, -1, -1> tensor_51;
    mk::gl<int, -1, -1, -1, -1> tensor_52;
    mk::gl<int, -1, -1, -1, -1> tensor_53;
    mk::gl<int, -1, -1, -1, -1> tensor_54;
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
        else if constexpr (I == 47) return tensor_47;
        else if constexpr (I == 48) return tensor_48;
        else if constexpr (I == 49) return tensor_49;
        else if constexpr (I == 50) return tensor_50;
        else if constexpr (I == 51) return tensor_51;
        else if constexpr (I == 52) return tensor_52;
        else if constexpr (I == 53) return tensor_53;
        else if constexpr (I == 54) return tensor_54;
    }
};

template <WorkerType worker_type, typename T, typename Config, typename Globals, typename... Args>
__device__ __forceinline__ static T dispatch_instruction(const int icode, Args &...args) {
    int ic = icode;
    if (ic == 0) return megakernel::dispatch_instruction<Noop<MKConfig, MKGlobals>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 1) return megakernel::dispatch_instruction<A2eFdQuant<MKConfig, MKGlobals, 1,0,2,2>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 2) return megakernel::dispatch_instruction<A2eFdLinear<MKConfig, MKGlobals, 2,3,0,4,4>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 3) return megakernel::dispatch_instruction<A2eFdNormCodes<MKConfig, MKGlobals, 4,5,0,6,6>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 4) return megakernel::dispatch_instruction<A2eFdContextKv<MKConfig, MKGlobals, 6,7,8,9,0,10,11,12,13,11,12,13>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 5) return megakernel::dispatch_instruction<A2eFdNormSeed<MKConfig, MKGlobals, 16,9,15,17,18,17,18>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 6) return megakernel::dispatch_instruction<A2eFdIdle<MKConfig, MKGlobals, 19,19>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 7) return megakernel::dispatch_instruction<A2eFdCoeff<MKConfig, MKGlobals, 18,20,21,22,21,22>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 8) return megakernel::dispatch_instruction<A2eFdConvIn<MKConfig, MKGlobals, 18,21,23,24,25,25>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 9) return megakernel::dispatch_instruction<A2eFdQ<MKConfig, MKGlobals, 25,26,8,9,27,28,10,29,11,12,29,11,12>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 10) return megakernel::dispatch_instruction<A2eFdKv<MKConfig, MKGlobals, 25,26,8,9,27,28,10,29,11,12,29,11,12>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 11) return megakernel::dispatch_instruction<A2eFdAttentionLate<MKConfig, MKGlobals, 29,11,12,9,30,31,13,32,32>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 12) return megakernel::dispatch_instruction<A2eFdAttentionEarly<MKConfig, MKGlobals, 29,11,12,9,30,31,13,32,33,33>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 13) return megakernel::dispatch_instruction<A2eFdFetch<MKConfig, MKGlobals, 34,14,19,19>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 14) return megakernel::dispatch_instruction<A2eFdConvOut<MKConfig, MKGlobals, 33,31,35,22,23,17,17>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 15) return megakernel::dispatch_instruction<A2eFdNorm<MKConfig, MKGlobals, 17,15,18,18>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 16) return megakernel::dispatch_instruction<A2eFdGateTake<MKConfig, MKGlobals, 25,34,36,14,37,37>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 17) return megakernel::dispatch_instruction<A2eFdConvOut<MKConfig, MKGlobals, 37,38,39,22,23,17,17>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 18) return megakernel::dispatch_instruction<A2eFdNormLast<MKConfig, MKGlobals, 17,40,41,42,43,42,43>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 19) return megakernel::dispatch_instruction<A2eFdProject<MKConfig, MKGlobals, 42,44,45,45>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 20) return megakernel::dispatch_instruction<A2eFdHead<MKConfig, MKGlobals, 43,46,47,48,14,49,49>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 21) return megakernel::dispatch_instruction<A2eFdScores<MKConfig, MKGlobals, 49,45,9,50,51,14,52,53,52,53>, worker_type, T>(args...);
    asm volatile("" : "+r"(ic));
    if (ic == 22) return megakernel::dispatch_instruction<A2eFdWalk<MKConfig, MKGlobals, 52,53,54,54>, worker_type, T>(args...);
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
using megakernel_draft_with_context::MKConfig;
using megakernel_draft_with_context::MKGlobals;

constexpr int SMS = 20;
constexpr int WAVES = 52;
constexpr int TENSORS = 55;
constexpr int BARRIERS = 508;
static_assert(MKConfig::NUM_THREADS == 384 && MKConfig::DYNAMIC_SHARED_MEMORY == 230400);

const int ARGUMENT[TENSORS] = {54, 47, 48, 51, 49, 52, 50, 53, 2, 1, 38, 9, 10, 22, 18, 34, 0, 3, 4, 33, 35, 5, 6, 36, 43, 7, 39, 31, 37, 8, 30, 40, 11, 12, 41, 44, 45, 13, 42, 46, 32, 26, 14, 15, 27, 16, 23, 24, 25, 17, 28, 29, 20, 21, 19};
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
    {AT(tensor_46), 48}, {AT(tensor_47), 49}, {AT(tensor_48), 50}, {AT(tensor_49), 51}, {AT(tensor_50), 52}, {AT(tensor_51), 53}, {AT(tensor_52), 54}, {AT(tensor_53), 55},
    {AT(tensor_54), 56}
};
const dim_t DIMS[] = {
    {DIM(instructions, depth), 52}, {DIM(instructions, rows), 20}, {DIM(instructions, cols), 64}, {DIM(barriers, rows), 1},
    {DIM(barriers, cols), 508}, {DIM(tensor_0, batch), 1}, {DIM(tensor_0, depth), 1}, {DIM(tensor_0, rows), 1},
    {DIM(tensor_0, cols), 14}, {DIM(tensor_1, batch), 1}, {DIM(tensor_1, depth), 1}, {DIM(tensor_1, rows), 32},
    {DIM(tensor_1, cols), 10240}, {DIM(tensor_2, batch), 1}, {DIM(tensor_2, depth), 1}, {DIM(tensor_2, rows), 32},
    {DIM(tensor_2, cols), 10240}, {DIM(tensor_3, batch), 1}, {DIM(tensor_3, depth), 1}, {DIM(tensor_3, rows), 2048},
    {DIM(tensor_3, cols), 10240}, {DIM(tensor_4, batch), 1}, {DIM(tensor_4, depth), 1}, {DIM(tensor_4, rows), 32},
    {DIM(tensor_4, cols), 2048}, {DIM(tensor_5, batch), 1}, {DIM(tensor_5, depth), 1}, {DIM(tensor_5, rows), 1},
    {DIM(tensor_5, cols), 2048}, {DIM(tensor_6, batch), 1}, {DIM(tensor_6, depth), 1}, {DIM(tensor_6, rows), 32},
    {DIM(tensor_6, cols), 2048}, {DIM(tensor_7, batch), 1}, {DIM(tensor_7, depth), 1}, {DIM(tensor_7, rows), 10240},
    {DIM(tensor_7, cols), 2048}, {DIM(tensor_8, batch), 1}, {DIM(tensor_8, depth), 1}, {DIM(tensor_8, rows), 6656},
    {DIM(tensor_8, cols), 128}, {DIM(tensor_9, batch), 1}, {DIM(tensor_9, depth), 1}, {DIM(tensor_9, rows), 1},
    {DIM(tensor_9, cols), 5}, {DIM(tensor_10, batch), 1}, {DIM(tensor_10, depth), 1}, {DIM(tensor_10, rows), 5},
    {DIM(tensor_10, cols), 128}, {DIM(tensor_11, batch), 5}, {DIM(tensor_11, depth), 8}, {DIM(tensor_11, rows), 3328},
    {DIM(tensor_11, cols), 256}, {DIM(tensor_12, batch), 5}, {DIM(tensor_12, depth), 8}, {DIM(tensor_12, rows), 3328},
    {DIM(tensor_12, cols), 256}, {DIM(tensor_13, batch), 1}, {DIM(tensor_13, depth), 1}, {DIM(tensor_13, rows), 5},
    {DIM(tensor_13, cols), 8}, {DIM(tensor_14, batch), 1}, {DIM(tensor_14, depth), 1}, {DIM(tensor_14, rows), 1},
    {DIM(tensor_14, cols), 16}, {DIM(tensor_15, batch), 1}, {DIM(tensor_15, depth), 1}, {DIM(tensor_15, rows), 10},
    {DIM(tensor_15, cols), 2048}, {DIM(tensor_16, batch), 1}, {DIM(tensor_16, depth), 1}, {DIM(tensor_16, rows), 135168},
    {DIM(tensor_16, cols), 2048}, {DIM(tensor_17, batch), 1}, {DIM(tensor_17, depth), 1}, {DIM(tensor_17, rows), 32},
    {DIM(tensor_17, cols), 2048}, {DIM(tensor_18, batch), 1}, {DIM(tensor_18, depth), 1}, {DIM(tensor_18, rows), 32},
    {DIM(tensor_18, cols), 2048}, {DIM(tensor_19, batch), 1}, {DIM(tensor_19, depth), 1}, {DIM(tensor_19, rows), 1},
    {DIM(tensor_19, cols), 32}, {DIM(tensor_20, batch), 1}, {DIM(tensor_20, depth), 10}, {DIM(tensor_20, rows), 512},
    {DIM(tensor_20, cols), 2048}, {DIM(tensor_21, batch), 1}, {DIM(tensor_21, depth), 4}, {DIM(tensor_21, rows), 32},
    {DIM(tensor_21, cols), 256}, {DIM(tensor_22, batch), 1}, {DIM(tensor_22, depth), 4}, {DIM(tensor_22, rows), 256},
    {DIM(tensor_22, cols), 32}, {DIM(tensor_23, batch), 10}, {DIM(tensor_23, depth), 2}, {DIM(tensor_23, rows), 2},
    {DIM(tensor_23, cols), 2048}, {DIM(tensor_24, batch), 1}, {DIM(tensor_24, depth), 1}, {DIM(tensor_24, rows), 1},
    {DIM(tensor_24, cols), 10}, {DIM(tensor_25, batch), 1}, {DIM(tensor_25, depth), 1}, {DIM(tensor_25, rows), 32},
    {DIM(tensor_25, cols), 2048}, {DIM(tensor_26, batch), 1}, {DIM(tensor_26, depth), 5}, {DIM(tensor_26, rows), 4096},
    {DIM(tensor_26, cols), 2048}, {DIM(tensor_27, batch), 1}, {DIM(tensor_27, depth), 1}, {DIM(tensor_27, rows), 5},
    {DIM(tensor_27, cols), 3}, {DIM(tensor_28, batch), 1}, {DIM(tensor_28, depth), 1}, {DIM(tensor_28, rows), 5},
    {DIM(tensor_28, cols), 128}, {DIM(tensor_29, batch), 1}, {DIM(tensor_29, depth), 1}, {DIM(tensor_29, rows), 32},
    {DIM(tensor_29, cols), 2048}, {DIM(tensor_30, batch), 1}, {DIM(tensor_30, depth), 1}, {DIM(tensor_30, rows), 5},
    {DIM(tensor_30, cols), 4}, {DIM(tensor_31, batch), 1}, {DIM(tensor_31, depth), 5}, {DIM(tensor_31, rows), 2048},
    {DIM(tensor_31, cols), 2048}, {DIM(tensor_32, batch), 1}, {DIM(tensor_32, depth), 8}, {DIM(tensor_32, rows), 65},
    {DIM(tensor_32, cols), 128}, {DIM(tensor_33, batch), 1}, {DIM(tensor_33, depth), 1}, {DIM(tensor_33, rows), 32},
    {DIM(tensor_33, cols), 2048}, {DIM(tensor_34, batch), 1}, {DIM(tensor_34, depth), 5}, {DIM(tensor_34, rows), 18432},
    {DIM(tensor_34, cols), 2048}, {DIM(tensor_35, batch), 1}, {DIM(tensor_35, depth), 1}, {DIM(tensor_35, rows), 1},
    {DIM(tensor_35, cols), 5}, {DIM(tensor_36, batch), 1}, {DIM(tensor_36, depth), 1}, {DIM(tensor_36, rows), 5},
    {DIM(tensor_36, cols), 2}, {DIM(tensor_37, batch), 1}, {DIM(tensor_37, depth), 1}, {DIM(tensor_37, rows), 32},
    {DIM(tensor_37, cols), 9216}, {DIM(tensor_38, batch), 1}, {DIM(tensor_38, depth), 5}, {DIM(tensor_38, rows), 2048},
    {DIM(tensor_38, cols), 9216}, {DIM(tensor_39, batch), 1}, {DIM(tensor_39, depth), 1}, {DIM(tensor_39, rows), 1},
    {DIM(tensor_39, cols), 5}, {DIM(tensor_40, batch), 1}, {DIM(tensor_40, depth), 1}, {DIM(tensor_40, rows), 1},
    {DIM(tensor_40, cols), 2048}, {DIM(tensor_41, batch), 1}, {DIM(tensor_41, depth), 1}, {DIM(tensor_41, rows), 1},
    {DIM(tensor_41, cols), 1}, {DIM(tensor_42, batch), 1}, {DIM(tensor_42, depth), 1}, {DIM(tensor_42, rows), 32},
    {DIM(tensor_42, cols), 2048}, {DIM(tensor_43, batch), 1}, {DIM(tensor_43, depth), 1}, {DIM(tensor_43, rows), 32},
    {DIM(tensor_43, cols), 2048}, {DIM(tensor_44, batch), 1}, {DIM(tensor_44, depth), 1}, {DIM(tensor_44, rows), 256},
    {DIM(tensor_44, cols), 2048}, {DIM(tensor_45, batch), 1}, {DIM(tensor_45, depth), 1}, {DIM(tensor_45, rows), 32},
    {DIM(tensor_45, cols), 256}, {DIM(tensor_46, batch), 1}, {DIM(tensor_46, depth), 1}, {DIM(tensor_46, rows), 135168},
    {DIM(tensor_46, cols), 2048}, {DIM(tensor_47, batch), 1}, {DIM(tensor_47, depth), 1}, {DIM(tensor_47, rows), 1},
    {DIM(tensor_47, cols), 1}, {DIM(tensor_48, batch), 1}, {DIM(tensor_48, depth), 1}, {DIM(tensor_48, rows), 1},
    {DIM(tensor_48, cols), 1}, {DIM(tensor_49, batch), 1}, {DIM(tensor_49, depth), 20}, {DIM(tensor_49, rows), 32},
    {DIM(tensor_49, cols), 16}, {DIM(tensor_50, batch), 1}, {DIM(tensor_50, depth), 1}, {DIM(tensor_50, rows), 135168},
    {DIM(tensor_50, cols), 256}, {DIM(tensor_51, batch), 1}, {DIM(tensor_51, depth), 1}, {DIM(tensor_51, rows), 135168},
    {DIM(tensor_51, cols), 256}, {DIM(tensor_52, batch), 1}, {DIM(tensor_52, depth), 1}, {DIM(tensor_52, rows), 32},
    {DIM(tensor_52, cols), 16}, {DIM(tensor_53, batch), 1}, {DIM(tensor_53, depth), 1}, {DIM(tensor_53, rows), 32},
    {DIM(tensor_53, cols), 16}, {DIM(tensor_54, batch), 1}, {DIM(tensor_54, depth), 1}, {DIM(tensor_54, rows), 1},
    {DIM(tensor_54, cols), 32}
};
const map_t MAPS[] = {
    {MAP(tensor_2, 0), 4, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 32, 80, 1, 1}, {10240, 128, 327680, 327680}, {128, 32, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_3, 0), 5, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 2048, 80, 1, 1}, {10240, 128, 20971520, 20971520}, {128, 128, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_6, 0), 8, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 32, 16, 1, 1}, {2048, 128, 65536, 65536}, {128, 32, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_7, 0), 9, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 10240, 16, 1, 1}, {2048, 128, 20971520, 20971520}, {128, 128, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_11, 0), 13, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 3328, 2, 8, 5}, {256, 128, 851968, 6815744}, {128, 64, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_12, 0), 14, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 3328, 2, 8, 5}, {256, 128, 851968, 6815744}, {128, 64, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_18, 0), 20, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 5, {64, 32, 32, 1, 1}, {4096, 128, 131072, 131072}, {64, 32, 8, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_20, 0), 22, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 5, {64, 512, 32, 10, 1}, {4096, 128, 2097152, 20971520}, {64, 128, 2, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_25, 0), 27, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 32, 16, 1, 1}, {2048, 128, 65536, 65536}, {128, 32, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_26, 0), 28, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 4096, 16, 5, 1}, {2048, 128, 8388608, 41943040}, {128, 128, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_31, 0), 33, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 2048, 16, 5, 1}, {2048, 128, 4194304, 20971520}, {128, 128, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_33, 0), 35, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 32, 16, 1, 1}, {2048, 128, 65536, 65536}, {128, 32, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_34, 0), 36, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 18432, 16, 5, 1}, {2048, 128, 37748736, 188743680}, {128, 128, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_37, 0), 39, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 32, 72, 1, 1}, {9216, 128, 294912, 294912}, {128, 32, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_38, 0), 40, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 2048, 72, 5, 1}, {9216, 128, 18874368, 94371840}, {128, 128, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_42, 0), 44, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 5, {64, 32, 32, 1, 1}, {4096, 128, 131072, 131072}, {64, 32, 8, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_43, 0), 45, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 32, 16, 1, 1}, {2048, 128, 65536, 65536}, {128, 32, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_44, 0), 46, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 5, {64, 256, 32, 1, 1}, {4096, 128, 1048576, 1048576}, {64, 128, 2, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B},
    {MAP(tensor_46, 0), 48, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, {128, 135168, 16, 1, 1}, {2048, 128, 276824064, 276824064}, {128, 128, 1, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B}
};
#undef AT
#undef DIM
#undef MAP

const instruction_t QUEUES[WAVES][SMS] = {
    {
        {1, {1, 0, 2}, {2}, {0, 11}, {}, {}, 0, 0, 1, 0, {}},
        {1, {1, 0, 2}, {2}, {1, 11}, {}, {}, 0, 0, 1, 0, {}},
        {1, {1, 0, 2}, {2}, {2, 11}, {}, {}, 0, 0, 1, 0, {}},
        {1, {1, 0, 2}, {2}, {3, 11}, {}, {}, 0, 0, 1, 0, {}},
        {1, {1, 0, 2}, {2}, {4, 11}, {}, {}, 0, 0, 1, 0, {}},
        {1, {1, 0, 2}, {2}, {5, 11}, {}, {}, 0, 0, 1, 0, {}},
        {1, {1, 0, 2}, {2}, {6, 11}, {}, {}, 0, 0, 1, 0, {}},
        {1, {1, 0, 2}, {2}, {7, 11}, {}, {}, 0, 0, 1, 0, {}},
        {1, {1, 0, 2}, {2}, {8, 11}, {}, {}, 0, 0, 1, 0, {}},
        {1, {1, 0, 2}, {2}, {9, 11}, {}, {}, 0, 0, 1, 0, {}},
        {1, {1, 0, 2}, {2}, {10, 11}, {}, {}, 0, 0, 1, 0, {}},
        {1, {1, 0, 2}, {2}, {11, 11}, {}, {}, 0, 0, 1, 0, {}},
        {1, {1, 0, 2}, {2}, {12, 11}, {}, {}, 0, 0, 1, 0, {}},
        {1, {1, 0, 2}, {2}, {13, 11}, {}, {}, 0, 0, 1, 0, {}},
        {1, {1, 0, 2}, {2}, {14, 11}, {}, {}, 0, 0, 1, 0, {}},
        {1, {1, 0, 2}, {2}, {15, 11}, {}, {}, 0, 0, 1, 0, {}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {0, 2}, {2}, {16}, 1, 0, 1, 0, {158}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {1, 2}, {2}, {16}, 1, 0, 1, 0, {159}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {2, 2}, {2}, {16}, 1, 0, 1, 0, {160}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {3, 2}, {2}, {16}, 1, 0, 1, 0, {161}},
    },
    {
        {2, {2, 3, 0, 4}, {4}, {0, 12}, {}, {16}, 1, 0, 1, 0, {1}},
        {2, {2, 3, 0, 4}, {4}, {1, 12}, {}, {16}, 1, 0, 1, 0, {1}},
        {2, {2, 3, 0, 4}, {4}, {2, 12}, {}, {16}, 1, 0, 1, 0, {1}},
        {2, {2, 3, 0, 4}, {4}, {3, 12}, {}, {16}, 1, 0, 1, 0, {1}},
        {2, {2, 3, 0, 4}, {4}, {4, 12}, {}, {16}, 1, 0, 1, 0, {1}},
        {2, {2, 3, 0, 4}, {4}, {5, 12}, {}, {16}, 1, 0, 1, 0, {1}},
        {2, {2, 3, 0, 4}, {4}, {6, 12}, {}, {16}, 1, 0, 1, 0, {1}},
        {2, {2, 3, 0, 4}, {4}, {7, 12}, {}, {16}, 1, 0, 1, 0, {1}},
        {2, {2, 3, 0, 4}, {4}, {8, 12}, {}, {16}, 1, 0, 1, 0, {1}},
        {2, {2, 3, 0, 4}, {4}, {9, 12}, {}, {16}, 1, 0, 1, 0, {1}},
        {2, {2, 3, 0, 4}, {4}, {10, 12}, {}, {16}, 1, 0, 1, 0, {1}},
        {2, {2, 3, 0, 4}, {4}, {11, 12}, {}, {16}, 1, 0, 1, 0, {1}},
        {2, {2, 3, 0, 4}, {4}, {12, 12}, {}, {16}, 1, 0, 1, 0, {1}},
        {2, {2, 3, 0, 4}, {4}, {13, 12}, {}, {16}, 1, 0, 1, 0, {1}},
        {2, {2, 3, 0, 4}, {4}, {14, 12}, {}, {16}, 1, 0, 1, 0, {1}},
        {2, {2, 3, 0, 4}, {4}, {15, 12}, {}, {16}, 1, 0, 1, 0, {1}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {4, 4}, {2}, {16}, 1, 0, 1, 0, {314}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {5, 4}, {2}, {16}, 1, 0, 1, 0, {315}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {6, 4}, {2}, {16}, 1, 0, 1, 0, {316}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {7, 4}, {2}, {16}, 1, 0, 1, 0, {317}},
    },
    {
        {3, {4, 5, 0, 6}, {6}, {0, 13}, {1}, {16}, 1, 0, 1, 0, {2}},
        {3, {4, 5, 0, 6}, {6}, {1, 13}, {1}, {16}, 1, 0, 1, 0, {2}},
        {3, {4, 5, 0, 6}, {6}, {2, 13}, {1}, {16}, 1, 0, 1, 0, {2}},
        {3, {4, 5, 0, 6}, {6}, {3, 13}, {1}, {16}, 1, 0, 1, 0, {2}},
        {3, {4, 5, 0, 6}, {6}, {4, 13}, {1}, {16}, 1, 0, 1, 0, {2}},
        {3, {4, 5, 0, 6}, {6}, {5, 13}, {1}, {16}, 1, 0, 1, 0, {2}},
        {3, {4, 5, 0, 6}, {6}, {6, 13}, {1}, {16}, 1, 0, 1, 0, {2}},
        {3, {4, 5, 0, 6}, {6}, {7, 13}, {1}, {16}, 1, 0, 1, 0, {2}},
        {3, {4, 5, 0, 6}, {6}, {8, 13}, {1}, {16}, 1, 0, 1, 0, {2}},
        {3, {4, 5, 0, 6}, {6}, {9, 13}, {1}, {16}, 1, 0, 1, 0, {2}},
        {3, {4, 5, 0, 6}, {6}, {10, 13}, {1}, {16}, 1, 0, 1, 0, {2}},
        {3, {4, 5, 0, 6}, {6}, {11, 13}, {1}, {16}, 1, 0, 1, 0, {2}},
        {3, {4, 5, 0, 6}, {6}, {12, 13}, {1}, {16}, 1, 0, 1, 0, {2}},
        {3, {4, 5, 0, 6}, {6}, {13, 13}, {1}, {16}, 1, 0, 1, 0, {2}},
        {3, {4, 5, 0, 6}, {6}, {14, 13}, {1}, {16}, 1, 0, 1, 0, {2}},
        {3, {4, 5, 0, 6}, {6}, {15, 13}, {1}, {16}, 1, 0, 1, 0, {2}},
        {5, {16, 9, 15, 17, 18}, {17, 18}, {}, {}, {}, 0, 0, 1, 1, {3, 380}},
        {5, {16, 9, 15, 17, 18}, {17, 18}, {1}, {}, {}, 0, 0, 1, 1, {3, 380}},
        {5, {16, 9, 15, 17, 18}, {17, 18}, {2}, {}, {}, 0, 0, 1, 1, {3, 380}},
        {5, {16, 9, 15, 17, 18}, {17, 18}, {3}, {}, {}, 0, 0, 1, 1, {3, 380}},
    },
    {
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {}, {2}, {16}, 1, 0, 1, 1, {22, 371}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {1}, {2}, {16}, 1, 0, 1, 1, {23, 372}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {2}, {2}, {16}, 1, 0, 1, 1, {24, 373}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {3}, {2}, {16}, 1, 0, 1, 1, {25, 374}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {4}, {2}, {16}, 1, 0, 1, 1, {26, 375}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {5}, {2}, {16}, 1, 0, 1, 1, {27, 376}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {6}, {2}, {16}, 1, 0, 1, 1, {28, 377}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {7}, {2}, {16}, 1, 0, 1, 1, {29, 378}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {0, 1}, {2}, {16}, 1, 0, 1, 0, {82}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {1, 1}, {2}, {16}, 1, 0, 1, 0, {83}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {2, 1}, {2}, {16}, 1, 0, 1, 0, {84}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {3, 1}, {2}, {16}, 1, 0, 1, 0, {85}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {4, 1}, {2}, {16}, 1, 0, 1, 0, {86}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {5, 1}, {2}, {16}, 1, 0, 1, 0, {87}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {6, 1}, {2}, {16}, 1, 0, 1, 0, {88}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {7, 1}, {2}, {16}, 1, 0, 1, 0, {89}},
        {8, {18, 21, 23, 24, 25}, {25}, {}, {3, 4}, {4, 8}, 2, 0, 1, 2, {5, 382, 384}},
        {8, {18, 21, 23, 24, 25}, {25}, {1}, {3, 4}, {4, 8}, 2, 0, 1, 2, {5, 382, 384}},
        {8, {18, 21, 23, 24, 25}, {25}, {2}, {3, 4}, {4, 8}, 2, 0, 1, 2, {5, 382, 384}},
        {8, {18, 21, 23, 24, 25}, {25}, {3}, {3, 4}, {4, 8}, 2, 0, 1, 2, {5, 382, 384}},
    },
    {
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {4, 2}, {2}, {16}, 1, 0, 1, 0, {162}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {5, 2}, {2}, {16}, 1, 0, 1, 0, {163}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {6, 2}, {2}, {16}, 1, 0, 1, 0, {164}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {7, 2}, {2}, {16}, 1, 0, 1, 0, {165}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {0, 3}, {2}, {16}, 1, 0, 1, 0, {234}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {1, 3}, {2}, {16}, 1, 0, 1, 0, {235}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {2, 3}, {2}, {16}, 1, 0, 1, 0, {236}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {3, 3}, {2}, {16}, 1, 0, 1, 0, {237}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {4, 3}, {2}, {16}, 1, 0, 1, 0, {238}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {5, 3}, {2}, {16}, 1, 0, 1, 0, {239}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {6, 3}, {2}, {16}, 1, 0, 1, 0, {240}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {7, 3}, {2}, {16}, 1, 0, 1, 0, {241}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {0, 4}, {2}, {16}, 1, 0, 1, 0, {310}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {1, 4}, {2}, {16}, 1, 0, 1, 0, {311}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {2, 4}, {2}, {16}, 1, 0, 1, 0, {312}},
        {4, {6, 7, 8, 9, 0, 10, 11, 12, 13}, {11, 12, 13}, {3, 4}, {2}, {16}, 1, 0, 1, 0, {313}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {0, 0, 1}, {5, 371, 371}, {4, 1, 1}, 1, 2, 1, 1, {14, 386}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {1, 0, 1}, {5, 372, 372}, {4, 1, 1}, 1, 2, 1, 1, {15, 386}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {2, 0, 1}, {5, 373, 373}, {4, 1, 1}, 1, 2, 1, 1, {16, 386}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {3, 0, 1}, {5, 374, 374}, {4, 1, 1}, 1, 2, 1, 1, {17, 386}},
    },
    {
        {6, {19}, {19}, {}, {}, {}, 0, 0, 0, 1, {379}},
        {6, {19}, {19}, {1}, {}, {}, 0, 0, 0, 1, {379}},
        {6, {19}, {19}, {2}, {}, {}, 0, 0, 0, 1, {379}},
        {6, {19}, {19}, {3}, {}, {}, 0, 0, 0, 1, {379}},
        {6, {19}, {19}, {4}, {}, {}, 0, 0, 0, 1, {379}},
        {6, {19}, {19}, {5}, {}, {}, 0, 0, 0, 1, {379}},
        {6, {19}, {19}, {6}, {}, {}, 0, 0, 0, 1, {379}},
        {6, {19}, {19}, {7}, {}, {}, 0, 0, 0, 1, {379}},
        {6, {19}, {19}, {8}, {}, {}, 0, 0, 0, 1, {379}},
        {6, {19}, {19}, {9}, {}, {}, 0, 0, 0, 1, {379}},
        {6, {19}, {19}, {10}, {}, {}, 0, 0, 0, 1, {379}},
        {6, {19}, {19}, {11}, {}, {}, 0, 0, 0, 1, {379}},
        {6, {19}, {19}, {12}, {}, {}, 0, 0, 0, 1, {379}},
        {6, {19}, {19}, {13}, {}, {}, 0, 0, 0, 1, {379}},
        {6, {19}, {19}, {14}, {}, {}, 0, 0, 0, 1, {379}},
        {6, {19}, {19}, {15}, {}, {}, 0, 0, 0, 1, {379}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {4, 0, 1}, {5, 375, 375}, {4, 1, 1}, 1, 2, 1, 1, {18, 386}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {5, 0, 1}, {5, 376, 376}, {4, 1, 1}, 1, 2, 1, 1, {19, 386}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {6, 0, 1}, {5, 377, 377}, {4, 1, 1}, 1, 2, 1, 1, {20, 386}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {7, 0, 1}, {5, 378, 378}, {4, 1, 1}, 1, 2, 1, 1, {21, 386}},
    },
    {
        {7, {18, 20, 21, 22}, {21, 22}, {}, {3}, {4}, 1, 0, 1, 1, {4, 382}},
        {7, {18, 20, 21, 22}, {21, 22}, {1}, {3}, {4}, 1, 0, 1, 1, {4, 382}},
        {7, {18, 20, 21, 22}, {21, 22}, {2}, {3}, {4}, 1, 0, 1, 1, {39, 382}},
        {7, {18, 20, 21, 22}, {21, 22}, {3}, {3}, {4}, 1, 0, 1, 1, {39, 382}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 1}, {3}, {4}, 1, 0, 1, 1, {4, 382}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 1}, {3}, {4}, 1, 0, 1, 1, {4, 382}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 1}, {3}, {4}, 1, 0, 1, 1, {39, 382}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 1}, {3}, {4}, 1, 0, 1, 1, {39, 382}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 2}, {3}, {4}, 1, 0, 1, 1, {4, 382}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 2}, {3}, {4}, 1, 0, 1, 1, {4, 382}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 2}, {3}, {4}, 1, 0, 1, 1, {39, 382}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 2}, {3}, {4}, 1, 0, 1, 1, {39, 382}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 3}, {3}, {4}, 1, 0, 1, 1, {4, 382}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 3}, {3}, {4}, 1, 0, 1, 1, {4, 382}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 3}, {3}, {4}, 1, 0, 1, 1, {39, 382}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 3}, {3}, {4}, 1, 0, 1, 1, {39, 382}},
        {13, {34, 14, 19}, {19}, {0, 1, 2}, {379}, {16}, 0, 1, 0, 1, {381}},
        {13, {34, 14, 19}, {19}, {1, 1, 2}, {379}, {16}, 0, 1, 0, 1, {381}},
        {13, {34, 14, 19}, {19}, {2, 1, 2}, {379}, {16}, 0, 1, 0, 1, {381}},
        {13, {34, 14, 19}, {19}, {3, 1, 2}, {379}, {16}, 0, 1, 0, 1, {381}},
    },
    {
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {}, {5}, {4}, 1, 0, 1, 1, {6, 386}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {1}, {5}, {4}, 1, 0, 1, 1, {6, 386}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {2}, {5}, {4}, 1, 0, 1, 1, {7, 386}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {3}, {5}, {4}, 1, 0, 1, 1, {7, 386}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {4}, {5}, {4}, 1, 0, 1, 1, {8, 386}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {5}, {5}, {4}, 1, 0, 1, 1, {8, 386}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {6}, {5}, {4}, 1, 0, 1, 1, {9, 386}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {7}, {5}, {4}, 1, 0, 1, 1, {9, 386}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {8}, {5}, {4}, 1, 0, 1, 1, {10, 386}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {9}, {5}, {4}, 1, 0, 1, 1, {10, 386}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {10}, {5}, {4}, 1, 0, 1, 1, {11, 386}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {11}, {5}, {4}, 1, 0, 1, 1, {11, 386}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {12}, {5}, {4}, 1, 0, 1, 1, {12, 386}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {13}, {5}, {4}, 1, 0, 1, 1, {12, 386}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {14}, {5}, {4}, 1, 0, 1, 1, {13, 386}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {15}, {5}, {4}, 1, 0, 1, 1, {13, 386}},
        {13, {34, 14, 19}, {19}, {0, 1, 2}, {381}, {4}, 0, 1, 0, 1, {383}},
        {13, {34, 14, 19}, {19}, {1, 1, 2}, {381}, {4}, 0, 1, 0, 1, {383}},
        {13, {34, 14, 19}, {19}, {2, 1, 2}, {381}, {4}, 0, 1, 0, 1, {383}},
        {13, {34, 14, 19}, {19}, {3, 1, 2}, {381}, {4}, 0, 1, 0, 1, {383}},
    },
    {
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {0, 0, 0, -1}, {22, 6, 14}, {1, 2, 1}, 3, 0, 1, 1, {30, 393}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {1, 0, 0, -1}, {23, 7, 15}, {1, 2, 1}, 3, 0, 1, 1, {31, 394}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {2, 0, 0, -1}, {24, 8, 16}, {1, 2, 1}, 3, 0, 1, 1, {32, 395}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {3, 0, 0, -1}, {25, 9, 17}, {1, 2, 1}, 3, 0, 1, 1, {33, 396}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {4, 0, 0, -1}, {26, 10, 18}, {1, 2, 1}, 3, 0, 1, 1, {34, 397}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {5, 0, 0, -1}, {27, 11, 19}, {1, 2, 1}, 3, 0, 1, 1, {35, 398}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {6, 0, 0, -1}, {28, 12, 20}, {1, 2, 1}, 3, 0, 1, 1, {36, 399}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {7, 0, 0, -1}, {29, 13, 21}, {1, 2, 1}, 3, 0, 1, 1, {37, 400}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {0, 0, 0, -1}, {22, 6, 14, 30}, {1, 2, 1, 1}, 4, 0, 1, 2, {38, 393, 401}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {1, 0, 0, -1}, {23, 7, 15, 31}, {1, 2, 1, 1}, 4, 0, 1, 2, {38, 394, 402}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {2, 0, 0, -1}, {24, 8, 16, 32}, {1, 2, 1, 1}, 4, 0, 1, 2, {38, 395, 403}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {3, 0, 0, -1}, {25, 9, 17, 33}, {1, 2, 1, 1}, 4, 0, 1, 2, {38, 396, 404}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {4, 0, 0, -1}, {26, 10, 18, 34}, {1, 2, 1, 1}, 4, 0, 1, 2, {38, 397, 405}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {5, 0, 0, -1}, {27, 11, 19, 35}, {1, 2, 1, 1}, 4, 0, 1, 2, {38, 398, 406}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {6, 0, 0, -1}, {28, 12, 20, 36}, {1, 2, 1, 1}, 4, 0, 1, 2, {38, 399, 407}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {7, 0, 0, -1}, {29, 13, 21, 37}, {1, 2, 1, 1}, 4, 0, 1, 2, {38, 400, 408}},
        {15, {17, 15, 18}, {18}, {0, 1}, {40, 382}, {16, 20}, 1, 1, 1, 1, {41, 387}},
        {15, {17, 15, 18}, {18}, {1, 1}, {40, 382}, {16, 20}, 1, 1, 1, 1, {41, 387}},
        {15, {17, 15, 18}, {18}, {2, 1}, {40, 382}, {16, 20}, 1, 1, 1, 1, {41, 387}},
        {15, {17, 15, 18}, {18}, {3, 1}, {40, 382}, {16, 20}, 1, 1, 1, 1, {41, 387}},
    },
    {
        {14, {33, 31, 35, 22, 23, 17}, {17}, {}, {3, 39, 38, 380}, {4, 8, 8, 4}, 3, 1, 2, 1, {40, 46, 385}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {1}, {3, 39, 38, 380}, {4, 8, 8, 4}, 3, 1, 2, 1, {40, 47, 385}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {2}, {3, 39, 38, 380}, {4, 8, 8, 4}, 3, 1, 2, 1, {40, 48, 385}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {3}, {3, 39, 38, 380}, {4, 8, 8, 4}, 3, 1, 2, 1, {40, 49, 385}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {4}, {3, 39, 38, 380}, {4, 8, 8, 4}, 3, 1, 2, 1, {40, 50, 385}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {5}, {3, 39, 38, 380}, {4, 8, 8, 4}, 3, 1, 2, 1, {40, 51, 385}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {6}, {3, 39, 38, 380}, {4, 8, 8, 4}, 3, 1, 2, 1, {40, 52, 385}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {7}, {3, 39, 38, 380}, {4, 8, 8, 4}, 3, 1, 2, 1, {40, 53, 385}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {8}, {3, 39, 38, 380}, {4, 8, 8, 4}, 3, 1, 2, 1, {40, 54, 385}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {9}, {3, 39, 38, 380}, {4, 8, 8, 4}, 3, 1, 2, 1, {40, 55, 385}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {10}, {3, 39, 38, 380}, {4, 8, 8, 4}, 3, 1, 2, 1, {40, 56, 385}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {11}, {3, 39, 38, 380}, {4, 8, 8, 4}, 3, 1, 2, 1, {40, 57, 385}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {12}, {3, 39, 38, 380}, {4, 8, 8, 4}, 3, 1, 2, 1, {40, 58, 385}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {13}, {3, 39, 38, 380}, {4, 8, 8, 4}, 3, 1, 2, 1, {40, 59, 385}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {14}, {3, 39, 38, 380}, {4, 8, 8, 4}, 3, 1, 2, 1, {40, 60, 385}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {15}, {3, 39, 38, 380}, {4, 8, 8, 4}, 3, 1, 2, 1, {40, 61, 385}},
        {8, {18, 21, 23, 24, 25}, {25}, {0, 1, 1}, {41, 42, 386}, {4, 8, 24}, 2, 1, 1, 2, {43, 388, 390}},
        {8, {18, 21, 23, 24, 25}, {25}, {1, 1, 1}, {41, 42, 386}, {4, 8, 24}, 2, 1, 1, 2, {43, 388, 390}},
        {8, {18, 21, 23, 24, 25}, {25}, {2, 1, 1}, {41, 42, 386}, {4, 8, 24}, 2, 1, 1, 2, {43, 388, 390}},
        {8, {18, 21, 23, 24, 25}, {25}, {3, 1, 1}, {41, 42, 386}, {4, 8, 24}, 2, 1, 1, 2, {43, 388, 390}},
    },
    {
        {6, {19}, {19}, {}, {383}, {4}, 0, 1, 0, 1, {389}},
        {6, {19}, {19}, {1}, {383}, {4}, 0, 1, 0, 1, {389}},
        {6, {19}, {19}, {2}, {383}, {4}, 0, 1, 0, 1, {389}},
        {6, {19}, {19}, {3}, {383}, {4}, 0, 1, 0, 1, {389}},
        {6, {19}, {19}, {4}, {383}, {4}, 0, 1, 0, 1, {389}},
        {6, {19}, {19}, {5}, {383}, {4}, 0, 1, 0, 1, {389}},
        {6, {19}, {19}, {6}, {383}, {4}, 0, 1, 0, 1, {389}},
        {6, {19}, {19}, {7}, {383}, {4}, 0, 1, 0, 1, {389}},
        {6, {19}, {19}, {8}, {383}, {4}, 0, 1, 0, 1, {389}},
        {6, {19}, {19}, {9}, {383}, {4}, 0, 1, 0, 1, {389}},
        {6, {19}, {19}, {10}, {383}, {4}, 0, 1, 0, 1, {389}},
        {6, {19}, {19}, {11}, {383}, {4}, 0, 1, 0, 1, {389}},
        {6, {19}, {19}, {12}, {383}, {4}, 0, 1, 0, 1, {389}},
        {6, {19}, {19}, {13}, {383}, {4}, 0, 1, 0, 1, {389}},
        {6, {19}, {19}, {14}, {383}, {4}, 0, 1, 0, 1, {389}},
        {6, {19}, {19}, {15}, {383}, {4}, 0, 1, 0, 1, {389}},
        {16, {25, 34, 36, 14, 37}, {37}, {16, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {17, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {18, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {19, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
    },
    {
        {7, {18, 20, 21, 22}, {21, 22}, {0, 0, 1}, {41, 384}, {4, 4}, 1, 1, 1, 1, {42, 388}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 0, 1}, {41, 384}, {4, 4}, 1, 1, 1, 1, {42, 388}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 0, 1}, {41, 385}, {4, 16}, 1, 1, 1, 1, {45, 388}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 0, 1}, {41, 385}, {4, 16}, 1, 1, 1, 1, {45, 388}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 1, 1}, {41, 384}, {4, 4}, 1, 1, 1, 1, {42, 388}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 1, 1}, {41, 384}, {4, 4}, 1, 1, 1, 1, {42, 388}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 1, 1}, {41, 385}, {4, 16}, 1, 1, 1, 1, {45, 388}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 1, 1}, {41, 385}, {4, 16}, 1, 1, 1, 1, {45, 388}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 2, 1}, {41, 384}, {4, 4}, 1, 1, 1, 1, {42, 388}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 2, 1}, {41, 384}, {4, 4}, 1, 1, 1, 1, {42, 388}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 2, 1}, {41, 385}, {4, 16}, 1, 1, 1, 1, {45, 388}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 2, 1}, {41, 385}, {4, 16}, 1, 1, 1, 1, {45, 388}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 3, 1}, {41, 384}, {4, 4}, 1, 1, 1, 1, {42, 388}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 3, 1}, {41, 384}, {4, 4}, 1, 1, 1, 1, {42, 388}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 3, 1}, {41, 385}, {4, 16}, 1, 1, 1, 1, {45, 388}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 3, 1}, {41, 385}, {4, 16}, 1, 1, 1, 1, {45, 388}},
        {15, {17, 15, 18}, {18}, {0, 2}, {62, 388}, {16, 20}, 1, 1, 1, 1, {63, 410}},
        {15, {17, 15, 18}, {18}, {1, 2}, {62, 388}, {16, 20}, 1, 1, 1, 1, {63, 410}},
        {15, {17, 15, 18}, {18}, {2, 2}, {62, 388}, {16, 20}, 1, 1, 1, 1, {63, 410}},
        {15, {17, 15, 18}, {18}, {3, 2}, {62, 388}, {16, 20}, 1, 1, 1, 1, {63, 410}},
    },
    {
        {16, {25, 34, 36, 14, 37}, {37}, {0, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {1, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {2, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {3, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {4, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {5, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {6, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {7, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {8, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {9, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {10, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {11, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {12, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {13, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {14, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {16, {25, 34, 36, 14, 37}, {37}, {15, 1}, {43}, {4}, 1, 0, 1, 1, {44, 392}},
        {8, {18, 21, 23, 24, 25}, {25}, {0, 2, 2}, {63, 64, 392}, {4, 8, 20}, 2, 1, 1, 2, {65, 412, 414}},
        {8, {18, 21, 23, 24, 25}, {25}, {1, 2, 2}, {63, 64, 392}, {4, 8, 20}, 2, 1, 1, 2, {65, 412, 414}},
        {8, {18, 21, 23, 24, 25}, {25}, {2, 2, 2}, {63, 64, 392}, {4, 8, 20}, 2, 1, 1, 2, {65, 412, 414}},
        {8, {18, 21, 23, 24, 25}, {25}, {3, 2, 2}, {63, 64, 392}, {4, 8, 20}, 2, 1, 1, 2, {65, 412, 414}},
    },
    {
        {17, {37, 38, 39, 22, 23, 17}, {17}, {0, 0, 1}, {46, 45, 44, 387}, {1, 8, 20, 4}, 3, 1, 2, 1, {62, 100, 391}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {1, 0, 1}, {47, 45, 44, 387}, {1, 8, 20, 4}, 3, 1, 2, 1, {62, 101, 391}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {2, 0, 1}, {48, 45, 44, 387}, {1, 8, 20, 4}, 3, 1, 2, 1, {62, 102, 391}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {3, 0, 1}, {49, 45, 44, 387}, {1, 8, 20, 4}, 3, 1, 2, 1, {62, 103, 391}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {4, 0, 1}, {50, 45, 44, 387}, {1, 8, 20, 4}, 3, 1, 2, 1, {62, 104, 391}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {5, 0, 1}, {51, 45, 44, 387}, {1, 8, 20, 4}, 3, 1, 2, 1, {62, 105, 391}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {6, 0, 1}, {52, 45, 44, 387}, {1, 8, 20, 4}, 3, 1, 2, 1, {62, 106, 391}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {7, 0, 1}, {53, 45, 44, 387}, {1, 8, 20, 4}, 3, 1, 2, 1, {62, 107, 391}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {8, 0, 1}, {54, 45, 44, 387}, {1, 8, 20, 4}, 3, 1, 2, 1, {62, 108, 391}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {9, 0, 1}, {55, 45, 44, 387}, {1, 8, 20, 4}, 3, 1, 2, 1, {62, 109, 391}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {10, 0, 1}, {56, 45, 44, 387}, {1, 8, 20, 4}, 3, 1, 2, 1, {62, 110, 391}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {11, 0, 1}, {57, 45, 44, 387}, {1, 8, 20, 4}, 3, 1, 2, 1, {62, 111, 391}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {12, 0, 1}, {58, 45, 44, 387}, {1, 8, 20, 4}, 3, 1, 2, 1, {62, 112, 391}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {13, 0, 1}, {59, 45, 44, 387}, {1, 8, 20, 4}, 3, 1, 2, 1, {62, 113, 391}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {14, 0, 1}, {60, 45, 44, 387}, {1, 8, 20, 4}, 3, 1, 2, 1, {62, 114, 391}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {15, 0, 1}, {61, 45, 44, 387}, {1, 8, 20, 4}, 3, 1, 2, 1, {62, 115, 391}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {0, 1, 1}, {65}, {4}, 1, 0, 1, 1, {74, 416}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {1, 1, 1}, {65}, {4}, 1, 0, 1, 1, {75, 416}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {2, 1, 1}, {65}, {4}, 1, 0, 1, 1, {76, 416}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {3, 1, 1}, {65}, {4}, 1, 0, 1, 1, {77, 416}},
    },
    {
        {6, {19}, {19}, {}, {389}, {16}, 0, 1, 0, 1, {409}},
        {6, {19}, {19}, {1}, {389}, {16}, 0, 1, 0, 1, {409}},
        {6, {19}, {19}, {2}, {389}, {16}, 0, 1, 0, 1, {409}},
        {6, {19}, {19}, {3}, {389}, {16}, 0, 1, 0, 1, {409}},
        {6, {19}, {19}, {4}, {389}, {16}, 0, 1, 0, 1, {409}},
        {6, {19}, {19}, {5}, {389}, {16}, 0, 1, 0, 1, {409}},
        {6, {19}, {19}, {6}, {389}, {16}, 0, 1, 0, 1, {409}},
        {6, {19}, {19}, {7}, {389}, {16}, 0, 1, 0, 1, {409}},
        {6, {19}, {19}, {8}, {389}, {16}, 0, 1, 0, 1, {409}},
        {6, {19}, {19}, {9}, {389}, {16}, 0, 1, 0, 1, {409}},
        {6, {19}, {19}, {10}, {389}, {16}, 0, 1, 0, 1, {409}},
        {6, {19}, {19}, {11}, {389}, {16}, 0, 1, 0, 1, {409}},
        {6, {19}, {19}, {12}, {389}, {16}, 0, 1, 0, 1, {409}},
        {6, {19}, {19}, {13}, {389}, {16}, 0, 1, 0, 1, {409}},
        {6, {19}, {19}, {14}, {389}, {16}, 0, 1, 0, 1, {409}},
        {6, {19}, {19}, {15}, {389}, {16}, 0, 1, 0, 1, {409}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {4, 1, 1}, {65}, {4}, 1, 0, 1, 1, {78, 416}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {5, 1, 1}, {65}, {4}, 1, 0, 1, 1, {79, 416}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {6, 1, 1}, {65}, {4}, 1, 0, 1, 1, {80, 416}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {7, 1, 1}, {65}, {4}, 1, 0, 1, 1, {81, 416}},
    },
    {
        {7, {18, 20, 21, 22}, {21, 22}, {0, 0, 2}, {63, 390}, {4, 4}, 1, 1, 1, 1, {64, 412}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 0, 2}, {63, 390}, {4, 4}, 1, 1, 1, 1, {64, 412}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 0, 2}, {63, 391}, {4, 16}, 1, 1, 1, 1, {99, 412}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 0, 2}, {63, 391}, {4, 16}, 1, 1, 1, 1, {99, 412}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 1, 2}, {63, 390}, {4, 4}, 1, 1, 1, 1, {64, 412}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 1, 2}, {63, 390}, {4, 4}, 1, 1, 1, 1, {64, 412}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 1, 2}, {63, 391}, {4, 16}, 1, 1, 1, 1, {99, 412}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 1, 2}, {63, 391}, {4, 16}, 1, 1, 1, 1, {99, 412}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 2, 2}, {63, 390}, {4, 4}, 1, 1, 1, 1, {64, 412}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 2, 2}, {63, 390}, {4, 4}, 1, 1, 1, 1, {64, 412}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 2, 2}, {63, 391}, {4, 16}, 1, 1, 1, 1, {99, 412}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 2, 2}, {63, 391}, {4, 16}, 1, 1, 1, 1, {99, 412}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 3, 2}, {63, 390}, {4, 4}, 1, 1, 1, 1, {64, 412}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 3, 2}, {63, 390}, {4, 4}, 1, 1, 1, 1, {64, 412}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 3, 2}, {63, 391}, {4, 16}, 1, 1, 1, 1, {99, 412}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 3, 2}, {63, 391}, {4, 16}, 1, 1, 1, 1, {99, 412}},
        {13, {34, 14, 19}, {19}, {0, 3, 2, 1}, {409}, {16}, 0, 1, 0, 1, {411}},
        {13, {34, 14, 19}, {19}, {1, 3, 2, 1}, {409}, {16}, 0, 1, 0, 1, {411}},
        {13, {34, 14, 19}, {19}, {2, 3, 2, 1}, {409}, {16}, 0, 1, 0, 1, {411}},
        {13, {34, 14, 19}, {19}, {3, 3, 2, 1}, {409}, {16}, 0, 1, 0, 1, {411}},
    },
    {
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {0, 1}, {65, 393}, {4, 2}, 1, 1, 1, 1, {66, 416}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {1, 1}, {65, 393}, {4, 2}, 1, 1, 1, 1, {66, 416}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {2, 1}, {65, 394}, {4, 2}, 1, 1, 1, 1, {67, 416}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {3, 1}, {65, 394}, {4, 2}, 1, 1, 1, 1, {67, 416}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {4, 1}, {65, 395}, {4, 2}, 1, 1, 1, 1, {68, 416}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {5, 1}, {65, 395}, {4, 2}, 1, 1, 1, 1, {68, 416}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {6, 1}, {65, 396}, {4, 2}, 1, 1, 1, 1, {69, 416}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {7, 1}, {65, 396}, {4, 2}, 1, 1, 1, 1, {69, 416}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {8, 1}, {65, 397}, {4, 2}, 1, 1, 1, 1, {70, 416}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {9, 1}, {65, 397}, {4, 2}, 1, 1, 1, 1, {70, 416}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {10, 1}, {65, 398}, {4, 2}, 1, 1, 1, 1, {71, 416}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {11, 1}, {65, 398}, {4, 2}, 1, 1, 1, 1, {71, 416}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {12, 1}, {65, 399}, {4, 2}, 1, 1, 1, 1, {72, 416}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {13, 1}, {65, 399}, {4, 2}, 1, 1, 1, 1, {72, 416}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {14, 1}, {65, 400}, {4, 2}, 1, 1, 1, 1, {73, 416}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {15, 1}, {65, 400}, {4, 2}, 1, 1, 1, 1, {73, 416}},
        {13, {34, 14, 19}, {19}, {0, 3, 2, 1}, {411}, {4}, 0, 1, 0, 1, {413}},
        {13, {34, 14, 19}, {19}, {1, 3, 2, 1}, {411}, {4}, 0, 1, 0, 1, {413}},
        {13, {34, 14, 19}, {19}, {2, 3, 2, 1}, {411}, {4}, 0, 1, 0, 1, {413}},
        {13, {34, 14, 19}, {19}, {3, 3, 2, 1}, {411}, {4}, 0, 1, 0, 1, {413}},
    },
    {
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {0, 1, 0, -1}, {82, 66, 74, 401}, {1, 2, 1, 1}, 3, 1, 1, 1, {90, 423}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {1, 1, 0, -1}, {83, 67, 75, 402}, {1, 2, 1, 1}, 3, 1, 1, 1, {91, 424}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {2, 1, 0, -1}, {84, 68, 76, 403}, {1, 2, 1, 1}, 3, 1, 1, 1, {92, 425}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {3, 1, 0, -1}, {85, 69, 77, 404}, {1, 2, 1, 1}, 3, 1, 1, 1, {93, 426}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {4, 1, 0, -1}, {86, 70, 78, 405}, {1, 2, 1, 1}, 3, 1, 1, 1, {94, 427}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {5, 1, 0, -1}, {87, 71, 79, 406}, {1, 2, 1, 1}, 3, 1, 1, 1, {95, 428}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {6, 1, 0, -1}, {88, 72, 80, 407}, {1, 2, 1, 1}, 3, 1, 1, 1, {96, 429}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {7, 1, 0, -1}, {89, 73, 81, 408}, {1, 2, 1, 1}, 3, 1, 1, 1, {97, 430}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {0, 1, 0, -1}, {82, 66, 74, 90, 385}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {98, 423, 431}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {1, 1, 0, -1}, {83, 67, 75, 91, 385}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {98, 424, 432}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {2, 1, 0, -1}, {84, 68, 76, 92, 385}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {98, 425, 433}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {3, 1, 0, -1}, {85, 69, 77, 93, 385}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {98, 426, 434}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {4, 1, 0, -1}, {86, 70, 78, 94, 385}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {98, 427, 435}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {5, 1, 0, -1}, {87, 71, 79, 95, 385}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {98, 428, 436}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {6, 1, 0, -1}, {88, 72, 80, 96, 385}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {98, 429, 437}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {7, 1, 0, -1}, {89, 73, 81, 97, 385}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {98, 430, 438}},
        {15, {17, 15, 18}, {18}, {0, 3}, {116, 412}, {16, 20}, 1, 1, 1, 1, {117, 417}},
        {15, {17, 15, 18}, {18}, {1, 3}, {116, 412}, {16, 20}, 1, 1, 1, 1, {117, 417}},
        {15, {17, 15, 18}, {18}, {2, 3}, {116, 412}, {16, 20}, 1, 1, 1, 1, {117, 417}},
        {15, {17, 15, 18}, {18}, {3, 3}, {116, 412}, {16, 20}, 1, 1, 1, 1, {117, 417}},
    },
    {
        {14, {33, 31, 35, 22, 23, 17}, {17}, {0, 1, 2}, {100, 99, 98, 410}, {1, 8, 8, 4}, 3, 1, 2, 1, {116, 122, 415}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {1, 1, 2}, {101, 99, 98, 410}, {1, 8, 8, 4}, 3, 1, 2, 1, {116, 123, 415}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {2, 1, 2}, {102, 99, 98, 410}, {1, 8, 8, 4}, 3, 1, 2, 1, {116, 124, 415}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {3, 1, 2}, {103, 99, 98, 410}, {1, 8, 8, 4}, 3, 1, 2, 1, {116, 125, 415}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {4, 1, 2}, {104, 99, 98, 410}, {1, 8, 8, 4}, 3, 1, 2, 1, {116, 126, 415}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {5, 1, 2}, {105, 99, 98, 410}, {1, 8, 8, 4}, 3, 1, 2, 1, {116, 127, 415}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {6, 1, 2}, {106, 99, 98, 410}, {1, 8, 8, 4}, 3, 1, 2, 1, {116, 128, 415}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {7, 1, 2}, {107, 99, 98, 410}, {1, 8, 8, 4}, 3, 1, 2, 1, {116, 129, 415}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {8, 1, 2}, {108, 99, 98, 410}, {1, 8, 8, 4}, 3, 1, 2, 1, {116, 130, 415}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {9, 1, 2}, {109, 99, 98, 410}, {1, 8, 8, 4}, 3, 1, 2, 1, {116, 131, 415}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {10, 1, 2}, {110, 99, 98, 410}, {1, 8, 8, 4}, 3, 1, 2, 1, {116, 132, 415}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {11, 1, 2}, {111, 99, 98, 410}, {1, 8, 8, 4}, 3, 1, 2, 1, {116, 133, 415}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {12, 1, 2}, {112, 99, 98, 410}, {1, 8, 8, 4}, 3, 1, 2, 1, {116, 134, 415}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {13, 1, 2}, {113, 99, 98, 410}, {1, 8, 8, 4}, 3, 1, 2, 1, {116, 135, 415}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {14, 1, 2}, {114, 99, 98, 410}, {1, 8, 8, 4}, 3, 1, 2, 1, {116, 136, 415}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {15, 1, 2}, {115, 99, 98, 410}, {1, 8, 8, 4}, 3, 1, 2, 1, {116, 137, 415}},
        {8, {18, 21, 23, 24, 25}, {25}, {0, 3, 3}, {117, 118, 416}, {4, 8, 24}, 2, 1, 1, 2, {119, 418, 420}},
        {8, {18, 21, 23, 24, 25}, {25}, {1, 3, 3}, {117, 118, 416}, {4, 8, 24}, 2, 1, 1, 2, {119, 418, 420}},
        {8, {18, 21, 23, 24, 25}, {25}, {2, 3, 3}, {117, 118, 416}, {4, 8, 24}, 2, 1, 1, 2, {119, 418, 420}},
        {8, {18, 21, 23, 24, 25}, {25}, {3, 3, 3}, {117, 118, 416}, {4, 8, 24}, 2, 1, 1, 2, {119, 418, 420}},
    },
    {
        {6, {19}, {19}, {}, {413}, {4}, 0, 1, 0, 1, {419}},
        {6, {19}, {19}, {1}, {413}, {4}, 0, 1, 0, 1, {419}},
        {6, {19}, {19}, {2}, {413}, {4}, 0, 1, 0, 1, {419}},
        {6, {19}, {19}, {3}, {413}, {4}, 0, 1, 0, 1, {419}},
        {6, {19}, {19}, {4}, {413}, {4}, 0, 1, 0, 1, {419}},
        {6, {19}, {19}, {5}, {413}, {4}, 0, 1, 0, 1, {419}},
        {6, {19}, {19}, {6}, {413}, {4}, 0, 1, 0, 1, {419}},
        {6, {19}, {19}, {7}, {413}, {4}, 0, 1, 0, 1, {419}},
        {6, {19}, {19}, {8}, {413}, {4}, 0, 1, 0, 1, {419}},
        {6, {19}, {19}, {9}, {413}, {4}, 0, 1, 0, 1, {419}},
        {6, {19}, {19}, {10}, {413}, {4}, 0, 1, 0, 1, {419}},
        {6, {19}, {19}, {11}, {413}, {4}, 0, 1, 0, 1, {419}},
        {6, {19}, {19}, {12}, {413}, {4}, 0, 1, 0, 1, {419}},
        {6, {19}, {19}, {13}, {413}, {4}, 0, 1, 0, 1, {419}},
        {6, {19}, {19}, {14}, {413}, {4}, 0, 1, 0, 1, {419}},
        {6, {19}, {19}, {15}, {413}, {4}, 0, 1, 0, 1, {419}},
        {16, {25, 34, 36, 14, 37}, {37}, {16, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {17, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {18, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {19, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
    },
    {
        {7, {18, 20, 21, 22}, {21, 22}, {0, 0, 3}, {117, 414}, {4, 4}, 1, 1, 1, 1, {118, 418}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 0, 3}, {117, 414}, {4, 4}, 1, 1, 1, 1, {118, 418}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 0, 3}, {117, 415}, {4, 16}, 1, 1, 1, 1, {121, 418}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 0, 3}, {117, 415}, {4, 16}, 1, 1, 1, 1, {121, 418}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 1, 3}, {117, 414}, {4, 4}, 1, 1, 1, 1, {118, 418}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 1, 3}, {117, 414}, {4, 4}, 1, 1, 1, 1, {118, 418}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 1, 3}, {117, 415}, {4, 16}, 1, 1, 1, 1, {121, 418}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 1, 3}, {117, 415}, {4, 16}, 1, 1, 1, 1, {121, 418}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 2, 3}, {117, 414}, {4, 4}, 1, 1, 1, 1, {118, 418}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 2, 3}, {117, 414}, {4, 4}, 1, 1, 1, 1, {118, 418}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 2, 3}, {117, 415}, {4, 16}, 1, 1, 1, 1, {121, 418}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 2, 3}, {117, 415}, {4, 16}, 1, 1, 1, 1, {121, 418}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 3, 3}, {117, 414}, {4, 4}, 1, 1, 1, 1, {118, 418}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 3, 3}, {117, 414}, {4, 4}, 1, 1, 1, 1, {118, 418}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 3, 3}, {117, 415}, {4, 16}, 1, 1, 1, 1, {121, 418}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 3, 3}, {117, 415}, {4, 16}, 1, 1, 1, 1, {121, 418}},
        {15, {17, 15, 18}, {18}, {0, 4}, {138, 418}, {16, 20}, 1, 1, 1, 1, {139, 440}},
        {15, {17, 15, 18}, {18}, {1, 4}, {138, 418}, {16, 20}, 1, 1, 1, 1, {139, 440}},
        {15, {17, 15, 18}, {18}, {2, 4}, {138, 418}, {16, 20}, 1, 1, 1, 1, {139, 440}},
        {15, {17, 15, 18}, {18}, {3, 4}, {138, 418}, {16, 20}, 1, 1, 1, 1, {139, 440}},
    },
    {
        {16, {25, 34, 36, 14, 37}, {37}, {0, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {1, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {2, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {3, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {4, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {5, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {6, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {7, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {8, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {9, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {10, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {11, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {12, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {13, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {14, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {16, {25, 34, 36, 14, 37}, {37}, {15, 3, 1}, {119, 391}, {4, 16}, 1, 1, 1, 1, {120, 422}},
        {8, {18, 21, 23, 24, 25}, {25}, {0, 4, 4}, {139, 140, 422}, {4, 8, 20}, 2, 1, 1, 2, {141, 442, 444}},
        {8, {18, 21, 23, 24, 25}, {25}, {1, 4, 4}, {139, 140, 422}, {4, 8, 20}, 2, 1, 1, 2, {141, 442, 444}},
        {8, {18, 21, 23, 24, 25}, {25}, {2, 4, 4}, {139, 140, 422}, {4, 8, 20}, 2, 1, 1, 2, {141, 442, 444}},
        {8, {18, 21, 23, 24, 25}, {25}, {3, 4, 4}, {139, 140, 422}, {4, 8, 20}, 2, 1, 1, 2, {141, 442, 444}},
    },
    {
        {17, {37, 38, 39, 22, 23, 17}, {17}, {0, 1, 3}, {122, 121, 120, 417}, {1, 8, 20, 4}, 3, 1, 2, 1, {138, 176, 421}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {1, 1, 3}, {123, 121, 120, 417}, {1, 8, 20, 4}, 3, 1, 2, 1, {138, 177, 421}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {2, 1, 3}, {124, 121, 120, 417}, {1, 8, 20, 4}, 3, 1, 2, 1, {138, 178, 421}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {3, 1, 3}, {125, 121, 120, 417}, {1, 8, 20, 4}, 3, 1, 2, 1, {138, 179, 421}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {4, 1, 3}, {126, 121, 120, 417}, {1, 8, 20, 4}, 3, 1, 2, 1, {138, 180, 421}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {5, 1, 3}, {127, 121, 120, 417}, {1, 8, 20, 4}, 3, 1, 2, 1, {138, 181, 421}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {6, 1, 3}, {128, 121, 120, 417}, {1, 8, 20, 4}, 3, 1, 2, 1, {138, 182, 421}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {7, 1, 3}, {129, 121, 120, 417}, {1, 8, 20, 4}, 3, 1, 2, 1, {138, 183, 421}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {8, 1, 3}, {130, 121, 120, 417}, {1, 8, 20, 4}, 3, 1, 2, 1, {138, 184, 421}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {9, 1, 3}, {131, 121, 120, 417}, {1, 8, 20, 4}, 3, 1, 2, 1, {138, 185, 421}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {10, 1, 3}, {132, 121, 120, 417}, {1, 8, 20, 4}, 3, 1, 2, 1, {138, 186, 421}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {11, 1, 3}, {133, 121, 120, 417}, {1, 8, 20, 4}, 3, 1, 2, 1, {138, 187, 421}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {12, 1, 3}, {134, 121, 120, 417}, {1, 8, 20, 4}, 3, 1, 2, 1, {138, 188, 421}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {13, 1, 3}, {135, 121, 120, 417}, {1, 8, 20, 4}, 3, 1, 2, 1, {138, 189, 421}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {14, 1, 3}, {136, 121, 120, 417}, {1, 8, 20, 4}, 3, 1, 2, 1, {138, 190, 421}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {15, 1, 3}, {137, 121, 120, 417}, {1, 8, 20, 4}, 3, 1, 2, 1, {138, 191, 421}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {0, 2, 1}, {141}, {4}, 1, 0, 1, 1, {150, 446}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {1, 2, 1}, {141}, {4}, 1, 0, 1, 1, {151, 446}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {2, 2, 1}, {141}, {4}, 1, 0, 1, 1, {152, 446}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {3, 2, 1}, {141}, {4}, 1, 0, 1, 1, {153, 446}},
    },
    {
        {6, {19}, {19}, {}, {419}, {16}, 0, 1, 0, 1, {439}},
        {6, {19}, {19}, {1}, {419}, {16}, 0, 1, 0, 1, {439}},
        {6, {19}, {19}, {2}, {419}, {16}, 0, 1, 0, 1, {439}},
        {6, {19}, {19}, {3}, {419}, {16}, 0, 1, 0, 1, {439}},
        {6, {19}, {19}, {4}, {419}, {16}, 0, 1, 0, 1, {439}},
        {6, {19}, {19}, {5}, {419}, {16}, 0, 1, 0, 1, {439}},
        {6, {19}, {19}, {6}, {419}, {16}, 0, 1, 0, 1, {439}},
        {6, {19}, {19}, {7}, {419}, {16}, 0, 1, 0, 1, {439}},
        {6, {19}, {19}, {8}, {419}, {16}, 0, 1, 0, 1, {439}},
        {6, {19}, {19}, {9}, {419}, {16}, 0, 1, 0, 1, {439}},
        {6, {19}, {19}, {10}, {419}, {16}, 0, 1, 0, 1, {439}},
        {6, {19}, {19}, {11}, {419}, {16}, 0, 1, 0, 1, {439}},
        {6, {19}, {19}, {12}, {419}, {16}, 0, 1, 0, 1, {439}},
        {6, {19}, {19}, {13}, {419}, {16}, 0, 1, 0, 1, {439}},
        {6, {19}, {19}, {14}, {419}, {16}, 0, 1, 0, 1, {439}},
        {6, {19}, {19}, {15}, {419}, {16}, 0, 1, 0, 1, {439}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {4, 2, 1}, {141}, {4}, 1, 0, 1, 1, {154, 446}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {5, 2, 1}, {141}, {4}, 1, 0, 1, 1, {155, 446}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {6, 2, 1}, {141}, {4}, 1, 0, 1, 1, {156, 446}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {7, 2, 1}, {141}, {4}, 1, 0, 1, 1, {157, 446}},
    },
    {
        {7, {18, 20, 21, 22}, {21, 22}, {0, 0, 4}, {139, 420}, {4, 4}, 1, 1, 1, 1, {140, 442}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 0, 4}, {139, 420}, {4, 4}, 1, 1, 1, 1, {140, 442}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 0, 4}, {139, 421}, {4, 16}, 1, 1, 1, 1, {175, 442}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 0, 4}, {139, 421}, {4, 16}, 1, 1, 1, 1, {175, 442}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 1, 4}, {139, 420}, {4, 4}, 1, 1, 1, 1, {140, 442}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 1, 4}, {139, 420}, {4, 4}, 1, 1, 1, 1, {140, 442}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 1, 4}, {139, 421}, {4, 16}, 1, 1, 1, 1, {175, 442}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 1, 4}, {139, 421}, {4, 16}, 1, 1, 1, 1, {175, 442}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 2, 4}, {139, 420}, {4, 4}, 1, 1, 1, 1, {140, 442}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 2, 4}, {139, 420}, {4, 4}, 1, 1, 1, 1, {140, 442}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 2, 4}, {139, 421}, {4, 16}, 1, 1, 1, 1, {175, 442}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 2, 4}, {139, 421}, {4, 16}, 1, 1, 1, 1, {175, 442}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 3, 4}, {139, 420}, {4, 4}, 1, 1, 1, 1, {140, 442}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 3, 4}, {139, 420}, {4, 4}, 1, 1, 1, 1, {140, 442}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 3, 4}, {139, 421}, {4, 16}, 1, 1, 1, 1, {175, 442}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 3, 4}, {139, 421}, {4, 16}, 1, 1, 1, 1, {175, 442}},
        {13, {34, 14, 19}, {19}, {0, 5, 2, 2}, {439}, {16}, 0, 1, 0, 1, {441}},
        {13, {34, 14, 19}, {19}, {1, 5, 2, 2}, {439}, {16}, 0, 1, 0, 1, {441}},
        {13, {34, 14, 19}, {19}, {2, 5, 2, 2}, {439}, {16}, 0, 1, 0, 1, {441}},
        {13, {34, 14, 19}, {19}, {3, 5, 2, 2}, {439}, {16}, 0, 1, 0, 1, {441}},
    },
    {
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {0, 2}, {141, 423}, {4, 2}, 1, 1, 1, 1, {142, 446}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {1, 2}, {141, 423}, {4, 2}, 1, 1, 1, 1, {142, 446}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {2, 2}, {141, 424}, {4, 2}, 1, 1, 1, 1, {143, 446}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {3, 2}, {141, 424}, {4, 2}, 1, 1, 1, 1, {143, 446}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {4, 2}, {141, 425}, {4, 2}, 1, 1, 1, 1, {144, 446}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {5, 2}, {141, 425}, {4, 2}, 1, 1, 1, 1, {144, 446}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {6, 2}, {141, 426}, {4, 2}, 1, 1, 1, 1, {145, 446}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {7, 2}, {141, 426}, {4, 2}, 1, 1, 1, 1, {145, 446}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {8, 2}, {141, 427}, {4, 2}, 1, 1, 1, 1, {146, 446}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {9, 2}, {141, 427}, {4, 2}, 1, 1, 1, 1, {146, 446}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {10, 2}, {141, 428}, {4, 2}, 1, 1, 1, 1, {147, 446}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {11, 2}, {141, 428}, {4, 2}, 1, 1, 1, 1, {147, 446}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {12, 2}, {141, 429}, {4, 2}, 1, 1, 1, 1, {148, 446}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {13, 2}, {141, 429}, {4, 2}, 1, 1, 1, 1, {148, 446}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {14, 2}, {141, 430}, {4, 2}, 1, 1, 1, 1, {149, 446}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {15, 2}, {141, 430}, {4, 2}, 1, 1, 1, 1, {149, 446}},
        {13, {34, 14, 19}, {19}, {0, 5, 2, 2}, {441}, {4}, 0, 1, 0, 1, {443}},
        {13, {34, 14, 19}, {19}, {1, 5, 2, 2}, {441}, {4}, 0, 1, 0, 1, {443}},
        {13, {34, 14, 19}, {19}, {2, 5, 2, 2}, {441}, {4}, 0, 1, 0, 1, {443}},
        {13, {34, 14, 19}, {19}, {3, 5, 2, 2}, {441}, {4}, 0, 1, 0, 1, {443}},
    },
    {
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {0, 2, 0, -1}, {158, 142, 150, 431}, {1, 2, 1, 1}, 3, 1, 1, 1, {166, 453}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {1, 2, 0, -1}, {159, 143, 151, 432}, {1, 2, 1, 1}, 3, 1, 1, 1, {167, 454}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {2, 2, 0, -1}, {160, 144, 152, 433}, {1, 2, 1, 1}, 3, 1, 1, 1, {168, 455}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {3, 2, 0, -1}, {161, 145, 153, 434}, {1, 2, 1, 1}, 3, 1, 1, 1, {169, 456}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {4, 2, 0, -1}, {162, 146, 154, 435}, {1, 2, 1, 1}, 3, 1, 1, 1, {170, 457}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {5, 2, 0, -1}, {163, 147, 155, 436}, {1, 2, 1, 1}, 3, 1, 1, 1, {171, 458}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {6, 2, 0, -1}, {164, 148, 156, 437}, {1, 2, 1, 1}, 3, 1, 1, 1, {172, 459}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {7, 2, 0, -1}, {165, 149, 157, 438}, {1, 2, 1, 1}, 3, 1, 1, 1, {173, 460}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {0, 2, 0, -1}, {158, 142, 150, 166, 415}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {174, 453, 461}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {1, 2, 0, -1}, {159, 143, 151, 167, 415}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {174, 454, 462}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {2, 2, 0, -1}, {160, 144, 152, 168, 415}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {174, 455, 463}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {3, 2, 0, -1}, {161, 145, 153, 169, 415}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {174, 456, 464}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {4, 2, 0, -1}, {162, 146, 154, 170, 415}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {174, 457, 465}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {5, 2, 0, -1}, {163, 147, 155, 171, 415}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {174, 458, 466}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {6, 2, 0, -1}, {164, 148, 156, 172, 415}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {174, 459, 467}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {7, 2, 0, -1}, {165, 149, 157, 173, 415}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {174, 460, 468}},
        {15, {17, 15, 18}, {18}, {0, 5}, {192, 442}, {16, 20}, 1, 1, 1, 1, {193, 447}},
        {15, {17, 15, 18}, {18}, {1, 5}, {192, 442}, {16, 20}, 1, 1, 1, 1, {193, 447}},
        {15, {17, 15, 18}, {18}, {2, 5}, {192, 442}, {16, 20}, 1, 1, 1, 1, {193, 447}},
        {15, {17, 15, 18}, {18}, {3, 5}, {192, 442}, {16, 20}, 1, 1, 1, 1, {193, 447}},
    },
    {
        {14, {33, 31, 35, 22, 23, 17}, {17}, {0, 2, 4}, {176, 175, 174, 440}, {1, 8, 8, 4}, 3, 1, 2, 1, {192, 198, 445}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {1, 2, 4}, {177, 175, 174, 440}, {1, 8, 8, 4}, 3, 1, 2, 1, {192, 199, 445}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {2, 2, 4}, {178, 175, 174, 440}, {1, 8, 8, 4}, 3, 1, 2, 1, {192, 200, 445}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {3, 2, 4}, {179, 175, 174, 440}, {1, 8, 8, 4}, 3, 1, 2, 1, {192, 201, 445}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {4, 2, 4}, {180, 175, 174, 440}, {1, 8, 8, 4}, 3, 1, 2, 1, {192, 202, 445}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {5, 2, 4}, {181, 175, 174, 440}, {1, 8, 8, 4}, 3, 1, 2, 1, {192, 203, 445}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {6, 2, 4}, {182, 175, 174, 440}, {1, 8, 8, 4}, 3, 1, 2, 1, {192, 204, 445}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {7, 2, 4}, {183, 175, 174, 440}, {1, 8, 8, 4}, 3, 1, 2, 1, {192, 205, 445}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {8, 2, 4}, {184, 175, 174, 440}, {1, 8, 8, 4}, 3, 1, 2, 1, {192, 206, 445}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {9, 2, 4}, {185, 175, 174, 440}, {1, 8, 8, 4}, 3, 1, 2, 1, {192, 207, 445}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {10, 2, 4}, {186, 175, 174, 440}, {1, 8, 8, 4}, 3, 1, 2, 1, {192, 208, 445}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {11, 2, 4}, {187, 175, 174, 440}, {1, 8, 8, 4}, 3, 1, 2, 1, {192, 209, 445}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {12, 2, 4}, {188, 175, 174, 440}, {1, 8, 8, 4}, 3, 1, 2, 1, {192, 210, 445}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {13, 2, 4}, {189, 175, 174, 440}, {1, 8, 8, 4}, 3, 1, 2, 1, {192, 211, 445}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {14, 2, 4}, {190, 175, 174, 440}, {1, 8, 8, 4}, 3, 1, 2, 1, {192, 212, 445}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {15, 2, 4}, {191, 175, 174, 440}, {1, 8, 8, 4}, 3, 1, 2, 1, {192, 213, 445}},
        {8, {18, 21, 23, 24, 25}, {25}, {0, 5, 5}, {193, 194, 446}, {4, 8, 24}, 2, 1, 1, 2, {195, 448, 450}},
        {8, {18, 21, 23, 24, 25}, {25}, {1, 5, 5}, {193, 194, 446}, {4, 8, 24}, 2, 1, 1, 2, {195, 448, 450}},
        {8, {18, 21, 23, 24, 25}, {25}, {2, 5, 5}, {193, 194, 446}, {4, 8, 24}, 2, 1, 1, 2, {195, 448, 450}},
        {8, {18, 21, 23, 24, 25}, {25}, {3, 5, 5}, {193, 194, 446}, {4, 8, 24}, 2, 1, 1, 2, {195, 448, 450}},
    },
    {
        {6, {19}, {19}, {}, {443}, {4}, 0, 1, 0, 1, {449}},
        {6, {19}, {19}, {1}, {443}, {4}, 0, 1, 0, 1, {449}},
        {6, {19}, {19}, {2}, {443}, {4}, 0, 1, 0, 1, {449}},
        {6, {19}, {19}, {3}, {443}, {4}, 0, 1, 0, 1, {449}},
        {6, {19}, {19}, {4}, {443}, {4}, 0, 1, 0, 1, {449}},
        {6, {19}, {19}, {5}, {443}, {4}, 0, 1, 0, 1, {449}},
        {6, {19}, {19}, {6}, {443}, {4}, 0, 1, 0, 1, {449}},
        {6, {19}, {19}, {7}, {443}, {4}, 0, 1, 0, 1, {449}},
        {6, {19}, {19}, {8}, {443}, {4}, 0, 1, 0, 1, {449}},
        {6, {19}, {19}, {9}, {443}, {4}, 0, 1, 0, 1, {449}},
        {6, {19}, {19}, {10}, {443}, {4}, 0, 1, 0, 1, {449}},
        {6, {19}, {19}, {11}, {443}, {4}, 0, 1, 0, 1, {449}},
        {6, {19}, {19}, {12}, {443}, {4}, 0, 1, 0, 1, {449}},
        {6, {19}, {19}, {13}, {443}, {4}, 0, 1, 0, 1, {449}},
        {6, {19}, {19}, {14}, {443}, {4}, 0, 1, 0, 1, {449}},
        {6, {19}, {19}, {15}, {443}, {4}, 0, 1, 0, 1, {449}},
        {16, {25, 34, 36, 14, 37}, {37}, {16, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {17, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {18, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {19, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
    },
    {
        {7, {18, 20, 21, 22}, {21, 22}, {0, 0, 5}, {193, 444}, {4, 4}, 1, 1, 1, 1, {194, 448}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 0, 5}, {193, 444}, {4, 4}, 1, 1, 1, 1, {194, 448}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 0, 5}, {193, 445}, {4, 16}, 1, 1, 1, 1, {197, 448}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 0, 5}, {193, 445}, {4, 16}, 1, 1, 1, 1, {197, 448}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 1, 5}, {193, 444}, {4, 4}, 1, 1, 1, 1, {194, 448}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 1, 5}, {193, 444}, {4, 4}, 1, 1, 1, 1, {194, 448}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 1, 5}, {193, 445}, {4, 16}, 1, 1, 1, 1, {197, 448}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 1, 5}, {193, 445}, {4, 16}, 1, 1, 1, 1, {197, 448}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 2, 5}, {193, 444}, {4, 4}, 1, 1, 1, 1, {194, 448}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 2, 5}, {193, 444}, {4, 4}, 1, 1, 1, 1, {194, 448}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 2, 5}, {193, 445}, {4, 16}, 1, 1, 1, 1, {197, 448}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 2, 5}, {193, 445}, {4, 16}, 1, 1, 1, 1, {197, 448}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 3, 5}, {193, 444}, {4, 4}, 1, 1, 1, 1, {194, 448}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 3, 5}, {193, 444}, {4, 4}, 1, 1, 1, 1, {194, 448}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 3, 5}, {193, 445}, {4, 16}, 1, 1, 1, 1, {197, 448}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 3, 5}, {193, 445}, {4, 16}, 1, 1, 1, 1, {197, 448}},
        {15, {17, 15, 18}, {18}, {0, 6}, {214, 448}, {16, 20}, 1, 1, 1, 1, {215, 470}},
        {15, {17, 15, 18}, {18}, {1, 6}, {214, 448}, {16, 20}, 1, 1, 1, 1, {215, 470}},
        {15, {17, 15, 18}, {18}, {2, 6}, {214, 448}, {16, 20}, 1, 1, 1, 1, {215, 470}},
        {15, {17, 15, 18}, {18}, {3, 6}, {214, 448}, {16, 20}, 1, 1, 1, 1, {215, 470}},
    },
    {
        {16, {25, 34, 36, 14, 37}, {37}, {0, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {1, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {2, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {3, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {4, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {5, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {6, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {7, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {8, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {9, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {10, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {11, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {12, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {13, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {14, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {16, {25, 34, 36, 14, 37}, {37}, {15, 5, 2}, {195, 421}, {4, 16}, 1, 1, 1, 1, {196, 452}},
        {8, {18, 21, 23, 24, 25}, {25}, {0, 6, 6}, {215, 216, 452}, {4, 8, 20}, 2, 1, 1, 2, {217, 472, 474}},
        {8, {18, 21, 23, 24, 25}, {25}, {1, 6, 6}, {215, 216, 452}, {4, 8, 20}, 2, 1, 1, 2, {217, 472, 474}},
        {8, {18, 21, 23, 24, 25}, {25}, {2, 6, 6}, {215, 216, 452}, {4, 8, 20}, 2, 1, 1, 2, {217, 472, 474}},
        {8, {18, 21, 23, 24, 25}, {25}, {3, 6, 6}, {215, 216, 452}, {4, 8, 20}, 2, 1, 1, 2, {217, 472, 474}},
    },
    {
        {17, {37, 38, 39, 22, 23, 17}, {17}, {0, 2, 5}, {198, 197, 196, 447}, {1, 8, 20, 4}, 3, 1, 2, 1, {214, 252, 451}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {1, 2, 5}, {199, 197, 196, 447}, {1, 8, 20, 4}, 3, 1, 2, 1, {214, 253, 451}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {2, 2, 5}, {200, 197, 196, 447}, {1, 8, 20, 4}, 3, 1, 2, 1, {214, 254, 451}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {3, 2, 5}, {201, 197, 196, 447}, {1, 8, 20, 4}, 3, 1, 2, 1, {214, 255, 451}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {4, 2, 5}, {202, 197, 196, 447}, {1, 8, 20, 4}, 3, 1, 2, 1, {214, 256, 451}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {5, 2, 5}, {203, 197, 196, 447}, {1, 8, 20, 4}, 3, 1, 2, 1, {214, 257, 451}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {6, 2, 5}, {204, 197, 196, 447}, {1, 8, 20, 4}, 3, 1, 2, 1, {214, 258, 451}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {7, 2, 5}, {205, 197, 196, 447}, {1, 8, 20, 4}, 3, 1, 2, 1, {214, 259, 451}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {8, 2, 5}, {206, 197, 196, 447}, {1, 8, 20, 4}, 3, 1, 2, 1, {214, 260, 451}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {9, 2, 5}, {207, 197, 196, 447}, {1, 8, 20, 4}, 3, 1, 2, 1, {214, 261, 451}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {10, 2, 5}, {208, 197, 196, 447}, {1, 8, 20, 4}, 3, 1, 2, 1, {214, 262, 451}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {11, 2, 5}, {209, 197, 196, 447}, {1, 8, 20, 4}, 3, 1, 2, 1, {214, 263, 451}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {12, 2, 5}, {210, 197, 196, 447}, {1, 8, 20, 4}, 3, 1, 2, 1, {214, 264, 451}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {13, 2, 5}, {211, 197, 196, 447}, {1, 8, 20, 4}, 3, 1, 2, 1, {214, 265, 451}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {14, 2, 5}, {212, 197, 196, 447}, {1, 8, 20, 4}, 3, 1, 2, 1, {214, 266, 451}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {15, 2, 5}, {213, 197, 196, 447}, {1, 8, 20, 4}, 3, 1, 2, 1, {214, 267, 451}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {0, 3, 1}, {217}, {4}, 1, 0, 1, 1, {226, 476}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {1, 3, 1}, {217}, {4}, 1, 0, 1, 1, {227, 476}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {2, 3, 1}, {217}, {4}, 1, 0, 1, 1, {228, 476}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {3, 3, 1}, {217}, {4}, 1, 0, 1, 1, {229, 476}},
    },
    {
        {6, {19}, {19}, {}, {449}, {16}, 0, 1, 0, 1, {469}},
        {6, {19}, {19}, {1}, {449}, {16}, 0, 1, 0, 1, {469}},
        {6, {19}, {19}, {2}, {449}, {16}, 0, 1, 0, 1, {469}},
        {6, {19}, {19}, {3}, {449}, {16}, 0, 1, 0, 1, {469}},
        {6, {19}, {19}, {4}, {449}, {16}, 0, 1, 0, 1, {469}},
        {6, {19}, {19}, {5}, {449}, {16}, 0, 1, 0, 1, {469}},
        {6, {19}, {19}, {6}, {449}, {16}, 0, 1, 0, 1, {469}},
        {6, {19}, {19}, {7}, {449}, {16}, 0, 1, 0, 1, {469}},
        {6, {19}, {19}, {8}, {449}, {16}, 0, 1, 0, 1, {469}},
        {6, {19}, {19}, {9}, {449}, {16}, 0, 1, 0, 1, {469}},
        {6, {19}, {19}, {10}, {449}, {16}, 0, 1, 0, 1, {469}},
        {6, {19}, {19}, {11}, {449}, {16}, 0, 1, 0, 1, {469}},
        {6, {19}, {19}, {12}, {449}, {16}, 0, 1, 0, 1, {469}},
        {6, {19}, {19}, {13}, {449}, {16}, 0, 1, 0, 1, {469}},
        {6, {19}, {19}, {14}, {449}, {16}, 0, 1, 0, 1, {469}},
        {6, {19}, {19}, {15}, {449}, {16}, 0, 1, 0, 1, {469}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {4, 3, 1}, {217}, {4}, 1, 0, 1, 1, {230, 476}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {5, 3, 1}, {217}, {4}, 1, 0, 1, 1, {231, 476}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {6, 3, 1}, {217}, {4}, 1, 0, 1, 1, {232, 476}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {7, 3, 1}, {217}, {4}, 1, 0, 1, 1, {233, 476}},
    },
    {
        {7, {18, 20, 21, 22}, {21, 22}, {0, 0, 6}, {215, 450}, {4, 4}, 1, 1, 1, 1, {216, 472}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 0, 6}, {215, 450}, {4, 4}, 1, 1, 1, 1, {216, 472}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 0, 6}, {215, 451}, {4, 16}, 1, 1, 1, 1, {251, 472}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 0, 6}, {215, 451}, {4, 16}, 1, 1, 1, 1, {251, 472}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 1, 6}, {215, 450}, {4, 4}, 1, 1, 1, 1, {216, 472}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 1, 6}, {215, 450}, {4, 4}, 1, 1, 1, 1, {216, 472}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 1, 6}, {215, 451}, {4, 16}, 1, 1, 1, 1, {251, 472}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 1, 6}, {215, 451}, {4, 16}, 1, 1, 1, 1, {251, 472}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 2, 6}, {215, 450}, {4, 4}, 1, 1, 1, 1, {216, 472}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 2, 6}, {215, 450}, {4, 4}, 1, 1, 1, 1, {216, 472}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 2, 6}, {215, 451}, {4, 16}, 1, 1, 1, 1, {251, 472}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 2, 6}, {215, 451}, {4, 16}, 1, 1, 1, 1, {251, 472}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 3, 6}, {215, 450}, {4, 4}, 1, 1, 1, 1, {216, 472}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 3, 6}, {215, 450}, {4, 4}, 1, 1, 1, 1, {216, 472}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 3, 6}, {215, 451}, {4, 16}, 1, 1, 1, 1, {251, 472}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 3, 6}, {215, 451}, {4, 16}, 1, 1, 1, 1, {251, 472}},
        {13, {34, 14, 19}, {19}, {0, 7, 2, 3}, {469}, {16}, 0, 1, 0, 1, {471}},
        {13, {34, 14, 19}, {19}, {1, 7, 2, 3}, {469}, {16}, 0, 1, 0, 1, {471}},
        {13, {34, 14, 19}, {19}, {2, 7, 2, 3}, {469}, {16}, 0, 1, 0, 1, {471}},
        {13, {34, 14, 19}, {19}, {3, 7, 2, 3}, {469}, {16}, 0, 1, 0, 1, {471}},
    },
    {
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {0, 3}, {217, 453}, {4, 2}, 1, 1, 1, 1, {218, 476}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {1, 3}, {217, 453}, {4, 2}, 1, 1, 1, 1, {218, 476}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {2, 3}, {217, 454}, {4, 2}, 1, 1, 1, 1, {219, 476}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {3, 3}, {217, 454}, {4, 2}, 1, 1, 1, 1, {219, 476}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {4, 3}, {217, 455}, {4, 2}, 1, 1, 1, 1, {220, 476}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {5, 3}, {217, 455}, {4, 2}, 1, 1, 1, 1, {220, 476}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {6, 3}, {217, 456}, {4, 2}, 1, 1, 1, 1, {221, 476}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {7, 3}, {217, 456}, {4, 2}, 1, 1, 1, 1, {221, 476}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {8, 3}, {217, 457}, {4, 2}, 1, 1, 1, 1, {222, 476}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {9, 3}, {217, 457}, {4, 2}, 1, 1, 1, 1, {222, 476}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {10, 3}, {217, 458}, {4, 2}, 1, 1, 1, 1, {223, 476}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {11, 3}, {217, 458}, {4, 2}, 1, 1, 1, 1, {223, 476}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {12, 3}, {217, 459}, {4, 2}, 1, 1, 1, 1, {224, 476}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {13, 3}, {217, 459}, {4, 2}, 1, 1, 1, 1, {224, 476}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {14, 3}, {217, 460}, {4, 2}, 1, 1, 1, 1, {225, 476}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {15, 3}, {217, 460}, {4, 2}, 1, 1, 1, 1, {225, 476}},
        {13, {34, 14, 19}, {19}, {0, 7, 2, 3}, {471}, {4}, 0, 1, 0, 1, {473}},
        {13, {34, 14, 19}, {19}, {1, 7, 2, 3}, {471}, {4}, 0, 1, 0, 1, {473}},
        {13, {34, 14, 19}, {19}, {2, 7, 2, 3}, {471}, {4}, 0, 1, 0, 1, {473}},
        {13, {34, 14, 19}, {19}, {3, 7, 2, 3}, {471}, {4}, 0, 1, 0, 1, {473}},
    },
    {
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {0, 3, 0, -1}, {234, 218, 226, 461}, {1, 2, 1, 1}, 3, 1, 1, 1, {242, 483}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {1, 3, 0, -1}, {235, 219, 227, 462}, {1, 2, 1, 1}, 3, 1, 1, 1, {243, 484}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {2, 3, 0, -1}, {236, 220, 228, 463}, {1, 2, 1, 1}, 3, 1, 1, 1, {244, 485}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {3, 3, 0, -1}, {237, 221, 229, 464}, {1, 2, 1, 1}, 3, 1, 1, 1, {245, 486}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {4, 3, 0, -1}, {238, 222, 230, 465}, {1, 2, 1, 1}, 3, 1, 1, 1, {246, 487}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {5, 3, 0, -1}, {239, 223, 231, 466}, {1, 2, 1, 1}, 3, 1, 1, 1, {247, 488}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {6, 3, 0, -1}, {240, 224, 232, 467}, {1, 2, 1, 1}, 3, 1, 1, 1, {248, 489}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {7, 3, 0, -1}, {241, 225, 233, 468}, {1, 2, 1, 1}, 3, 1, 1, 1, {249, 490}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {0, 3, 0, -1}, {234, 218, 226, 242, 445}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {250, 483, 491}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {1, 3, 0, -1}, {235, 219, 227, 243, 445}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {250, 484, 492}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {2, 3, 0, -1}, {236, 220, 228, 244, 445}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {250, 485, 493}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {3, 3, 0, -1}, {237, 221, 229, 245, 445}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {250, 486, 494}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {4, 3, 0, -1}, {238, 222, 230, 246, 445}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {250, 487, 495}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {5, 3, 0, -1}, {239, 223, 231, 247, 445}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {250, 488, 496}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {6, 3, 0, -1}, {240, 224, 232, 248, 445}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {250, 489, 497}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {7, 3, 0, -1}, {241, 225, 233, 249, 445}, {1, 2, 1, 1, 16}, 4, 1, 1, 2, {250, 490, 498}},
        {15, {17, 15, 18}, {18}, {0, 7}, {268, 472}, {16, 20}, 1, 1, 1, 1, {269, 477}},
        {15, {17, 15, 18}, {18}, {1, 7}, {268, 472}, {16, 20}, 1, 1, 1, 1, {269, 477}},
        {15, {17, 15, 18}, {18}, {2, 7}, {268, 472}, {16, 20}, 1, 1, 1, 1, {269, 477}},
        {15, {17, 15, 18}, {18}, {3, 7}, {268, 472}, {16, 20}, 1, 1, 1, 1, {269, 477}},
    },
    {
        {14, {33, 31, 35, 22, 23, 17}, {17}, {0, 3, 6}, {252, 251, 250, 470}, {1, 8, 8, 4}, 3, 1, 2, 1, {268, 274, 475}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {1, 3, 6}, {253, 251, 250, 470}, {1, 8, 8, 4}, 3, 1, 2, 1, {268, 275, 475}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {2, 3, 6}, {254, 251, 250, 470}, {1, 8, 8, 4}, 3, 1, 2, 1, {268, 276, 475}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {3, 3, 6}, {255, 251, 250, 470}, {1, 8, 8, 4}, 3, 1, 2, 1, {268, 277, 475}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {4, 3, 6}, {256, 251, 250, 470}, {1, 8, 8, 4}, 3, 1, 2, 1, {268, 278, 475}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {5, 3, 6}, {257, 251, 250, 470}, {1, 8, 8, 4}, 3, 1, 2, 1, {268, 279, 475}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {6, 3, 6}, {258, 251, 250, 470}, {1, 8, 8, 4}, 3, 1, 2, 1, {268, 280, 475}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {7, 3, 6}, {259, 251, 250, 470}, {1, 8, 8, 4}, 3, 1, 2, 1, {268, 281, 475}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {8, 3, 6}, {260, 251, 250, 470}, {1, 8, 8, 4}, 3, 1, 2, 1, {268, 282, 475}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {9, 3, 6}, {261, 251, 250, 470}, {1, 8, 8, 4}, 3, 1, 2, 1, {268, 283, 475}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {10, 3, 6}, {262, 251, 250, 470}, {1, 8, 8, 4}, 3, 1, 2, 1, {268, 284, 475}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {11, 3, 6}, {263, 251, 250, 470}, {1, 8, 8, 4}, 3, 1, 2, 1, {268, 285, 475}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {12, 3, 6}, {264, 251, 250, 470}, {1, 8, 8, 4}, 3, 1, 2, 1, {268, 286, 475}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {13, 3, 6}, {265, 251, 250, 470}, {1, 8, 8, 4}, 3, 1, 2, 1, {268, 287, 475}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {14, 3, 6}, {266, 251, 250, 470}, {1, 8, 8, 4}, 3, 1, 2, 1, {268, 288, 475}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {15, 3, 6}, {267, 251, 250, 470}, {1, 8, 8, 4}, 3, 1, 2, 1, {268, 289, 475}},
        {8, {18, 21, 23, 24, 25}, {25}, {0, 7, 7}, {269, 270, 476}, {4, 8, 24}, 2, 1, 1, 2, {271, 478, 480}},
        {8, {18, 21, 23, 24, 25}, {25}, {1, 7, 7}, {269, 270, 476}, {4, 8, 24}, 2, 1, 1, 2, {271, 478, 480}},
        {8, {18, 21, 23, 24, 25}, {25}, {2, 7, 7}, {269, 270, 476}, {4, 8, 24}, 2, 1, 1, 2, {271, 478, 480}},
        {8, {18, 21, 23, 24, 25}, {25}, {3, 7, 7}, {269, 270, 476}, {4, 8, 24}, 2, 1, 1, 2, {271, 478, 480}},
    },
    {
        {6, {19}, {19}, {}, {473}, {4}, 0, 1, 0, 1, {479}},
        {6, {19}, {19}, {1}, {473}, {4}, 0, 1, 0, 1, {479}},
        {6, {19}, {19}, {2}, {473}, {4}, 0, 1, 0, 1, {479}},
        {6, {19}, {19}, {3}, {473}, {4}, 0, 1, 0, 1, {479}},
        {6, {19}, {19}, {4}, {473}, {4}, 0, 1, 0, 1, {479}},
        {6, {19}, {19}, {5}, {473}, {4}, 0, 1, 0, 1, {479}},
        {6, {19}, {19}, {6}, {473}, {4}, 0, 1, 0, 1, {479}},
        {6, {19}, {19}, {7}, {473}, {4}, 0, 1, 0, 1, {479}},
        {6, {19}, {19}, {8}, {473}, {4}, 0, 1, 0, 1, {479}},
        {6, {19}, {19}, {9}, {473}, {4}, 0, 1, 0, 1, {479}},
        {6, {19}, {19}, {10}, {473}, {4}, 0, 1, 0, 1, {479}},
        {6, {19}, {19}, {11}, {473}, {4}, 0, 1, 0, 1, {479}},
        {6, {19}, {19}, {12}, {473}, {4}, 0, 1, 0, 1, {479}},
        {6, {19}, {19}, {13}, {473}, {4}, 0, 1, 0, 1, {479}},
        {6, {19}, {19}, {14}, {473}, {4}, 0, 1, 0, 1, {479}},
        {6, {19}, {19}, {15}, {473}, {4}, 0, 1, 0, 1, {479}},
        {16, {25, 34, 36, 14, 37}, {37}, {16, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {17, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {18, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {19, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
    },
    {
        {7, {18, 20, 21, 22}, {21, 22}, {0, 0, 7}, {269, 474}, {4, 4}, 1, 1, 1, 1, {270, 478}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 0, 7}, {269, 474}, {4, 4}, 1, 1, 1, 1, {270, 478}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 0, 7}, {269, 475}, {4, 16}, 1, 1, 1, 1, {273, 478}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 0, 7}, {269, 475}, {4, 16}, 1, 1, 1, 1, {273, 478}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 1, 7}, {269, 474}, {4, 4}, 1, 1, 1, 1, {270, 478}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 1, 7}, {269, 474}, {4, 4}, 1, 1, 1, 1, {270, 478}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 1, 7}, {269, 475}, {4, 16}, 1, 1, 1, 1, {273, 478}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 1, 7}, {269, 475}, {4, 16}, 1, 1, 1, 1, {273, 478}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 2, 7}, {269, 474}, {4, 4}, 1, 1, 1, 1, {270, 478}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 2, 7}, {269, 474}, {4, 4}, 1, 1, 1, 1, {270, 478}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 2, 7}, {269, 475}, {4, 16}, 1, 1, 1, 1, {273, 478}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 2, 7}, {269, 475}, {4, 16}, 1, 1, 1, 1, {273, 478}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 3, 7}, {269, 474}, {4, 4}, 1, 1, 1, 1, {270, 478}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 3, 7}, {269, 474}, {4, 4}, 1, 1, 1, 1, {270, 478}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 3, 7}, {269, 475}, {4, 16}, 1, 1, 1, 1, {273, 478}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 3, 7}, {269, 475}, {4, 16}, 1, 1, 1, 1, {273, 478}},
        {15, {17, 15, 18}, {18}, {0, 8}, {290, 478}, {16, 20}, 1, 1, 1, 1, {291, 500}},
        {15, {17, 15, 18}, {18}, {1, 8}, {290, 478}, {16, 20}, 1, 1, 1, 1, {291, 500}},
        {15, {17, 15, 18}, {18}, {2, 8}, {290, 478}, {16, 20}, 1, 1, 1, 1, {291, 500}},
        {15, {17, 15, 18}, {18}, {3, 8}, {290, 478}, {16, 20}, 1, 1, 1, 1, {291, 500}},
    },
    {
        {16, {25, 34, 36, 14, 37}, {37}, {0, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {1, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {2, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {3, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {4, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {5, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {6, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {7, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {8, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {9, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {10, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {11, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {12, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {13, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {14, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {16, {25, 34, 36, 14, 37}, {37}, {15, 7, 3}, {271, 451}, {4, 16}, 1, 1, 1, 1, {272, 482}},
        {8, {18, 21, 23, 24, 25}, {25}, {0, 8, 8}, {291, 292, 482}, {4, 8, 20}, 2, 1, 1, 2, {293, 502, 504}},
        {8, {18, 21, 23, 24, 25}, {25}, {1, 8, 8}, {291, 292, 482}, {4, 8, 20}, 2, 1, 1, 2, {293, 502, 504}},
        {8, {18, 21, 23, 24, 25}, {25}, {2, 8, 8}, {291, 292, 482}, {4, 8, 20}, 2, 1, 1, 2, {293, 502, 504}},
        {8, {18, 21, 23, 24, 25}, {25}, {3, 8, 8}, {291, 292, 482}, {4, 8, 20}, 2, 1, 1, 2, {293, 502, 504}},
    },
    {
        {17, {37, 38, 39, 22, 23, 17}, {17}, {0, 3, 7}, {274, 273, 272, 477}, {1, 8, 20, 4}, 3, 1, 2, 1, {290, 328, 481}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {1, 3, 7}, {275, 273, 272, 477}, {1, 8, 20, 4}, 3, 1, 2, 1, {290, 329, 481}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {2, 3, 7}, {276, 273, 272, 477}, {1, 8, 20, 4}, 3, 1, 2, 1, {290, 330, 481}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {3, 3, 7}, {277, 273, 272, 477}, {1, 8, 20, 4}, 3, 1, 2, 1, {290, 331, 481}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {4, 3, 7}, {278, 273, 272, 477}, {1, 8, 20, 4}, 3, 1, 2, 1, {290, 332, 481}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {5, 3, 7}, {279, 273, 272, 477}, {1, 8, 20, 4}, 3, 1, 2, 1, {290, 333, 481}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {6, 3, 7}, {280, 273, 272, 477}, {1, 8, 20, 4}, 3, 1, 2, 1, {290, 334, 481}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {7, 3, 7}, {281, 273, 272, 477}, {1, 8, 20, 4}, 3, 1, 2, 1, {290, 335, 481}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {8, 3, 7}, {282, 273, 272, 477}, {1, 8, 20, 4}, 3, 1, 2, 1, {290, 336, 481}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {9, 3, 7}, {283, 273, 272, 477}, {1, 8, 20, 4}, 3, 1, 2, 1, {290, 337, 481}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {10, 3, 7}, {284, 273, 272, 477}, {1, 8, 20, 4}, 3, 1, 2, 1, {290, 338, 481}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {11, 3, 7}, {285, 273, 272, 477}, {1, 8, 20, 4}, 3, 1, 2, 1, {290, 339, 481}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {12, 3, 7}, {286, 273, 272, 477}, {1, 8, 20, 4}, 3, 1, 2, 1, {290, 340, 481}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {13, 3, 7}, {287, 273, 272, 477}, {1, 8, 20, 4}, 3, 1, 2, 1, {290, 341, 481}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {14, 3, 7}, {288, 273, 272, 477}, {1, 8, 20, 4}, 3, 1, 2, 1, {290, 342, 481}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {15, 3, 7}, {289, 273, 272, 477}, {1, 8, 20, 4}, 3, 1, 2, 1, {290, 343, 481}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {0, 4, 1}, {293}, {4}, 1, 0, 1, 1, {302, 506}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {1, 4, 1}, {293}, {4}, 1, 0, 1, 1, {303, 506}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {2, 4, 1}, {293}, {4}, 1, 0, 1, 1, {304, 506}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {3, 4, 1}, {293}, {4}, 1, 0, 1, 1, {305, 506}},
    },
    {
        {6, {19}, {19}, {}, {479}, {16}, 0, 1, 0, 1, {499}},
        {6, {19}, {19}, {1}, {479}, {16}, 0, 1, 0, 1, {499}},
        {6, {19}, {19}, {2}, {479}, {16}, 0, 1, 0, 1, {499}},
        {6, {19}, {19}, {3}, {479}, {16}, 0, 1, 0, 1, {499}},
        {6, {19}, {19}, {4}, {479}, {16}, 0, 1, 0, 1, {499}},
        {6, {19}, {19}, {5}, {479}, {16}, 0, 1, 0, 1, {499}},
        {6, {19}, {19}, {6}, {479}, {16}, 0, 1, 0, 1, {499}},
        {6, {19}, {19}, {7}, {479}, {16}, 0, 1, 0, 1, {499}},
        {6, {19}, {19}, {8}, {479}, {16}, 0, 1, 0, 1, {499}},
        {6, {19}, {19}, {9}, {479}, {16}, 0, 1, 0, 1, {499}},
        {6, {19}, {19}, {10}, {479}, {16}, 0, 1, 0, 1, {499}},
        {6, {19}, {19}, {11}, {479}, {16}, 0, 1, 0, 1, {499}},
        {6, {19}, {19}, {12}, {479}, {16}, 0, 1, 0, 1, {499}},
        {6, {19}, {19}, {13}, {479}, {16}, 0, 1, 0, 1, {499}},
        {6, {19}, {19}, {14}, {479}, {16}, 0, 1, 0, 1, {499}},
        {6, {19}, {19}, {15}, {479}, {16}, 0, 1, 0, 1, {499}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {4, 4, 1}, {293}, {4}, 1, 0, 1, 1, {306, 506}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {5, 4, 1}, {293}, {4}, 1, 0, 1, 1, {307, 506}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {6, 4, 1}, {293}, {4}, 1, 0, 1, 1, {308, 506}},
        {10, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {7, 4, 1}, {293}, {4}, 1, 0, 1, 1, {309, 506}},
    },
    {
        {7, {18, 20, 21, 22}, {21, 22}, {0, 0, 8}, {291, 480}, {4, 4}, 1, 1, 1, 1, {292, 502}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 0, 8}, {291, 480}, {4, 4}, 1, 1, 1, 1, {292, 502}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 0, 8}, {291, 481}, {4, 16}, 1, 1, 1, 1, {327, 502}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 0, 8}, {291, 481}, {4, 16}, 1, 1, 1, 1, {327, 502}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 1, 8}, {291, 480}, {4, 4}, 1, 1, 1, 1, {292, 502}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 1, 8}, {291, 480}, {4, 4}, 1, 1, 1, 1, {292, 502}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 1, 8}, {291, 481}, {4, 16}, 1, 1, 1, 1, {327, 502}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 1, 8}, {291, 481}, {4, 16}, 1, 1, 1, 1, {327, 502}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 2, 8}, {291, 480}, {4, 4}, 1, 1, 1, 1, {292, 502}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 2, 8}, {291, 480}, {4, 4}, 1, 1, 1, 1, {292, 502}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 2, 8}, {291, 481}, {4, 16}, 1, 1, 1, 1, {327, 502}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 2, 8}, {291, 481}, {4, 16}, 1, 1, 1, 1, {327, 502}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 3, 8}, {291, 480}, {4, 4}, 1, 1, 1, 1, {292, 502}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 3, 8}, {291, 480}, {4, 4}, 1, 1, 1, 1, {292, 502}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 3, 8}, {291, 481}, {4, 16}, 1, 1, 1, 1, {327, 502}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 3, 8}, {291, 481}, {4, 16}, 1, 1, 1, 1, {327, 502}},
        {13, {34, 14, 19}, {19}, {0, 9, 2, 4}, {499}, {16}, 0, 1, 0, 1, {501}},
        {13, {34, 14, 19}, {19}, {1, 9, 2, 4}, {499}, {16}, 0, 1, 0, 1, {501}},
        {13, {34, 14, 19}, {19}, {2, 9, 2, 4}, {499}, {16}, 0, 1, 0, 1, {501}},
        {13, {34, 14, 19}, {19}, {3, 9, 2, 4}, {499}, {16}, 0, 1, 0, 1, {501}},
    },
    {
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {0, 4}, {293, 483}, {4, 2}, 1, 1, 1, 1, {294, 506}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {1, 4}, {293, 483}, {4, 2}, 1, 1, 1, 1, {294, 506}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {2, 4}, {293, 484}, {4, 2}, 1, 1, 1, 1, {295, 506}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {3, 4}, {293, 484}, {4, 2}, 1, 1, 1, 1, {295, 506}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {4, 4}, {293, 485}, {4, 2}, 1, 1, 1, 1, {296, 506}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {5, 4}, {293, 485}, {4, 2}, 1, 1, 1, 1, {296, 506}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {6, 4}, {293, 486}, {4, 2}, 1, 1, 1, 1, {297, 506}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {7, 4}, {293, 486}, {4, 2}, 1, 1, 1, 1, {297, 506}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {8, 4}, {293, 487}, {4, 2}, 1, 1, 1, 1, {298, 506}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {9, 4}, {293, 487}, {4, 2}, 1, 1, 1, 1, {298, 506}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {10, 4}, {293, 488}, {4, 2}, 1, 1, 1, 1, {299, 506}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {11, 4}, {293, 488}, {4, 2}, 1, 1, 1, 1, {299, 506}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {12, 4}, {293, 489}, {4, 2}, 1, 1, 1, 1, {300, 506}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {13, 4}, {293, 489}, {4, 2}, 1, 1, 1, 1, {300, 506}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {14, 4}, {293, 490}, {4, 2}, 1, 1, 1, 1, {301, 506}},
        {9, {25, 26, 8, 9, 27, 28, 10, 29, 11, 12}, {29, 11, 12}, {15, 4}, {293, 490}, {4, 2}, 1, 1, 1, 1, {301, 506}},
        {13, {34, 14, 19}, {19}, {0, 9, 2, 4}, {501}, {4}, 0, 1, 0, 1, {503}},
        {13, {34, 14, 19}, {19}, {1, 9, 2, 4}, {501}, {4}, 0, 1, 0, 1, {503}},
        {13, {34, 14, 19}, {19}, {2, 9, 2, 4}, {501}, {4}, 0, 1, 0, 1, {503}},
        {13, {34, 14, 19}, {19}, {3, 9, 2, 4}, {501}, {4}, 0, 1, 0, 1, {503}},
    },
    {
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {0, 4, 0, -1}, {310, 294, 302, 491}, {1, 2, 1, 1}, 3, 1, 1, 0, {318}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {1, 4, 0, -1}, {311, 295, 303, 492}, {1, 2, 1, 1}, 3, 1, 1, 0, {319}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {2, 4, 0, -1}, {312, 296, 304, 493}, {1, 2, 1, 1}, 3, 1, 1, 0, {320}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {3, 4, 0, -1}, {313, 297, 305, 494}, {1, 2, 1, 1}, 3, 1, 1, 0, {321}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {4, 4, 0, -1}, {314, 298, 306, 495}, {1, 2, 1, 1}, 3, 1, 1, 0, {322}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {5, 4, 0, -1}, {315, 299, 307, 496}, {1, 2, 1, 1}, 3, 1, 1, 0, {323}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {6, 4, 0, -1}, {316, 300, 308, 497}, {1, 2, 1, 1}, 3, 1, 1, 0, {324}},
        {11, {29, 11, 12, 9, 30, 31, 13, 32}, {32}, {7, 4, 0, -1}, {317, 301, 309, 498}, {1, 2, 1, 1}, 3, 1, 1, 0, {325}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {0, 4, 0, -1}, {310, 294, 302, 318, 475}, {1, 2, 1, 1, 16}, 4, 1, 1, 0, {326}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {1, 4, 0, -1}, {311, 295, 303, 319, 475}, {1, 2, 1, 1, 16}, 4, 1, 1, 0, {326}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {2, 4, 0, -1}, {312, 296, 304, 320, 475}, {1, 2, 1, 1, 16}, 4, 1, 1, 0, {326}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {3, 4, 0, -1}, {313, 297, 305, 321, 475}, {1, 2, 1, 1, 16}, 4, 1, 1, 0, {326}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {4, 4, 0, -1}, {314, 298, 306, 322, 475}, {1, 2, 1, 1, 16}, 4, 1, 1, 0, {326}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {5, 4, 0, -1}, {315, 299, 307, 323, 475}, {1, 2, 1, 1, 16}, 4, 1, 1, 0, {326}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {6, 4, 0, -1}, {316, 300, 308, 324, 475}, {1, 2, 1, 1, 16}, 4, 1, 1, 0, {326}},
        {12, {29, 11, 12, 9, 30, 31, 13, 32, 33}, {33}, {7, 4, 0, -1}, {317, 301, 309, 325, 475}, {1, 2, 1, 1, 16}, 4, 1, 1, 0, {326}},
        {15, {17, 15, 18}, {18}, {0, 9}, {344, 502}, {16, 20}, 1, 1, 1, 1, {345, 507}},
        {15, {17, 15, 18}, {18}, {1, 9}, {344, 502}, {16, 20}, 1, 1, 1, 1, {345, 507}},
        {15, {17, 15, 18}, {18}, {2, 9}, {344, 502}, {16, 20}, 1, 1, 1, 1, {345, 507}},
        {15, {17, 15, 18}, {18}, {3, 9}, {344, 502}, {16, 20}, 1, 1, 1, 1, {345, 507}},
    },
    {
        {14, {33, 31, 35, 22, 23, 17}, {17}, {0, 4, 8}, {328, 327, 326, 500}, {1, 8, 8, 4}, 3, 1, 2, 1, {344, 350, 505}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {1, 4, 8}, {329, 327, 326, 500}, {1, 8, 8, 4}, 3, 1, 2, 1, {344, 351, 505}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {2, 4, 8}, {330, 327, 326, 500}, {1, 8, 8, 4}, 3, 1, 2, 1, {344, 352, 505}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {3, 4, 8}, {331, 327, 326, 500}, {1, 8, 8, 4}, 3, 1, 2, 1, {344, 353, 505}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {4, 4, 8}, {332, 327, 326, 500}, {1, 8, 8, 4}, 3, 1, 2, 1, {344, 354, 505}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {5, 4, 8}, {333, 327, 326, 500}, {1, 8, 8, 4}, 3, 1, 2, 1, {344, 355, 505}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {6, 4, 8}, {334, 327, 326, 500}, {1, 8, 8, 4}, 3, 1, 2, 1, {344, 356, 505}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {7, 4, 8}, {335, 327, 326, 500}, {1, 8, 8, 4}, 3, 1, 2, 1, {344, 357, 505}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {8, 4, 8}, {336, 327, 326, 500}, {1, 8, 8, 4}, 3, 1, 2, 1, {344, 358, 505}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {9, 4, 8}, {337, 327, 326, 500}, {1, 8, 8, 4}, 3, 1, 2, 1, {344, 359, 505}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {10, 4, 8}, {338, 327, 326, 500}, {1, 8, 8, 4}, 3, 1, 2, 1, {344, 360, 505}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {11, 4, 8}, {339, 327, 326, 500}, {1, 8, 8, 4}, 3, 1, 2, 1, {344, 361, 505}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {12, 4, 8}, {340, 327, 326, 500}, {1, 8, 8, 4}, 3, 1, 2, 1, {344, 362, 505}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {13, 4, 8}, {341, 327, 326, 500}, {1, 8, 8, 4}, 3, 1, 2, 1, {344, 363, 505}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {14, 4, 8}, {342, 327, 326, 500}, {1, 8, 8, 4}, 3, 1, 2, 1, {344, 364, 505}},
        {14, {33, 31, 35, 22, 23, 17}, {17}, {15, 4, 8}, {343, 327, 326, 500}, {1, 8, 8, 4}, 3, 1, 2, 1, {344, 365, 505}},
        {8, {18, 21, 23, 24, 25}, {25}, {0, 9, 9}, {345, 346, 506}, {4, 8, 24}, 2, 1, 1, 0, {347}},
        {8, {18, 21, 23, 24, 25}, {25}, {1, 9, 9}, {345, 346, 506}, {4, 8, 24}, 2, 1, 1, 0, {347}},
        {8, {18, 21, 23, 24, 25}, {25}, {2, 9, 9}, {345, 346, 506}, {4, 8, 24}, 2, 1, 1, 0, {347}},
        {8, {18, 21, 23, 24, 25}, {25}, {3, 9, 9}, {345, 346, 506}, {4, 8, 24}, 2, 1, 1, 0, {347}},
    },
    {
        {6, {19}, {19}, {}, {503}, {4}, 0, 1, 0, 0, {}},
        {6, {19}, {19}, {1}, {503}, {4}, 0, 1, 0, 0, {}},
        {6, {19}, {19}, {2}, {503}, {4}, 0, 1, 0, 0, {}},
        {6, {19}, {19}, {3}, {503}, {4}, 0, 1, 0, 0, {}},
        {6, {19}, {19}, {4}, {503}, {4}, 0, 1, 0, 0, {}},
        {6, {19}, {19}, {5}, {503}, {4}, 0, 1, 0, 0, {}},
        {6, {19}, {19}, {6}, {503}, {4}, 0, 1, 0, 0, {}},
        {6, {19}, {19}, {7}, {503}, {4}, 0, 1, 0, 0, {}},
        {6, {19}, {19}, {8}, {503}, {4}, 0, 1, 0, 0, {}},
        {6, {19}, {19}, {9}, {503}, {4}, 0, 1, 0, 0, {}},
        {6, {19}, {19}, {10}, {503}, {4}, 0, 1, 0, 0, {}},
        {6, {19}, {19}, {11}, {503}, {4}, 0, 1, 0, 0, {}},
        {6, {19}, {19}, {12}, {503}, {4}, 0, 1, 0, 0, {}},
        {6, {19}, {19}, {13}, {503}, {4}, 0, 1, 0, 0, {}},
        {6, {19}, {19}, {14}, {503}, {4}, 0, 1, 0, 0, {}},
        {6, {19}, {19}, {15}, {503}, {4}, 0, 1, 0, 0, {}},
        {16, {25, 34, 36, 14, 37}, {37}, {16, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {17, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {18, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {19, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
    },
    {
        {7, {18, 20, 21, 22}, {21, 22}, {0, 0, 9}, {345, 504}, {4, 4}, 1, 1, 1, 0, {346}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 0, 9}, {345, 504}, {4, 4}, 1, 1, 1, 0, {346}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 0, 9}, {345, 505}, {4, 16}, 1, 1, 1, 0, {349}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 0, 9}, {345, 505}, {4, 16}, 1, 1, 1, 0, {349}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 1, 9}, {345, 504}, {4, 4}, 1, 1, 1, 0, {346}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 1, 9}, {345, 504}, {4, 4}, 1, 1, 1, 0, {346}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 1, 9}, {345, 505}, {4, 16}, 1, 1, 1, 0, {349}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 1, 9}, {345, 505}, {4, 16}, 1, 1, 1, 0, {349}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 2, 9}, {345, 504}, {4, 4}, 1, 1, 1, 0, {346}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 2, 9}, {345, 504}, {4, 4}, 1, 1, 1, 0, {346}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 2, 9}, {345, 505}, {4, 16}, 1, 1, 1, 0, {349}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 2, 9}, {345, 505}, {4, 16}, 1, 1, 1, 0, {349}},
        {7, {18, 20, 21, 22}, {21, 22}, {0, 3, 9}, {345, 504}, {4, 4}, 1, 1, 1, 0, {346}},
        {7, {18, 20, 21, 22}, {21, 22}, {1, 3, 9}, {345, 504}, {4, 4}, 1, 1, 1, 0, {346}},
        {7, {18, 20, 21, 22}, {21, 22}, {2, 3, 9}, {345, 505}, {4, 16}, 1, 1, 1, 0, {349}},
        {7, {18, 20, 21, 22}, {21, 22}, {3, 3, 9}, {345, 505}, {4, 16}, 1, 1, 1, 0, {349}},
        {18, {17, 40, 41, 42, 43}, {42, 43}, {}, {366}, {16}, 1, 0, 1, 0, {367}},
        {18, {17, 40, 41, 42, 43}, {42, 43}, {1}, {366}, {16}, 1, 0, 1, 0, {367}},
        {18, {17, 40, 41, 42, 43}, {42, 43}, {2}, {366}, {16}, 1, 0, 1, 0, {367}},
        {18, {17, 40, 41, 42, 43}, {42, 43}, {3}, {366}, {16}, 1, 0, 1, 0, {367}},
    },
    {
        {16, {25, 34, 36, 14, 37}, {37}, {0, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {1, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {2, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {3, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {4, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {5, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {6, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {7, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {8, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {9, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {10, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {11, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {12, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {13, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {14, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {16, {25, 34, 36, 14, 37}, {37}, {15, 9, 4}, {347, 481}, {4, 16}, 1, 1, 1, 0, {348}},
        {19, {42, 44, 45}, {45}, {}, {367}, {4}, 1, 0, 1, 0, {369}},
        {19, {42, 44, 45}, {45}, {1}, {367}, {4}, 1, 0, 1, 0, {369}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {18}, {367}, {4}, 1, 0, 1, 0, {368}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {19}, {367}, {4}, 1, 0, 1, 0, {368}},
    },
    {
        {17, {37, 38, 39, 22, 23, 17}, {17}, {0, 4, 9}, {350, 349, 348, 507}, {1, 8, 20, 4}, 3, 1, 1, 0, {366}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {1, 4, 9}, {351, 349, 348, 507}, {1, 8, 20, 4}, 3, 1, 1, 0, {366}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {2, 4, 9}, {352, 349, 348, 507}, {1, 8, 20, 4}, 3, 1, 1, 0, {366}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {3, 4, 9}, {353, 349, 348, 507}, {1, 8, 20, 4}, 3, 1, 1, 0, {366}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {4, 4, 9}, {354, 349, 348, 507}, {1, 8, 20, 4}, 3, 1, 1, 0, {366}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {5, 4, 9}, {355, 349, 348, 507}, {1, 8, 20, 4}, 3, 1, 1, 0, {366}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {6, 4, 9}, {356, 349, 348, 507}, {1, 8, 20, 4}, 3, 1, 1, 0, {366}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {7, 4, 9}, {357, 349, 348, 507}, {1, 8, 20, 4}, 3, 1, 1, 0, {366}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {8, 4, 9}, {358, 349, 348, 507}, {1, 8, 20, 4}, 3, 1, 1, 0, {366}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {9, 4, 9}, {359, 349, 348, 507}, {1, 8, 20, 4}, 3, 1, 1, 0, {366}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {10, 4, 9}, {360, 349, 348, 507}, {1, 8, 20, 4}, 3, 1, 1, 0, {366}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {11, 4, 9}, {361, 349, 348, 507}, {1, 8, 20, 4}, 3, 1, 1, 0, {366}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {12, 4, 9}, {362, 349, 348, 507}, {1, 8, 20, 4}, 3, 1, 1, 0, {366}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {13, 4, 9}, {363, 349, 348, 507}, {1, 8, 20, 4}, 3, 1, 1, 0, {366}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {14, 4, 9}, {364, 349, 348, 507}, {1, 8, 20, 4}, 3, 1, 1, 0, {366}},
        {17, {37, 38, 39, 22, 23, 17}, {17}, {15, 4, 9}, {365, 349, 348, 507}, {1, 8, 20, 4}, 3, 1, 1, 0, {366}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {16}, {367}, {4}, 1, 0, 1, 0, {368}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {17}, {367}, {4}, 1, 0, 1, 0, {368}},
        {},
        {},
    },
    {
        {20, {43, 46, 47, 48, 14, 49}, {49}, {}, {367}, {4}, 1, 0, 1, 0, {368}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {1}, {367}, {4}, 1, 0, 1, 0, {368}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {2}, {367}, {4}, 1, 0, 1, 0, {368}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {3}, {367}, {4}, 1, 0, 1, 0, {368}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {4}, {367}, {4}, 1, 0, 1, 0, {368}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {5}, {367}, {4}, 1, 0, 1, 0, {368}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {6}, {367}, {4}, 1, 0, 1, 0, {368}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {7}, {367}, {4}, 1, 0, 1, 0, {368}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {8}, {367}, {4}, 1, 0, 1, 0, {368}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {9}, {367}, {4}, 1, 0, 1, 0, {368}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {10}, {367}, {4}, 1, 0, 1, 0, {368}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {11}, {367}, {4}, 1, 0, 1, 0, {368}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {12}, {367}, {4}, 1, 0, 1, 0, {368}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {13}, {367}, {4}, 1, 0, 1, 0, {368}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {14}, {367}, {4}, 1, 0, 1, 0, {368}},
        {20, {43, 46, 47, 48, 14, 49}, {49}, {15}, {367}, {4}, 1, 0, 1, 0, {368}},
        {22, {52, 53, 54}, {54}, {}, {370}, {16}, 1, 0, 0, 0, {}},
        {},
        {},
        {},
    },
    {
        {21, {49, 45, 9, 50, 51, 14, 52, 53}, {52, 53}, {0, 16}, {369, 368}, {2, 20}, 2, 0, 1, 0, {370}},
        {21, {49, 45, 9, 50, 51, 14, 52, 53}, {52, 53}, {1, 16}, {369, 368}, {2, 20}, 2, 0, 1, 0, {370}},
        {21, {49, 45, 9, 50, 51, 14, 52, 53}, {52, 53}, {2, 16}, {369, 368}, {2, 20}, 2, 0, 1, 0, {370}},
        {21, {49, 45, 9, 50, 51, 14, 52, 53}, {52, 53}, {3, 16}, {369, 368}, {2, 20}, 2, 0, 1, 0, {370}},
        {21, {49, 45, 9, 50, 51, 14, 52, 53}, {52, 53}, {4, 16}, {369, 368}, {2, 20}, 2, 0, 1, 0, {370}},
        {21, {49, 45, 9, 50, 51, 14, 52, 53}, {52, 53}, {5, 16}, {369, 368}, {2, 20}, 2, 0, 1, 0, {370}},
        {21, {49, 45, 9, 50, 51, 14, 52, 53}, {52, 53}, {6, 16}, {369, 368}, {2, 20}, 2, 0, 1, 0, {370}},
        {21, {49, 45, 9, 50, 51, 14, 52, 53}, {52, 53}, {7, 16}, {369, 368}, {2, 20}, 2, 0, 1, 0, {370}},
        {21, {49, 45, 9, 50, 51, 14, 52, 53}, {52, 53}, {8, 16}, {369, 368}, {2, 20}, 2, 0, 1, 0, {370}},
        {21, {49, 45, 9, 50, 51, 14, 52, 53}, {52, 53}, {9, 16}, {369, 368}, {2, 20}, 2, 0, 1, 0, {370}},
        {21, {49, 45, 9, 50, 51, 14, 52, 53}, {52, 53}, {10, 16}, {369, 368}, {2, 20}, 2, 0, 1, 0, {370}},
        {21, {49, 45, 9, 50, 51, 14, 52, 53}, {52, 53}, {11, 16}, {369, 368}, {2, 20}, 2, 0, 1, 0, {370}},
        {21, {49, 45, 9, 50, 51, 14, 52, 53}, {52, 53}, {12, 16}, {369, 368}, {2, 20}, 2, 0, 1, 0, {370}},
        {21, {49, 45, 9, 50, 51, 14, 52, 53}, {52, 53}, {13, 16}, {369, 368}, {2, 20}, 2, 0, 1, 0, {370}},
        {21, {49, 45, 9, 50, 51, 14, 52, 53}, {52, 53}, {14, 16}, {369, 368}, {2, 20}, 2, 0, 1, 0, {370}},
        {21, {49, 45, 9, 50, 51, 14, 52, 53}, {52, 53}, {15, 16}, {369, 368}, {2, 20}, 2, 0, 1, 0, {370}},
        {},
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

extern "C" int prepare_megakernel_draft_with_context() { return prepare(); }

extern "C" int launch_megakernel_draft_with_context(void* const* tensors, void* stream) {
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
