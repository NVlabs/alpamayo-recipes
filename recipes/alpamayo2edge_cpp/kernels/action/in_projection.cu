// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The action head's input projection, one launch per Euler step.
//
//   features = sqrt(2) * (sin | cos)(x * 2 pi f) of the 2-d waypoint state, then the step's time features (60 values,
//              zero padded to 64)
//   h = linear_0(features);  h = RMSNorm_0(SiLU(h));  h = linear_1(h);  h = RMSNorm_1(SiLU(h));  h = linear_2(h)
//   out = LayerNorm(h)                                            fp16 [rows, 512]
//
// fp16 products accumulate in fp32 on the tensor cores (mma.sync.aligned.m16n8k16 + ldmatrix.x4 over XOR-swizzled SMEM
// with KS=64 stages), every layer's output is rounded to fp16, the norms' statistics are fp32, eps is 1e-5.
// `params` is one packed fp16 buffer (offsets below).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int H = 512, FIN = 60, K0 = 64, NF = 10, RB = 32, KS = 64, DEPTH = 3, NT = 512;
constexpr int O_W0 = 0, O_B0 = O_W0 + K0 * H, O_R0 = O_B0 + H, O_W3 = O_R0 + H, O_B3 = O_W3 + H * H, O_R1 = O_B3 + H,
              O_W6 = O_R1 + H, O_B6 = O_W6 + H * H, O_LW = O_B6 + H, O_LB = O_LW + H;

// SMEM layout (224 KiB total):
//   ring: DEPTH * KS * H * 2 = 3 * 64 * 512 * 2 = 196,608 B (also aliases Cs: RB * H * 4 = 32 * 512 * 4 = 65,536 B)
//   hs  : RB * H * 2         = 32 * 512 * 2     =  32,768 B (also aliases hin: RB * 64 * 2 = 4,096 B)
constexpr int RING_B = DEPTH * KS * H * 2;
constexpr int HS_B = RB * H * 2;
constexpr int SMEM_B = RING_B + HS_B;
static_assert(RB * H * 4 <= RING_B, "result tile must fit the ring it aliases");
constexpr float SQRT2 = 1.4142135623730951f, EPS = 1e-5f;

__device__ __forceinline__ int swz8(int row, int col) {
  return ((col >> 3) ^ (row & 7)) << 3;
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// Load KS=64 rows x 512 cols (64 KB = 4096 chunks of 16B) across NT=512 threads (8 chunks/thread) into XOR-swizzled SMEM.
__device__ __forceinline__ void issue_stage(half* ring_slot, const half* __restrict__ Wt, int stage, int tid) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c = tid + i * NT;
    const int row = c >> 6;           // 0..63
    const int col = (c & 63) << 3;    // 0, 8, ..., 504
    const int scol = swz8(row, col);
    cp_async16(ring_slot + row * H + scol, Wt + (size_t)(stage * KS + row) * H + col);
  }
}

__device__ __forceinline__ float warp_sum(float s) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  return s;
}

// Cs[32][512] (fp32, aliases ring) = A[32][K] (XOR-swizzled) * Wt[K][512] via mma.sync.aligned.m16n8k16.
// 16 warps: 2 warp-rows (m0 = 0, 16) x 8 warp-cols (n0 = 0, 64, ..., 448; each warp owns 8 m16n8 tiles = 32 float regs).
template <int K, int LDA>
__device__ __forceinline__ void block_dense(const half* A, const half* __restrict__ Wt, half* ring, float* Cs, int tid, int warp, int lane) {
  constexpr int S = K / KS;
  constexpr int PRE = S < DEPTH - 1 ? S : DEPTH - 1;
  const int m0 = (warp >> 3) * 16;    // 0 or 16
  const int n0 = (warp & 7) * 64;     // 0, 64, ..., 448

  float d[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) { d[j][0] = 0.f; d[j][1] = 0.f; d[j][2] = 0.f; d[j][3] = 0.f; }

#pragma unroll
  for (int s = 0; s < PRE; ++s) {
    issue_stage(ring + s * KS * H, Wt, s, tid);
    cp_commit();
  }

  const int a_row = m0 + (lane & 15);
  const int a_col_off = ((lane >> 4) & 1) * 8;
  const int b_k_off = (((lane >> 3) & 1) * 8) + (lane & 7);
  const int b_n_off = ((lane >> 4) & 1) * 8;

  for (int s = 0; s < S; ++s) {
    cp_wait<PRE - 1>();
    __syncthreads();
    if (s + DEPTH - 1 < S) {
      issue_stage(ring + ((s + DEPTH - 1) % DEPTH) * KS * H, Wt, s + DEPTH - 1, tid);
    }
    cp_commit();

    const half* Ws = ring + (s % DEPTH) * KS * H;
#pragma unroll
    for (int kk = 0; kk < KS; kk += 16) {
      const int k_a = s * KS + kk + a_col_off;
      const unsigned a_addr = (unsigned)__cvta_generic_to_shared(A + a_row * LDA + swz8(a_row, k_a));
      uint32_t a0, a1, a2, a3;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr));

#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        const int b_row = kk + b_k_off;
        const int b_col = n0 + nb * 16 + b_n_off;
        const unsigned b_addr = (unsigned)__cvta_generic_to_shared(Ws + b_row * H + swz8(b_row, b_col));
        uint32_t b0, b1, b2, b3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(b_addr));

        const int j0 = nb * 2;
        const int j1 = j0 + 1;
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d[j0][0]), "+f"(d[j0][1]), "+f"(d[j0][2]), "+f"(d[j0][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d[j1][0]), "+f"(d[j1][1]), "+f"(d[j1][2]), "+f"(d[j1][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
      }
    }
  }
  cp_wait<0>();
  __syncthreads();

  // Store 16x64 fp32 tile into Cs[32][512]
  const int gid = lane >> 2;
  const int tid_g = (lane & 3) * 2;
  float* c_lo = Cs + (size_t)(m0 + gid) * H + n0 + tid_g;
  float* c_hi = Cs + (size_t)(m0 + gid + 8) * H + n0 + tid_g;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    *reinterpret_cast<float2*>(c_lo + j * 8) = make_float2(d[j][0], d[j][1]);
    *reinterpret_cast<float2*>(c_hi + j * 8) = make_float2(d[j][2], d[j][3]);
  }
  __syncthreads();
}

__device__ __forceinline__ void load16(half* dst, const half* __restrict__ src) {
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
  *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(src + 8);
}

__device__ __forceinline__ void load16f(float* dst, const float* src) {
#pragma unroll
  for (int i = 0; i < 16; i += 4) {
    const float4 c4 = *reinterpret_cast<const float4*>(src + i);
    dst[i] = c4.x; dst[i + 1] = c4.y; dst[i + 2] = c4.z; dst[i + 3] = c4.w;
  }
}

// Each of the 16 warps processes 2 rows (warp and warp + 16), storing XOR-swizzled into hs[32][512].
__device__ __forceinline__ void silu_rms_2rows(const float* Cs, const half* __restrict__ b, const half* __restrict__ w, half* hs, int warp, int lane) {
  const int col = lane * 16;
  alignas(16) half bv[16], wv[16];
  load16(bv, b + col);
  load16(wv, w + col);
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int r = warp + pass * 16;
    float c[16];
    alignas(16) half v[16];
    float ss = 0.f;
    load16f(c, Cs + (size_t)r * H + col);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const half t = __hadd(__float2half_rn(c[i]), bv[i]);
      const float tf = __half2float(t);
      v[i] = __hmul(t, __float2half_rn(1.f / (1.f + expf(-tf))));
      const float f = __half2float(v[i]);
      ss = fmaf(f, f, ss);
    }
    const float rr = rsqrtf(warp_sum(ss) * (1.f / H) + EPS);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const half n = __float2half_rn(__half2float(v[i]) * rr);
      v[i] = __float2half_rn(__half2float(n) * __half2float(wv[i]));
    }
    half* dst0 = hs + (size_t)r * H + swz8(r, col);
    half* dst1 = hs + (size_t)r * H + swz8(r, col + 8);
    *reinterpret_cast<uint4*>(dst0) = *reinterpret_cast<const uint4*>(&v[0]);
    *reinterpret_cast<uint4*>(dst1) = *reinterpret_cast<const uint4*>(&v[8]);
  }
}

__global__ void __launch_bounds__(NT, 1) action_in_projection(
    const float* __restrict__ x,
    const float* __restrict__ two_pi_f,
    const float* __restrict__ tf,
    const half* __restrict__ P,
    half* __restrict__ out,
    int rows) {
  extern __shared__ __align__(128) unsigned char smem[];
  half* ring = reinterpret_cast<half*>(smem);
  float* Cs = reinterpret_cast<float*>(smem);
  half* hs = reinterpret_cast<half*>(smem + RING_B);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int row0 = blockIdx.x * RB, nr = min(RB, rows - row0);

  // Prefetch W0 + W3 + W6 (1.1 MB) into L2 immediately from block 0 while sin/cos and W0 run.
  if (blockIdx.x == 0 && tid == 0) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(P + O_W0), "r"((uint32_t)(K0 * H * 2)) : "memory");
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(P + O_W3), "r"((uint32_t)(H * H * 2)) : "memory");
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(P + O_W6), "r"((uint32_t)(H * H * 2)) : "memory");
  }

  // Build hin[32][64] XOR-swizzled into hs (aliases hs, 4 KB)
  for (int idx = tid; idx < RB * K0; idx += NT) {
    const int r = idx / K0, c = idx % K0;
    float v = 0.f;
    if (r < nr && c < FIN) {
      if (c < 2 * 2 * NF) {
        const int d = c / (2 * NF), cc = c % (2 * NF);
        const float arg = x[(row0 + r) * 2 + d] * two_pi_f[cc % NF];
        v = (cc < NF ? sinf(arg) : cosf(arg)) * SQRT2;
      } else {
        v = tf[c - 2 * 2 * NF];
      }
    }
    const int sc = swz8(r, c & ~7) + (c & 7);
    hs[r * K0 + sc] = __float2half_rn(v);
  }
  __syncthreads();

  block_dense<K0, K0>(hs, P + O_W0, ring, Cs, tid, warp, lane);
  silu_rms_2rows(Cs, P + O_B0, P + O_R0, hs, warp, lane);
  __syncthreads();

  block_dense<H, H>(hs, P + O_W3, ring, Cs, tid, warp, lane);
  silu_rms_2rows(Cs, P + O_B3, P + O_R1, hs, warp, lane);
  __syncthreads();

  block_dense<H, H>(hs, P + O_W6, ring, Cs, tid, warp, lane);

  // LayerNorm over 2 rows per warp
  const int col = lane * 16;
  alignas(16) half b6v[16], gv[16], lbv[16];
  load16(b6v, P + O_B6 + col);
  load16(gv, P + O_LW + col);
  load16(lbv, P + O_LB + col);
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int r = warp + pass * 16;
    if (r >= nr) continue;
    float f[16], m = 0.f;
    load16f(f, Cs + (size_t)r * H + col);
#pragma unroll
    for (int i = 0; i < 16; ++i) { f[i] = __half2float(__hadd(__float2half_rn(f[i]), b6v[i])); m += f[i]; }
    const float mu = warp_sum(m) * (1.f / H);
    float var = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) { f[i] -= mu; var = fmaf(f[i], f[i], var); }
    const float inv = 1.f / sqrtf(warp_sum(var) * (1.f / H) + EPS);
    alignas(16) half ov[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) ov[i] = __float2half_rn(f[i] * inv * __half2float(gv[i]) + __half2float(lbv[i]));
    half* dst = out + (size_t)(row0 + r) * H + col;
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&ov[0]);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(&ov[8]);
  }
}
}  // namespace

// x fp32 [rows, 2]; two_pi_f fp32 [10]; tf fp32 [20] (this step's time features, already x sqrt2); P packed fp16 params
// (W0^T zero-padded to [64][512], b0, rms0, W3^T [512][512], b3, rms1, W6^T, b6, ln gamma, ln beta); out fp16 [rows, 512].
extern "C" int launch_action_in_projection(void* x, void* two_pi_f, void* tf, void* params, void* out, int rows, void* stream) {
  static bool attr = false;
  if (!attr) { cudaError_t err = cudaFuncSetAttribute(action_in_projection, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_B); if (err != cudaSuccess) return (int)err; attr = true; }
  action_in_projection<<<(rows + RB - 1) / RB, NT, SMEM_B, (cudaStream_t)stream>>>((const float*)x, (const float*)two_pi_f, (const float*)tf, (const half*)params, (half*)out, rows);
  return (int)cudaGetLastError();
}

extern "C" int load_action_in_projection(void) {
  cudaFuncAttributes attributes;
  return (int)cudaFuncGetAttributes(&attributes, action_in_projection);
}
