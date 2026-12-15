// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// One camera frame, uint8, to the model's input in one pass: torchvision's antialiased bicubic resize to the camera's
// size (`torchvision.transforms.functional.resize` of a uint8 tensor on CUDA: PyTorch's `_upsample_bicubic2d_aa` in
// float32, clamp to 0..255, round half to even), then the image processor's patches and their normalization.
//
// Bit for bit with PyTorch's kernel: each output pixel is the sum along y (window rows, in order) of the sums along x
// (window columns, in order), each sum a product followed by fused multiply-adds, over weights computed as PyTorch
// computes them: the scale in float32 (input / output size), the window centre in double, the bicubic filter (a = -0.5)
// of the float32 offset from the centre times 1 / scale, and the weights divided by their float32 sum. A frame of the
// output size passes unchanged, as torchvision returns it.
//
// A block makes a tile of 32 x 8 output pixels. The sum along x of one input row at one output column is the same for
// every output row whose window holds that input row, so the block makes each once, for the input rows its tile's
// windows span, in shared memory (sized by the launch to the span), and each thread then sums its own window rows
// along y. The tile's column and row weights are made once, in shared memory too, and a thread runs the three channels'
// sums side by side. The same arithmetic in the same order as one thread per pixel: the same bits.
//
// src: uint8, any layout given by its strides (elements, not negative) of channel, row and column; image: uint8
// [3, out_h, out_w], out_h and out_w multiples of 32;
// patches: float32 [(out_h / 16) * (out_w / 16), 768] in the processor's order (2 x 2 blocks of 16 x 16 patches, each
// patch row-major with the channel last); norm: float32 [6], each channel's mean then each channel's std, times 255.

#include <cuda_runtime.h>
#include <stdint.h>

#define PATCH 16
#define MERGE 2
#define TX 32
#define TY 8
#define MAXW 24        // taps along one axis: 4 scale + 2 for a downscale by up to 5.5 (the launch checks)
#define MAX_SCALE 5.5f
#define WORDS ((MAXW + 3) / 4 + 1)   // 32-bit words holding a window of MAXW bytes at any alignment

__device__ __forceinline__ float bicubic(float x) {
  const float a = -0.5f;
  if (x < 0) x = -x;
  if (x < 1) return __fmaf_rn(__fmul_rn(__fmaf_rn(a + 2, x, -(a + 3)), x), x, 1.f);      // ((a + 2) x - (a + 3)) x x + 1
  if (x < 2) return __fmul_rn(__fmaf_rn(__fmaf_rn(x - 5, x, 8.f), x, -4.f), a);           // (((x - 5) x + 8) x - 4) a
  return 0.f;
}

__device__ __forceinline__ void span(int i, int in_size, float scale, float support, int* first, int* count) {
  const float center = scale * (i + 0.5f);
  const int lo = max((int)(center - support + 0.5f), 0);
  *first = lo;
  *count = min((int)(center + support + 0.5f), in_size) - lo;
}

// the normalized weights of output position i over its window (PyTorch's _compute_weights)
__device__ __forceinline__ int weights(int i, int in_size, float scale, float support, float* w, int* first) {
  int lo, n;
  span(i, in_size, scale, support, &lo, &n);
  const float center = scale * (i + 0.5f);
  const float invscale = scale >= 1.0f ? (float)(1.0 / (double)scale) : 1.0f;
  const float lo_m_center = (float)lo - center;
  float total = 0.f;
  for (int j = 0; j < n; j++) {
    const float v = bicubic(__fmul_rn(__fadd_rn(__fadd_rn((float)j, lo_m_center), 0.5f), invscale));
    w[j] = v;
    total = __fadd_rn(total, v);
  }
  if (total != 0.f)
    for (int j = 0; j < n; j++) w[j] = __fdiv_rn(w[j], total);
  for (int j = n; j < MAXW; j++) w[j] = 0.f;
  *first = lo;
  return n;
}

__device__ __forceinline__ float byte(uint8_t u) { return __fsub_rn(__int_as_float(0x4B000000 | u), 8388608.f); }   // exact
// byte k (0..3, known when compiled) of a word as a float, exactly: the byte under 2^23's exponent, minus 2^23
template <int K> __device__ __forceinline__ float byte_of(uint32_t word) { return __fsub_rn(__int_as_float(__byte_perm(word, 0x4B000000u, 0x7650 + K)), 8388608.f); }

__device__ __forceinline__ void store(int x, int y, int out_h, int out_w, const float* v, uint8_t* image, float* patches, const float* norm) {
  const int gw = out_w / PATCH, py = y / PATCH, px = x / PATCH;
  const int row = (((py / MERGE) * (gw / MERGE) + px / MERGE) * MERGE + py % MERGE) * MERGE + px % MERGE;
  float* patch = patches + (long)row * (PATCH * PATCH * 3) + ((y % PATCH) * PATCH + (x % PATCH)) * 3;
  for (int c = 0; c < 3; c++) {
    const float u = rintf(fminf(fmaxf(v[c], 0.f), 255.f));     // clamp, round half to even
    image[((long)c * out_h + y) * out_w + x] = (uint8_t)u;
    patch[c] = __fdiv_rn(__fsub_rn(u, norm[c]), norm[3 + c]);
  }
}

template <int TAPS>
__global__ void __launch_bounds__(TX * TY) resize_patches(const uint8_t* __restrict__ src, int in_h, int in_w, int sc, int sy, int sx,
                                                           uint8_t* __restrict__ image, int out_h, int out_w, float* __restrict__ patches,
                                                           const float* __restrict__ norm) {
  extern __shared__ float rows[];                             // [span rows][3][TX], sized by the launch
  __shared__ float wxs[TX][MAXW], wys[TY][MAXW];
  __shared__ int x0s[TX], nxs[TX], y0s[TY], nys[TY];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int x = blockIdx.x * TX + tx, y = blockIdx.y * TY + ty;
  if (in_h == out_h && in_w == out_w) {                       // torchvision returns the frame as it is
    if (x < out_w && y < out_h) {
      float v[3];
      for (int c = 0; c < 3; c++) v[c] = byte(src[(long)c * sc + (long)y * sy + (long)x * sx]);
      store(x, y, out_h, out_w, v, image, patches, norm);
    }
    return;
  }
  const float scale_h = (float)in_h / (float)out_h, scale_w = (float)in_w / (float)out_w;
  const float support_h = (float)(2.0 * (double)(scale_h >= 1.0f ? scale_h : 1.0f));
  const float support_w = (float)(2.0 * (double)(scale_w >= 1.0f ? scale_w : 1.0f));
  // the input rows this tile's windows span
  int top, n_top, bottom, n_bottom;
  span(blockIdx.y * TY, in_h, scale_h, support_h, &top, &n_top);
  span(min(blockIdx.y * TY + TY - 1, out_h - 1), in_h, scale_h, support_h, &bottom, &n_bottom);
  const int n_rows = bottom + n_bottom - top;
  if (ty == 0 && x < out_w) nxs[tx] = weights(x, in_w, scale_w, support_w, wxs[tx], &x0s[tx]);
  if (ty == 1 && tx < TY && blockIdx.y * TY + tx < out_h) nys[tx] = weights(blockIdx.y * TY + tx, in_h, scale_h, support_h, wys[tx], &y0s[tx]);
  __syncthreads();
  // along x: each input row of the span at this thread's column, once; the three channels side by side
  if (x < out_w && sx == 1) {                                 // rows of each channel contiguous: the window as 32-bit words
    float w[TAPS];
#pragma unroll
    for (int j = 0; j < TAPS; j++) w[j] = wxs[tx][j];
    const int nx = nxs[tx];
    const uint8_t* end = src + (long)(in_h - 1) * sy + (long)(in_w - 1) + 2L * sc;     // the frame's last byte
    for (int r = ty; r < n_rows; r += TY) {
      float s[3];
#pragma unroll
      for (int c = 0; c < 3; c++) {
        const uint8_t* p = src + (long)c * sc + (long)(top + r) * sy + x0s[tx];
        const int a = (int)((uintptr_t)p & 3);
        const uint32_t* q = (const uint32_t*)(p - a);
        const int n_words = (a + nx + 3) >> 2;
        constexpr int NW = (TAPS + 3) / 4 + 1;
        uint32_t word[NW], al[NW - 1];
        const bool whole = (const uint8_t*)(q + n_words) - 1 <= end;   // the last word stays inside the frame
        const bool lead_ok = (const uint8_t*)q >= src;                  // the first word stays inside the frame
#pragma unroll
        for (int k = 0; k < NW; k++) {
          if (k < n_words) {
            if ((k > 0 || lead_ok) && (whole || k < n_words - 1)) word[k] = q[k];
            else {
              uint32_t v = 0;
              const uint8_t* base = (const uint8_t*)(q + k);
              for (int b = 0; b < 4; b++) {
                const uint8_t* bp = base + b;
                if (bp >= src && bp <= end) v |= (uint32_t)(*bp) << (8 * b);
              }
              word[k] = v;
            }
          } else word[k] = 0;
        }
#pragma unroll
        for (int k = 0; k < NW - 1; k++) al[k] = __funnelshift_r(word[k], word[k + 1], 8 * a);   // byte j of the window at al[j / 4]
        float acc = __fmul_rn(byte_of<0>(al[0]), w[0]);
#pragma unroll
        for (int j = 1; j < TAPS; j++) {
          if (j < nx) {
            const uint32_t v = al[j >> 2];
            const float t = (j & 3) == 0 ? byte_of<0>(v) : (j & 3) == 1 ? byte_of<1>(v) : (j & 3) == 2 ? byte_of<2>(v) : byte_of<3>(v);
            acc = __fmaf_rn(t, w[j], acc);
          }
        }
        s[c] = acc;
      }
      float* row = rows + r * 3 * TX + tx;
      row[0] = s[0]; row[TX] = s[1]; row[2 * TX] = s[2];
    }
  } else if (x < out_w) {                                     // any other layout: byte by byte
    const float* wx = wxs[tx];
    const int nx = nxs[tx];
    const long step = sx;
    for (int r = ty; r < n_rows; r += TY) {
      const uint8_t* p = src + (long)(top + r) * sy + (long)x0s[tx] * sx;
      float s0 = __fmul_rn(byte(p[0]), wx[0]), s1 = __fmul_rn(byte(p[sc]), wx[0]), s2 = __fmul_rn(byte(p[2 * (long)sc]), wx[0]);
#pragma unroll 4
      for (int j = 1; j < nx; j++) {
        const uint8_t* q = p + j * step;
        const float w = wx[j];
        s0 = __fmaf_rn(byte(q[0]), w, s0);
        s1 = __fmaf_rn(byte(q[sc]), w, s1);
        s2 = __fmaf_rn(byte(q[2 * (long)sc]), w, s2);
      }
      float* row = rows + r * 3 * TX + tx;
      row[0] = s0; row[TX] = s1; row[2 * TX] = s2;
    }
  }
  __syncthreads();
  // along y: this thread's window rows
  if (x < out_w && y < out_h) {
    float wy[TAPS];
#pragma unroll
    for (int j = 0; j < TAPS; j++) wy[j] = wys[ty][j];
    const int ny = nys[ty];
    const float* col = rows + (y0s[ty] - top) * 3 * TX + tx;
    float v0 = __fmul_rn(col[0], wy[0]), v1 = __fmul_rn(col[TX], wy[0]), v2 = __fmul_rn(col[2 * TX], wy[0]);
#pragma unroll
    for (int r = 1; r < TAPS; r++) {
      if (r < ny) {
        const float* q = col + r * 3 * TX;
        v0 = __fmaf_rn(q[0], wy[r], v0);
        v1 = __fmaf_rn(q[TX], wy[r], v1);
        v2 = __fmaf_rn(q[2 * TX], wy[r], v2);
      }
    }
    const float v[3] = {v0, v1, v2};
    store(x, y, out_h, out_w, v, image, patches, norm);
  }
}

extern "C" int launch_frames_resize_patches(void* src, int in_h, int in_w, int stride_c, int stride_y, int stride_x, void* image, int out_h,
                                                int out_w, void* patches, void* norm, void* stream) {
  // The patches are stored in 2 x 2 blocks of patches, 32 x 32 pixels, and the frame's last byte is found from strides
  // that are not negative.
  const int side = PATCH * MERGE;
  if (in_h < 1 || in_w < 1 || out_h < side || out_w < side || out_h % side || out_w % side) return -1;
  if (stride_c < 0 || stride_y < 0 || stride_x < 0) return -1;
  const float scale_h = (float)in_h / out_h, scale_w = (float)in_w / out_w;
  if (scale_h > MAX_SCALE || scale_w > MAX_SCALE) return -1;                          // MAXW
  const float s = scale_h > 1.f ? scale_h : 1.f;
  const int span_rows = (int)((TY - 1) * s + 4 * s) + 4;     // the input rows a tile's windows can span
  const size_t smem = (size_t)span_rows * 3 * TX * sizeof(float);
  // taps a window can have along either axis: 4 scale + 2 (the span of 2 support, both ends rounded)
  const float big = scale_h > scale_w ? scale_h : scale_w;
  const bool small = 4.f * (big > 1.f ? big : 1.f) + 2.f <= 16.f;
  auto kernel = small ? resize_patches<16> : resize_patches<MAXW>;
  if (smem > 48 * 1024) cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  dim3 block(TX, TY), grid((out_w + TX - 1) / TX, (out_h + TY - 1) / TY);
  kernel<<<grid, block, smem, (cudaStream_t)stream>>>((const uint8_t*)src, in_h, in_w, stride_c, stride_y, stride_x, (uint8_t*)image, out_h,
                                                      out_w, (float*)patches, (const float*)norm);
  return (int)cudaGetLastError();
}

extern "C" int load_frames_resize_patches(void) {
  cudaFuncAttributes attributes;
  const cudaError_t first = cudaFuncGetAttributes(&attributes, resize_patches<16>);
  return first != cudaSuccess ? (int)first : (int)cudaFuncGetAttributes(&attributes, resize_patches<MAXW>);
}
