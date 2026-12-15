// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The small operations between the model's kernels (glue.h). Built with --fmad=false: PyTorch rounds after
// every operation, and so does this file; where it fuses a multiply and an add, the code says so with fmaf.

#include "glue.h"

#include <cuda/atomic>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace {

inline int launched() { return int(cudaGetLastError()); }

// ------------------------------------------------------------------------------------------------- embeddings

__global__ void prompt_embeddings(__half* __restrict__ out, const __half* __restrict__ embedding, const int* __restrict__ ids,
                                  const int* __restrict__ image_row, const __half* __restrict__ images, int rows, int width) {
    const int row = blockIdx.x;
    const __half* from = image_row[row] >= 0 ? images + size_t(image_row[row]) * width : embedding + size_t(ids[row]) * width;
    if ((width & 7) == 0) {
        const int vecs = width >> 3;
        uint4* dst = reinterpret_cast<uint4*>(out + size_t(row) * width);
        const uint4* src = reinterpret_cast<const uint4*>(from);
        for (int j = threadIdx.x; j < vecs; j += blockDim.x) dst[j] = src[j];
    } else {
        for (int j = threadIdx.x; j < width; j += blockDim.x) out[size_t(row) * width + j] = from[j];
    }
}

__device__ inline uint32_t canon_half2_zero(uint32_t pair) {
    const uint16_t lo = uint16_t(pair & 0xffffu);
    const uint16_t hi = uint16_t(pair >> 16);
    return uint32_t(lo == 0x8000u ? 0u : lo) | (uint32_t(hi == 0x8000u ? 0u : hi) << 16);
}

__global__ void token_embeddings(__half* __restrict__ out, const __half* __restrict__ embedding, glue_tokens tokens, int width) {
    const int row = blockIdx.x;
    const __half* from = embedding + size_t(tokens.id[row]) * width;
    if ((width & 7) == 0) {
        const int vecs = width >> 3;
        uint4* dst = reinterpret_cast<uint4*>(out + size_t(row) * width);
        const uint4* src = reinterpret_cast<const uint4*>(from);
        for (int j = threadIdx.x; j < vecs; j += blockDim.x) {
            uint4 v = src[j];
            v.x = canon_half2_zero(v.x);
            v.y = canon_half2_zero(v.y);
            v.z = canon_half2_zero(v.z);
            v.w = canon_half2_zero(v.w);
            dst[j] = v;
        }
    } else {
        for (int j = threadIdx.x; j < width; j += blockDim.x)
            out[size_t(row) * width + j] = __float2half(__half2float(from[j]) + 0.0f);
    }
}

__global__ void token_embeddings_draft(__half* __restrict__ out, const __half* __restrict__ embedding, int anchor, const int* __restrict__ proposed, int width) {
    const int row = blockIdx.x;
    const int id = (row == 0) ? anchor : proposed[row - 1];
    const __half* from = embedding + size_t(id) * width;
    if ((width & 7) == 0) {
        const int vecs = width >> 3;
        uint4* dst = reinterpret_cast<uint4*>(out + size_t(row) * width);
        const uint4* src = reinterpret_cast<const uint4*>(from);
        for (int j = threadIdx.x; j < vecs; j += blockDim.x) {
            uint4 v = src[j];
            v.x = canon_half2_zero(v.x);
            v.y = canon_half2_zero(v.y);
            v.z = canon_half2_zero(v.z);
            v.w = canon_half2_zero(v.w);
            dst[j] = v;
        }
    } else {
        for (int j = threadIdx.x; j < width; j += blockDim.x)
            out[size_t(row) * width + j] = __float2half(__half2float(from[j]) + 0.0f);
    }
}

// fp32 -> bfloat16, round to nearest even, returned as the fp32 it stands for.
__device__ inline float through_bfloat16(float value) {
    unsigned bits = __float_as_uint(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return value;                                   // NaN
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return __uint_as_float(bits & 0xffff0000u);
}

__global__ void patch_pixels(__half* pixels, const float* values, int patches) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;                                    // an output value
    if (i >= patches * 768) return;
    const int patch = i / 768, channel = i % 768 / 256, pixel = i % 256;                    // out: [patch, channel, pixel]
    pixels[i] = __float2half(through_bfloat16(values[patch * 768 + pixel * 3 + channel]));  // in: [patch, pixel, channel]
}

// ----------------------------------------------------------------------------------------------- position table

__device__ inline void write_position(float* out, int row, int rows, int j, int dim, int transposed, double position, double theta) {
    const double frequency = pow(theta, -double(2 * j) / double(dim));
    const double angle = position * frequency;
    const int pairs = dim / 2;
    if (transposed) {
        out[size_t(j) * rows + row] = float(cos(angle));
        out[size_t(pairs + j) * rows + row] = float(sin(angle));
    } else {
        out[size_t(row) * dim + j] = float(cos(angle));
        out[size_t(row) * dim + pairs + j] = float(sin(angle));
    }
}

__global__ void position_rows(float* out, int first, int rows, double theta, int dim, int transposed) {
    const int row = blockIdx.x;
    for (int j = threadIdx.x; j < dim / 2; j += blockDim.x) write_position(out, row, rows, j, dim, transposed, double(first + row), theta);
}

__global__ void position_rows_lookup(float* __restrict__ out, const float* __restrict__ table, int first, int rows, int dim, int transposed) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (transposed) {
        const int total = rows * dim;
        if (tid >= total) return;
        const int row = tid % rows;
        const int col = tid / rows;
        out[tid] = __ldg(table + size_t(first + row) * dim + col);
    } else {
        const int total = rows * (dim / 4);
        if (tid >= total) return;
        const int row = tid / (dim / 4);
        const int vec = tid % (dim / 4);
        reinterpret_cast<float4*>(out + size_t(row) * dim)[vec] = __ldg(reinterpret_cast<const float4*>(table + size_t(first + row) * dim) + vec);
    }
}

__global__ void position_prompt(float* out, const int* positions, int rows, double theta, int dim, int height_pairs, int width_pairs) {
    const int row = blockIdx.x;
    for (int j = threadIdx.x; j < dim / 2; j += blockDim.x) {
        const int axis = (j % 3 == 1 && j < 3 * height_pairs) ? 1 : (j % 3 == 2 && j < 3 * width_pairs) ? 2 : 0;
        write_position(out, row, rows, j, dim, 0, double(positions[size_t(axis) * rows + row]), theta);
    }
}

__global__ void position_prompt_lookup(float* __restrict__ out, const float* __restrict__ table, int table_rows,
                                       const int* __restrict__ positions, int rows, int dim, int height_pairs, int width_pairs) {
    const int pairs = dim >> 1;
    const int j = threadIdx.x & 63;
    const int r_in_blk = threadIdx.x >> 6;
    const int axis = (j % 3 == 1 && j < 3 * height_pairs) ? 1 : (j % 3 == 2 && j < 3 * width_pairs) ? 2 : 0;
    const int stride = gridDim.x * 4;
    for (int row = blockIdx.x * 4 + r_in_blk; row < rows; row += stride) {
        const int pos = positions[size_t(axis) * rows + row];
        if (j < pairs && pos >= 0 && pos < table_rows) {
            const float* src = table + size_t(pos) * dim;
            float* dst = out + size_t(row) * dim;
            dst[j] = __ldg(src + j);
            dst[pairs + j] = __ldg(src + pairs + j);
        }
    }
}

// --------------------------------------------------------------------------------------------------- final norm

// One block a row, `lanes` threads. The mean of the squares is summed as PyTorch's reduction sums it: each
// thread adds every `lanes`-th group of four values into four sums, the four are added in order, the threads' sums
// are folded in halves down to one warp, and the warp adds neighbours 1, 2, 4, 8 and 16 lanes apart.
__global__ void head_codes(unsigned char* __restrict__ out, const void* __restrict__ hidden, int half_input,
                           const __half* __restrict__ weight, float eps, float inverse_scale, int width) {
    __shared__ float fold[512];
    const int lanes = blockDim.x, lane = threadIdx.x, row = blockIdx.x;
    const float* h32 = static_cast<const float*>(hidden) + size_t(row) * width;
    const __half* h16 = static_cast<const __half*>(hidden) + size_t(row) * width;
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (half_input) {
        for (int group = lane; group * 4 + 3 < width; group += lanes) {
            const uint2 raw = *reinterpret_cast<const uint2*>(h16 + group * 4);
            const __half* v = reinterpret_cast<const __half*>(&raw);
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const float value = __half2float(v[i]);
                sums[i] = sums[i] + value * value;
            }
        }
    } else {
        for (int group = lane; group * 4 + 3 < width; group += lanes) {
            const float4 v = *reinterpret_cast<const float4*>(h32 + group * 4);
            sums[0] = sums[0] + v.x * v.x;
            sums[1] = sums[1] + v.y * v.y;
            sums[2] = sums[2] + v.z * v.z;
            sums[3] = sums[3] + v.w * v.w;
        }
    }
    float sum = ((sums[0] + sums[1]) + sums[2]) + sums[3];
    if (lanes > 32) {
        fold[lane] = sum;
        for (int reach = lanes / 2; reach >= 32; reach >>= 1) {
            __syncthreads();
            if (lane < reach) {
                sum = sum + fold[lane + reach];
                fold[lane] = sum;
            }
        }
        __syncthreads();
    }
    for (int reach = 1; reach < 32; reach <<= 1) sum = sum + __shfl_down_sync(0xffffffffu, sum, reach);
    if (lanes > 32) {
        if (lane == 0) fold[0] = sum;
        __syncthreads();
        sum = fold[0];
    } else {
        sum = __shfl_sync(0xffffffffu, sum, 0);
    }
    const float mean = sum * (1.0f / float(width));
    const float scale = rsqrtf(mean + eps);
    uint32_t* out4 = reinterpret_cast<uint32_t*>(out + size_t(row) * width);
    for (int group = lane; group * 4 + 3 < width; group += lanes) {
        const uint2 wraw = *reinterpret_cast<const uint2*>(weight + group * 4);
        const __half* wv = reinterpret_cast<const __half*>(&wraw);
        float vals[4];
        if (half_input) {
            const uint2 raw = *reinterpret_cast<const uint2*>(h16 + group * 4);
            const __half* hv = reinterpret_cast<const __half*>(&raw);
            #pragma unroll
            for (int i = 0; i < 4; i++) vals[i] = __half2float(hv[i]);
        } else {
            const float4 v = *reinterpret_cast<const float4*>(h32 + group * 4);
            vals[0] = v.x; vals[1] = v.y; vals[2] = v.z; vals[3] = v.w;
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float x = vals[i] * scale;
            x = __half2float(__float2half(x)) * __half2float(wv[i]);
            x = __half2float(__float2half(x)) * inverse_scale;
            vals[i] = fminf(fmaxf(x, -448.0f), 448.0f);
        }
        const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(vals[0], vals[1]), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(vals[2], vals[3]), __NV_SATFINITE, __NV_E4M3);
        out4[group] = uint32_t(lo) | (uint32_t(hi) << 16);
    }
}

// --------------------------------------------------------------------------------------------------- best logits

struct Best {
    float best, second;
    int index, unused;
};

__device__ inline void offer(Best& b, float value, int index) {
    if (value > b.best || (value == b.best && index < b.index)) {
        b.second = b.best;
        b.best = value;
        b.index = index;
    } else if (value > b.second) {
        b.second = value;
    }
}

__device__ inline void merge_best(Best& dst, const Best& src) {
    offer(dst, src.best, src.index);
    if (src.second > dst.second) dst.second = src.second;
}

__device__ inline Best warp_reduce_best(Best mine) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        Best other;
        other.best = __shfl_down_sync(0xffffffffu, mine.best, offset);
        other.second = __shfl_down_sync(0xffffffffu, mine.second, offset);
        other.index = __shfl_down_sync(0xffffffffu, mine.index, offset);
        other.unused = 0;
        merge_best(mine, other);
    }
    return mine;
}

constexpr int kBestSplitBlocks = 40;
__device__ Best best_partials[kBestSplitBlocks];
__device__ unsigned int best_done_count = 0;

__global__ void best_logits_single(Best* __restrict__ out, const float* __restrict__ logits, int count) {
    __shared__ Best warp_best[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int global_tid = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;
    Best mine{-INFINITY, -INFINITY, 0x7fffffff, 0};
    const int vecs = count >> 2;
    const float4* vlogits = reinterpret_cast<const float4*>(logits);
    for (int i = global_tid; i < vecs; i += stride) {
        const float4 v = vlogits[i];
        const int base = i << 2;
        offer(mine, v.x, base);
        offer(mine, v.y, base + 1);
        offer(mine, v.z, base + 2);
        offer(mine, v.w, base + 3);
    }
    for (int i = (vecs << 2) + global_tid; i < count; i += stride) offer(mine, logits[i], i);
    mine = warp_reduce_best(mine);
    if (lane == 0) warp_best[warp] = mine;
    __syncthreads();
    if (warp == 0) {
        Best b = (lane < 8) ? warp_best[lane] : Best{-INFINITY, -INFINITY, 0x7fffffff, 0};
        b = warp_reduce_best(b);
        if (lane == 0) {
            best_partials[blockIdx.x] = b;
            cuda::atomic_ref<unsigned int, cuda::thread_scope_device> done(best_done_count);
            const unsigned int finished = done.fetch_add(1u, cuda::memory_order_acq_rel) + 1u;
            if (finished == unsigned(gridDim.x)) {
                Best final_b = best_partials[0];
                for (int k = 1; k < int(gridDim.x); k++) merge_best(final_b, best_partials[k]);
                out[0] = final_b;
                done.store(0u, cuda::memory_order_relaxed);
            }
        }
    }
}

__global__ void best_logits(Best* __restrict__ out, const float* __restrict__ logits, int count, int pitch) {
    __shared__ Best warp_best[8];
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* values = logits + size_t(row) * pitch;
    Best mine{-INFINITY, -INFINITY, 0x7fffffff, 0};
    if ((pitch & 3) == 0 && (reinterpret_cast<uintptr_t>(values) & 15) == 0) {
        const int vecs = count >> 2;
        const float4* vvals = reinterpret_cast<const float4*>(values);
        for (int i = tid; i < vecs; i += blockDim.x) {
            const float4 v = vvals[i];
            const int base = i << 2;
            offer(mine, v.x, base);
            offer(mine, v.y, base + 1);
            offer(mine, v.z, base + 2);
            offer(mine, v.w, base + 3);
        }
        for (int i = (vecs << 2) + tid; i < count; i += blockDim.x) offer(mine, values[i], i);
    } else {
        for (int i = tid; i < count; i += blockDim.x) offer(mine, values[i], i);
    }
    mine = warp_reduce_best(mine);
    if (lane == 0) warp_best[warp] = mine;
    __syncthreads();
    if (warp == 0) {
        Best b = (lane < 8) ? warp_best[lane] : Best{-INFINITY, -INFINITY, 0x7fffffff, 0};
        b = warp_reduce_best(b);
        if (lane == 0) out[row] = b;
    }
}

__device__ inline float decode_top_logit(uint64_t key) {
    const uint32_t order = uint32_t(key >> 32);
    const uint32_t bits = (order >> 31) ? (order ^ 0x80000000u) : (order ^ 0xFFFFFFFFu);
    return __uint_as_float(bits);
}

__global__ void reduce_block_top(Best* __restrict__ out, const uint64_t* __restrict__ keys, int sms, int rows, int candidates) {
    __shared__ uint64_t s_best[8], s_second[8];
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int total = sms * candidates;
    uint64_t best = 0, second = 0;
    for (int i = tid; i < total; i += blockDim.x) {
        const int sm = i / candidates, c = i % candidates;
        const uint64_t k = keys[(size_t(sm) * rows + row) * candidates + c];
        if (k > best) { second = best; best = k; }
        else if (k > second) second = k;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t ob = __shfl_down_sync(0xffffffffu, best, off);
        const uint64_t os = __shfl_down_sync(0xffffffffu, second, off);
        if (ob > best) { second = (best > os) ? best : os; best = ob; }
        else if (ob > second) second = ob;
    }
    if (lane == 0) { s_best[warp] = best; s_second[warp] = second; }
    __syncthreads();
    if (warp == 0) {
        best = (lane < 8) ? s_best[lane] : 0ull;
        second = (lane < 8) ? s_second[lane] : 0ull;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const uint64_t ob = __shfl_down_sync(0xffffffffu, best, off);
            const uint64_t os = __shfl_down_sync(0xffffffffu, second, off);
            if (ob > best) { second = (best > os) ? best : os; best = ob; }
            else if (ob > second) second = ob;
        }
        if (lane == 0) out[row] = {decode_top_logit(best), decode_top_logit(second), int(~best & 0xFFFFFFFFu), 0};
    }
}

// --------------------------------------------------------------------------------------------------------- noise

__device__ inline void philox_round(unsigned* counter, const unsigned* key) {
    const unsigned long long p0 = 0xD2511F53ull * counter[0], p1 = 0xCD9E8D57ull * counter[2];
    const unsigned c0 = unsigned(p1 >> 32) ^ counter[1] ^ key[0], c2 = unsigned(p0 >> 32) ^ counter[3] ^ key[1];
    counter[1] = unsigned(p1);
    counter[3] = unsigned(p0);
    counter[0] = c0;
    counter[2] = c2;
}

__global__ void noise(float* out, unsigned long long seed, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned counter[4] = {0u, 0u, unsigned(i), 0u}, key[2] = {unsigned(seed), unsigned(seed >> 32)};      // Philox4x32-10
    for (int round = 0; round < 10; round++) {
        if (round) {
            key[0] += 0x9E3779B9u;
            key[1] += 0xBB67AE85u;
        }
        philox_round(counter, key);
    }
    // Box-Muller, as cuRAND's device code computes it: u in (0, 1] from the first word, the angle from the second.
    const float inverse = 2.3283064e-10f, inverse_2pi = 2.3283064e-10f * 6.2831855f;                          // 2^-32, 2 pi 2^-32
    const float u = fmaf(float(counter[0]), inverse, inverse / 2.0f);
    const float v = fmaf(float(counter[1]), inverse_2pi, inverse_2pi / 2.0f);
    const float radius = sqrtf(-2.0f * logf(u));
    float sine, cosine;
    __sincosf(v, &sine, &cosine);
    out[i] = sine * radius;
}

// ------------------------------------------------------------------------------------------------------- solver

__global__ void solver_features(float* two_pi_f, float* features, const float* times, int steps, int frequencies, float log10_max) {
    const int j = threadIdx.x;                                                               // a frequency
    if (j >= frequencies) return;
    // Frequencies spaced evenly in the exponent: the first half counted up from 0, the second down from the last.
    const float step = (log10_max - 0.0f) / float(frequencies - 1);
    const float exponent = j < frequencies / 2 ? 0.0f + step * float(j) : fmaf(-step, float(frequencies - j - 1), log10_max);
    const float frequency = powf(10.0f, exponent);
    const float pi = 3.14159265358979323846f, root2 = 1.41421356237309504880f;
    two_pi_f[j] = frequency * 2.0f * pi;
    for (int s = 0; s < steps; s++) {
        const float angle = times[s] * frequency * 2.0f * pi;
        features[s * 2 * frequencies + j] = sinf(angle) * root2;
        features[s * 2 * frequencies + frequencies + j] = cosf(angle) * root2;
    }
}

__global__ void set_int(int* target, int value) { *target = value; }

__global__ void set_ints(int* target, glue_tokens values, int count) {
    for (int i = 0; i < count; i++) target[i] = values.id[i];
}

}   // namespace

extern "C" {

int glue_prompt_embeddings(void* out, const void* embedding, const void* ids, const void* image_row, const void* images, int rows,
                           int width, void* stream) {
    prompt_embeddings<<<rows, 256, 0, cudaStream_t(stream)>>>(static_cast<__half*>(out), static_cast<const __half*>(embedding),
                                                              static_cast<const int*>(ids), static_cast<const int*>(image_row),
                                                              static_cast<const __half*>(images), rows, width);
    return launched();
}

int glue_token_embeddings(void* out, const void* embedding, glue_tokens tokens, int rows, int width, void* stream) {
    token_embeddings<<<rows, 256, 0, cudaStream_t(stream)>>>(static_cast<__half*>(out), static_cast<const __half*>(embedding), tokens, width);
    return launched();
}

int glue_token_embeddings_draft(void* out, const void* embedding, int anchor, const void* proposed, int rows, int width, void* stream) {
    token_embeddings_draft<<<rows, 256, 0, cudaStream_t(stream)>>>(
        static_cast<__half*>(out), static_cast<const __half*>(embedding), anchor, static_cast<const int*>(proposed), width);
    return launched();
}

int glue_patch_pixels(void* pixels, const void* values, int patches, void* stream) {
    patch_pixels<<<(patches * 768 + 255) / 256, 256, 0, cudaStream_t(stream)>>>(static_cast<__half*>(pixels), static_cast<const float*>(values),
                                                                                 patches);
    return launched();
}

int glue_position_rows(void* out, int first, int rows, double theta, int dim, int transposed, void* stream) {
    position_rows<<<rows, 64, 0, cudaStream_t(stream)>>>(static_cast<float*>(out), first, rows, theta, dim, transposed);
    return launched();
}

int glue_position_rows_lookup(void* out, const void* table, int first, int rows, int dim, int transposed, void* stream) {
    const int total = transposed ? rows * dim : rows * (dim / 4);
    position_rows_lookup<<<(total + 255) / 256, 256, 0, cudaStream_t(stream)>>>(
        static_cast<float*>(out), static_cast<const float*>(table), first, rows, dim, transposed);
    return launched();
}

int glue_position_prompt(void* out, const void* positions, int rows, double theta, int dim, int height_pairs, int width_pairs, void* stream) {
    position_prompt<<<rows, 64, 0, cudaStream_t(stream)>>>(static_cast<float*>(out), static_cast<const int*>(positions), rows, theta, dim,
                                                           height_pairs, width_pairs);
    return launched();
}

int glue_position_prompt_lookup(void* out, const void* table, int table_rows, const void* positions, int rows, int dim,
                                int height_pairs, int width_pairs, void* stream) {
    const int blocks = (rows + 3) / 4 < 160 ? (rows + 3) / 4 : 160;
    position_prompt_lookup<<<blocks, 256, 0, cudaStream_t(stream)>>>(
        static_cast<float*>(out), static_cast<const float*>(table), table_rows,
        static_cast<const int*>(positions), rows, dim, height_pairs, width_pairs);
    return launched();
}

int glue_head_codes(void* out, const void* hidden, int half_input, const void* weight, float eps, float inverse_scale, int rows, int width,
                    int lanes, void* stream) {
    if (lanes < 32 || lanes > 512 || (lanes & (lanes - 1)) || width % 4) return int(cudaErrorInvalidValue);
    head_codes<<<rows, lanes, 0, cudaStream_t(stream)>>>(static_cast<unsigned char*>(out), hidden, half_input, static_cast<const __half*>(weight),
                                                         eps, inverse_scale, width);
    return launched();
}

int glue_best_logits(void* out, const void* logits, int rows, int count, int pitch, void* stream) {
    if (rows == 1 && (reinterpret_cast<uintptr_t>(logits) & 15) == 0) {
        best_logits_single<<<kBestSplitBlocks, 256, 0, cudaStream_t(stream)>>>(
            static_cast<Best*>(out), static_cast<const float*>(logits), count);
    } else {
        best_logits<<<rows, 256, 0, cudaStream_t(stream)>>>(
            static_cast<Best*>(out), static_cast<const float*>(logits), count, pitch);
    }
    return launched();
}

int glue_reduce_block_top(void* out, const void* keys, int sms, int rows, int candidates, void* stream) {
    reduce_block_top<<<rows, 256, 0, cudaStream_t(stream)>>>(
        static_cast<Best*>(out), static_cast<const uint64_t*>(keys), sms, rows, candidates);
    return launched();
}

int glue_noise(void* out, uint64_t seed, int count, void* stream) {
    noise<<<(count + 255) / 256, 256, 0, cudaStream_t(stream)>>>(static_cast<float*>(out), seed, count);
    return launched();
}

int glue_solver_features(void* two_pi_f, void* features, const void* times, int steps, int frequencies, float log10_max_frequency,
                         void* stream) {
    // A thread per frequency, in one block of 64; the spacing divides by frequencies - 1.
    if (steps < 1 || frequencies < 2 || frequencies > 64) return int(cudaErrorInvalidValue);
    solver_features<<<1, 64, 0, cudaStream_t(stream)>>>(static_cast<float*>(two_pi_f), static_cast<float*>(features),
                                                        static_cast<const float*>(times), steps, frequencies, log10_max_frequency);
    return launched();
}

int glue_set_int(void* target, int32_t value, void* stream) {
    set_int<<<1, 1, 0, cudaStream_t(stream)>>>(static_cast<int*>(target), value);
    return launched();
}

int glue_set_ints(void* target, glue_tokens values, int count, void* stream) {
    set_ints<<<1, 1, 0, cudaStream_t(stream)>>>(static_cast<int*>(target), values, count);
    return launched();
}

int glue_load(void) {
    const void* kernels[] = {
        reinterpret_cast<const void*>(prompt_embeddings),
        reinterpret_cast<const void*>(token_embeddings),
        reinterpret_cast<const void*>(token_embeddings_draft),
        reinterpret_cast<const void*>(patch_pixels),
        reinterpret_cast<const void*>(position_rows),
        reinterpret_cast<const void*>(position_rows_lookup),
        reinterpret_cast<const void*>(position_prompt),
        reinterpret_cast<const void*>(position_prompt_lookup),
        reinterpret_cast<const void*>(head_codes),
        reinterpret_cast<const void*>(best_logits),
        reinterpret_cast<const void*>(best_logits_single),
        reinterpret_cast<const void*>(reduce_block_top),
        reinterpret_cast<const void*>(noise),
        reinterpret_cast<const void*>(solver_features),
        reinterpret_cast<const void*>(set_int),
        reinterpret_cast<const void*>(set_ints),
    };
    cudaFuncAttributes attributes;
    for (const void* kernel : kernels) {
        const cudaError_t error = cudaFuncGetAttributes(&attributes, kernel);
        if (error != cudaSuccess) return int(error);
    }
    return 0;
}

}   // extern "C"
