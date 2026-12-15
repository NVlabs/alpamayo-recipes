// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Drop a dead buffer's lines from the L2 cache without writing them back (discard.global.L2, 128-byte lines): the whole lines
// inside [x, x + bytes). A fixed grid of 160 blocks of 256 threads, consecutive lanes on consecutive lines. The buffer's
// values are undefined afterwards.

#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int BLOCKS = 160;
__global__ void __launch_bounds__(256) common_discard_kernel(const char* __restrict__ first, long long lines) {
  const long long threads = (long long)gridDim.x * blockDim.x;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < lines; i += threads)
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(first + i * 128) : "memory");
}
}  // namespace

extern "C" int launch_common_discard(void* x, int bytes, void* stream) {
  const uintptr_t begin = (reinterpret_cast<uintptr_t>(x) + 127) & ~uintptr_t(127), end = (reinterpret_cast<uintptr_t>(x) + (uintptr_t)bytes) & ~uintptr_t(127);
  if (end <= begin) return 0;
  const long long lines = (long long)((end - begin) / 128);
  const int blocks = lines < (long long)BLOCKS * 256 ? (int)((lines + 255) / 256) : BLOCKS;
  common_discard_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(reinterpret_cast<const char*>(begin), lines);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int load_common_discard(void) {
  cudaFuncAttributes attributes;
  return (int)cudaFuncGetAttributes(&attributes, common_discard_kernel);
}
