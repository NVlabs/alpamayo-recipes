// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Device memory and streams. Everything the engine allocates on the GPU comes from one `Device`, which frees it.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "util.h"

namespace a2e {

inline void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) fail("%s: %s", what, cudaGetErrorString(status));
}

// A kernel's launch function returns 0 or a CUDA error code.
inline void launched(int status, const char* kernel) {
    if (status) fail("%s: launch returned %d (%s)", kernel, status, cudaGetErrorString(cudaError_t(status)));
}

#define A2E_LAUNCH(function, ...) ::a2e::launched(function(__VA_ARGS__), #function)

inline void* offset(void* p, size_t bytes) { return static_cast<char*>(p) + bytes; }

class Device {
  public:
    Device();
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    int device() const { return device_; }                   // the CUDA device of the stream and the memory
    int sms() const { return sms_; }                         // streaming multiprocessors of the GPU
    void commit_device() const;                              // commits the process to this device before megakernel prep
    cudaStream_t stream() const { return stream_; }          // the stream every stage runs on
    cudaStream_t side(size_t i);                             // further streams, for launches that may overlap

    void* zeros(size_t bytes);                               // device memory, zero-filled
    void* copy(const void* host, size_t bytes);              // device memory holding a copy of host memory
    void* pinned(size_t bytes);                              // page-locked host memory, freed with the device
    void reserve_block();                                    // ensures the next track() call cannot throw
    void track(void* block, size_t bytes) noexcept;          // transfers ownership of a cudaMalloc block to this Device
    template <class T>
    void* copy(const std::vector<T>& host) { return copy(host.data(), host.size() * sizeof(T)); }

    // A one-element fp32 tensor: kernels read their scales from device memory. Valid after `flush()`.
    float* one(float value);
    float* floats(const std::vector<float>& values);         // a few fp32 values in a row
    void flush();                                            // upload the values handed out by `one` and `floats`

    void sync() const { check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize"); }
    void move(void* to, const void* from, size_t bytes) const;        // device to device, on the stream
    void upload(void* to, const void* host, size_t bytes) const;      // host to device, complete on return
    void download(void* host, const void* from, size_t bytes) const;  // device to host, after the stream's work
    void clear(void* p, size_t bytes) const;                          // zero, on the stream
    void wait(cudaStream_t waiter, cudaStream_t for_stream);          // `waiter` continues after `for_stream`'s work so far
    void drain() noexcept;                                            // waits for the work on every stream; for failure paths

    size_t allocated() const { return allocated_; }

  private:
    void release() noexcept;                                 // frees everything the device holds

    int device_ = 0;
    int sms_ = 0;
    cudaStream_t stream_ = nullptr;
    std::vector<cudaStream_t> sides_;
    std::vector<cudaEvent_t> events_;
    size_t next_event_ = 0;
    std::vector<void*> blocks_;
    std::vector<void*> pinned_blocks_;
    size_t allocated_ = 0;
    std::vector<float> scalars_;                             // host mirror of the scalar block
    float* scalar_block_ = nullptr;
    size_t flushed_ = 0;
    static constexpr size_t kScalars = 1 << 16;
};

}   // namespace a2e
