// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device.h"

namespace a2e {

namespace {

// The CUDA device of the process's first engine that prepares a megakernel. The megakernels keep their launch state in
// device memory once per process, so every engine of the process runs on that device. Once committed immediately before
// megakernel preparation, it stays set even if loading fails afterwards. Set and read inside a call of the C API, one
// at a time.
int process_device = -1;

}   // namespace

Device::Device() {
    try {
        // The engine runs on the device that is current for the calling thread: the stream and the memory below are
        // created there, so the SM count is that device's too.
        int device = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        if (process_device >= 0 && device != process_device)
            fail("CUDA device %d is current, and this process runs its engines on device %d", device, process_device);
        cudaDeviceProp properties;
        check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
        sms_ = properties.multiProcessorCount;
        // Checked here, before the engine loads its weights or prepares its first megakernel.
        if (sms_ != 20) fail("the megakernels' instruction queues are dealt for 20 SMs; this GPU has %d", sms_);
        device_ = device;
        check(cudaStreamCreate(&stream_), "cudaStreamCreate");
        scalars_.reserve(kScalars);
        scalar_block_ = static_cast<float*>(zeros(kScalars * sizeof(float)));
    } catch (...) {
        release();                                           // no destructor runs for a constructor that throws
        throw;
    }
}

void Device::commit_device() const {
    if (process_device >= 0 && process_device != device_)
        fail("CUDA device %d is current, and this process runs its engines on device %d", device_, process_device);
    process_device = device_;
}

Device::~Device() { release(); }

void Device::release() noexcept {
    const bool has_resources =
        stream_ != nullptr || !sides_.empty() || !events_.empty() || !blocks_.empty() || !pinned_blocks_.empty();
    if (has_resources) cudaDeviceSynchronize();
    for (void* block : blocks_) cudaFree(block);
    for (void* block : pinned_blocks_) cudaFreeHost(block);
    for (cudaEvent_t event : events_) cudaEventDestroy(event);
    for (cudaStream_t side : sides_) cudaStreamDestroy(side);
    if (stream_) cudaStreamDestroy(stream_);
    blocks_.clear();
    pinned_blocks_.clear();
    events_.clear();
    sides_.clear();
    stream_ = nullptr;
}

void Device::drain() noexcept {
    if (stream_) cudaStreamSynchronize(stream_);
    for (cudaStream_t side : sides_) cudaStreamSynchronize(side);
}

cudaStream_t Device::side(size_t i) {
    sides_.reserve(i + 1);
    while (sides_.size() <= i) {
        cudaStream_t stream = nullptr;
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        sides_.push_back(stream);
    }
    return sides_[i];
}

void Device::reserve_block() { blocks_.reserve(blocks_.size() + 1); }

void Device::track(void* block, size_t bytes) noexcept {
    blocks_.push_back(block);
    allocated_ += bytes;
}

void* Device::zeros(size_t bytes) {
    void* p = nullptr;
    if (!bytes) bytes = 16;
    blocks_.reserve(blocks_.size() + 1);
    check(cudaMalloc(&p, bytes), "cudaMalloc");
    blocks_.push_back(p);
    allocated_ += bytes;
    check(cudaMemset(p, 0, bytes), "cudaMemset");
    return p;
}

void* Device::copy(const void* host, size_t bytes) {
    void* p = nullptr;
    blocks_.reserve(blocks_.size() + 1);
    check(cudaMalloc(&p, bytes ? bytes : 16), "cudaMalloc");
    blocks_.push_back(p);
    allocated_ += bytes;
    if (bytes) check(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
    return p;
}

void* Device::pinned(size_t bytes) {
    void* p = nullptr;
    pinned_blocks_.reserve(pinned_blocks_.size() + 1);
    check(cudaHostAlloc(&p, bytes ? bytes : 16, cudaHostAllocDefault), "cudaHostAlloc");
    pinned_blocks_.push_back(p);
    return p;
}

float* Device::one(float value) { return floats({value}); }

float* Device::floats(const std::vector<float>& values) {
    // Each run of values starts on a 16-byte boundary, as a tensor of its own would.
    while (scalars_.size() % 4) scalars_.push_back(0.0f);
    if (scalars_.size() + values.size() > kScalars) fail("too many scale values");
    float* at = scalar_block_ + scalars_.size();
    scalars_.insert(scalars_.end(), values.begin(), values.end());
    return at;
}

void Device::flush() {
    if (scalars_.size() > flushed_)
        check(cudaMemcpy(scalar_block_ + flushed_, scalars_.data() + flushed_, (scalars_.size() - flushed_) * sizeof(float),
                         cudaMemcpyHostToDevice), "cudaMemcpy");
    flushed_ = scalars_.size();
}

void Device::move(void* to, const void* from, size_t bytes) const {
    check(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToDevice, stream_), "cudaMemcpyAsync");
}

void Device::upload(void* to, const void* host, size_t bytes) const {
    check(cudaMemcpyAsync(to, host, bytes, cudaMemcpyHostToDevice, stream_), "cudaMemcpyAsync");
    sync();
}

void Device::download(void* host, const void* from, size_t bytes) const {
    check(cudaMemcpyAsync(host, from, bytes, cudaMemcpyDeviceToHost, stream_), "cudaMemcpyAsync");
    sync();
}

void Device::clear(void* p, size_t bytes) const {
    check(cudaMemsetAsync(p, 0, bytes, stream_), "cudaMemsetAsync");
}

void Device::wait(cudaStream_t waiter, cudaStream_t for_stream) {
    if (events_.size() < 64) {
        events_.reserve(events_.size() + 1);
        cudaEvent_t event = nullptr;
        check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "cudaEventCreate");
        events_.push_back(event);
    }
    cudaEvent_t event = events_[next_event_++ % events_.size()];
    check(cudaEventRecord(event, for_stream), "cudaEventRecord");
    check(cudaStreamWaitEvent(waiter, event, 0), "cudaStreamWaitEvent");
}

}   // namespace a2e
