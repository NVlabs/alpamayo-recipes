// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Reading the checkpoint's files: safetensors (tensors, memory-mapped) and JSON (the activation scales).
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace a2e {

// A parsed JSON value. Only what the checkpoint's files use: objects, arrays, strings, numbers, true/false/null.
struct Json {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    double number = 0;
    uint64_t uint_value = 0;
    bool is_uint = false;
    std::string text;
    std::vector<Json> items;
    std::vector<std::pair<std::string, Json>> members;

    const Json& at(const std::string& key) const;       // a member of an object; fails if it is missing
    const Json* find(const std::string& key) const;     // or nullptr
    const Json& at(size_t index) const;                 // an item of an array
    size_t size() const { return kind == Array ? items.size() : members.size(); }

    static Json parse(const char* begin, const char* end);
    static Json load(const std::string& path);
};

// One tensor of a safetensors file: its bytes stay in the file's mapping.
struct Tensor {
    std::string dtype;                  // "F16", "F32", "F64", "U8", "I64", ...
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t bytes = 0;

    int64_t count() const;              // elements
    int64_t rows() const { return shape.empty() ? 1 : shape[0]; }
    int64_t cols() const { return shape.size() < 2 ? 1 : shape[1]; }
};

class SafeTensors {
  public:
    explicit SafeTensors(const std::string& path);
    ~SafeTensors();
    SafeTensors(const SafeTensors&) = delete;
    SafeTensors& operator=(const SafeTensors&) = delete;

    bool has(const std::string& name) const { return tensors_.count(name) != 0; }
    const Tensor& operator[](const std::string& name) const;             // fails if it is missing
    const Tensor& get(const std::string& name, const char* dtype) const;  // and checks its type
    // And checks its shape: a reader that copies a fixed number of bytes names the shape it reads.
    const Tensor& get(const std::string& name, const char* dtype, const std::vector<int64_t>& shape) const;
    double scalar(const std::string& name) const;                         // a one-element F32 or F64 tensor
    int layers() const;                                                   // 1 + the largest N of "layers.N.*"
    const std::string& path() const { return path_; }

  private:
    void read_header();                                                   // fills `tensors_` from the mapped file

    std::string path_;
    void* map_ = nullptr;
    size_t size_ = 0;
    std::map<std::string, Tensor> tensors_;
};

}   // namespace a2e
