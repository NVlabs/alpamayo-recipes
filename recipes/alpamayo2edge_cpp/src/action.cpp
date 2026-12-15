// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The action head: the whole solver, noise to actions, over the language model's cache.
//
// The state is 6 trajectories of 64 2-d points (384 rows). Each Euler step:
//   r    = in_projection(x, step)       Fourier features of the state and the step's time -> the residual stream, fp16
//   the layers                          one megakernel over the head's E4M3 weights and the cache
//   x   += dt * out_projection(r)
// Per layer, inside the megakernel:
//   x8   = norm(r)
//   q8, k, v = qkv(x8)                  k and v: the action rows' own codes, beside the cache
//   a8   = attention(q8, cache, k, v)   each trajectory over the prefix rows (prompt and text) and its own rows
//   r   += o(a8)
//   x8   = norm(r)
//   h8   = fc1(x8)                      relu squared, E4M3
//   r   += fc2(h8)

#include <algorithm>
#include <cmath>
#include <cstring>

#include "glue.h"
#include "kernels.h"
#include "model.h"

namespace a2e {

using namespace config;

namespace {

constexpr int kLayers = 28;
constexpr int kWidth = 512;                                      // the action head's hidden size
constexpr int kInner = 3840;
constexpr double kE4m3Max = 448.0;
constexpr int kFeatures = 60;                                    // the input projection's features
constexpr int kPaddedFeatures = 64;                              // the same, zero padded

// As in lm.cpp: a weight [N, K] with each rows x cols box as one contiguous block.
void tile_major(uint8_t* out, const uint8_t* w, int n, int k, int rows, int cols) {
    for (int nt = 0; nt < n / rows; nt++)
        for (int kt = 0; kt < k / cols; kt++)
            for (int r = 0; r < rows; r++)
                memcpy(out + (size_t(nt * (k / cols) + kt) * rows + r) * cols, w + size_t(nt * rows + r) * k + size_t(kt) * cols, size_t(cols));
}

double checked_activation_scale(const Json& amax, const std::string& scales_path, const char* key, int layer) {
    const Json* entry = amax.find(key);
    if (!entry || entry->kind != Json::Array || size_t(layer) >= entry->items.size())
        fail("%s: missing or non-array entry \"%s\" for layer %d", scales_path.c_str(), key, layer);
    const Json& item = entry->items[size_t(layer)];
    if (item.kind != Json::Number || !std::isfinite(item.number) || item.number <= 0.0)
        fail("%s: entry \"%s\" layer %d must be a finite positive number", scales_path.c_str(), key, layer);
    const double scale = item.number / kE4m3Max;
    const float f_scale = float(scale), f_inv = float(1.0 / scale);
    if (!std::isfinite(f_scale) || f_scale <= 0.0f || !std::isfinite(f_inv) || f_inv <= 0.0f)
        fail("%s: entry \"%s\" layer %d has an out-of-range calibration scale", scales_path.c_str(), key, layer);
    return scale;
}

float checked_float(double value, const std::string& path, const char* key, int layer) {
    const float out = float(value);
    if (!std::isfinite(out) || out <= 0.0f)
        fail("%s: entry \"%s\" layer %d yields a non-finite or non-positive kernel scale", path.c_str(), key, layer);
    return out;
}

}   // namespace

Action::Action(Device& d, const LmWeights& lm, Cache& cache, const std::string& file, const std::string& scales) : d_(d) {
    const SafeTensors t(file);
    const Json root = Json::load(scales);
    if (root.kind != Json::Object) fail("%s: calibration file must be a JSON object", scales.c_str());
    const Json& amax = root.at("amax");
    if (amax.kind != Json::Object) fail("%s: \"amax\" must be a JSON object", scales.c_str());
    if (t.layers() != kLayers || int(lm.layers.size()) != kLayers) fail("%s: the action head reads the language model's cache layer by layer", file.c_str());
    if (t["layers.0.fc1"].cols() != kWidth || t["layers.0.fc1"].rows() != kInner) fail("%s: the action megakernel is built for hidden %d, inner %d", file.c_str(), kWidth, kInner);

    const size_t qkv_bytes = size_t(4096) * kWidth, o_bytes = size_t(kWidth) * kHidden, fc_bytes = size_t(kInner) * kWidth;
    std::vector<uint8_t> wqkv(qkv_bytes * kLayers), wo(o_bytes * kLayers), w1(fc_bytes * kLayers), w2(fc_bytes * kLayers);
    std::vector<uint16_t> norm(size_t(2) * kLayers * kWidth);
    std::vector<float> s_norm, s_qkv, s_attn, s_o, s_fc1, s_fc2;
    for (int i = 0; i < kLayers; i++) {
        const std::string p = "layers." + std::to_string(i) + ".";
        auto activation = [&](const char* name) { return checked_activation_scale(amax, scales, name, i); };
        auto weight = [&](const char* name) {
            const double w = t.scalar(p + name + ".weight_scale");
            if (!std::isfinite(w) || w <= 0.0) fail("%s: layer %d \"%s.weight_scale\" must be finite and positive", file.c_str(), i, name);
            return w;
        };
        const double s_qkv_in = activation("qkv_in"), s_q = activation("q"), s_o_in = activation("o_in"),
                     s_fc1_in = activation("fc1_in"), s_fc2_in = activation("fc2_in");
        (void)activation("k");
        (void)activation("v");
        // Each GEMM's weight box (output rows, input columns), as its instructions load it.
        // Each tensor is taken with the shape that is read from it: a file with another shape is refused.
        tile_major(&wqkv[i * qkv_bytes], t.get(p + "qkv", "U8", {4096, kWidth}).data, 4096, kWidth, 256, 128);
        tile_major(&wo[i * o_bytes], t.get(p + "o", "U8", {kWidth, kHidden}).data, kWidth, kHidden, 128, 256);
        tile_major(&w1[i * fc_bytes], t.get(p + "fc1", "U8", {kInner, kWidth}).data, kInner, kWidth, 256, 128);
        tile_major(&w2[i * fc_bytes], t.get(p + "fc2", "U8", {kWidth, kInner}).data, kWidth, kInner, 64, 256);
        memcpy(&norm[size_t(2 * i) * kWidth], t.get(p + "norm1", "F16", {kWidth}).data, size_t(kWidth) * 2);
        memcpy(&norm[size_t(2 * i + 1) * kWidth], t.get(p + "norm2", "F16", {kWidth}).data, size_t(kWidth) * 2);
        // The attention's output is in units of the kernel's V code scale; the layer's own scale is folded in here.
        const double v_ratio = lm.layers[i].v_scale / kActionVScale;
        s_norm.insert(s_norm.end(), {float(1.0 / s_qkv_in), float(1.0 / s_fc1_in)});
        s_qkv.insert(s_qkv.end(), {checked_float(s_qkv_in * weight("qkv"), scales, "qkv_in", i), float(1.0 / s_q),
                                   float(1.0 / kQkCodeScale), lm.layers[i].f_v_inverse});
        s_attn.insert(s_attn.end(), {checked_float(std::pow(double(kHeadDim), -0.5) * s_q * kQkCodeScale, scales, "q", i),
                                     checked_float(v_ratio / s_o_in, scales, "o_in", i)});
        s_o.push_back(checked_float(s_o_in * weight("o"), scales, "o_in", i));
        s_fc1.insert(s_fc1.end(), {checked_float(s_fc1_in * weight("fc1"), scales, "fc1_in", i), float(1.0 / s_fc2_in)});
        s_fc2.push_back(checked_float(s_fc2_in * weight("fc2"), scales, "fc2_in", i));
    }

    // The input projection's parameters as one fp16 buffer: three linear layers (weights transposed, the first padded
    // to 64 inputs) with the two RMSNorm weights between them, then the LayerNorm. SafeTensors does not guarantee
    // 2-byte alignment of raw tensor offsets, so FP16 words are copied with memcpy.
    std::vector<uint16_t> params;
    auto append = [&](const std::string& name) {
        const Tensor& x = t.get(name, "F16", {kWidth});
        const size_t base = params.size();
        params.resize(base + size_t(x.count()));
        memcpy(params.data() + base, x.data, x.bytes);
    };
    auto append_transposed = [&](const std::string& name, int inputs_of_file, int padded_inputs) {
        const Tensor& x = t.get(name, "F16", {kWidth, inputs_of_file});
        const int outputs = int(x.rows()), inputs = int(x.cols());
        for (int k = 0; k < std::max(inputs, padded_inputs); k++)
            for (int n = 0; n < outputs; n++) {
                uint16_t value = 0;
                if (k < inputs) memcpy(&value, x.data + (size_t(n) * inputs + k) * sizeof(uint16_t), sizeof(uint16_t));
                params.push_back(value);
            }
    };
    append_transposed("in_proj.linear.0.weight", kFeatures, kPaddedFeatures);
    append("in_proj.linear.0.bias");
    append("in_proj.rms.0");
    append_transposed("in_proj.linear.1.weight", kWidth, 0);
    append("in_proj.linear.1.bias");
    append("in_proj.rms.1");
    append_transposed("in_proj.linear.2.weight", kWidth, 0);
    append("in_proj.linear.2.bias");
    append("in_proj.norm.weight");
    append("in_proj.norm.bias");
    params_ = d.copy(params);
    final_norm_ = d.copy(t.get("final_norm", "F16", {kWidth}).data, size_t(kWidth) * 2);
    out_weight_ = d.copy(t.get("out_proj.weight", "F16", {2, kWidth}).data, size_t(2) * kWidth * 2);
    out_bias_ = d.copy(t.get("out_proj.bias", "F16", {2}).data, 4);

    const size_t rows = kActionRows;
    x_ = d.zeros(rows * 2 * 4);
    r_ = d.zeros(rows * kWidth * 2);
    zero_ = d.zeros(rows * kWidth * 2);
    table_ = d.zeros(size_t(kHeadDim) * kWaypoints * 4);
    prefix_ = d.zeros(4);
    const size_t own = size_t(kLayers) * kKvHeads * rows * kHeadDim;
    args_ = {r_, d.zeros(rows * kWidth), d.zeros(rows * kHidden), d.zeros(own), d.zeros(own), d.zeros(rows * kHidden), d.zeros(rows * kInner), table_, prefix_,
             cache.kv, cache.v_codes, d.copy(wqkv), d.copy(wo), d.copy(w1), d.copy(w2), d.copy(norm), d.floats(s_norm), d.floats(s_qkv), d.floats(s_attn),
             d.floats(s_o), d.floats(s_fc1), d.floats(s_fc2)};

    two_pi_f_ = d.zeros(kFourierFrequencies * 4);
    solver_times_ = d.zeros(size_t(kMostEulerSteps + 1) * 4);
    solver(kEulerSteps);
    d.commit_device();
    A2E_LAUNCH(prepare_megakernel_action_layers);
}

// The Euler solver over t = 0..1 in `steps` steps: the steps' times, evenly spaced (the first half counted up from 0,
// the second down from 1), their time features, and each step's dt. Made once per step count and kept.
const Action::Solver& Action::solver(int steps) {
    const auto found = solvers_.find(steps);
    if (found != solvers_.end()) return found->second;
    std::vector<float> times(steps + 1), dt(steps);
    const float step = (1.0f - 0.0f) / float(steps);
    for (int i = 0; i <= steps; i++) times[i] = i < (steps + 1) / 2 ? 0.0f + step * float(i) : 1.0f - step * float(steps - i);
    for (int i = 0; i < steps; i++) dt[i] = float(double(times[i + 1]) - double(times[i]));
    // Allocate both features and dt in one buffer under a local owner so any failure reclaims it cleanly.
    const size_t feat_bytes = size_t(steps) * 2 * kFourierFrequencies * 4;
    const size_t dt_bytes = size_t(steps) * 4;
    const size_t total_bytes = feat_bytes + dt_bytes;
    void* buf = nullptr;
    check(cudaMalloc(&buf, total_bytes), "cudaMalloc");
    bool launched_gpu = false;
    try {
        check(cudaMemsetAsync(buf, 0, feat_bytes, d_.stream()), "cudaMemsetAsync");
        d_.upload(solver_times_, times.data(), times.size() * 4);
        void* dt_dev = offset(buf, feat_bytes);
        check(cudaMemcpyAsync(dt_dev, dt.data(), dt_bytes, cudaMemcpyHostToDevice, d_.stream()), "cudaMemcpyAsync");
        A2E_LAUNCH(glue_solver_features, two_pi_f_, buf, solver_times_, steps, kFourierFrequencies, kFourierLog10MaxFrequency, d_.stream());
        launched_gpu = true;
        d_.sync();
        d_.reserve_block();
        const auto [it, _] = solvers_.emplace(steps, Solver{buf, dt_dev});
        d_.track(buf, total_bytes);
        return it->second;
    } catch (...) {
        if (launched_gpu) d_.drain();
        cudaFree(buf);
        throw;
    }
}

void Action::sample(LanguageModel& lm, int prefix, int first, int steps) {
    if (prefix < 1 || prefix > kCacheRows - 128) fail("a prefix of %d rows: the cache holds %d rows", prefix, kCacheRows);
    if (steps < 1 || steps > kMostEulerSteps) fail("%d Euler steps: the action head takes 1 to %d", steps, kMostEulerSteps);
    const Solver& s = solver(steps);
    cudaStream_t stream = d_.stream();
    A2E_LAUNCH(glue_set_int, prefix_, prefix, stream);
    lm.table_rows(table_, first, kWaypoints, true);              // the same positions for every trajectory
    for (int step = 0; step < steps; step++) {
        A2E_LAUNCH(launch_action_in_projection, x_, two_pi_f_, offset(s.features, size_t(step) * 2 * kFourierFrequencies * 4), params_, r_, kActionRows, stream);
        A2E_LAUNCH(launch_megakernel_action_layers, args_.data(), stream);
        A2E_LAUNCH(launch_action_out_projection, r_, zero_, final_norm_, out_weight_, out_bias_, offset(s.dt, size_t(step) * 4), x_, kActionRows, stream);
    }
}

}   // namespace a2e
