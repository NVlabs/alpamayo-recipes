// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The drafter: a small transformer (5 layers) that proposes a block of the language model's text at once.
//
// It does not read the prompt itself. Its context is the language model's residual stream after a few of its layers
// (the taps), projected once per row into the drafter's own K/V cache:
//
//   a few rows   taps8 = quantize(taps);  h8 = norm(fc(taps8));  k, v = context_kv(h8)      inside the next draft's launch
//   many rows    h8 = norm(fc(taps8));  K and V from context_kv's product straight into the cache
//
// A draft is one megakernel: the drafter's layers on a block of 32 rows (the last accepted token, then mask
// tokens), the language model's head over the block's rows, the choice of each row's 16 best tokens, and a walk
// that picks each proposal among them. A proposal only saves work: the language model keeps the tokens it would
// choose itself, so the text does not depend on what the drafter proposes.

#include <cmath>
#include <initializer_list>

#include "glue.h"
#include "kernels.h"
#include "model.h"

namespace a2e {

using namespace config;

namespace {

constexpr int kLayers = 5;                                       // the draft megakernels are built for these two
constexpr int kInner = 9216;                                     // the MLP's width
constexpr double kE4m3Max = 448.0;
constexpr size_t kRow = size_t(kHidden) * 2;
constexpr int kTapValues = kTapCount * kHidden;                  // a row's tapped states

double checked_scalar_scale(const Json& amax, const std::string& scales_path, const char* key) {
    const Json* item = amax.find(key);
    if (!item || item->kind != Json::Number || !std::isfinite(item->number) || item->number <= 0.0)
        fail("%s: entry \"%s\" must be a finite positive number", scales_path.c_str(), key);
    const double scale = item->number / kE4m3Max;
    const float f_scale = float(scale), f_inv = float(1.0 / scale);
    if (!std::isfinite(f_scale) || f_scale <= 0.0f || !std::isfinite(f_inv) || f_inv <= 0.0f)
        fail("%s: entry \"%s\" has an out-of-range calibration scale", scales_path.c_str(), key);
    return scale;
}

double checked_layer_scale(const Json& amax, const std::string& scales_path, const char* key, int layer) {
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
    if (!std::isfinite(out) || out <= 0.0f) {
        if (layer >= 0) fail("%s: entry \"%s\" layer %d yields a non-finite or non-positive kernel scale", path.c_str(), key, layer);
        fail("%s: entry \"%s\" yields a non-finite or non-positive kernel scale", path.c_str(), key);
    }
    return out;
}

}   // namespace

Drafter::Drafter(Device& d, const LmWeights& lm, void* rope_table, const std::string& file, const std::string& scales)
    : d_(d), table_(rope_table) {
    const SafeTensors t(file);
    const Json root = Json::load(scales);
    if (root.kind != Json::Object) fail("%s: calibration file must be a JSON object", scales.c_str());
    const Json& amax = root.at("amax");
    if (amax.kind != Json::Object) fail("%s: \"amax\" must be a JSON object", scales.c_str());
    if (t.layers() != kLayers) fail("%s has %d layers; the draft megakernel is built for %d", file.c_str(), t.layers(), kLayers);
    const Tensor& down0 = t.get("layers.0.down", "U8");
    if (down0.rows() != kHidden || down0.cols() != kInner)
        fail("%s: the draft megakernel is built for hidden %d, inner %d", file.c_str(), kHidden, kInner);
    // Every tensor is copied whole, and the megakernels read it with a fixed shape: a file with another shape is refused.
    struct Shape { const char* name; const char* dtype; std::vector<int64_t> shape; };
    const std::vector<Shape> whole{
        {"fc", "U8", {kHidden, kTapValues}}, {"context_kv", "U8", {kLayers * 2 * kKvHeads * kHeadDim, kHidden}}, {"hidden_norm", "F16", {kHidden}},
        {"norm", "F32", {kHidden}}, {"selector.projection", "F16", {256, kHidden}}, {"selector.predecessor", "F16", {lm.tokens, 256}},
        {"selector.successor", "F16", {lm.tokens, 256}}};
    const std::vector<Shape> per_layer{
        {"norm1", "F32", {kHidden}}, {"norm2", "F32", {kHidden}}, {"attention_conv", "F16", {512, kHidden}}, {"mlp_conv", "F16", {512, kHidden}},
        {"attention_base", "F32", {2, 2, kHidden}}, {"mlp_base", "F32", {2, 2, kHidden}}, {"q_norm", "F32", {kHeadDim}}, {"k_norm", "F32", {kHeadDim}},
        {"qkv", "U8", {4096, kHidden}}, {"o", "U8", {kHidden, kHidden}}, {"gate_up", "U8", {2 * kInner, kHidden}}, {"down", "U8", {kHidden, kInner}}};
    for (const Shape& s : whole) t.get(s.name, s.dtype, s.shape);
    for (int i = 0; i < kLayers; i++)
        for (const Shape& s : per_layer) t.get("layers." + std::to_string(i) + "." + s.name, s.dtype, s.shape);
    auto tensor = [&](const std::string& name) { return d.copy(t[name].data, t[name].bytes); };
    // The megakernel takes a weight of every layer as one tensor, the layers one after another (two names: a layer's
    // two sublayers one after the other), so one of its instruction types serves every layer.
    auto stacked = [&](std::initializer_list<const char*> names) {
        size_t bytes = 0;
        for (const char* name : names) bytes += t[std::string("layers.0.") + name].bytes;
        void* all = d.zeros(bytes * kLayers);
        size_t at = 0;
        for (int i = 0; i < kLayers; i++)
            for (const char* name : names) {
                const Tensor& one = t["layers." + std::to_string(i) + "." + name];
                if (one.bytes != t[std::string("layers.0.") + name].bytes) fail("%s: %s differs in size between layers", file.c_str(), name);
                d.upload(offset(all, at), one.data, one.bytes);
                at += one.bytes;
            }
        return all;
    };

    // An activation's E4M3 scale is its calibrated largest value / 448; a matrix's is stored with it.
    std::vector<float> k_encodes, v_encodes, s_att, s_qkv, s_in, s_o, s_gate, s_down;
    for (int i = 0; i < kLayers; i++) {
        const std::string p = "layers." + std::to_string(i) + ".";
        auto activation = [&](const char* name) { return checked_layer_scale(amax, scales, name, i); };
        auto weight = [&](const char* name) {
            const double w = t.scalar(p + name + ".weight_scale");
            if (!std::isfinite(w) || w <= 0.0) fail("%s: layer %d \"%s.weight_scale\" must be finite and positive", file.c_str(), i, name);
            return w;
        };
        const double sk = activation("k"), sv = activation("v"), so = activation("o_in"),
                     sqkv = activation("qkv_in"), sgu = activation("gate_up_in"), sd = activation("down_in");
        k_encodes.push_back(float(1.0 / sk));
        v_encodes.push_back(float(1.0 / sv));
        s_att.insert(s_att.end(), {float(sk), float(sv), float(1.0 / so), 0.0f});
        s_qkv.insert(s_qkv.end(), {checked_float(sqkv * weight("qkv"), scales, "qkv_in", i), k_encodes.back(), v_encodes.back()});
        s_in.insert(s_in.end(), {float(1.0 / sqkv), float(1.0 / sgu)});
        s_o.push_back(checked_float(so * weight("o"), scales, "o_in", i));
        s_gate.insert(s_gate.end(), {checked_float(sgu * weight("gate_up"), scales, "gate_up_in", i), float(1.0 / sd)});
        s_down.push_back(checked_float(sd * weight("down"), scales, "down_in", i));
    }
    const double taps = checked_scalar_scale(amax, scales, "taps");
    const double context = checked_scalar_scale(amax, scales, "context");
    const double fc_w = t.scalar("fc.weight_scale"), ctx_w = t.scalar("context_kv.weight_scale");
    if (!std::isfinite(fc_w) || fc_w <= 0.0) fail("%s: \"fc.weight_scale\" must be finite and positive", file.c_str());
    if (!std::isfinite(ctx_w) || ctx_w <= 0.0) fail("%s: \"context_kv.weight_scale\" must be finite and positive", file.c_str());
    const float f_taps_inverse = float(1.0 / taps),
                f_fc = checked_float(taps * fc_w, scales, "taps", -1),
                f_context = float(context),
                f_context_kv = checked_float(context * ctx_w, scales, "context", -1);
    taps_inverse_ = d.one(f_taps_inverse);
    fc_scale_ = d.one(f_fc);
    context_ = d.one(f_context);
    context_kv_scale_ = d.one(f_context_kv);
    k_encodes_ = d.floats(k_encodes);
    v_encodes_ = d.floats(v_encodes);
    fc_ = tensor("fc");
    context_kv_ = tensor("context_kv");
    hidden_norm_ = tensor("hidden_norm");
    norm_ = tensor("norm");
    k_norms_ = stacked({"k_norm"});
    projection_ = tensor("selector.projection");
    predecessor_ = tensor("selector.predecessor");
    successor_ = tensor("selector.successor");
    if (t["fc"].cols() != kTapValues || t["context_kv"].rows() != kLayers * 2 * kKvHeads * kHeadDim)
        fail("%s: the drafter reads %d taps of %d and writes %d layers of %d KV heads", file.c_str(), kTapCount, kHidden, kLayers, kKvHeads);

    // The context cache: E4M3, one scale a layer for K and for V. Positions are cache rows.
    const size_t plane = size_t(kLayers) * kKvHeads * kCacheRows * kHeadDim;
    k_ = d.zeros(plane);
    v_ = d.zeros(plane);
    zero_ = d.zeros(size_t(kLayers) * 2 * kKvHeads * kHeadDim * 2);    // a zero bias, for the kernels that take one
    const size_t rows = kPrefillRows;
    h_ = d.zeros(rows * kRow);
    h8_ = d.zeros(rows * kHidden);
    kv_ = d.zeros(size_t(kBlock) * kLayers * 2 * kKvHeads * kHeadDim * 2);
    taps8_ = d.zeros(size_t(kBlock) * kTapValues);

    // The draft megakernels' tensors, in their order (kernels/kernels.h).
    const size_t block = kBlock;
    auto f32 = [&](size_t values) { return d.zeros(values * 4); };
    ints_ = d.zeros(5 * 4);
    chosen_ = d.zeros(block * 4);
    taps_ = d.zeros(block * kTapValues * 2);
    void* out = d.zeros(block * kRow);
    const int count = lm.tokens;
    args_ = {lm.embedding, ints_, table_, f32(block * kHidden), d.zeros(block * kRow), f32(size_t(kQuarters) * block * 256),
             f32(size_t(kQuarters) * 256 * block), d.zeros(block * kHidden), d.zeros(block * kRow), k_, v_, f32(size_t(kKvHeads) * 65 * 128),
             d.zeros(block * kHidden), d.zeros(block * kInner), out, d.zeros(block * kHidden), d.zeros(block * 256 * 2),
             d.zeros(size_t(d.sms()) * block * kCandidates * 8), d.zeros(16 * 4), chosen_, d.zeros(block * kCandidates * 4),
             d.zeros(block * kCandidates * 4), f32(size_t(kLayers) * kKvHeads), lm.head, lm.head_scale, d.copy(&count, 4), d.one(lm.head_code),
             projection_, predecessor_, successor_, d.floats(s_att), d.floats(s_qkv), norm_, d.zeros(32 * 4),
             stacked({"norm1", "norm2"}), stacked({"attention_conv", "mlp_conv"}), stacked({"attention_base", "mlp_base"}), stacked({"q_norm"}),
             k_norms_, stacked({"qkv"}), stacked({"o"}), stacked({"gate_up"}), stacked({"down"}), d.floats(s_in), d.floats(s_o), d.floats(s_gate),
             d.floats(s_down)};
    std::vector<float> context_scales{f_context_kv};
    context_scales.insert(context_scales.end(), k_encodes.begin(), k_encodes.end());
    context_scales.insert(context_scales.end(), v_encodes.begin(), v_encodes.end());
    context_scales.insert(context_scales.end(), {f_taps_inverse, f_fc, f_context});
    context_args_ = args_;
    for (void* more : {taps_, d.zeros(block * kTapValues), d.zeros(block * kRow), d.zeros(block * kHidden), fc_, hidden_norm_, context_kv_,
                       static_cast<void*>(d.floats(context_scales))})
        context_args_.push_back(more);
    d.commit_device();
    A2E_LAUNCH(prepare_megakernel_draft);
    A2E_LAUNCH(prepare_megakernel_draft_with_context);
}

// E4M3 codes of tapped states [rows, taps * hidden] -> the rows' normalized hidden states [rows, hidden] E4M3.
void* Drafter::hidden(void* codes, int rows) {
    cudaStream_t stream = d_.stream();
    if (rows > kBlock)                                           // the same product, tiled for many rows; it takes a bias, given as zero
        A2E_LAUNCH(launch_common_linear_bias, codes, fc_, h_, fc_scale_, zero_, rows, kHidden, kTapValues, kHidden / 256,
                   d_.sms(), stream);
    else
        A2E_LAUNCH(launch_common_linear, codes, fc_, h_, fc_scale_, rows, kHidden, kTapValues, kHidden / 128, d_.sms(), stream);
    A2E_LAUNCH(launch_drafter_context_norm, h_, hidden_norm_, h8_, context_, rows, stream);
    return h8_;
}

// The context K and V of `rows` rows at cache rows start.., from their tapped states' codes.
void Drafter::publish(void* codes, int rows, int start) {
    cudaStream_t stream = d_.stream();
    const int columns = kLayers * 2 * kKvHeads * kHeadDim;
    void* h8 = hidden(codes, rows);
    void* table = offset(table_, size_t(start) * kHeadDim * 4);
    if (rows > kBlock) {                                         // K and V from the GEMM straight into the cache
        A2E_LAUNCH(launch_drafter_context_kv, h8, context_kv_, context_kv_scale_, zero_, k_norms_, table,
                   k_, v_, k_encodes_, v_encodes_, kCacheRows, start, rows, columns, kHidden, columns / 256, d_.sms(), stream);
    } else {                                                     // K and V before the norm and the rotation, then into the cache
        A2E_LAUNCH(launch_common_linear, h8, context_kv_, kv_, context_kv_scale_, rows, columns, kHidden, columns / 128, d_.sms(),
                   stream);
        A2E_LAUNCH(launch_drafter_publish_context, kv_, k_norms_, table, k_, v_, k_encodes_, v_encodes_, rows, kCacheRows, start, stream);
    }
}

// Kept rows that no draft has taken into the context go there through the kernels.
void Drafter::flush() {
    if (!pending_rows_) return;
    const int rows = pending_rows_, start = pending_start_;
    A2E_LAUNCH(launch_common_quantize, taps_, taps8_, taps_inverse_, rows * kTapValues / 512, d_.stream());
    publish(taps8_, rows, start);
    pending_rows_ = 0;                                           // kept until they are in: a failed call can be repeated
}

void Drafter::context_codes(void* codes, int rows) {
    if (rows <= kBlock) fail("tapped states as codes are for a prompt's rows, more than %d", kBlock);
    pending_rows_ = 0;                                           // a new prompt starts from row 0; any previous request's kept rows are dead
    publish(codes, rows, 0);
}

void Drafter::keep(const void* taps, int rows, int start) {
    flush();
    if (rows < 1 || rows > kBlock) fail("%d kept rows: a round keeps 1 to %d", rows, kBlock);
    d_.move(taps_, taps, size_t(rows) * kTapValues * 2);
    pending_start_ = start;
    pending_rows_ = rows;
}

const void* Drafter::propose_async(int anchor, int start) {
    if (start < kBlock || start > kCacheRows - kBlock || (start + kBlock + 127) / 128 < 2)
        fail("a block at cache row %d: the megakernel's attention takes a cache of 129 to %d rows", start, kCacheRows);
    if (pending_rows_ && pending_start_ + pending_rows_ != start) flush();
    const int first = pending_rows_ ? pending_start_ : start, rows = pending_rows_;
    glue_tokens ints{};
    ints.id[0] = start;
    ints.id[1] = first;
    ints.id[2] = rows;
    ints.id[3] = anchor;
    ints.id[4] = kMaskToken;
    A2E_LAUNCH(glue_set_ints, ints_, ints, 5, d_.stream());
    if (rows) A2E_LAUNCH(launch_megakernel_draft_with_context, context_args_.data(), d_.stream());
    else A2E_LAUNCH(launch_megakernel_draft, args_.data(), d_.stream());
    pending_rows_ = 0;                                           // the draft took them into the context
    return chosen_;
}

}   // namespace a2e
