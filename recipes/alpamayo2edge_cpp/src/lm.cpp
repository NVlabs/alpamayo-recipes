// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The language model: the prefill of a prompt, the head, one token's decode step, and the text in draft and
// verify rounds.
//
// The weights are E4M3 codes with one scale a matrix. A GEMM `x @ w^T` over E4M3 operands takes x = x8 * in_scale and
// w = w8 * weight_scale; the kernels fold the product into one scale.

#include <algorithm>
#include <cmath>

#include "glue.h"
#include "kernels.h"
#include "model.h"

namespace a2e {

using namespace config;

namespace {

constexpr size_t kRow = size_t(kHidden) * 2;                     // bytes of an fp16 row of the residual stream
constexpr int kLayers = 28;
constexpr int kTile = 256;                                       // rows of a prefill GEMM tile

// A weight [N, K] tile-major: each rows x cols box as one contiguous block, an N tile's K boxes in order. The
// megakernels load a box at a time; row-major, a box's rows would lie K bytes apart.
void tile_major(uint8_t* out, const uint8_t* w, int n, int k, int rows, int cols) {
    for (int nt = 0; nt < n / rows; nt++)
        for (int kt = 0; kt < k / cols; kt++)
            for (int r = 0; r < rows; r++)
                memcpy(out + (size_t(nt * (k / cols) + kt) * rows + r) * cols, w + size_t(nt * rows + r) * k + size_t(kt) * cols, size_t(cols));
}

void* pointer_bits(float value) { return reinterpret_cast<void*>(uintptr_t(float_bits(value))); }   // a float passed in a pointer argument

}   // namespace

// ----------------------------------------------------------------------------------------------------- weights

LmWeights::LmWeights(Device& d, const std::string& file) {
    const SafeTensors t(file);
    if (t.layers() != kLayers) fail("%s has %d layers; the megakernels are built for %d", file.c_str(), t.layers(), kLayers);
    const Tensor& table = t.get("embedding", "F16");
    tokens = int(table.rows());
    inner = int(t["layers.0.fc1"].rows());
    if (table.cols() != kHidden || inner != 9216 || t["lm_head"].rows() != tokens || tokens % 128 || tokens <= kEndToken)
        fail("%s: the kernels are built for hidden %d, inner 9216 and a head of whole 128-token tiles above end token %d",
             file.c_str(), kHidden, kEndToken);
    auto positive_scale = [&](const std::string& name, bool need_inv = false) {
        const double v = t.scalar(name);
        const float fv = float(v);
        if (!std::isfinite(v) || v <= 0.0 || !std::isfinite(fv) || fv <= 0.0f)
            fail("%s: \"%s\" must be a finite positive scale", file.c_str(), name.c_str());
        if (need_inv) {
            const float inv = float(1.0 / v);
            if (!std::isfinite(inv) || inv <= 0.0f)
                fail("%s: \"%s\" has an out-of-range reciprocal scale", file.c_str(), name.c_str());
        }
        return v;
    };
    auto positive_product = [&](double a, double b, const std::string& name) {
        const float p = float(a * b);
        if (!std::isfinite(p) || p <= 0.0f)
            fail("%s: \"%s\" produces a non-finite or non-positive combined scale", file.c_str(), name.c_str());
        return p;
    };
    // A tensor that is copied or read in a fixed size is taken with its shape: a file with another shape is refused.
    embedding = d.copy(t.get("embedding", "F16", {tokens, kHidden}).data, table.bytes);
    final_norm = d.copy(t.get("final_norm", "F16", {kHidden}).data, kRow);
    head = d.copy(t.get("lm_head", "U8", {tokens, kHidden}).data, t["lm_head"].bytes);
    head_in = positive_scale("lm_head.in_scale", true);
    head_scale = d.one(positive_product(head_in, positive_scale("lm_head.weight_scale"), "lm_head"));
    head_code = 1.0f / float(head_in);

    const size_t qkv_bytes = size_t(4096) * kHidden, o_bytes = size_t(kHidden) * kHidden, fc_bytes = size_t(inner) * kHidden;
    std::vector<uint8_t> t_qkv(qkv_bytes * kLayers), t_o(o_bytes * kLayers), t_fc1(fc_bytes * kLayers), t_fc2(fc_bytes * kLayers), stored(qkv_bytes);
    std::vector<uint16_t> n1(size_t(kLayers) * kHidden), n2(size_t(kLayers) * kHidden);
    std::vector<float> v_norm1, v_norm2, v_qkv, v_att, v_o, v_fc1, v_fc2;
    for (int i = 0; i < kLayers; i++) {
        const std::string p = "layers." + std::to_string(i) + ".";
        LmLayer ly;
        auto in = [&](const char* m, bool need_inv = false) { return positive_scale(p + m + ".in_scale", need_inv); };
        auto fold = [&](const char* m, double in_s) {
            return positive_product(in_s, positive_scale(p + m + ".weight_scale"), p + m);
        };
        ly.v_scale = positive_scale(p + "v_scale", true);
        ly.o_in = in("o", true);
        const double qkv_in = in("qkv"), fc1_in = in("fc1"), fc2_in = in("fc2", true);
        ly.qkv_in = d.one(ly.f_qkv_in = float(qkv_in));
        ly.qkv_scale = d.one(ly.f_qkv = fold("qkv", qkv_in));
        ly.o_in_inverse = d.one(ly.f_o_in_inverse = float(1.0 / ly.o_in));
        ly.o_scale = d.one(ly.f_o = fold("o", ly.o_in));
        ly.fc1_in = d.one(ly.f_fc1_in = float(fc1_in));
        ly.fc1_scale = d.one(ly.f_fc1 = fold("fc1", fc1_in));
        ly.fc2_in_inverse = d.one(ly.f_fc2_in_inverse = float(1.0 / fc2_in));
        ly.fc2_scale = d.one(ly.f_fc2 = fold("fc2", fc2_in));
        ly.v = d.one(ly.f_v = float(ly.v_scale));
        ly.v_inverse = d.one(ly.f_v_inverse = float(1.0 / ly.v_scale));
        const Tensor &qkv = t.get(p + "qkv", "U8", {4096, kHidden}), &o = t.get(p + "o", "U8", {kHidden, kHidden});
        const Tensor &fc1 = t.get(p + "fc1", "U8", {inner, kHidden}), &fc2 = t.get(p + "fc2", "U8", {kHidden, inner});
        ly.norm1 = d.copy(t.get(p + "norm1", "F16", {kHidden}).data, kRow);
        ly.norm2 = d.copy(t.get(p + "norm2", "F16", {kHidden}).data, kRow);
        ly.qkv = d.copy(qkv.data, qkv.bytes);
        ly.o = d.copy(o.data, o.bytes);
        ly.fc1 = d.copy(fc1.data, fc1.bytes);
        ly.fc2 = d.copy(fc2.data, fc2.bytes);
        layers.push_back(ly);

        // The verify megakernel's copy. qkv's 128-row blocks go by KV head (block 4 g + r holds query heads 2 g and
        // 2 g + 1, key head g, value head g), so a KV head's attention waits only for its own four blocks.
        for (int g = 0; g < kKvHeads; g++) {
            const int from[4] = {2 * g, 2 * g + 1, kQueryHeads + g, kQueryHeads + kKvHeads + g};
            for (int r = 0; r < 4; r++) memcpy(&stored[size_t(4 * g + r) * 128 * kHidden], qkv.data + size_t(from[r]) * 128 * kHidden, size_t(128) * kHidden);
        }
        tile_major(&t_qkv[i * qkv_bytes], stored.data(), 4096, kHidden, 128, 128);
        tile_major(&t_o[i * o_bytes], o.data, kHidden, kHidden, 128, 128);
        tile_major(&t_fc1[i * fc_bytes], fc1.data, inner, kHidden, 128, 128);
        tile_major(&t_fc2[i * fc_bytes], fc2.data, kHidden, inner, 128, 128);
        memcpy(&n1[size_t(i) * kHidden], t[p + "norm1"].data, kRow);
        memcpy(&n2[size_t(i) * kHidden], t[p + "norm2"].data, kRow);
        v_norm1.push_back(ly.f_qkv_in);
        v_norm2.push_back(ly.f_fc1_in);
        v_qkv.insert(v_qkv.end(), {ly.f_qkv, float(1.0 / kQkCodeScale), ly.f_v_inverse});
        v_att.insert(v_att.end(), {float(kQkCodeScale), ly.f_v, ly.f_o_in_inverse, 0.0f});
        v_o.push_back(ly.f_o);
        v_fc1.insert(v_fc1.end(), {ly.f_fc1, ly.f_fc2_in_inverse});
        v_fc2.push_back(ly.f_fc2);
    }
    wqkv = d.copy(t_qkv);
    wo = d.copy(t_o);
    w1 = d.copy(t_fc1);
    w2 = d.copy(t_fc2);
    norm1 = d.copy(n1);
    norm2 = d.copy(n2);
    s_norm1 = d.floats(v_norm1);
    s_norm2 = d.floats(v_norm2);
    s_qkv = d.floats(v_qkv);
    s_att = d.floats(v_att);
    s_o = d.floats(v_o);
    s_fc1 = d.floats(v_fc1);
    s_fc2 = d.floats(v_fc2);
}

Cache::Cache(Device& d, int layers) {
    kv = d.zeros(size_t(layers) * kLayerBytes);
    v_codes = d.zeros(size_t(layers) * kCodeBytes);
    rope_table = d.zeros(size_t(kCacheRows) * kHeadDim * 4);
    A2E_LAUNCH(glue_position_rows, rope_table, 0, kCacheRows, kRopeTheta, kHeadDim, 0, d.stream());
}

// ---------------------------------------------------------------------------------------------- language model

LanguageModel::LanguageModel(Device& d, const LmWeights& w, Cache& cache, Drafter* drafter) : d_(d), w_(w), cache_(cache), drafter_(drafter) {
    const size_t rows = kPrefillRows, heads = size_t(kQueryHeads) * kHeadDim;
    // prefill: sized for the longest prompt the attention kernel takes
    x_ = d.zeros(rows * kRow);
    x8_ = d.zeros(rows * kHidden);
    h_ = d.zeros(rows * w.inner);
    q_ = d.zeros(rows * heads);
    a_ = d.zeros(rows * heads);
    lse_ = d.zeros(rows * kQueryHeads * 4);
    table_ = d.zeros(rows * kHeadDim * 4);
    tap_codes_ = drafter_ ? d.zeros(rows * kTapCount * kHidden) : nullptr;
    code_ = d.one(float(1.0 / kQkCodeScale));
    // decode
    d_zero_ = d.zeros(kRow);
    d_y_ = d.zeros(kRow);
    d_r0_ = d.zeros(kRow);
    d_r1_ = d.zeros(kRow);
    d_x8_ = d.zeros(kHidden);
    d_h_ = d.zeros(size_t(w.inner));
    d_q_ = d.zeros(heads * 2);
    d_a_ = d.zeros(heads * 2);
    d_a8_ = d.zeros(heads);
    d_table_ = d.zeros(kHeadDim * 4);
    d_lens_ = d.zeros(2 * 4);
    d_workspace_ = d.zeros(size_t(1064960) * 4);                // the one-row attention kernel's scratch
    d_counters_ = d.zeros(kKvHeads * 4);
    code_scale_ = d.one(float(kQkCodeScale));
    // head
    h_x8_ = d.zeros(size_t(kGuessRows) * kHidden);
    h_logits_ = d.zeros(size_t(kGuessRows) * w.tokens * 4);
    h_best_ = d.zeros(size_t(kGuessRows) * 16);
    h_best_pinned_ = d.pinned(size_t(kGuessRows) * 16);
    h_block_pinned_ = d.pinned(size_t(kBlock) * 4);
    // verify and the head over its block
    const size_t block = kBlock;
    v_x_ = d.zeros(block * kRow);
    v_x8_ = d.zeros(block * kHidden);
    v_q_ = d.zeros(block * kRow);
    v_part_ = d.zeros(size_t(kKvHeads) * 65 * 128 * 4);         // a KV head's attention partials
    v_a8_ = d.zeros(block * kHidden);
    v_h_ = d.zeros(block * w.inner);
    v_hidden_ = d.zeros(block * kHidden * 4);
    v_taps_ = d.zeros(block * kTapCount * kRow);
    v_table_ = d.zeros(block * kHeadDim * 4);
    v_row_ = d.zeros(4);
    b_x8_ = d.zeros(block * kHidden);
    b_top_ = d.zeros(size_t(d.sms()) * block * kCandidates * 8);
    const int count = w.tokens;
    b_count_ = d.copy(&count, 4);
    b_taken_ = d.zeros(16 * 4);
    verify_args_ = {v_x_,   v_x8_,  v_q_,  v_part_, v_a8_,  v_h_,     v_hidden_, v_taps_, v_table_, v_row_,  w.wqkv,  w.wo,   w.w1,
                    w.w2,   cache.kv, cache.v_codes, w.norm1, w.norm2, w.s_norm1, w.s_norm2, w.s_qkv,  w.s_att, w.s_o,   w.s_fc1, w.s_fc2};
    head_args_ = {b_x8_, w.head, w.head_scale, b_count_, b_taken_, b_top_};
    d.commit_device();
    A2E_LAUNCH(prepare_megakernel_verify);
    A2E_LAUNCH(prepare_megakernel_block_head);
}

void LanguageModel::table_rows(void* out, int first, int rows, bool transposed) {
    if (first >= 0 && first + rows <= kCacheRows)
        A2E_LAUNCH(glue_position_rows_lookup, out, cache_.rope_table, first, rows, kHeadDim, transposed ? 1 : 0, d_.stream());
    else
        A2E_LAUNCH(glue_position_rows, out, first, rows, kRopeTheta, kHeadDim, transposed ? 1 : 0, d_.stream());
}

// Per layer (the residual stream x is fp16; each GEMM adds onto it):
//   x8      = rmsnorm(x)                      E4M3
//   q, k, v = qkv(x8)                         q codes; k and v codes written at cache rows 0..rows-1
//   a       = attention(q, cache)             causal, E4M3
//   r       = o(a) + x                        fp16
//   x8      = rmsnorm(r)
//   x       = fc2(fc1(x8)) + r                fc1 relu squared, E4M3
// fc1 and fc2 run a group of rows at a time, so that fc1's output (9216 bytes a row) stays in the processor's cache
// between the two. The last layer's output is read from row `read_from` on (the prompt's last row; with a guessed
// text, the guessed rows after it too): after its q, k and v, the layer runs on the 256-row tiles from that row's
// tile on. That is one tile, or two when the guessed rows cross into the next tile.
void LanguageModel::prefill(int rows, int read_from) {
    if (rows < 1 || rows > kPrefillRows) fail("a prefill of %d rows: the attention kernel takes 1 to %d", rows, kPrefillRows);
    if (read_from < 0 || read_from >= rows) fail("a prefill of %d rows cannot be read from row %d", rows, read_from);
    cudaStream_t stream = d_.stream();
    const int sms = d_.sms(), n = rows, inner = w_.inner, last = kLayers - 1;
    const int tail_from = read_from / kTile * kTile;             // the first row of the first tile that is read
    const int tiles = (n + kTile - 1) / kTile;
    std::vector<std::pair<int, int>> groups;
    int most = 0;
    for (int g = 0; g < kPrefillGroups; g++) {
        const int first = std::min(n, kTile * int(std::nearbyint(double(g) * tiles / kPrefillGroups)));
        const int end = std::min(n, kTile * int(std::nearbyint(double(g + 1) * tiles / kPrefillGroups)));
        if (end > first) groups.emplace_back(first, end);
        most = std::max(most, end - first);
    }
    void* a_rows = a_;                                           // [rows, heads * dim]
    for (int i = 0; i < kLayers; i++) {
        const LmLayer& ly = w_.layers[i];
        const int t0 = i == last ? tail_from : 0;                // the rows whose stream is read after this layer
        A2E_LAUNCH(launch_prefill_norm_first, x_, ly.norm1, x8_, ly.qkv_in, n, stream);
        A2E_LAUNCH(launch_prefill_qkv, x8_, ly.qkv, q_, cache_.k_codes_of(i), cache_.v_codes_of(i),
                   table_, ly.qkv_scale, code_, code_, ly.v_inverse, n, 4096, kHidden, 4096 / 256, sms, 0, stream);
        // 16 work items a query tile, the last tile first: with t0, only the items of the tiles from t0 on.
        const float reciprocal = float((1.0 / ly.o_in) * (ly.v_scale / 0.0625));
        A2E_LAUNCH(launch_prefill_attention, q_, cache_.k_codes_of(i),
                   cache_.v_codes_of(i), table_, a_, lse_, pointer_bits(reciprocal), 208 - t0 / kTile * kQueryHeads, stream);
        A2E_LAUNCH(launch_prefill_o, offset(a_rows, size_t(t0) * kHidden), ly.o, offset(x_, t0 * kRow),
                   ly.o_scale, offset(x_, t0 * kRow), n - t0, kHidden, kHidden, kHidden / 256, sms, stream);
        A2E_LAUNCH(launch_prefill_norm, offset(x_, t0 * kRow), ly.norm2, offset(x8_, size_t(t0) * kHidden), ly.fc1_in, n - t0, stream);
        if (t0) A2E_LAUNCH(launch_common_discard, x_, int(t0 * kRow), stream);          // the stream's other rows are dead
        const std::vector<std::pair<int, int>> tail{{t0, n}};
        for (const auto& [first, end] : t0 ? tail : groups) {
            A2E_LAUNCH(launch_prefill_fc1, offset(x8_, size_t(first) * kHidden), ly.fc1, h_, ly.fc1_scale,
                       ly.fc2_in_inverse, end - first, inner, kHidden, inner / 256, sms, stream);
            A2E_LAUNCH(launch_prefill_fc2, h_, ly.fc2, offset(x_, first * kRow), ly.fc2_scale,
                       offset(x_, first * kRow), end - first, kHidden, inner, kHidden / 256, sms, stream);
        }
        A2E_LAUNCH(launch_common_discard, h_, most * inner, stream);                     // dead until the next layer's fc1
        for (int tap = 0; tap < kTapCount; tap++)                                         // the drafter's input, straight from the stream
            if (kTaps[tap] == i) {
                if (drafter_)
                    A2E_LAUNCH(launch_prefill_taps, x_, offset(tap_codes_, size_t(tap) * kHidden), drafter_->tap_scale(), n, kTapCount * kHidden,
                               stream);
                if (kept_taps_)                                                           // calibration reads the states themselves
                    check(cudaMemcpy2DAsync(offset(kept_taps_, size_t(tap) * kRow), kTapCount * kRow, x_, kRow, kRow, n,
                                            cudaMemcpyDeviceToDevice, stream), "cudaMemcpy2DAsync");
            }
    }
    if (drafter_) drafter_->context_codes(tap_codes_, n);
}

// The final RMSNorm, the head's input codes and the head, for prefill rows: fp32 logits of every token.
void LanguageModel::row_choices(int row, int count, std::vector<Choice>& out) {
    cudaStream_t stream = d_.stream();
    if (count < 1 || count > kGuessRows) fail("the head takes 1 to %d rows at a time, not %d", kGuessRows, count);
    A2E_LAUNCH(glue_head_codes, h_x8_, offset(x_, row * kRow), 1, w_.final_norm, kNormEps, w_.head_code, count, kHidden, glue_mean_lanes(count), stream);
    A2E_LAUNCH(launch_decode_head, h_x8_, w_.head, h_logits_, w_.head_scale, count, w_.tokens, kHidden, w_.tokens / 128, d_.sms(),
               stream);
    A2E_LAUNCH(glue_best_logits, h_best_, h_logits_, count, w_.tokens, w_.tokens, stream);
    struct Best { float best, second; int index, unused; };
    check(cudaMemcpyAsync(h_best_pinned_, h_best_, size_t(count) * sizeof(Best), cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync");
    d_.sync();
    const Best* best = static_cast<const Best*>(h_best_pinned_);
    for (int i = 0; i < count; i++) out.push_back({best[i].index, best[i].best, best[i].second});
}

LanguageModel::Choice LanguageModel::first_choice(int row) {
    std::vector<Choice> one;
    row_choices(row, 1, one);
    return one[0];
}

// One token's step over the cache: it writes the token's K and V at cache row `row`, which the action head reads.
// Per layer (y is the previous GEMM's output, r the residual stream, both fp16):
//   r, x8   = rmsnorm_residual(y, r)          r = y + r; x8 = RMSNorm(r) as E4M3
//   q, k, v = qkv(x8)                         q fp16 with RoPE; k and v written at cache row `row`
//   a       = attention(q, cache)             over rows 0..row, fp16
//   y       = o(quantize(a))
//   r, x8   = rmsnorm_residual(y, r)
//   y       = fc2(fc1(x8))
void LanguageModel::decode(int token, int position, int row) {
    cudaStream_t stream = d_.stream();
    const int sms = d_.sms();
    d_.move(d_y_, offset(w_.embedding, size_t(token) * kRow), kRow);
    table_rows(d_table_, position, 1);
    A2E_LAUNCH(glue_set_int, offset(d_lens_, 4), row + 1, stream);
    for (int i = 0; i < kLayers; i++) {
        const LmLayer& ly = w_.layers[i];
        A2E_LAUNCH(launch_decode_norm, d_y_, i ? d_r1_ : d_zero_, ly.norm1, d_r0_, d_x8_,
                   ly.qkv_in, 1, stream);
        A2E_LAUNCH(launch_decode_qkv, d_x8_, ly.qkv, d_q_, cache_.k_codes_of(i), cache_.v_of(i),
                   cache_.v_codes_of(i), d_table_, ly.qkv_scale, code_, ly.v_inverse, 1, 4096, kHidden, 4096 / 128, sms, row, stream);
        A2E_LAUNCH(launch_decode_attention, d_q_, cache_.k_codes_of(i),
                   cache_.v_codes_of(i), d_a_, d_lens_, d_workspace_, d_counters_, code_scale_, ly.v, stream);
        A2E_LAUNCH(launch_common_quantize, d_a_, d_a8_, ly.o_in_inverse, kHidden / 512, stream);
        A2E_LAUNCH(launch_common_linear, d_a8_, ly.o, d_y_, ly.o_scale, 1, kHidden, kHidden, kHidden / 128, sms, stream);
        A2E_LAUNCH(launch_decode_norm, d_y_, d_r0_, ly.norm2, d_r1_, d_x8_, ly.fc1_in, 1,
                   stream);
        A2E_LAUNCH(launch_decode_fc1, d_x8_, ly.fc1, d_h_, ly.fc1_scale, ly.fc2_in_inverse, 1, w_.inner, kHidden, w_.inner / 128,
                   sms, stream);
        A2E_LAUNCH(launch_common_linear, d_h_, ly.fc2, d_y_, ly.fc2_scale, 1, kHidden, w_.inner, kHidden / 128, sms, stream);
    }
}

// A verify pass: a block of 32 rows through every layer as one megakernel. The block's token embeddings go in; the
// final residual stream comes out in fp32, the block's K and V are in the cache, and the drafter's taps are kept.
void LanguageModel::verify(const std::vector<int>& block, int position, int row) {
    if (int(block.size()) != kBlock) fail("a verify block has %d rows, not %zu", kBlock, block.size());
    if (!(128 < row + kBlock && row + kBlock <= kCacheRows)) fail("a block at cache row %d: the megakernel's attention takes a cache of 129 to %d rows", row, kCacheRows);
    cudaStream_t stream = d_.stream();
    glue_tokens tokens{};
    for (int i = 0; i < kBlock; i++) tokens.id[i] = block[i];
    A2E_LAUNCH(glue_token_embeddings, v_x_, w_.embedding, tokens, kBlock, kHidden, stream);
    table_rows(v_table_, position, kBlock);
    A2E_LAUNCH(glue_set_int, v_row_, row, stream);
    A2E_LAUNCH(launch_megakernel_verify, verify_args_.data(), stream);
}

void LanguageModel::verify_draft(int anchor, const void* proposed, int position, int row) {
    if (!(128 < row + kBlock && row + kBlock <= kCacheRows)) fail("a block at cache row %d: the megakernel's attention takes a cache of 129 to %d rows", row, kCacheRows);
    cudaStream_t stream = d_.stream();
    A2E_LAUNCH(glue_token_embeddings_draft, v_x_, w_.embedding, anchor, proposed, kBlock, kHidden, stream);
    table_rows(v_table_, position, kBlock);
    A2E_LAUNCH(glue_set_int, v_row_, row, stream);
    A2E_LAUNCH(launch_megakernel_verify, verify_args_.data(), stream);
}

// The head over the verify block: an instruction per SM takes 128-token blocks of the head's matrix as its SM gets
// free and keeps each row's 16 best logits of them, as 64-bit keys. A larger key (unsigned) is the larger logit, then
// the smaller token.
void LanguageModel::block_choices_async() {
    cudaStream_t stream = d_.stream();
    A2E_LAUNCH(glue_head_codes, b_x8_, v_hidden_, 0, w_.final_norm, kNormEps, w_.head_code, kBlock, kHidden, glue_mean_lanes(kBlock), stream);
    d_.clear(b_taken_, 16 * 4);
    A2E_LAUNCH(launch_megakernel_block_head, head_args_.data(), stream);
    A2E_LAUNCH(glue_reduce_block_top, h_best_, b_top_, d_.sms(), kBlock, kCandidates, stream);
    check(cudaMemcpyAsync(h_best_pinned_, h_best_, size_t(kBlock) * 16, cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync");
}

// The text in rounds: the drafter proposes a block after the last token, a verify pass checks the whole block, and a
// proposal is kept while it equals the model's own choice; the first that differs is replaced by the model's choice
// and starts the next round. The text is the model's greedy text, in fewer passes.
void LanguageModel::write(int rows, int first, std::vector<int>& tokens, std::vector<int>& rounds, std::vector<float>& margins) {
    const int end = kEndToken, most = kMostTextTokens;
    bool last_in_cache = false;
    struct Best { float best, second; int index, unused; };
    int* block = static_cast<int*>(h_block_pinned_);
    const Best* best = static_cast<const Best*>(h_best_pinned_);
    while (tokens.back() != end && int(tokens.size()) < most) {
        const int at = int(tokens.size()) - 1;                   // the anchor: the last token, not yet in the cache
        const int anchor = tokens.back();
        if (!drafter_) {
            // Greedy decoding without a drafter: row 0 of the causal verify block runs the anchor token and writes its
            // K/V into cache row `rows + at`.
            std::vector<int> step_block(kBlock, anchor);
            verify(step_block, first + at, rows + at);
            block_choices_async();
            d_.sync();
            tokens.push_back(best[0].index);
            margins.push_back(best[0].best - best[0].second);
            if (kept_taps_) d_.move(offset(kept_taps_, size_t(rows + at) * kTapCount * kRow), v_taps_, kTapCount * kRow);
            rounds.push_back(0);
            last_in_cache = false;
            continue;
        }
        const void* proposed = drafter_->propose_async(anchor, rows + at);
        verify_draft(anchor, proposed, first + at, rows + at);
        block_choices_async();
        check(cudaMemcpyAsync(block + 1, proposed, size_t(kBlock - 1) * 4, cudaMemcpyDeviceToHost, d_.stream()), "cudaMemcpyAsync");
        d_.sync();
        block[0] = anchor;
        int kept = 0;                                            // rows of the block whose choice was taken
        last_in_cache = false;
        for (int j = 0; j < kBlock; j++) {
            kept++;
            tokens.push_back(best[j].index);
            margins.push_back(best[j].best - best[j].second);
            const bool matched_next = (j < kBlock - 1 && block[j + 1] == tokens.back());
            if (tokens.back() == end || int(tokens.size()) >= most) {
                last_in_cache = matched_next;                    // verify already wrote tokens.back()'s K/V at cache row rows + at + j + 1
                break;
            }
            if (!matched_next) break;
        }
        drafter_->keep(v_taps_, kept, rows + at);                // the anchor and the kept proposals join the drafter's context
        if (kept_taps_) d_.move(offset(kept_taps_, size_t(rows + at) * kTapCount * kRow), v_taps_, size_t(kept) * kTapCount * kRow);
        rounds.push_back(kept - 1);
    }
    // The last token needs its row in the cache too, because the action head reads the prompt and the whole text.
    if (!last_in_cache) {
        const int last_row = rows + int(tokens.size()) - 1;
        const int last_pos = first + int(tokens.size()) - 1;
        if (128 < last_row + kBlock && last_row + kBlock <= kCacheRows) {
            std::vector<int> tail(kBlock, tokens.back());
            verify(tail, last_pos, last_row);                    // persistent verify megakernel is faster than 196 standalone decode launches
        } else {
            decode(tokens.back(), last_pos, last_row);
        }
    }
}

}   // namespace a2e
