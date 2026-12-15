// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The vision encoder: one pass over the newest frame of every camera, pixels to embeddings.
//
//   x = patch_embedding(pixels) + position                        fp16
//   per layer:
//     x8      = layernorm(x)                                      E4M3
//     q, k, v = one GEMM of x8 over the three stacked matrices    fp16 [rows, heads, dim]
//     a       = attention(q, k, v)                                within each image
//     x      += o(quantize(a))
//     x8      = layernorm(x)
//     x      += fc2(fc1(x8))                                      fc1 GELU, E4M3
//   out = projector(post_norm(x))                                 2 x 2 patches -> one embedding
//
// Images of one size form a group that one attention kernel attends. Every image starts on a multiple of 8 rows,
// so a 364-patch image takes 368 rows; its 4 padding rows are zero and are dropped from the result.

#include <algorithm>
#include <cmath>

#include "kernels.h"
#include "model.h"

#include <cublas_v2.h>

namespace a2e {

using namespace config;

namespace {

int up(int n, int tile) { return (n + tile - 1) / tile * tile; }

void blas(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) fail("%s: cuBLAS status %d", what, int(status));
}

// An E4M3 weight matrix [outputs, inputs] with its fp16 bias, padded with zero rows and columns up to the tiles of
// the kernel that takes it. The padding changes nothing in the result.
struct HostMatrix {
    std::vector<uint8_t> w;
    std::vector<uint16_t> b;
    double in_scale = 0;
    float scale = 0;                     // in_scale * weight_scale: the GEMM's kernel takes the product
    int rows = 0, cols = 0;
};

HostMatrix load(const SafeTensors& t, const std::string& name, int rows, int cols) {
    const Tensor& w = t.get(name + ".weight", "U8");
    const Tensor& b = t.get(name + ".bias", "F16");
    if (w.shape.size() != 2 || w.rows() <= 0 || w.cols() <= 0 || b.shape.size() != 1 || b.count() != w.rows())
        fail("%s: \"%s\" needs a nonempty weight [rows, columns] and a bias [rows]", t.path().c_str(), name.c_str());
    HostMatrix m;
    m.rows = std::max<int>(rows, int(w.rows()));
    m.cols = std::max<int>(cols, int(w.cols()));
    m.w.assign(size_t(m.rows) * m.cols, 0);
    for (int64_t r = 0; r < w.rows(); r++) memcpy(&m.w[size_t(r) * m.cols], w.data + r * w.cols(), size_t(w.cols()));
    m.b.assign(size_t(m.rows), 0);
    memcpy(m.b.data(), b.data, b.bytes);
    m.in_scale = t.scalar(name + ".in_scale");
    m.scale = float(m.in_scale * t.scalar(name + ".weight_scale"));
    return m;
}

}   // namespace

Vision::Matrix Vision::matrix(const SafeTensors& t, const std::string& name, int rows, int cols) {
    const HostMatrix host = load(t, name, rows, cols);
    Matrix m;
    m.w = d_.copy(host.w);
    m.b = d_.copy(host.b);
    m.scale = d_.one(host.scale);
    m.in_scale = host.in_scale;
    m.rows = host.rows;
    m.cols = host.cols;
    return m;
}

// Position embeddings of a pass: the learned table is a 16 x 16 grid, and an image of h x w patches reads it by
// bilinear interpolation. Patches are in merge-block order (the 2 x 2 patches of one output token are consecutive).
// Returns fp16 [live patches of the pass, hidden], image after image.
std::vector<uint16_t> Vision::positions(const Tensor& table) const {
    auto load_f16 = [&](size_t idx) {
        uint16_t bits = 0;
        memcpy(&bits, table.data + idx * sizeof(uint16_t), sizeof(uint16_t));
        return bits;
    };
    const int side = kPositionSide;
    std::vector<uint16_t> out(size_t(live_) * hidden_);
    size_t at = 0;
    for (int image = 0; image < kImages; image++) {
        const Camera& camera = kCameras[order_[image]];
        const int h = camera.height, w = camera.width;
        auto axis = [side](int n, std::vector<int>& low, std::vector<int>& high, std::vector<float>& part) {
            const float scale = float(double(side) / double(n));
            for (int i = 0; i < n; i++) {
                float p = (float(i) + 0.5f) * scale - 0.5f;
                p = std::min(std::max(p, 0.0f), float(side - 1));
                low.push_back(int(std::floor(p)));
                high.push_back(std::min(low.back() + 1, side - 1));
                part.push_back(p - float(low.back()));
            }
        };
        std::vector<int> h0, h1, w0, w1;
        std::vector<float> dh, dw;
        axis(h, h0, h1, dh);
        axis(w, w0, w1, dw);
        for (int block_row = 0; block_row < h / kMerge; block_row++)
            for (int block_col = 0; block_col < w / kMerge; block_col++)
                for (int in_row = 0; in_row < kMerge; in_row++)
                    for (int in_col = 0; in_col < kMerge; in_col++, at++) {
                        const int y = block_row * kMerge + in_row, x = block_col * kMerge + in_col;
                        // The four neighbours, each weight rounded to fp16 before it is used.
                        const int index[4] = {h0[y] * side + w0[x], h0[y] * side + w1[x], h1[y] * side + w0[x], h1[y] * side + w1[x]};
                        const float weight[4] = {half_value(half_bits((1.0f - dh[y]) * (1.0f - dw[x]))), half_value(half_bits((1.0f - dh[y]) * dw[x])),
                                                 half_value(half_bits(dh[y] * (1.0f - dw[x]))), half_value(half_bits(dh[y] * dw[x]))};
                        for (int c = 0; c < hidden_; c++) {
                            float sum = 0.0f;
                            for (int tap = 0; tap < 4; tap++) sum = sum + half_value(load_f16(size_t(index[tap]) * hidden_ + c)) * weight[tap];
                            out[at * hidden_ + c] = half_bits(sum);
                        }
                    }
    }
    return out;
}

Vision::Vision(Device& device, const std::string& file) : d_(device) {
    const SafeTensors t(file);
    hidden_ = int(t["layers.0.fc1.weight"].cols());
    inner_ = int(t["layers.0.fc1.weight"].rows());
    pitch_ = up(hidden_, kVisionTile);                       // the residual stream and fc1's output, in whole tiles
    inner_pad_ = up(inner_, kVisionTile);

    // A pass takes one frame per camera, larger images first (stable): the order the attention kernels are built for.
    for (int i = 0; i < kImages; i++) order_[i] = i;
    std::stable_sort(order_, order_ + kImages, [](int a, int b) { return kCameras[a].patches() > kCameras[b].patches(); });
    rows_ = live_ = 0;
    for (int i = 0; i < kImages; i++) {
        size_[i] = kCameras[order_[i]].patches();
        start_[i] = rows_;
        rows_ += up(size_[i], 8);
        live_ += size_[i];
    }
    if (size_[0] != 720 || size_[1] != 720 || size_[2] != 364 || size_[5] != 364 || hidden_ != 1152 || hidden_ / kVisionHeads != 72)
        fail("%s: the vision kernels are built for 2 images of 720 patches and 4 of 364, hidden 1152", file.c_str());
    // Scratch rows of a group's attention: its images' tokens, each rounded up to 256.
    groups_[0] = {start_[0], start_[2], 0};
    groups_[1] = {start_[2], rows_, 2 * up(720, 256)};
    const int scratch = groups_[1].scratch_row + 4 * up(364, 256);

    const int count = t.layers();
    if (count != 27) fail("%s has %d vision layers; the vision encoder is built for 27", file.c_str(), count);
    for (int i = 0; i < count; i++) {
        const std::string p = "layers." + std::to_string(i) + ".";
        Layer layer;
        // The kernels read each matrix with the shape they are built for: a file with another shape is refused.
        for (const char* name : {"q", "k", "v", "o"}) t.get(p + name + ".weight", "U8", {hidden_, hidden_});
        t.get(p + "fc1.weight", "U8", {inner_, hidden_});
        t.get(p + "fc2.weight", "U8", {hidden_, inner_});
        // q, k and v as one stacked matrix: the projection is one launch that writes three planes.
        HostMatrix qkv = load(t, p + "q", pitch_, 0);
        std::vector<float> scales{qkv.scale};
        for (const char* name : {"k", "v"}) {
            const HostMatrix next = load(t, p + name, pitch_, 0);
            if (next.in_scale != qkv.in_scale) fail("%s: q, k and v read one quantized input", file.c_str());
            qkv.w.insert(qkv.w.end(), next.w.begin(), next.w.end());
            qkv.b.insert(qkv.b.end(), next.b.begin(), next.b.end());
            scales.push_back(next.scale);
        }
        layer.qkv_w = d_.copy(qkv.w);
        layer.qkv_b = d_.copy(qkv.b);
        layer.qkv_scale = d_.floats(scales);
        layer.o = matrix(t, p + "o", pitch_, 0);
        layer.fc1 = matrix(t, p + "fc1", inner_pad_, 0);
        layer.fc2 = matrix(t, p + "fc2", pitch_, inner_pad_);
        layer.norm1_w = d_.copy(t.get(p + "norm1.weight", "F32", {hidden_}).data, size_t(hidden_) * 4);
        layer.norm1_b = d_.copy(t.get(p + "norm1.bias", "F32", {hidden_}).data, size_t(hidden_) * 4);
        layer.norm2_w = d_.copy(t.get(p + "norm2.weight", "F32", {hidden_}).data, size_t(hidden_) * 4);
        layer.norm2_b = d_.copy(t.get(p + "norm2.bias", "F32", {hidden_}).data, size_t(hidden_) * 4);
        layer.norm1_out = d_.one(float(qkv.in_scale));
        layer.norm2_out = d_.one(float(layer.fc1.in_scale));
        layer.o_in_inverse = d_.one(1.0f / float(layer.o.in_scale));
        layer.fc2_in_inverse = d_.one(1.0f / float(layer.fc2.in_scale));
        layers_.push_back(layer);
    }
    post_norm_w_ = d_.copy(t.get("post_norm.weight", "F32", {hidden_}).data, size_t(hidden_) * 4);
    post_norm_b_ = d_.copy(t.get("post_norm.bias", "F32", {hidden_}).data, size_t(hidden_) * 4);
    projector_norm_w_ = d_.copy(t.get("projector.norm.weight", "F32", {hidden_}).data, size_t(hidden_) * 4);
    projector_norm_b_ = d_.copy(t.get("projector.norm.bias", "F32", {hidden_}).data, size_t(hidden_) * 4);
    projector_fc1_ = matrix(t, "projector.fc1", 0, 0);
    projector_fc2_ = matrix(t, "projector.fc2", 0, 0);
    // The projector reads the patches of one token and writes a prompt row. Its kernels take the input columns in
    // tiles of 128 and write the outputs in tiles of 256: a projector of another shape is refused.
    const int token = kMerge * kMerge * hidden_;
    if (projector_fc1_.cols != token || token % 128 || projector_fc1_.rows < 256 || projector_fc1_.rows % 256 ||
        projector_fc2_.cols != projector_fc1_.rows || projector_fc2_.rows != kHidden)
        fail("%s: the projector is built for fc1 [n, %d] and fc2 [%d, n], with n a multiple of 256", file.c_str(), token, kHidden);
    projector_in_ = d_.one(float(projector_fc1_.in_scale));
    projector_fc2_in_inverse_ = d_.one(1.0f / float(projector_fc2_.in_scale));
    out_ = projector_fc2_.rows;

    // The patch embedding's weight, transposed and padded to the stream's pitch: fp16 [768, pitch].
    const Tensor& patch = t.get("patch.weight", "F16", {hidden_, kPatchValues});
    std::vector<uint16_t> weight_t(size_t(kPatchValues) * pitch_, 0);
    for (int n = 0; n < hidden_; n++)
        for (int k = 0; k < kPatchValues; k++) {
            uint16_t val = 0;
            memcpy(&val, patch.data + (size_t(n) * kPatchValues + k) * sizeof(uint16_t), sizeof(uint16_t));
            weight_t[size_t(k) * pitch_ + n] = val;
        }
    patch_weight_t_ = d_.copy(weight_t);

    // What the patch embedding adds to: the bias and, on live rows, the position embedding.
    const Tensor& bias_tensor = t.get("patch.bias", "F16", {hidden_});
    std::vector<uint16_t> bias(static_cast<size_t>(hidden_));
    memcpy(bias.data(), bias_tensor.data, bias_tensor.bytes);
    const std::vector<uint16_t> position = positions(t.get("position_table", "F16", {kPositionSide * kPositionSide, hidden_}));
    std::vector<uint16_t> add(size_t(rows_) * pitch_);
    for (int row = 0; row < rows_; row++)
        for (int c = 0; c < pitch_; c++) add[size_t(row) * pitch_ + c] = half_bits((c < hidden_ ? half_value(bias[c]) : 0.0f) + 0.0f);
    size_t at = 0;
    for (int i = 0; i < kImages; i++)
        for (int n = 0; n < size_[i]; n++, at++)
            for (int c = 0; c < hidden_; c++)
                add[size_t(start_[i] + n) * pitch_ + c] = half_bits(half_value(bias[c]) + half_value(position[at * hidden_ + c]));
    offset_ = d_.copy(add);

    const size_t n = size_t(rows_), m = n / (kMerge * kMerge), head = size_t(hidden_);
    pixels_ = d_.zeros(n * kPatchValues * 2);                // padding patches stay zero
    x_ = d_.zeros(n * pitch_ * 2);
    zero_ = d_.zeros(n * pitch_ * 2);
    x8_ = d_.zeros(n * head);
    h_ = d_.zeros(n * inner_pad_);
    // Pack q_, k_, v_, a_, a8_ contiguously (9 * head bytes/row, exact multiple of 128 B) so the second layernorm
    // discards all five dead buffers from L2 in one pass without DRAM writebacks before fc1/fc2.
    q_ = d_.zeros(n * head * 9);
    k_ = offset(q_, n * head * 2);
    v_ = offset(q_, n * head * 4);
    a_ = offset(q_, n * head * 6);
    a8_ = offset(q_, n * head * 8);
    lse_ = d_.zeros(size_t(scratch) * kVisionHeads * 4);
    p8_ = d_.zeros(m * head * kMerge * kMerge);
    ph_ = d_.zeros(m * projector_fc1_.rows);
    out_all_ = d_.zeros(m * out_ * 2);

    blas(cublasCreate(&blas_), "cublasCreate");
    try {
        blas(cublasSetStream(blas_, d_.stream()), "cublasSetStream");
        // The fp16 patch embedding accumulates in fp32.
        blas(cublasSetMathMode(blas_, cublasMath_t(CUBLAS_DEFAULT_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)), "cublasSetMathMode");
    } catch (...) {
        cublasDestroy(blas_);                                 // no destructor runs for a constructor that throws
        throw;
    }
}

Vision::~Vision() {
    if (blas_) cublasDestroy(blas_);
}

// x += pixels @ weight^T, fp16 with fp32 accumulation; x holds bias + position before. cuBLAS is column-major: the
// row-major buffers are the transposes, so this is x^T = weight_t^T @ pixels^T.
void Vision::embed() {
    const float one = 1.0f;
    blas(cublasGemmEx(blas_, CUBLAS_OP_N, CUBLAS_OP_N, pitch_, rows_, kPatchValues, &one, patch_weight_t_, CUDA_R_16F, pitch_, pixels_,
                      CUDA_R_16F, kPatchValues, &one, x_, CUDA_R_16F, pitch_, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
         "cublasGemmEx");
}

void Vision::warm_up() {
    embed();                             // x_ += 0: the zeroed pass buffers leave it as it is
    d_.sync();
}

void Vision::encode(const std::array<const void*, kImages>& pixels, const std::array<void*, kImages>& embeddings) {
    cudaStream_t stream = d_.stream();
    const int sms = d_.sms(), n = rows_, m = rows_ / (kMerge * kMerge);
    const size_t patch_bytes = size_t(kPatchValues) * 2;
    for (int i = 0; i < kImages; i++) {
        void* rows = offset(pixels_, size_t(start_[i]) * patch_bytes);
        if (pixels[i]) d_.move(rows, pixels[i], size_t(size_[i]) * patch_bytes);
        else d_.clear(rows, size_t(size_[i]) * patch_bytes);
    }

    d_.move(x_, offset_, size_t(n) * pitch_ * 2);
    embed();

    const int head_values = hidden_;                          // heads * dim of a row
    for (size_t i = 0; i < layers_.size(); i++) {
        const Layer& ly = layers_[i];
        // The first norm also drops fc1's output of the layer before from the cache: it is dead by now.
        A2E_LAUNCH(launch_vision_layernorm, x_, ly.norm1_w, ly.norm1_b, x8_, ly.norm1_out, h_, inner_pad_, n, pitch_,
                   sms * 4, stream);
        A2E_LAUNCH(launch_vision_qkv, x8_, ly.qkv_w, q_, k_, v_, ly.qkv_scale,
                   ly.qkv_b, n, 3 * pitch_, hidden_, 3 * pitch_ / 256, sms, stream);
        // Each group attends within its own images, and its output is quantized behind its attention while the
        // other group still attends: the first group on the engine's stream, the second on a stream of its own.
        cudaStream_t side = d_.side(0);
        d_.wait(side, stream);
        for (int g = 0; g < 2; g++) {
            const Group& group = groups_[g];
            cudaStream_t on = g ? side : stream;
            const size_t at = size_t(group.first_row) * head_values * 2;
            void* lse = offset(lse_, size_t(group.scratch_row) * kVisionHeads * 4);
            if (g == 0) A2E_LAUNCH(launch_vision_attention_2x720, offset(q_, at), offset(k_, at), offset(v_, at), offset(a_, at), lse, on);
            else A2E_LAUNCH(launch_vision_attention_4x364, offset(q_, at), offset(k_, at), offset(v_, at), offset(a_, at), lse, on);
            const int values = (group.end_row - group.first_row) * head_values;
            A2E_LAUNCH(launch_vision_quantize, offset(a_, at), offset(a8_, size_t(group.first_row) * head_values), ly.o_in_inverse, values / 512, on);
        }
        d_.wait(stream, side);
        A2E_LAUNCH(launch_vision_o, a8_, ly.o.w, x_, ly.o.b, ly.o.scale, n,
                   pitch_, hidden_, pitch_ / 256, sms, stream);
        A2E_LAUNCH(launch_vision_layernorm, x_, ly.norm2_w, ly.norm2_b, x8_, ly.norm2_out, q_, head_values * 9, n, pitch_, sms * 4, stream);
        A2E_LAUNCH(launch_vision_fc1, x8_, ly.fc1.w, h_, ly.fc1.scale, ly.fc1.b, ly.fc2_in_inverse, n,
                   inner_pad_, hidden_, inner_pad_ / 256, sms, stream);
        A2E_LAUNCH(launch_vision_fc2, h_, ly.fc2.w, x_, ly.fc2.b, ly.fc2.scale, n, pitch_, inner_pad_,
                   pitch_ / 256, sms, stream);
    }
    A2E_LAUNCH(launch_vision_post_norm, x_, zero_, post_norm_w_, post_norm_b_, projector_norm_w_, projector_norm_b_, p8_,
               projector_in_, n, pitch_, pitch_, stream);
    A2E_LAUNCH(launch_common_discard, h_, int(size_t(n) * inner_pad_), stream);
    A2E_LAUNCH(launch_common_discard, x_, int(size_t(n) * pitch_ * 2), stream);
    A2E_LAUNCH(launch_vision_projector_fc1, p8_, projector_fc1_.w, ph_, projector_fc1_.scale, projector_fc1_.b,
               projector_fc2_in_inverse_, m, projector_fc1_.rows, projector_fc1_.cols, projector_fc1_.rows / 256, sms, stream);
    A2E_LAUNCH(launch_common_linear_bias, ph_, projector_fc2_.w, out_all_, projector_fc2_.scale, projector_fc2_.b, m,
               projector_fc2_.rows, projector_fc2_.cols, projector_fc2_.rows / 256, sms, stream);

    const size_t row_bytes = size_t(out_) * 2;
    for (int i = 0; i < kImages; i++)
        if (embeddings[i])
            d_.move(embeddings[i], offset(out_all_, size_t(start_[i] / (kMerge * kMerge)) * row_bytes), size_t(size_[i] / (kMerge * kMerge)) * row_bytes);
}

}   // namespace a2e
