// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The model's four parts as the kernels run them: the vision encoder, the language model, the drafter that
// proposes its text, and the action head. Each part loads its weights once and owns its buffers.
#pragma once

#include <map>
#include <array>
#include <string>
#include <vector>

#include "config.h"
#include "device.h"
#include "files.h"

struct cublasContext;

namespace a2e {

// ------------------------------------------------------------------------------------------------------ vision

// One pass of the vision encoder: the newest frame of every camera, larger images first.
class Vision {
  public:
    Vision(Device& device, const std::string& file);
    ~Vision();

    static constexpr int kImages = config::kCameraCount;
    int camera_of(int image) const { return order_[image]; }       // the camera whose frame is image `image` of a pass
    int out_width() const { return out_; }
    // A cuBLAS handle's first GEMM loads cuBLAS's kernels and chooses an algorithm, about 90 ms. warm_up() makes that
    // call once, so that the first request does not wait for it.
    void warm_up();

    // Encode one pass. pixels[i]: image i's patches, fp16 [patches, 768] on the device, or nullptr for a blank
    // image. embeddings[i] (fp16 [patches / 4, out_width]) receives image i's embeddings, unless it is nullptr.
    void encode(const std::array<const void*, kImages>& pixels, const std::array<void*, kImages>& embeddings);

  private:
    struct Matrix {
        void* w = nullptr;
        void* b = nullptr;
        float* scale = nullptr;
        double in_scale = 0;
        int rows = 0, cols = 0;
    };
    struct Layer {
        void* qkv_w;
        void* qkv_b;
        float* qkv_scale;
        Matrix o, fc1, fc2;
        void *norm1_w, *norm1_b, *norm2_w, *norm2_b;
        float *norm1_out, *norm2_out, *o_in_inverse, *fc2_in_inverse;
    };
    struct Group {                       // images of one size, attended together
        int first_row, end_row, scratch_row;
    };
    Matrix matrix(const SafeTensors& t, const std::string& name, int rows, int cols);
    void embed();                        // the patch embedding: one cuBLAS GEMM into x_
    std::vector<uint16_t> positions(const Tensor& table) const;

    Device& d_;
    cublasContext* blas_ = nullptr;
    int hidden_, inner_, pitch_, inner_pad_, out_;
    int order_[kImages];
    int size_[kImages], start_[kImages];
    int rows_, live_;
    Group groups_[2];
    std::vector<Layer> layers_;
    void *post_norm_w_, *post_norm_b_, *projector_norm_w_, *projector_norm_b_;
    Matrix projector_fc1_, projector_fc2_;
    float *projector_in_, *projector_fc2_in_inverse_;
    void* patch_weight_t_;               // fp16 [768, pitch]
    void *pixels_, *offset_, *x_, *zero_, *x8_, *a8_, *h_, *q_, *k_, *v_, *a_, *lse_, *p8_, *ph_, *out_all_;
};

// ---------------------------------------------------------------------------------------------- language model

struct LmLayer {
    void *norm1, *norm2, *qkv, *o, *fc1, *fc2;
    double v_scale, o_in;
    float *qkv_in, *qkv_scale, *o_in_inverse, *o_scale, *fc1_in, *fc1_scale, *fc2_in_inverse, *fc2_scale, *v, *v_inverse;
    float f_qkv_in, f_qkv, f_o_in_inverse, f_o, f_fc1_in, f_fc1, f_fc2_in_inverse, f_fc2, f_v, f_v_inverse;
};

struct LmWeights {
    LmWeights(Device& device, const std::string& file);
    std::vector<LmLayer> layers;
    void *embedding, *final_norm, *head;
    int tokens;                          // rows of the embedding table and of the head
    double head_in;
    float* head_scale;
    float head_code;                     // 1 / head_in, in fp32
    int inner;
    // The layers' weights once more, tile by tile, as the verify megakernel reads them.
    void *wqkv, *wo, *w1, *w2, *norm1, *norm2;
    float *s_norm1, *s_norm2, *s_qkv, *s_att, *s_o, *s_fc1, *s_fc2;
};

// The KV cache: one buffer set for all layers, shared by the language model's stages and the action head.
struct Cache {
    Cache(Device& device, int layers);
    void* kv;                            // fp16 [layers, 2 * kv_heads, rows, dim]: K codes fill a layer's first quarter
    void* v_codes;                       // E4M3 [layers, kv_heads, rows, dim]
    void* rope_table;                    // fp32 [kCacheRows, dim]: precomputed RoPE cos/sin lookup table
    void* k_codes_of(int layer) const { return offset(kv, size_t(layer) * kLayerBytes); }
    void* v_of(int layer) const { return offset(kv, size_t(layer) * kLayerBytes + kLayerBytes / 2); }
    void* v_codes_of(int layer) const { return offset(v_codes, size_t(layer) * kCodeBytes); }
    static constexpr size_t kCodeBytes = size_t(config::kKvHeads) * config::kCacheRows * config::kHeadDim;
    static constexpr size_t kLayerBytes = kCodeBytes * 4;
};

class Drafter;

class LanguageModel {
  public:
    LanguageModel(Device& device, const LmWeights& weights, Cache& cache, Drafter* drafter);

    void* prompt_rows() { return x_; }                 // fp16 [rows, hidden]: write the prompt's embeddings here
    void* prompt_table() { return table_; }            // fp32 [rows, dim]: and its position table here

    // Prefill `rows` rows (the prompt, and any guessed text after it): their K and V go to cache rows 0.., and the
    // drafter's context takes them when a drafter is loaded. Afterwards `prompt_rows()` holds the final residual
    // stream of the rows from the 256-row tile of row `read_from` on: `read_from` is the first row whose choice the
    // caller reads.
    void prefill(int rows, int read_from);
    // The model's token choice after prefill row `row`: its index, and the two largest logits.
    struct Choice { int token; float best, second; };
    Choice first_choice(int row);
    // The choices after each of `count` prefill rows from `row` on.
    void row_choices(int row, int count, std::vector<Choice>& out);

    // The model's greedy text after a prompt of `rows` rows whose last text position is `first - 1`, in draft and
    // verify rounds when a drafter is loaded or one verify pass per token otherwise. `tokens` holds the text so far
    // (at least its first token); the text is complete when its last token is the end token or it has kMostTextTokens
    // tokens, and its last token's row is in the cache on return. `rounds` receives the proposals kept per round.
    void write(int rows, int first, std::vector<int>& tokens, std::vector<int>& rounds, std::vector<float>& margins);

    void table_rows(void* out, int first, int rows, bool transposed = false);

    // Calibration: also copy the tapped states (fp16 [taps * hidden] per cache row) of every prefill row and of every
    // text row before the last text token (matching A2E_STATE_TAPS: rows - 1 rows) to `out`, by cache row. nullptr
    // stops it.
    void keep_taps(void* out) { kept_taps_ = out; }

  private:
    void decode(int token, int position, int row);     // one token's step: its K and V into cache row `row`
    void verify(const std::vector<int>& block, int position, int row);
    void verify_draft(int anchor, const void* proposed, int position, int row);
    void block_choices_async();                        // enqueues head + reduction + copy to h_best_pinned_

    Device& d_;
    const LmWeights& w_;
    Cache& cache_;
    Drafter* drafter_;
    // prefill
    void *x_, *x8_, *h_, *q_, *a_, *lse_, *table_, *tap_codes_;
    float* code_;
    // decode
    void *d_zero_, *d_y_, *d_r0_, *d_r1_, *d_x8_, *d_h_, *d_q_, *d_a_, *d_a8_, *d_table_, *d_lens_, *d_workspace_, *d_counters_;
    float* code_scale_;
    // head
    void *h_x8_, *h_logits_, *h_best_;
    void *h_best_pinned_, *h_block_pinned_;
    // verify and the head over its block
    void *v_x_, *v_x8_, *v_q_, *v_part_, *v_a8_, *v_h_, *v_hidden_, *v_taps_, *v_table_, *v_row_;
    void *b_x8_, *b_top_, *b_count_, *b_taken_;
    std::vector<void*> verify_args_, head_args_;
    void* kept_taps_ = nullptr;
};

// ------------------------------------------------------------------------------------------------------ drafter

// Proposes a block of text tokens for the language model to check. It reads the language model's residual stream
// after a few layers (the taps) as its context, in a cache of its own.
class Drafter {
  public:
    Drafter(Device& device, const LmWeights& lm, void* rope_table, const std::string& file, const std::string& scales);

    float* tap_scale() const { return taps_inverse_; }
    const void* rope_table() const { return table_; }
    // Prefill rows' tapped states, as E4M3 codes [rows, taps * hidden], into the context at cache rows 0.. .
    void context_codes(void* codes, int rows);
    // The tapped states (fp16 [rows <= 32, taps * hidden]) of kept rows at cache rows start..: they join the context
    // in the next draft's launch.
    void keep(const void* taps, int rows, int start);
    // Launches the draft megakernel for the 31 tokens after `anchor` (at cache row `start`) and returns their device buffer.
    const void* propose_async(int anchor, int start);

  private:
    void flush();
    void* hidden(void* codes, int rows);
    void publish(void* codes, int rows, int start);

    Device& d_;
    void *fc_, *context_kv_, *hidden_norm_, *norm_, *k_norms_, *projection_, *predecessor_, *successor_;
    float *taps_inverse_, *fc_scale_, *context_, *context_kv_scale_, *k_encodes_, *v_encodes_;
    void *k_, *v_, *zero_, *table_;
    void *h_, *h8_, *kv_, *taps8_;       // context buffers, for the most rows a prefill has
    void *ints_, *chosen_, *taps_;
    int pending_start_ = 0, pending_rows_ = 0;
    std::vector<void*> args_, context_args_;
};

// -------------------------------------------------------------------------------------------------- action head

// The flow-matching action head: noise to actions in Euler steps, over the language model's cache.
class Action {
  public:
    Action(Device& device, const LmWeights& lm, Cache& cache, const std::string& file, const std::string& scales);

    void* noise() { return x_; }                        // fp32 [rows, 2]: the starting noise goes here
    // Sample in `steps` Euler steps: the action rows follow `prefix` cache rows (the prompt and the text) at text
    // positions first.. . Afterwards `noise()` holds the actions.
    void sample(LanguageModel& lm, int prefix, int first, int steps);

  private:
    struct Solver { void *features, *dt; };             // of one step count: each step's time features and its dt
    const Solver& solver(int steps);

    Device& d_;
    void *params_, *final_norm_, *out_weight_, *out_bias_;
    void *x_, *r_, *zero_, *table_, *prefix_, *two_pi_f_, *solver_times_;
    std::map<int, Solver> solvers_;
    std::vector<void*> args_;
};

}   // namespace a2e
