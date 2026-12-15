// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The engine: one request, camera frames and prompt in, reasoning text and actions out.
//
//   1. Vision.  Frames the engine has not embedded yet go through the vision encoder, a pass per frame age. The
//               encoder treats every image on its own, so an embedding is made once and kept: in a drive at 10 Hz a
//               request brings one new frame per camera, one pass.
//   2. Prefill. The whole prompt goes through the language model.
//   3. Text.    In draft and verify rounds (lm.cpp). With a guess, the guessed tokens follow the prompt as rows of
//               the same prefill and are kept up to the first token the model would not choose; when all of the
//               guess is kept, the text costs no round.
//   4. Action.  The action head samples six trajectories over the cache.

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "alpamayo2edge.h"
#include "glue.h"
#include "kernels.h"
#include "model.h"

namespace a2e {

using namespace config;

namespace {

constexpr size_t kPixelBytes = size_t(720) * kPatchValues * 2;             // the largest frame's patches, fp16
constexpr size_t kEmbeddingBytes = size_t(180) * kHidden * 2;              // and its embeddings
constexpr int kPixelSlots = 64;                                            // frames waiting to be embedded
constexpr int kImageRows = (4 * 3 * 364 + 2 * 5 * 720) / (kMerge * kMerge);  // image rows of a prompt

std::string join(const char* directory, const char* file) { return std::string(directory) + "/" + file; }

// CUDA loads a kernel's code at the kernel's first use, and that load waits until the GPU has finished all the work
// queued before it: in the first requests, the GPU then idles while the queue fills again. Loading every kernel
// while the engine loads keeps these waits out of the requests. The megakernels are loaded by their prepare functions.
void load_kernels() {
    A2E_LAUNCH(glue_load);
    A2E_LAUNCH(load_action_in_projection);
    A2E_LAUNCH(load_action_out_projection);
    A2E_LAUNCH(load_common_discard);
    A2E_LAUNCH(load_common_linear);
    A2E_LAUNCH(load_common_linear_bias);
    A2E_LAUNCH(load_common_quantize);
    A2E_LAUNCH(load_decode_attention);
    A2E_LAUNCH(load_decode_fc1);
    A2E_LAUNCH(load_decode_head);
    A2E_LAUNCH(load_decode_norm);
    A2E_LAUNCH(load_decode_qkv);
    A2E_LAUNCH(load_drafter_context_kv);
    A2E_LAUNCH(load_drafter_context_norm);
    A2E_LAUNCH(load_drafter_publish_context);
    A2E_LAUNCH(load_frames_resize_patches);
    A2E_LAUNCH(load_prefill_attention);
    A2E_LAUNCH(load_prefill_fc1);
    A2E_LAUNCH(load_prefill_fc2);
    A2E_LAUNCH(load_prefill_norm);
    A2E_LAUNCH(load_prefill_norm_first);
    A2E_LAUNCH(load_prefill_o);
    A2E_LAUNCH(load_prefill_qkv);
    A2E_LAUNCH(load_prefill_taps);
    A2E_LAUNCH(load_vision_attention_2x720);
    A2E_LAUNCH(load_vision_attention_4x364);
    A2E_LAUNCH(load_vision_fc1);
    A2E_LAUNCH(load_vision_fc2);
    A2E_LAUNCH(load_vision_layernorm);
    A2E_LAUNCH(load_vision_o);
    A2E_LAUNCH(load_vision_post_norm);
    A2E_LAUNCH(load_vision_projector_fc1);
    A2E_LAUNCH(load_vision_qkv);
    A2E_LAUNCH(load_vision_quantize);
}

std::unique_ptr<Drafter> load_drafter(Device& d, const LmWeights& lm, const Cache& cache, const char* dir) {
    const std::string weights = join(dir, kDrafterFile);
    const std::string scales = join(dir, kDrafterScalesFile);
    const bool has_weights = std::filesystem::exists(weights);
    const bool has_scales = std::filesystem::exists(scales);
    if (!has_weights && !has_scales) return nullptr;
    if (has_weights != has_scales)
        fail("%s: found %s without %s; provide both drafter files or omit both for greedy decoding",
             dir, has_weights ? kDrafterFile : kDrafterScalesFile, has_weights ? kDrafterScalesFile : kDrafterFile);
    return std::make_unique<Drafter>(d, lm, cache.rope_table, weights, scales);
}

}   // namespace

class Engine {
  public:
    explicit Engine(const a2e_options& options)
        : lm_(d_, join(options.checkpoint_dir, kLmFile)),
          cache_(d_, int(lm_.layers.size())),
          vision_(d_, join(options.checkpoint_dir, kVisionFile)),
          drafter_(load_drafter(d_, lm_, cache_, options.checkpoint_dir)),
          model_(d_, lm_, cache_, drafter_.get()),
          action_(d_, lm_, cache_, join(options.checkpoint_dir, kActionFile), join(options.checkpoint_dir, kActionScalesFile)) {
        capacity_ = options.frame_capacity > 0 ? options.frame_capacity : 512;
        if (capacity_ < kFrames) fail("frame_capacity %d: a prompt has %d frames", capacity_, kFrames);
        // Allocate one spare pixel slot so put_frame converts and inserts before evicting an existing pending frame.
        pixel_pool_ = d_.zeros((kPixelSlots + 1) * kPixelBytes);
        embedding_pool_ = d_.zeros(size_t(capacity_) * kEmbeddingBytes);
        for (int i = kPixelSlots + 1; i-- > 0;) free_pixels_.push_back(i);
        for (int i = capacity_; i-- > 0;) free_embeddings_.push_back(i);
        staging_ = d_.zeros(size_t(720) * kPatchValues * 4);
        images_ = d_.zeros(size_t(kImageRows) * kHidden * 2);
        ids_ = d_.zeros(size_t(kPrefillRows) * 4);
        image_row_ = d_.zeros(size_t(kPrefillRows) * 4);
        positions_ = d_.zeros(size_t(3) * kPrefillRows * 4);
        h_ids_ = static_cast<int*>(d_.pinned(size_t(kPrefillRows) * 4));
        h_image_row_ = static_cast<int*>(d_.pinned(size_t(kPrefillRows) * 4));
        h_positions_ = static_cast<int*>(d_.pinned(size_t(3) * kPrefillRows * 4));
        d_.flush();
        d_.sync();
        load_kernels();                  // after the buffers, as the warm-up
        vision_.warm_up();               // last, so that cuBLAS's own allocations do not move the engine's buffers
    }

    void put_frame(uint64_t key, int camera, const void* patches, bool on_device) {
        if (camera < 0 || camera >= kCameraCount) fail("camera %d: a prompt has cameras 0 to %d", camera, kCameraCount - 1);
        if (frames_.count(key)) return;
        const void* values = patches;
        if (on_device) {
            cudaPointerAttributes attr{};
            const cudaError_t err = cudaPointerGetAttributes(&attr, patches);
            if (err != cudaSuccess) {
                cudaGetLastError();
                fail("a2e_put_frame: patches is not a valid CUDA pointer (%s)", cudaGetErrorString(err));
            }
            if (attr.type == cudaMemoryTypeUnregistered || attr.type == cudaMemoryTypeHost)
                fail("a2e_put_frame: on_device is set, but patches is not in CUDA device memory");
            if (attr.type == cudaMemoryTypeDevice && attr.device != d_.device())
                fail("a2e_put_frame: patches is on CUDA device %d, expected engine device %d", attr.device, d_.device());
            if (!attr.devicePointer)
                fail("a2e_put_frame: patches has no device pointer accessible from engine device %d", d_.device());
            values = attr.devicePointer;
        }
        // Always at least one spare slot in free_pixels_: convert and insert before evicting any pending frame.
        Frame frame;
        frame.camera = camera;
        frame.pixels = free_pixels_.back();                                 // taken once the patches are in: a failure leaves it free
        frame.inserted = ++insert_clock_;
        frame.used = ++clock_;
        const int patches_of_frame = kCameras[camera].patches();
        try {
            if (!on_device) {
                d_.upload(staging_, patches, size_t(patches_of_frame) * kPatchValues * 4);
                values = staging_;
            }
            A2E_LAUNCH(glue_patch_pixels, pixels_of(frame.pixels), values, patches_of_frame, d_.stream());
            d_.sync();
        } catch (...) {
            d_.drain();
            throw;
        }
        frames_[key] = frame;
        free_pixels_.pop_back();
        if (free_pixels_.empty()) {                                         // more than kPixelSlots pending: evict oldest by insertion order
            uint64_t oldest = 0, oldest_order = ~0ull;
            for (const auto& [k, f] : frames_)
                if (f.pixels >= 0 && f.inserted < oldest_order) { oldest = k; oldest_order = f.inserted; }
            forget(oldest);
        }
    }

    bool has_frame(uint64_t key) const { return frames_.count(key) != 0; }
    void drop_frame(uint64_t key) { forget(key); }
    uint64_t device_bytes() const { return d_.allocated(); }
    int device() const { return d_.device(); }

    void infer(const a2e_request& q, a2e_result& out) {
        state_rows_ = 0;
        try {
            request(q, out);
        } catch (...) {
            d_.drain();                                                     // a failed request leaves no work on any stream
            throw;
        }
    }

    // Calibration (alpamayo2edge.h): the language model's states of the last request, for tools/calibrate.py.
    void keep_states(bool keep) {
        if (keep && !kept_taps_) kept_taps_ = d_.zeros(size_t(kPrefillRows + kMostTextTokens) * kTapCount * kHidden * 2);
        model_.keep_taps(keep ? kept_taps_ : nullptr);
        keeping_ = keep;
        state_rows_ = 0;
    }

    void states(a2e_states& out) const {
        out.rows = state_rows_;
        out.text_position = state_position_;
        out.layers = int(lm_.layers.size());
        out.kv_heads = kKvHeads;
        out.head_dim = kHeadDim;
        out.taps = kTapCount;
        out.hidden = kHidden;
    }

    void read_state(int kind, int index, void* out, uint64_t bytes, float* scale) {
        if (!state_rows_) fail("the engine holds no states: call a2e_keep_states, then a2e_infer");
        d_.sync();
        float unit = 1.0f;
        if (kind == A2E_STATE_KEYS || kind == A2E_STATE_VALUES) {
            if (index < 0 || index >= int(lm_.layers.size())) fail("layer %d: the language model has layers 0 to %zu", index, lm_.layers.size() - 1);
            const size_t width = size_t(state_rows_) * kHeadDim;                // a head's rows; the cache holds kCacheRows of them
            if (bytes != width * kKvHeads) fail("the keys and values of a layer take %zu bytes, the buffer has %llu", width * kKvHeads, static_cast<unsigned long long>(bytes));
            const void* from = kind == A2E_STATE_KEYS ? cache_.k_codes_of(index) : cache_.v_codes_of(index);
            check(cudaMemcpy2D(out, width, from, size_t(kCacheRows) * kHeadDim, width, kKvHeads, cudaMemcpyDeviceToHost), "cudaMemcpy2D");
            unit = kind == A2E_STATE_KEYS ? float(kQkCodeScale) : float(lm_.layers[index].v_scale);
        } else if (kind == A2E_STATE_TAPS) {
            const size_t want = size_t(state_rows_ - 1) * kTapCount * kHidden * 2;
            if (bytes != want) fail("the tapped states take %zu bytes, the buffer has %llu", want, static_cast<unsigned long long>(bytes));
            d_.download(out, kept_taps_, want);
        } else {
            fail("state %d: A2E_STATE_KEYS, A2E_STATE_VALUES, or A2E_STATE_TAPS", kind);
        }
        if (scale) *scale = unit;
    }

  private:
    void request(const a2e_request& q, a2e_result& out) {
        const double t0 = now_ms();
        const int rows = q.rows;
        if (!q.input_ids || !q.frames || rows < 1) fail("a request needs input_ids and frames");
        if (rows > kPrefillRows) fail("a prompt of %d rows: the prefill takes up to %d", rows, kPrefillRows);
        if (q.action_steps < 0 || q.action_steps > kMostEulerSteps) fail("action_steps %d: 1 to %d, or 0 for the default", q.action_steps, kMostEulerSteps);
        const int steps = q.action_steps ? q.action_steps : kEulerSteps;
        int guess_rows = 0, guessed = 0;                                    // rows after the prompt, and guessed tokens in them
        if (q.guess && q.guess_tokens > 0) {
            guess_rows = std::min(kGuessRows, kPrefillRows - rows);         // the rows that the prompt leaves free, at most kGuessRows; a request without a guess has none
            guessed = std::min(q.guess_tokens, guess_rows);
        }

        // The prompt's layout: which rows are image rows, and every row's (time, height, width) position. A text row
        // takes one position; an image takes the rows and columns of its merged grid, all at one time position, and
        // advances the position by the larger of its merged sides.
        const int total = rows + guess_rows;
        int* ids = h_ids_;
        int* image_row = h_image_row_;
        int* position = h_positions_;
        std::fill_n(ids, total, kEndToken);
        std::fill_n(image_row, total, -1);
        std::array<int, kFrames> img_start{};
        std::array<int, kFrames> img_tokens{};
        int at = 0, image = 0, max_pos = 0;
        for (int k = 0; k < rows;) {
            if (q.input_ids[k] < 0 || q.input_ids[k] >= lm_.tokens)        // an id indexes the embedding table
                fail("input_ids[%d] is %lld: token ids are 0 to %d", k, static_cast<long long>(q.input_ids[k]), lm_.tokens - 1);
            ids[k] = int(q.input_ids[k]);
            if (ids[k] != kImageToken) {
                position[k] = position[rows + k] = position[2 * rows + k] = at;
                if (at > max_pos) max_pos = at;
                at++;
                k++;
                continue;
            }
            if (image >= kFrames) fail("the prompt has more image rows than its %d frames take", kFrames);
            const Camera& camera = kCameras[camera_of_frame(image)];
            const int h = camera.height / kMerge, w = camera.width / kMerge;
            if (k + h * w > rows) fail("the prompt ends inside image %d", image);
            img_start[image] = k;
            img_tokens[image] = h * w;
            for (int i = 0; i < h * w; i++) {
                if (q.input_ids[k + i] != kImageToken) fail("image %d has fewer than its %d rows", image, h * w);
                ids[k + i] = kImageToken;
                position[k + i] = at;
                position[rows + k + i] = at + i / w;
                position[2 * rows + k + i] = at + i % w;
            }
            const int end_pos = at + std::max(h, w) - 1;
            if (end_pos > max_pos) max_pos = end_pos;
            at += std::max(1, std::max(h, w));
            k += h * w;
            image++;
        }
        if (image != kFrames) fail("the prompt holds %d images, not %d", image, kFrames);
        const int first = 1 + max_pos;                                      // the text's first position
        for (int i = 0; i < guessed; i++) {                                 // rows after the guess: computed, never read
            if (q.guess[i] < 0 || q.guess[i] >= lm_.tokens) fail("guess[%d] is %d: token ids are 0 to %d", i, q.guess[i], lm_.tokens - 1);
            ids[rows + i] = q.guess[i];
        }

        // 1. Vision: a pass per frame age, oldest first, for the passes that hold a frame not embedded yet.
        out.vision_passes = 0;
        for (int f = 0; f < kFrames; f++) held(q.frames[f], camera_of_frame(f)).used = ++clock_;   // this request's frames stay
        std::vector<uint64_t> reserved;                                     // frames this request gives an embedding slot
        reserved.reserve(kFrames);
        try {
            for (int age = kMostFrames - 1; age >= 0; age--) {
                std::array<const void*, Vision::kImages> pixels{};
                std::array<void*, Vision::kImages> embeddings{};
                bool any = false;
                for (int i = 0; i < Vision::kImages; i++) {
                    const int camera = vision_.camera_of(i), index = kCameras[camera].frames - 1 - age;
                    if (index < 0) continue;                                // this camera has no frame this old: a blank image
                    const uint64_t key = q.frames[first_frame(camera) + index];
                    Frame& frame = held(key, camera);
                    if (frame.embedding >= 0) continue;                     // embedded before: an image is encoded on its own
                    frame.embedding = embedding_slot();
                    reserved.push_back(key);
                    pixels[i] = pixels_of(frame.pixels);
                    embeddings[i] = embedding_of(frame.embedding);
                    any = true;
                }
                if (!any) continue;
                vision_.encode(pixels, embeddings);
                out.vision_passes++;
            }
            // Map each prompt image row directly to its slot in embedding_pool_ while vision runs on GPU.
            int row = 0;
            for (int f = 0; f < kFrames; f++) {
                Frame& frame = held(q.frames[f], camera_of_frame(f));
                const int base = frame.embedding * 180;
                const int tokens = img_tokens[f];
                const int k0 = img_start[f];
                for (int i = 0; i < tokens; i++) image_row[k0 + i] = base + i;
                if (q.image_embeddings)
                    d_.move(offset(images_, size_t(row) * kHidden * 2), embedding_of(frame.embedding), size_t(tokens) * kHidden * 2);
                frame.used = ++clock_;
                row += tokens;
            }
            d_.sync();
        } catch (...) {
            // The embeddings of this request were not completed: their frames keep their patches and give the slots
            // back, so a later request encodes them again.
            d_.drain();
            for (uint64_t key : reserved) {
                const auto found = frames_.find(key);
                if (found == frames_.end() || found->second.embedding < 0) continue;
                free_embeddings_.push_back(found->second.embedding);
                found->second.embedding = -1;
            }
            throw;
        }
        for (int f = 0; f < kFrames; f++) {                                 // an embedded frame needs its patches no more
            Frame& frame = held(q.frames[f], camera_of_frame(f));
            if (frame.pixels >= 0) {
                free_pixels_.push_back(frame.pixels);
                frame.pixels = -1;
            }
        }
        const double t1 = now_ms();

        // 2. Prefill: the prompt's embeddings (and the guess's), their positions, then every layer.
        cudaStream_t stream = d_.stream();
        check(cudaMemcpyAsync(ids_, ids, size_t(total) * 4, cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync");
        check(cudaMemcpyAsync(image_row_, image_row, size_t(total) * 4, cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync");
        check(cudaMemcpyAsync(positions_, position, size_t(3) * rows * 4, cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync");
        A2E_LAUNCH(glue_prompt_embeddings, model_.prompt_rows(), lm_.embedding, ids_, image_row_, embedding_pool_, total, kHidden, stream);
        if (first <= kCacheRows)
            A2E_LAUNCH(glue_position_prompt_lookup, model_.prompt_table(), cache_.rope_table, kCacheRows, positions_, rows, kHeadDim, kRopeHeightPairs, kRopeWidthPairs, stream);
        else
            A2E_LAUNCH(glue_position_prompt, model_.prompt_table(), positions_, rows, kRopeTheta, kHeadDim, kRopeHeightPairs, kRopeWidthPairs, stream);
        if (guess_rows) model_.table_rows(offset(model_.prompt_table(), size_t(rows) * kHeadDim * 4), first, guess_rows);
        if (q.noise) check(cudaMemcpyAsync(action_.noise(), q.noise, sizeof out.actions, cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync");
        else A2E_LAUNCH(glue_noise, action_.noise(), q.has_noise_seed ? q.noise_seed : uint64_t(kNoiseSeed), kActionRows * 2, stream);
        model_.prefill(total, rows - 1);                                    // the choices are read from the prompt's last row on
        d_.sync();
        const double t2 = now_ms();

        // 3. Text.
        std::vector<int> tokens, rounds;
        std::vector<float> margins;
        const LanguageModel::Choice start = model_.first_choice(rows - 1);
        margins.push_back(start.best - start.second);
        out.guess_kept = -1;
        if (guess_rows) {
            std::vector<LanguageModel::Choice> choices{start};
            if (guessed) model_.row_choices(rows, guessed, choices);       // the model's own choice after each guessed row
            // Keep the guess while it is the model's choice, up to the length a text can have (as `write` does).
            for (int j = 0; j < guessed && int(tokens.size()) < kMostTextTokens; j++) {
                if (choices[j].token != q.guess[j]) break;
                if (j) margins.push_back(choices[j].best - choices[j].second);   // the first choice's margin is in already
                tokens.push_back(q.guess[j]);
                if (q.guess[j] == kEndToken) break;
            }
            out.guess_kept = int(tokens.size());
            // If the whole guess is kept, the prefill has computed every row of the text, the last token's row included.
            // Otherwise the text continues with the model's own choice after the kept tokens.
            const bool whole = !tokens.empty() && (tokens.back() == kEndToken || int(tokens.size()) >= kMostTextTokens);
            if (!whole) {
                const LanguageModel::Choice& next = choices[tokens.size()];
                if (!tokens.empty()) margins.push_back(next.best - next.second);
                tokens.push_back(next.token);
                model_.write(rows, first, tokens, rounds, margins);
            }
        } else {
            tokens.push_back(start.token);
            model_.write(rows, first, tokens, rounds, margins);
        }
        d_.sync();
        const double t3 = now_ms();

        // 4. Action: the action rows follow the prompt and the text.
        action_.sample(model_, rows + int(tokens.size()), first + int(tokens.size()), steps);
        d_.download(out.actions, action_.noise(), sizeof out.actions);
        const double t4 = now_ms();

        if (q.image_embeddings) d_.download(q.image_embeddings, images_, size_t(kImageRows) * kHidden * 2);
        if (int(tokens.size()) > A2E_MOST_TOKENS) fail("the text has %zu tokens", tokens.size());
        out.token_count = int(tokens.size());
        std::copy(tokens.begin(), tokens.end(), out.tokens);
        out.action_steps = steps;
        out.rounds = int(rounds.size());
        std::copy(rounds.begin(), rounds.end(), out.kept);
        out.closest_margin = *std::min_element(margins.begin(), margins.end());
        out.vision_ms = t1 - t0;
        out.prefill_ms = t2 - t1;
        out.text_ms = t3 - t2;
        out.action_ms = t4 - t3;
        out.total_ms = t4 - t0;
        if (keeping_) {                                                     // the cache rows of the prompt and the text
            state_rows_ = rows + int(tokens.size());
            state_position_ = first;
        }
    }

    struct Frame {
        int camera = 0;
        int pixels = -1;                 // its slot in the pixel pool, until it is embedded
        int embedding = -1;              // its slot in the embedding pool, once it is
        uint64_t inserted = 0;           // insertion order, used for pending-pixel eviction
        uint64_t used = 0;               // last-use order, used for embedding eviction
    };

    void* pixels_of(int slot) { return offset(pixel_pool_, size_t(slot) * kPixelBytes); }
    void* embedding_of(int slot) { return offset(embedding_pool_, size_t(slot) * kEmbeddingBytes); }

    static int first_frame(int camera) {                                    // a camera's oldest frame, in prompt order
        int at = 0;
        for (int c = 0; c < camera; c++) at += kCameras[c].frames;
        return at;
    }
    static int camera_of_frame(int frame) {
        for (int c = 0; c < kCameraCount; c++) {
            if (frame < kCameras[c].frames) return c;
            frame -= kCameras[c].frames;
        }
        fail("a prompt has %d frames", kFrames);
    }

    Frame& held(uint64_t key, int camera) {
        const auto found = frames_.find(key);
        if (found == frames_.end()) fail("the engine does not hold frame %llu: put it first", static_cast<unsigned long long>(key));
        if (found->second.camera != camera) fail("frame %llu was put for camera %d and is used for camera %d", static_cast<unsigned long long>(key), found->second.camera, camera);
        return found->second;
    }

    void forget(uint64_t key) {
        const auto found = frames_.find(key);
        if (found == frames_.end()) return;
        if (found->second.pixels >= 0) free_pixels_.push_back(found->second.pixels);
        if (found->second.embedding >= 0) free_embeddings_.push_back(found->second.embedding);
        frames_.erase(found);
    }

    int embedding_slot() {
        if (free_embeddings_.empty()) {                                     // forget the frame used longest ago
            uint64_t oldest = 0, used = ~0ull;
            for (const auto& [k, f] : frames_)
                if (f.embedding >= 0 && f.used < used) { oldest = k; used = f.used; }
            forget(oldest);
        }
        const int slot = free_embeddings_.back();
        free_embeddings_.pop_back();
        return slot;
    }

    Device d_;
    LmWeights lm_;
    Cache cache_;
    Vision vision_;
    std::unique_ptr<Drafter> drafter_;
    LanguageModel model_;
    Action action_;
    int capacity_ = 0;
    std::unordered_map<uint64_t, Frame> frames_;
    std::vector<int> free_pixels_, free_embeddings_;
    uint64_t clock_ = 0, insert_clock_ = 0;
    void *pixel_pool_, *embedding_pool_, *staging_, *images_, *ids_, *image_row_, *positions_;
    int *h_ids_, *h_image_row_, *h_positions_;
    void* kept_taps_ = nullptr;          // calibration: fp16 [cache rows, taps * hidden]
    bool keeping_ = false;
    int state_rows_ = 0, state_position_ = 0;
};

}   // namespace a2e

// --------------------------------------------------------------------------------------------------------- C API

namespace {

// Fixed-size thread-local buffer so error reporting never allocates (even when handling std::bad_alloc).
thread_local char last_error[1024] = "";

void set_last_error(const char* message) noexcept {
    if (!message) message = "unknown error";
    std::snprintf(last_error, sizeof last_error, "%s", message);
}

// One call at a time. The megakernels keep their launch state once per process and an engine's buffers serve one
// request, so a call waits for the call in progress on another thread, also when the two calls use different engines.
// A call that launches kernels returns when their work is complete, or after the streams are drained if the call fails.
std::mutex calls;

template <class Body>
int guarded(Body body) noexcept {
    try {
        const std::lock_guard<std::mutex> one(calls);
        body();
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return 1;
    } catch (...) {
        set_last_error("unknown exception");
        return 1;
    }
}

}   // namespace

struct a2e_engine {
    std::unique_ptr<a2e::Engine> engine;
};

namespace {

// The engine's CUDA device for the rest of a call, then the calling thread's own current device again. The thread
// that calls may have another device current than the one that created the engine. If selecting the device fails,
// GPU-backed entrypoints fail before mutating engine state; `a2e_destroy` suppresses errors to stay non-throwing.
class OnDevice {
  public:
    explicit OnDevice(const a2e_engine* engine, bool throw_on_error = true) {
        if (!engine) return;
        const cudaError_t get_err = cudaGetDevice(&caller_);
        if (get_err != cudaSuccess) {
            caller_ = -1;
            if (throw_on_error) a2e::check(get_err, "cudaGetDevice");
            return;
        }
        const int device = engine->engine->device();
        if (device == caller_) {
            caller_ = -1;
            return;
        }
        const cudaError_t set_err = cudaSetDevice(device);
        if (set_err != cudaSuccess) {
            caller_ = -1;
            if (throw_on_error) a2e::check(set_err, "cudaSetDevice");
        }
    }
    ~OnDevice() {
        if (caller_ >= 0) cudaSetDevice(caller_);
    }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;

  private:
    int caller_ = -1;
};

}   // namespace

extern "C" {

int a2e_create(const a2e_options* options, a2e_engine** engine) {
    return guarded([&] {
        if (!options || !options->checkpoint_dir || !engine) a2e::fail("a2e_create needs options with a checkpoint_dir");
        auto made = std::make_unique<a2e_engine>();
        made->engine = std::make_unique<a2e::Engine>(*options);
        *engine = made.release();
    });
}

void a2e_destroy(a2e_engine* engine) {
    const std::lock_guard<std::mutex> one(calls);
    const OnDevice on(engine, false);
    delete engine;
}

const char* a2e_last_error(void) { return last_error; }

int a2e_camera_patches(int camera) {
    return camera >= 0 && camera < a2e::config::kCameraCount ? a2e::config::kCameras[camera].patches() : 0;
}

int a2e_camera_size(int camera, int* height, int* width) {
    if (camera < 0 || camera >= a2e::config::kCameraCount || !height || !width) {
        set_last_error("a2e_camera_size needs camera 0 to 5 and non-null height and width");
        return -1;
    }
    *height = a2e::config::kCameras[camera].height * a2e::config::kPatch;
    *width = a2e::config::kCameras[camera].width * a2e::config::kPatch;
    return 0;
}

int a2e_put_frame(a2e_engine* engine, uint64_t key, int camera, const void* patches, int on_device) {
    return guarded([&] {
        if (!engine || !patches) a2e::fail("a2e_put_frame needs an engine and patches");
        const OnDevice on(engine);
        engine->engine->put_frame(key, camera, patches, on_device != 0);
    });
}

int a2e_has_frame(const a2e_engine* engine, uint64_t key) {
    const std::lock_guard<std::mutex> one(calls);
    return engine && engine->engine->has_frame(key) ? 1 : 0;
}

int a2e_drop_frame(a2e_engine* engine, uint64_t key) {
    return guarded([&] {
        if (!engine) a2e::fail("a2e_drop_frame needs an engine");
        const OnDevice on(engine);
        engine->engine->drop_frame(key);
    });
}

int a2e_infer(a2e_engine* engine, const a2e_request* request, a2e_result* result) {
    return guarded([&] {
        if (!engine || !request || !result) a2e::fail("a2e_infer needs an engine, a request and a result");
        const OnDevice on(engine);
        engine->engine->infer(*request, *result);
    });
}

uint64_t a2e_device_bytes(const a2e_engine* engine) {
    const std::lock_guard<std::mutex> one(calls);
    return engine ? engine->engine->device_bytes() : 0;
}

int a2e_keep_states(a2e_engine* engine, int keep) {
    return guarded([&] {
        if (!engine) a2e::fail("a2e_keep_states needs an engine");
        const OnDevice on(engine);
        engine->engine->keep_states(keep != 0);
    });
}

int a2e_states_info(const a2e_engine* engine, a2e_states* states) {
    return guarded([&] {
        if (!engine || !states) a2e::fail("a2e_states_info needs an engine and a2e_states");
        engine->engine->states(*states);
    });
}

int a2e_read_state(a2e_engine* engine, int kind, int index, void* out, uint64_t out_bytes, float* scale) {
    return guarded([&] {
        if (!engine || !out) a2e::fail("a2e_read_state needs an engine and a buffer");
        const OnDevice on(engine);
        engine->engine->read_state(kind, index, out, out_bytes, scale);
    });
}

}   // extern "C"
