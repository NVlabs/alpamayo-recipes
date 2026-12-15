// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The model this engine is built for: Alpamayo 2 Edge, as its checkpoint and the kernels' shapes fix it.
// The megakernels are generated for exactly these sizes; a checkpoint of other sizes needs other kernels.
#pragma once

namespace a2e::config {

// ---- vision encoder
inline constexpr int kPatch = 16;                    // pixels per patch side
inline constexpr int kPatchValues = 3 * kPatch * kPatch;
inline constexpr int kMerge = 2;                     // merge x merge patches become one embedding
inline constexpr int kPositionSide = 16;             // the learned position table is a 16 x 16 grid
inline constexpr int kVisionHeads = 16;
inline constexpr int kVisionTile = 256;              // the vision GEMMs' output tile: matrices are padded to it
inline constexpr int kImageToken = 19;               // prompt rows that hold image embeddings

// The prompt's cameras in order, each with its frames oldest first: the frame's grid in patches, and the frame count.
struct Camera {
    int height, width, frames;
    constexpr int patches() const { return height * width; }
    constexpr int tokens() const { return patches() / (kMerge * kMerge); }
};
inline constexpr Camera kCameras[] = {{14, 26, 3}, {20, 36, 5}, {14, 26, 3}, {14, 26, 3}, {14, 26, 3}, {20, 36, 5}};
inline constexpr int kCameraCount = 6;
inline constexpr int kFrames = 22;                   // frames in a prompt
inline constexpr int kMostFrames = 5;                // of one camera

// ---- language model
inline constexpr int kHidden = 2048;
inline constexpr int kQueryHeads = 16;
inline constexpr int kKvHeads = 8;
inline constexpr int kHeadDim = 128;
inline constexpr float kNormEps = 1e-5f;             // the final norm's
inline constexpr double kRopeTheta = 1e8;
inline constexpr int kRopeHeightPairs = 20;          // frequency pairs that take an image row's height position
inline constexpr int kRopeWidthPairs = 20;           // and its width position; the others take the time position
inline constexpr int kCacheRows = 6656;              // KV cache capacity per layer
inline constexpr double kQkCodeScale = 0.03125;      // Q and K codes are value / this
inline constexpr int kEndToken = 135084;             // ends the reasoning text
inline constexpr int kMostTextTokens = 49;               // of a reasoning text: the prefill's choice, then up to 48 more
inline constexpr int kPrefillRows = 3328;            // the most rows the prefill's attention kernel takes
inline constexpr int kPrefillGroups = 2;             // the prefill runs fc1 and fc2 in this many groups of rows
inline constexpr int kGuessRows = 64;                // rows after the prompt for a guessed text, at most

// ---- drafter
// DFlash2's config.json sets block_size=16. We use 32 rows at inference to reuse the fixed 32-row verify
// and LM head megakernels on DRIVE AGX Thor. The draft megakernels and tools/calibrate.py use the same size.
inline constexpr int kBlock = 32;                    // one anchor token and 31 proposal positions
inline constexpr int kTaps[] = {1, 7, 13, 19, 25};   // language-model layers whose output the drafter reads
inline constexpr int kTapCount = 5;
inline constexpr int kMaskToken = 999;               // fills a block's rows after the last accepted token
inline constexpr int kCandidates = 16;               // head candidates per row
inline constexpr int kQuarters = 4;

// ---- action head
inline constexpr int kTrajectories = 6;              // trajectories sampled per request
inline constexpr int kWaypoints = 64;                // 2-d points per trajectory
inline constexpr int kActionRows = kTrajectories * kWaypoints;
inline constexpr int kEulerSteps = 6;                // of a request that names none; the model's own setting is 10
inline constexpr int kMostEulerSteps = 64;
inline constexpr int kNoiseSeed = 43;                // the default draw, when a request gives neither noise nor a seed
inline constexpr int kFourierFrequencies = 10;
inline constexpr float kFourierLog10MaxFrequency = 2.0f;     // log10(100)
inline constexpr double kActionVScale = 0.0625;      // the unit of the attention's output in V codes

// ---- the checkpoint's files, in its directory
inline constexpr const char* kVisionFile = "vision-fp8.safetensors";
inline constexpr const char* kLmFile = "lm-fp8.safetensors";
inline constexpr const char* kActionFile = "action-fp8.safetensors";
inline constexpr const char* kActionScalesFile = "action-scales.json";
inline constexpr const char* kDrafterFile = "drafter-fp8.safetensors";
inline constexpr const char* kDrafterScalesFile = "drafter-scales.json";

}   // namespace a2e::config
