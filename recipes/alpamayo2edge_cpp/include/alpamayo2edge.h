/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 */

/* C API of the Alpamayo 2 Edge inference engine for DRIVE AGX Thor.
 *
 * A request contains the prompt token IDs, in which image rows are marked with the image token, and the keys of the
 * 22 camera frames of the prompt. The result contains the reasoning tokens and six trajectories as actions.
 *
 *   a2e_engine* engine;
 *   a2e_options options = {"<checkpoint directory>", 0};
 *   if (a2e_create(&options, &engine)) { puts(a2e_last_error()); ... }
 *   a2e_put_frame(engine, key, camera, patches, 0);        // Once per new frame.
 *   a2e_infer(engine, &request, &result);
 *   a2e_destroy(engine);
 *
 * a2e_create, a2e_put_frame, a2e_drop_frame, and a2e_infer return 0 on success. On failure, a2e_last_error() returns
 * the error message for the calling thread.
 *
 * The library runs one call at a time. A call from another thread waits until the call in progress returns, also if
 * the two calls use different engines. An engine runs on the CUDA device that is current for the thread that calls
 * a2e_create, and all engines of a process run on that device. A later call on the engine runs on that device
 * whatever device is current for its thread, and leaves the thread's current device as it was. Use one engine per
 * process and GPU. */
#ifndef ALPAMAYO2EDGE_H
#define ALPAMAYO2EDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    A2E_CAMERAS = 6,            /* Cameras in a prompt, numbered 0 to 5 in prompt order: cross left, front wide, cross
                                   right, rear left, rear right, front tele. The model numbers them 0, 1, 2, 3, 5, 6. */
    A2E_FRAMES = 22,            /* Frames in a prompt: 3 each for cameras 0, 2, 3, 4 and 5 each for cameras 1, 5. */
    A2E_PATCH_VALUES = 768,     /* Values per patch: 16 x 16 pixels x 3 channels. */
    A2E_TRAJECTORIES = 6,
    A2E_WAYPOINTS = 64,
    A2E_ACTION_STEPS = 6,       /* Euler steps of the action head when a request does not set them. */
    A2E_MOST_TOKENS = 64,       /* Size of the token buffer. A reasoning text has at most 49 tokens. */
    A2E_EMBEDDING_WIDTH = 2048
};

typedef struct a2e_engine a2e_engine;

typedef struct {
    const char* checkpoint_dir; /* Directory with vision-fp8.safetensors, lm-fp8.safetensors, action-fp8.safetensors,
                                   and action-scales.json, plus optional drafter-fp8.safetensors and
                                   drafter-scales.json for speculative decoding (greedy decoding when both are absent). */
    int frame_capacity;         /* Number of frames whose embeddings are kept between requests. 0 selects 512. */
} a2e_options;

/* Loads the checkpoint and allocates the core GPU buffers (including the default 6-step Euler solver). This takes a
 * few seconds, and no code is compiled at run time. Additional GPU buffers are allocated on first use for requests
 * with a non-default `action_steps` count (one solver buffer per distinct step count) and on the first call to
 * `a2e_keep_states(engine, 1)` (about 70 MB), so the post-creation value of `a2e_device_bytes` is not an upper bound
 * on later GPU memory use. */
int a2e_create(const a2e_options* options, a2e_engine** engine);
/* Releases the engine and its GPU memory. */
void a2e_destroy(a2e_engine* engine);
/* Returns the message of the last failed call on the calling thread. */
const char* a2e_last_error(void);

/* Returns the number of patches per frame of a camera (0 to 5, prompt order): 364 for cameras 0, 2, 3, 4 and 720 for
 * cameras 1, 5. */
int a2e_camera_patches(int camera);
/* Writes the height and width in pixels of a frame of a camera, as the engine takes it: 224 x 416 for cameras
 * 0, 2, 3, 4 and 320 x 576 for cameras 1, 5. The patches of a frame are 16 x 16 pixels. Returns 0, or -1 for a camera
 * that does not exist. */
int a2e_camera_size(int camera, int* height, int* width);

/* Adds a camera frame under a key chosen by the caller. `patches` points to float32
 * [a2e_camera_patches(camera), 768] with the normalized patches from the image processor. Each patch is stored
 * row-major with the channel last. The data is in host memory when `on_device` is 0, or in CUDA device memory on
 * the engine's CUDA device (or CUDA managed memory accessible on that device) when `on_device` is not 0. The engine
 * encodes the frame in the first request that references it and keeps the embedding, so each frame is added once.
 * Adding a key that the engine already holds has no effect. The engine holds the patches of at most 64 frames that
 * it has not encoded yet. Adding a further frame removes the oldest of them (in insertion order), and a request that
 * references a removed frame fails. */
int a2e_put_frame(a2e_engine* engine, uint64_t key, int camera, const void* patches, int on_device);
/* Returns 1 if the engine holds the frame and 0 otherwise. */
int a2e_has_frame(const a2e_engine* engine, uint64_t key);
/* Removes a frame from the engine. */
int a2e_drop_frame(a2e_engine* engine, uint64_t key);

typedef struct {
    const int64_t* input_ids;   /* Prompt token IDs [rows]. Image rows contain the image token (19). */
    int rows;
    const uint64_t* frames;     /* Keys of the 22 frames in prompt order: camera by camera, oldest frame first. */
    const float* noise;         /* Starting noise of the trajectories [6 * 64 * 2], or NULL. */
    int has_noise_seed;         /* If `noise` is NULL: nonzero draws the noise from `noise_seed`, 0 uses a fixed
                                   default noise. */
    uint64_t noise_seed;
    const int32_t* guess;       /* Tokens that the text is expected to match, for example the text of the previous
                                   request, or NULL. The engine verifies them during prefill. Tokens that match need
                                   no further pass. */
    int guess_tokens;
    uint16_t* image_embeddings; /* NULL, or a buffer that receives the image rows of the prompt as fp16
                                   [image rows, 2048]. */
    int action_steps;           /* Euler steps of the action head, 1 to 64. 0 selects A2E_ACTION_STEPS. The model's
                                   own setting is 10: fewer steps are faster and slightly less accurate. */
} a2e_request;

typedef struct {
    int32_t tokens[A2E_MOST_TOKENS];    /* Reasoning tokens, including the end token (135084) if it was reached. */
    int token_count;
    float actions[A2E_TRAJECTORIES * A2E_WAYPOINTS * 2];   /* [trajectory, waypoint, 2] */
    int rounds;                         /* Number of draft-and-verify rounds for the text. */
    int kept[A2E_MOST_TOKENS];          /* Number of drafted tokens kept in each round. */
    int vision_passes;                  /* Number of vision encoder passes. 0 if all frames were already encoded. */
    int guess_kept;                     /* Number of guessed tokens kept, or -1 without a guess. */
    float closest_margin;               /* Smallest logit gap between a selected token and the runner-up. */
    double vision_ms, prefill_ms, text_ms, action_ms, total_ms;   /* Stage times and total time in milliseconds. */
    int action_steps;                   /* Euler steps the action head took. */
} a2e_result;

/* Runs one request. */
int a2e_infer(a2e_engine* engine, const a2e_request* request, a2e_result* result);

/* Returns the GPU memory allocated by the engine, in bytes. */
uint64_t a2e_device_bytes(const a2e_engine* engine);

/* Calibration. tools/calibrate.py measures the activation ranges in action-scales.json and drafter-scales.json from
 * the states of the language model. These functions are not needed to run the model. They return 0 on success. */

typedef struct {
    int rows;                   /* Cache rows of the last request: the prompt rows, then one row per text token.
                                   0 if the engine holds no states. */
    int text_position;          /* Position of the first text token. Each text row and action row adds 1. */
    int layers;                 /* Layers of the language model. */
    int kv_heads, head_dim;     /* Shape of the keys and values of one cache row. */
    int taps;                   /* Number of layers whose output the drafter reads. */
    int hidden;                 /* Width of the language model. */
} a2e_states;

enum {
    A2E_STATE_KEYS = 0,         /* Layer `index`: keys after RoPE, E4M3 [kv_heads, rows, head_dim]. */
    A2E_STATE_VALUES = 1,       /* Layer `index`: values, E4M3 [kv_heads, rows, head_dim]. */
    A2E_STATE_TAPS = 2          /* Outputs of the tapped layers, fp16 [rows - 1, taps * hidden]. `index` is ignored. The
                                   row of the last text token is not included. */
};

/* Keeps the states of each following request if `keep` is not 0. This allocates 70 MB of GPU memory once. */
int a2e_keep_states(a2e_engine* engine, int keep);
/* Describes the states of the last request. */
int a2e_states_info(const a2e_engine* engine, a2e_states* states);
/* Copies one state of the last request to `out`, which holds `out_bytes` bytes. `scale` receives the value of one
 * code unit: a key or value is its E4M3 code times `*scale`. It is 1 for the tapped states. */
int a2e_read_state(a2e_engine* engine, int kind, int index, void* out, uint64_t out_bytes, float* scale);

#ifdef __cplusplus
}
#endif

#endif
