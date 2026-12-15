/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 */

/* The small operations between the model's kernels: lookups, position tables, the final norm, the solver's noise.
 *
 * The Alpamayo 2 Edge package (NVlabs/alpamayo2-edge) computes these steps with PyTorch on the GPU. Each function here
 * gives the same bits as PyTorch does: the same arithmetic in the same order, one rounding per operation. Like the kernels'
 * launch functions, each enqueues its work on `stream` (a cudaStream_t) and returns 0 or a CUDA error code. */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Up to 64 token ids, passed by value so that a launch needs no upload. */
typedef struct { int32_t id[64]; } glue_tokens;

/* out[r] = images[image_row[r]] if image_row[r] >= 0, else embedding[ids[r]].  fp16 rows of `width`;
 * ids, image_row: int32 [rows] on the device. */
int glue_prompt_embeddings(void* out, const void* embedding, const void* ids, const void* image_row, const void* images,
                           int rows, int width, void* stream);

/* out[r] = fp16(embedding[tokens.id[r]] + 0) for r < rows: the lookup, with the add of a zero residual. */
int glue_token_embeddings(void* out, const void* embedding, glue_tokens tokens, int rows, int width, void* stream);

/* Same lookup for a verify block: row 0 takes `anchor`, rows 1..rows-1 take device `proposed[r - 1]`. */
int glue_token_embeddings_draft(void* out, const void* embedding, int anchor, const void* proposed, int rows, int width, void* stream);

/* Patches as the image processor makes them (fp32 [patches, 16, 16, 3]) -> as the vision kernels take them
 * (fp16 [patches, 3, 16, 16]), through bfloat16 as the model casts its input. */
int glue_patch_pixels(void* pixels, const void* values, int patches, void* stream);

/* The language model's position table, `cos | sin` of position * theta^(-2 j / dim) in fp64, stored fp32.
 * Rows first, first + 1, ...: out [rows, dim], or [dim, rows] when `transposed`. */
int glue_position_rows(void* out, int first, int rows, double theta, int dim, int transposed, void* stream);

/* Lookup variant of glue_position_rows reading from a precomputed table [table_rows, dim]. */
int glue_position_rows_lookup(void* out, const void* table, int first, int rows, int dim, int transposed, void* stream);

/* The same for prompt rows with (time, height, width) positions: int32 [3, rows] on the device. Frequency pair j takes
 * the height position if j % 3 == 1 and j < 3 * height_pairs, the width position if j % 3 == 2 and
 * j < 3 * width_pairs, else the time position. */
int glue_position_prompt(void* out, const void* positions, int rows, double theta, int dim, int height_pairs, int width_pairs,
                         void* stream);

/* Lookup variant of glue_position_prompt reading from a precomputed table [table_rows, dim]. */
int glue_position_prompt_lookup(void* out, const void* table, int table_rows, const void* positions, int rows, int dim,
                                int height_pairs, int width_pairs, void* stream);

/* The final RMSNorm and the head's input codes of `rows` rows of `width`:
 *   x = h * rsqrt(mean(h^2) + eps);  x = fp16(fp16(x) * weight);  out = E4M3(clamp(x * inverse_scale, -448, 448))
 * h is fp32 or, with `half_input`, fp16. `lanes` (32, 64, 128, 256 or 512) is the width of PyTorch's summation
 * tree for this many rows: see `glue_mean_lanes`. */
int glue_head_codes(void* out, const void* hidden, int half_input, const void* weight, float eps, float inverse_scale,
                    int rows, int width, int lanes, void* stream);

/* For each of `rows` rows of fp32 logits (`pitch` values apart, `count` of them live): the largest logit, the second
 * largest, and the largest's index (the smallest index among equals). out: {float best, float second, int32 index,
 * int32 0} per row. */
int glue_best_logits(void* out, const void* logits, int rows, int count, int pitch, void* stream);

/* Reduces block_head's u64[sms, rows, candidates] keys to {float best, float second, int32 index, int32 0}[rows]. */
int glue_reduce_block_top(void* out, const void* keys, int sms, int rows, int candidates, void* stream);

/* Standard normal noise, fp32 [count]: element i is the first normal of the Philox4x32-10 stream (seed, sequence i),
 * by the Box-Muller transform. */
int glue_noise(void* out, uint64_t seed, int count, void* stream);

/* The Euler solver's constants. frequency[j] = 10^(j * log10(max_frequency) / (frequencies - 1));
 * two_pi_f [frequencies] = frequency * 2 pi;
 * features [steps, 2 * frequencies] = sqrt(2) * (sin | cos)(times[s] * frequency * 2 pi).
 * times: fp32 [steps] on the device. frequencies is 2 to 64; other counts return an error. */
int glue_solver_features(void* two_pi_f, void* features, const void* times, int steps, int frequencies, float log10_max_frequency,
                         void* stream);

/* *target = value (an int32 on the device). */
int glue_set_int(void* target, int32_t value, void* stream);

/* target[i] = values.id[i] for i < count (int32 on the device). */
int glue_set_ints(void* target, glue_tokens values, int count, void* stream);

/* Loads the kernels of these functions into the current CUDA context, as kernels.h's load_ functions do. */
int glue_load(void);

#ifdef __cplusplus
}

/* The lanes of PyTorch's summation tree for a mean over `width` values of each of `rows` rows. */
inline int glue_mean_lanes(int rows) {
    int height = 1;
    while (height * 2 <= rows && height < 16) height *= 2;
    return 512 / height;
}
#endif
