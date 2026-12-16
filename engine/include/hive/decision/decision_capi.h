// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// C ABI of libhive_decision.so: Gemma 4 NVFP4 System One decision engine (prefill-only, block/branch attention, vision tower, readout).
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hive_decision_engine hive_decision_engine;

// One image embedded into a decision forward pass (valid non-padding 16x16 RGB patches only, values in [0, 1]).
typedef struct hive_decision_image {
  int32_t token_row;          // first soft-token row inside the token sequence (contiguous soft_tokens rows)
  int32_t soft_tokens;        // pooled soft tokens produced by this image (num_patches / (pool * pool))
  int32_t num_patches;        // valid patch count (= soft_tokens * pool * pool)
  int32_t grid_w;             // patch grid width (max_x + 1)
  const float* pixel_values;  // host fp32 [num_patches, 3 * patch_size * patch_size] in [0, 1]
  const int32_t* pos_xy;      // host int32 [num_patches, 2] = (x, y) patch coordinates
} hive_decision_image;

// Create a decision engine from a checkpoint directory (config.json, decision_config.json, model*.safetensors, readout.safetensors).
// max_tokens: upper bound on total tokens per forward pass (default 16384 if <= 0).
// vram_limit_mb: optional startup VRAM budget check in MiB (0 = no explicit cap).
// device: CUDA device index (default 0).
hive_decision_engine* hive_decision_create(const char* model_dir, int32_t max_tokens, int32_t vram_limit_mb, int32_t device,
                                           char* err, int32_t err_len);

void hive_decision_destroy(hive_decision_engine* e);
const char* hive_decision_error(hive_decision_engine* e);

// Write a JSON object describing model dimensions, VRAM usage, attention mode, and capabilities into buf.
// Returns the byte length (or required length if buf == NULL || len <= 0), or -1 on error.
int32_t hive_decision_info(hive_decision_engine* e, char* buf, int32_t len);

// Run one decision forward pass over a single packed request (shared block segment 0 + optional branches 1..B).
// ids:        host int32 [n_tokens] token IDs
// positions:  host int32 [n_tokens] rotary positions (branches restart at shared_len)
// segments:   host int16 [n_tokens] segment IDs (0 = shared, 1..B = branches, non-decreasing)
// markers:    host int32 [n_markers] readout marker row indices (ascending; each branch's last token)
// images:     optional host array [n_images] of images placed at soft-token spans inside ids
// logits_out: host fp32 [n_markers, num_codes] soft-capped code logits
// Returns n_markers on success, -1 on error.
int32_t hive_decision_forward(hive_decision_engine* e,
                              const int32_t* ids, const int32_t* positions, const int16_t* segments, int32_t n_tokens,
                              const int32_t* markers, int32_t n_markers,
                              const hive_decision_image* images, int32_t n_images,
                              float* logits_out);

#ifdef __cplusplus
}
#endif
