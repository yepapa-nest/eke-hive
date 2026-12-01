// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#pragma once
#include "hive/common.h"

namespace hive::glm {
// Vectorized W8A16 GEMV: weights stay E4M3 [N,K] + UE8M0 [N,K/32]; BF16 activations are never quantized.
// Exactly one of y / yf is non-null. Optional rows[N] selects weight rows in place. M <= 16, K % 32 == 0.
// Weights must be 16-byte aligned; arbitrary element strides for activations and output are supported.
void mxfp8_gemv(const uint8_t* w, const uint8_t* s, int N, int K, const bf16* x, int ldx, int M,
                 bf16* y, float* yf, int ldy, cudaStream_t st, const int32_t* rows = nullptr);
// Temporary row tile [N,K] for prefill cuBLAS; caller can offset w/s to keep scratch bounded.
void mxfp8_dequant(const uint8_t* w, const uint8_t* s, int N, int K, bf16* out, cudaStream_t st);
}  // namespace hive::glm
