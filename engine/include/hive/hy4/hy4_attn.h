// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Hy4 Flash attention kernels:
//   1. Compressed Lightning Indexer (4:1 FP32 gated softmax pooling + group M-RoPE + top-511 complete groups + own group -> <=2048 tokens)
//   2. Absorbed Gated MLA with Learnable Attention Sinks for both Sparse (32 heads, indexed) and SWA (64 heads, 512-window ring)
//   3. DFly2 draft attention reusing target sparse KV cache + top-2048 indices + 6 causal draft rows.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

#include "hive/common.h"
#include "hive/hy4/hy4_model.h"
#include "hive/hy4/hy4_kv_fmt.h"

namespace hive::hy4 {

// ---- Compressed Indexer (12 sparse layers) ----
// Pool complete groups from the BF16 token ring plus the current chunk.
// ring_cap == 0 selects a linear BF16 token cache (reference/testing).
// Packed output rows use hy4_idx_grp_row_bytes(kv_fmt). Pool before updating the ring:
//   FP32 `values = tok_k @ kv_proj^T`, `gates = tok_k @ kg_proj^T + ape`, `pooled = sum_r softmax(gates)[r] * values[r]`,
//   `key_norm(pooled)` -> apply trailing-64 M-RoPE using `pos_3d[g * 4]` -> BF16 rounding -> optional compression into `grp_k_cache[g]`.
void hy4_indexer_pool_groups(const bf16* tok_k_cache, const Hy4IndexerWeights& w, const int32_t* pos_3d_cache,
                             int g_start, int g_end, float rms_eps, float rope_theta,
                             int sec0, int sec1, int sec2, void* grp_k_cache, cudaStream_t st,
                             const float2* coefficients = nullptr, int coeff_group0 = 0,
                             const bf16* cur_tok_k = nullptr, int cur_pos0 = 0, int cur_len = 0, int ring_cap = 0,
                             Hy4KvFmt kv_fmt = Hy4KvFmt::BF16);
// Store only the final min(M, ring_cap) normalized rows, after pooling.
void hy4_indexer_write_ring(const bf16* cur_tok_k, bf16* ring_tok_k, int M, int pos0, int ring_cap, cudaStream_t st);

// Score `M` queries (`q_rot [M, 16, 128]` BF16, `head_w [M, 16]` BF16) against complete groups [0, num_groups) in `grp_k_cache`:
//   For each query row `m` at token slot `q_slots[m]` (group `qg = q_slots[m] / 4`):
//     scores[g] = sum_h (head_w[m,h] / sqrt(16*128)) * relu(dot(q_rot[m,h], grp_k_cache[g]))  for g < qg, else -inf.
//   Selects top `min(group_topk - 1, qg)` complete groups + `qg`, expands to token slots (`<= 2048`, clamped to valid `<= q_slots[m]`),
//   writes valid token indices to `topk_idx [M, 2048]` (padded with -1), and writes valid count per row to `topk_cnt [M]`.
//   When `max_kv_len <= index_topk`, callers may skip scoring and run dense causal attention directly.
void hy4_indexer_score_select(const bf16* q_rot, const bf16* head_w, const void* grp_k_cache,
                              const int32_t* q_slots_d, int M, int num_groups, int group_topk, int index_topk,
                              float* scores_scratch_d, int32_t* topk_idx_d, int32_t* topk_cnt_d, cudaStream_t st, Hy4KvFmt kv_fmt = Hy4KvFmt::BF16);
// Explicit score-only A/B entry point; both paths preserve the FP32 operation order.
void hy4_indexer_scores(const bf16* q_rot, const bf16* head_w, const void* grp_k_cache,
                        const int32_t* q_slots_d, int M, int num_groups, float* scores_scratch_d,
                        bool optimized, cudaStream_t st, Hy4KvFmt kv_fmt = Hy4KvFmt::BF16);

// Tensor-core scores (HIVE_HY4_INDEXER_TC): the same keys and products, FP32 accumulation in tensor-core order — scores agree
// with hy4_indexer_scores to rounding, not bitwise.
void hy4_indexer_scores_tc(const bf16* q_rot, const bf16* head_w, const void* grp_k_cache,
                           const int32_t* q_slots_d, int M, int num_groups, float* scores_scratch_d,
                           cudaStream_t st, Hy4KvFmt kv_fmt = Hy4KvFmt::BF16);

// The selection half of hy4_indexer_score_select on a prepared score matrix [M, num_groups].
void hy4_indexer_select_only(const float* scores_d, const int32_t* q_slots_d, int M, int num_groups, int group_topk,
                             int index_topk, int32_t* topk_idx_d, int32_t* topk_cnt_d, cudaStream_t st);

// ---- Absorbed Gated MLA with Learnable Sinks ----
// Single-sequence prefill or decode/verify (contiguous rows `m = 0..M-1` at sequence slots `pos0 + m`):
//   `q_abs`: BF16 [M, n_heads, 512]   (computed as `q_nope @ w_uk` per head)
//   `q_pe`:  BF16 [M, n_heads, 64]    (M-RoPE rotated)
//   `kv_c`:  kv_cap rows of hy4_kv_c_row_bytes(kv_fmt) (sequence latent cache)
//   `k_pe`:  BF16 [kv_cap, 64]        (sequence KV rotary key cache)
//   `sinks`: F32  [n_heads]
//   `topk_idx`: optional int32 [M, index_topk] (-1 terminated/padded); if nullptr, attends densely to `[0 .. pos0 + m]`.
//   `o_lat`: BF16 [M, n_heads, 512]   (caller multiplies by `w_uv^T` -> [M, n_heads, 256]).
void hy4_mla_sparse_attn(const bf16* q_abs, const bf16* q_pe, const void* kv_c, const bf16* k_pe,
                         const float* sinks, const int32_t* topk_idx, int index_topk,
                         int M, int pos0, int n_heads, float scale, bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt = Hy4KvFmt::BF16);
// Explicit A/B entry points, independent of HIVE_HY4_FLASH_ATTN.
void hy4_mla_sparse_attn_reference(const bf16* q_abs, const bf16* q_pe, const void* kv_c, const bf16* k_pe,
                                   const float* sinks, const int32_t* topk_idx, int index_topk,
                                   int M, int pos0, int n_heads, float scale, bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt = Hy4KvFmt::BF16);
void hy4_mla_sparse_flash(const bf16* q_abs, const bf16* q_pe, const void* kv_c, const bf16* k_pe,
                           const float* sinks, const int32_t* topk_idx, int index_topk,
                           int M, int pos0, int n_heads, float scale, bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt = Hy4KvFmt::BF16);

// Batched decode (M sequences, 1 query row per sequence, different KV pointers & sequence lengths):
//   `kv_c_ptrs[m]`, `k_pe_ptrs[m]` point to sequence `m`'s cache; `seq_pos[m]` is the query's slot index.
//   `topk_idx` is `[M, index_topk]` (`topk_used[m] == 1` uses `topk_idx[m]`, `0` attends densely to `[0..seq_pos[m]]`).
void hy4_mla_sparse_decode_batch(const bf16* q_abs, const bf16* q_pe, const void* const* kv_c_ptrs_d, const bf16* const* k_pe_ptrs_d,
                                 const int32_t* seq_pos_d, const uint8_t* topk_used_d, const int32_t* topk_idx_d, int index_topk,
                                 const float* sinks, int M, int n_heads, float scale, bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt = Hy4KvFmt::BF16);

// SWA Gated MLA on ring buffer (`ring_cap = 528`, window = 512):
//   History slots `s < pos0` live in `ring_kv_c[s % ring_cap]`; current-chunk slots `s >= pos0` are read
//   directly from `cur_kv_c[s - pos0]` / `cur_k_pe[s - pos0]` when non-null (allowing prefill chunks M > ring_cap
//   without overwriting earlier keys in the ring before attention runs).
void hy4_mla_swa_attn(const bf16* q_abs, const bf16* q_pe, const bf16* ring_kv_c, const bf16* ring_k_pe,
                      const float* sinks, int M, int pos0, int ring_cap, int window, int n_heads, float scale,
                      bf16* o_lat, cudaStream_t st,
                      const bf16* cur_kv_c = nullptr, const bf16* cur_k_pe = nullptr);
void hy4_mla_swa_attn_reference(const bf16* q_abs, const bf16* q_pe, const bf16* ring_kv_c, const bf16* ring_k_pe,
                                const float* sinks, int M, int pos0, int ring_cap, int window, int n_heads, float scale,
                                bf16* o_lat, cudaStream_t st,
                                const bf16* cur_kv_c = nullptr, const bf16* cur_k_pe = nullptr);
void hy4_mla_swa_flash(const bf16* q_abs, const bf16* q_pe, const bf16* ring_kv_c, const bf16* ring_k_pe,
                        const float* sinks, int M, int pos0, int ring_cap, int window, int n_heads, float scale,
                        bf16* o_lat, cudaStream_t st,
                        const bf16* cur_kv_c = nullptr, const bf16* cur_k_pe = nullptr);

// Explicit A/B entry point for contiguous 512-token SWA prefill. The caller's
// scale is 1/sqrt(qk_head), not 1/sqrt(512+64). Does not update the ring.
void hy4_mla_swa_prefill_tc(const bf16* q_abs, const bf16* q_pe, const bf16* ring_kv_c, const bf16* ring_k_pe,
                            const float* sinks, int M, int pos0, int ring_cap, int n_heads, float scale,
                            bf16* o_lat, cudaStream_t st, const bf16* cur_kv_c, const bf16* cur_k_pe);

// Batched SWA decode (M sequences, 1 row per sequence):
void hy4_mla_swa_decode_batch(const bf16* q_abs, const bf16* q_pe, const void* const* ring_kv_c_ptrs_d,
                              const bf16* const* ring_k_pe_ptrs_d, const int32_t* seq_pos_d,
                              const float* sinks, int M, int ring_cap, int window, int n_heads, float scale,
                              bf16* o_lat, cudaStream_t st);

// Write KV rows [M] into linear cache at [pos0 .. pos0+M-1] or ring cache at [(pos0+m) % ring_cap] or per-seq batch ptrs.
void hy4_kv_write_linear(const bf16* kv_c_in, const bf16* k_pe_in, void* kv_c_cache, bf16* k_pe_cache, int M, int pos0, cudaStream_t st, Hy4KvFmt kv_fmt = Hy4KvFmt::BF16);
void hy4_kv_write_ring(const bf16* kv_c_in, const bf16* k_pe_in, bf16* ring_kv_c, bf16* ring_k_pe, int M, int pos0, int ring_cap, cudaStream_t st);
void hy4_kv_write_batch(const bf16* kv_c_in, const bf16* k_pe_in, void* const* kv_c_ptrs_d, bf16* const* k_pe_ptrs_d,
                        const int32_t* seq_pos_d, int M, int ring_cap_or_0, cudaStream_t st, Hy4KvFmt kv_fmt = Hy4KvFmt::BF16);

// ---- Lossless Tree Speculative Verification MLA Attention & Compaction (`B <= 64` tree nodes) ----
// Tree SWA MLA: query `q` at logical slot `pos0 + tree_depth_d[q]` attends to history `[max(0, slot - window + 1) .. pos0 - 1]`
// in `ring_kv_c/ring_k_pe` PLUS in-tree ancestors `j in [0..q]` with `(tree_anc_mask_d[q] >> j) & 1` in `tree_kv_c/tree_k_pe`.
void hy4_mla_swa_tree_attn(const bf16* q_abs, const bf16* q_pe,
                           const bf16* ring_kv_c, const bf16* ring_k_pe,
                           const bf16* tree_kv_c, const bf16* tree_k_pe,
                           const int16_t* tree_depth_d, const uint64_t* tree_anc_mask_d,
                           const float* sinks, int B, int pos0, int ring_cap, int window,
                           int n_heads, float scale, bf16* o_lat, cudaStream_t st);
// CUDA-Graph-safe SWA tree attention reading `ring_kv_c = ring_kv_c_ptrs_d[0]`, `ring_k_pe = ring_k_pe_ptrs_d[0]`,
// and `pos0 = pos0_d[0]` directly from device memory.
void hy4_mla_swa_tree_attn_graphed(const bf16* q_abs, const bf16* q_pe,
                                   const void* const* ring_kv_c_ptrs_d, const bf16* const* ring_k_pe_ptrs_d,
                                   const bf16* tree_kv_c, const bf16* tree_k_pe,
                                   const int32_t* pos0_d,
                                   const int16_t* tree_depth_d, const uint64_t* tree_anc_mask_d,
                                   const float* sinks, int B, int ring_cap, int window,
                                   int n_heads, float scale, bf16* o_lat, cudaStream_t st);

// Tree Sparse MLA: query `q` attends to history `< pos0` (either dense `[0 .. pos0 - 1]` when `topk_idx == nullptr`,
// or indexer-selected slots `< hist_grouped_end` from `topk_idx[q]` plus unpooled tail `[hist_grouped_end .. pos0 - 1]`)
// PLUS in-tree ancestors `j in [0..q]` with `(tree_anc_mask_d[q] >> j) & 1` in BF16 `tree_kv_c/tree_k_pe`.
void hy4_mla_sparse_tree_attn(const bf16* q_abs, const bf16* q_pe,
                              const void* hist_kv_c, const bf16* hist_k_pe,
                              const bf16* tree_kv_c, const bf16* tree_k_pe,
                              const int16_t* tree_depth_d, const uint64_t* tree_anc_mask_d,
                              const float* sinks, const int32_t* topk_idx, int index_topk,
                              int hist_grouped_end, int B, int pos0, int n_heads, float scale,
                              bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt = Hy4KvFmt::BF16);

// Gather `K` accepted tree rows (`dst[k, D] = src[acc_nodes_d[k], D]`, `D` divisible by 8 BF16s).
void hy4_tree_gather_bf16(const bf16* src, const int16_t* acc_nodes_d, int K, int D, bf16* dst, cudaStream_t st);

// DFly2 draft attention (B=1, Q=6 rows: attends over target history `hist_idx[0..hist_n-1]` in `tgt_kv_c/k_pe`
// PLUS causal draft rows `0..q` in `draft_kv_c/k_pe [Q, 512/64]`, with learnable sinks).
void hy4_dfly_mla_attn(const bf16* q_abs, const bf16* q_pe,
                       const void* tgt_kv_c, const bf16* tgt_k_pe,
                       const int32_t* hist_idx, int hist_n, bool dense_hist,
                       const bf16* draft_kv_c, const bf16* draft_k_pe,
                       const float* sinks, int Q, int n_heads, float scale, bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt = Hy4KvFmt::BF16);

// Batched DFly2 draft attention (`S` sequences x `Q` rows packed contiguously as `[S*Q, ...]`).
int hy4_dfly_mla_splits(int S, int Q, int n_heads, int max_hist_n);
void hy4_dfly_mla_attn_batch_splits(const bf16* q_abs, const bf16* q_pe,
                                    const void* const* tgt_kv_c_ptrs_d, const bf16* const* tgt_k_pe_ptrs_d,
                                    const int32_t* const* hist_idx_ptrs_d, const int32_t* hist_n_d,
                                    const uint8_t* dense_hist_d, int n_splits,
                                    const bf16* draft_kv_c, const bf16* draft_k_pe,
                                    const float* sinks, int S, int Q, int n_heads, float scale, bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt = Hy4KvFmt::BF16);
void hy4_dfly_mla_attn_batch(const bf16* q_abs, const bf16* q_pe,
                             const void* const* tgt_kv_c_ptrs_d, const bf16* const* tgt_k_pe_ptrs_d,
                             const int32_t* const* hist_idx_ptrs_d, const int32_t* hist_n_d,
                             const uint8_t* dense_hist_d, int max_hist_n,
                             const bf16* draft_kv_c, const bf16* draft_k_pe,
                             const float* sinks, int S, int Q, int n_heads, float scale, bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt = Hy4KvFmt::BF16);

}  // namespace hive::hy4
