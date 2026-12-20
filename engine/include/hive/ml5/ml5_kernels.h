// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// CUDA kernels for Mistral Large 5 (wide residual, clamped ReLU^2, sigmoid-bias router, linear helper,
// GDP Gated DeltaProduct linear attention, and DSA sparse MQA with FP8 KV & lightning indexer).
#pragma once
#include <cstdint>

#include "hive/common.h"
#include "hive/ml5/ml5_model.h"

namespace hive::ml5 {

// ---- Wide residual & activations (ml5_kernels.cu) -------------------------------------------------

// Initialize 3-stream wide residual by repeating x [M, D] across S streams -> streams [M, S, D] (BF16).
void ml5_wide_init(const bf16* x, bf16* streams, int M, int D, int S, cudaStream_t st);

// Fused Block-0 wide residual init + 1 or 2 RMSNorm reads directly from x [M, D] (skips 2 global reads of streams).
void ml5_wide_init_read_rmsnorm(const bf16* x, bf16* streams,
                                const float* read_logit1, const bf16* w_norm1, bf16* out1,
                                const float* read_logit2, const bf16* w_norm2, bf16* out2,
                                float eps, int M, int D, int S, cudaStream_t st);

// Read wide residual streams [M, S, D] with sigmoid(read_logit[s]) and apply RMSNorm(w, eps) -> out [M, D].
void ml5_wide_read_rmsnorm(const bf16* streams, const float* read_logit, const bf16* w_norm, float eps,
                           int M, int D, int S, bf16* out, cudaStream_t st);

// In-place update of wide residual streams [M, S, D]:
//   streams[m, s, d] = streams[m, s, d] * (1 - max_forget * sigmoid(-retention_logit[s]))
//                    + (update[m, d] + extra_update[m, d]) * (2 * sigmoid(write_logit[s]))
void ml5_wide_write(bf16* streams, const bf16* update, const bf16* extra_update,
                    const float* write_logit, const float* retention_logit, float max_forget,
                    int M, int D, int S, cudaStream_t st);

// Fused wide residual write + 1 or 2 RMSNorm reads in a single pass over streams [M, S, D].
// Updates streams in place, then writes out1 = RMSNorm(read1(streams), w_norm1) and (if out2 != nullptr)
// out2 = RMSNorm(read2(streams), w_norm2) without re-reading streams from global memory.
void ml5_wide_write_read_rmsnorm(bf16* streams, const bf16* update, const bf16* extra_update,
                                 const float* write_logit, const float* retention_logit, float max_forget,
                                 const float* read_logit1, const bf16* w_norm1, bf16* out1,
                                 const float* read_logit2, const bf16* w_norm2, bf16* out2,
                                 float eps, int M, int D, int S, cudaStream_t st);

// LayerNorm with weight and bias (FP32 compute, BF16 output): used by DSA indexer q_input_norm / k_norm.
void ml5_layernorm(const bf16* x, const bf16* w, const bf16* b, float eps, int M, int D, bf16* out, cudaStream_t st);

// Clamped squared-ReLU: y = bf16(relu(bf16(scale * tanh(x / scale)))^2).
void ml5_clamped_relu2(const bf16* x, bf16* out, int64_t numel, float scale, cudaStream_t st);

// Fused clamped squared-ReLU + 32-element MXFP8 (E4M3 + UE8M0) quantization for routed experts w2 input.
void ml5_clamped_relu2_quant_fp8(const bf16* x, uint8_t* yq, uint8_t* ys, int M, int I, float scale, cudaStream_t st);

// Router matmul: FP32 weights fallback or native BF16 weights via SM120 Tensor Core (fn_gemv_tc / cuBLAS, FP32 out).
void ml5_router_gemm_f32(const bf16* x, const float* gate_w, int M, int E, int D, float* logits_f32, cudaStream_t st,
                         float* x_f32_scratch = nullptr);
void ml5_router_gemm_bf16_f32(const bf16* x, const bf16* gate_w_bf16, int M, int E, int D,
                              float* logits_f32, cudaStream_t st);

// Sigmoid router with load-balancing bias in either logit space (Flash) or score space (Nano).
// logits [M, E] (FP32), bias [E] (FP32, nullable) -> topk_ids [M, K] (int32), topk_w [M, K] (FP32).
void ml5_router_sigmoid_topk(const float* logits, const float* bias, int M, int E, int K,
                             float routed_scale, bool bias_on_logits,
                             int32_t* topk_ids, float* topk_w, cudaStream_t st);

// Fused stacked BF16 [gate; down_proj] GEMV (M <= 16) + strided router top-K + FP32->BF16 latent split.
bool ml5_router_gate_down_fused(const MoeDenseW& moe, const bf16* x, int M, int E, int H_lat, int D,
                                int K, float routed_scale, bool bias_on_logits,
                                float* gate_down_f32, int32_t* topk_ids, float* topk_w,
                                bf16* latent_out, cudaStream_t st);

// Warm per-stream cuBLAS handle outside CUDA Graph capture.
void ml5_warm_blas(cudaStream_t st);

// Linear projection dispatch: BF16 via small-N coalesced GEMV (M<=4, N<=512) or cuBLAS,
// MXFP8 via W8A16 GEMV (M<=16) or dequant+cuBLAS (M>16).
void ml5_linear(const LinearW& W, const bf16* x, int M, bf16* y, float* yf,
                bf16* deq_scratch, size_t scratch_elems, cudaStream_t st);

// Fused ClampedReLU^2(x, clamp_scale) + Linear projection W: skips intermediate BF16 write+read when M > 16 MXFP8 TC is used.
void ml5_clamped_relu2_linear(const LinearW& W, bf16* x_inplace, int M, float clamp_scale, bf16* y,
                              bf16* deq_scratch, size_t scratch_elems, cudaStream_t st);

// Token embedding gather on GPU (or host-staged when tok_emb is on host).
void ml5_embed_gather(const bf16* table, const int32_t* ids, int M, int D, bf16* out, cudaStream_t st);

// Residual add (c = a + b), in-place FP32 add (dst += src), and FP32->BF16 cast helpers.
void ml5_add_bf16(const bf16* a, const bf16* b, bf16* out, int64_t n, cudaStream_t st);
void ml5_add_f32_inplace(float* dst, const float* src, int64_t n, cudaStream_t st);
void ml5_f32_to_bf16(const float* src, bf16* dst, int64_t n, cudaStream_t st);
void ml5_concat_bf16(const bf16* a, const bf16* b, bf16* out, int M, int D, cudaStream_t st);

// Fused FP32->BF16 rounding + RMSNorm (exact match to ml5_f32_to_bf16 + k::rmsnorm in 1 launch).
void ml5_f32_rmsnorm_bf16(const float* src_f32, const bf16* w_norm, float eps, int M, int D,
                          bf16* out_bf16, cudaStream_t st);

// Fused dual RMSNorm + concat: cat_out[m] = [RMSNorm(a[m], wa), RMSNorm(b[m], wb)] in 1 launch.
void ml5_rmsnorm2_concat_bf16(const bf16* a, const bf16* wa, const bf16* b, const bf16* wb,
                              float eps, int M, int D, bf16* cat_out, cudaStream_t st);

// Fused in-place residual add + RMSNorm: res += u1 (+ u2 if non-null, with exact intermediate BF16 rounding),
// norm_out = RMSNorm(res, w_norm, eps) in 1 launch.
void ml5_add_rmsnorm_bf16(bf16* res, const bf16* u1, const bf16* u2, const bf16* w_norm,
                          float eps, int M, int D, bf16* norm_out, cudaStream_t st);

// Non-gated MXFP4 routed expert helpers (gather, scatter-add) and batched row scatter / GDP snap restore.
void ml5_gather_rows_bf16(const bf16* x, const int32_t* rows, int n, int H, bf16* out, cudaStream_t st);
void ml5_gather_rows_u8(const uint8_t* x, const int32_t* rows, int n, int H, uint8_t* out, cudaStream_t st);
void ml5_gather_rows_f32(const float* x, const int32_t* rows, int n, int H, float* out, cudaStream_t st);
// 4-bit E2M1 + continuous BF16 scale (gs=32) draft-only lm_head quantization and SM120 GEMV (output FP32 [M, N]).
void ml5_quant_fp4_head(const bf16* w, int N, int K, uint8_t* q, bf16* s, cudaStream_t st);

// Answer-span token penalty (hive/token_mask.h): logits[r, ids[j]] -= pen[r] for every row r with pen[r] != 0 (inf -> -inf).
void ml5_mask_logits(float* logits, int rows, int V, const float* pen, const int32_t* ids, int n, cudaStream_t st);
void ml5_gemv_fp4_head(const uint8_t* q, const bf16* s, int N, int K,
                       const bf16* x, int M, float* out_f32, cudaStream_t st);
// High-bandwidth SM120 INT8 (gs=128) lm_head GEMV/GEMM (M <= 3 512B-coalesced 1wpr SIMT; M = 4..64 cp.async BF16 TC).
void ml5_gemv_int8_head(const uint8_t* q, const float* s, int N, int K,
                        const bf16* x, int M, float* out_f32, cudaStream_t st);
void ml5_scatter_rows_bf16(const bf16* src, bf16* const* dst_ptrs, int B, int D, cudaStream_t st);
void ml5_scatter_indexed_rows_bf16(const bf16* src, const int32_t* src_rows, bf16* const* dst_ptrs,
                                   int B, int D, cudaStream_t st);
void ml5_gather_ptrs_bf16(const bf16* const* src_ptrs, bf16* dst, int B, int D, cudaStream_t st);
void ml5_gdp_restore_snaps(bf16* const* conv_dst, const bf16* const* conv_src, size_t conv_elems,
                           float* const* ssm_dst, const float* const* ssm_src, size_t ssm_elems,
                           int n_gdp, cudaStream_t st);
void ml5_scatter_add_weighted_bf16(const bf16* y, const int32_t* rows, const float* weights,
                                   int n, int H, float* out_f32, cudaStream_t st);
void ml5_gather_sum_weighted_bf16(const bf16* expert_out, const int32_t* pair_pos, const float* weights,
                                  int M, int top_k, int H, float* out_f32, cudaStream_t st);

// Fused 2-pass split-V draft top-1 argmax + calibrated softmax probability p = 1/sumexp on [B, V] FP32 logits.
// Maps argmax index through vocab_map[V] when non-null. part_buf needs >= B * 64 * 3 floats.
static constexpr int kMl5DraftPickParts = 64;
void ml5_draft_pick(const float* logits, int B, int V, const int32_t* vocab_map,
                    float* part_buf, int32_t* out_ids, float* out_prob, cudaStream_t st);

// CUDA-graph-safe 2-pass exact top-K (K in 16..64) sparse draft sampler on [B, V] FP32 logits.
// Captures high-entropy probability mass at T > 0 without host syncs or dynamic fallback.
struct Ml5DraftSdParams {
  float inv_temp = 0.f;  // 0 = greedy argmax; >0 = 1 / temperature
  float top_p = 1.f;
  float min_p = 0.f;
  float u = 0.5f;        // uniform draw in [0, 1)
  int32_t top_k = 0;
};
static constexpr int kMl5DraftSdMaxK = 64;
static constexpr int kMl5DraftSdParts = 64;
void ml5_draft_sample_sparse(const float* logits, int B, int V, int K, const int32_t* vocab_map,
                             const Ml5DraftSdParams* params_d,
                             float* part_val, int32_t* part_idx,
                             int32_t* out_ids, float* out_prob,
                             int32_t* q_ids_out, float* q_probs_out, cudaStream_t st);

// ---- GDP (Gated DeltaProduct) linear attention (ml5_gdp.cu) ---------------------------------------

// Causal depthwise conv1d (kernel_size=4) + SiLU over mixed_qkv [M, C] with row stride `qkv_stride` (>= C),
// updating conv_state [C, 3] in place. If conv_snaps != nullptr, also saves post-token state after each
// token m in [0..M) at conv_snaps + m * C * (K_conv - 1) for zero-recompute MTP rollback.
void ml5_gdp_conv1d_silu(bf16* mixed_qkv, const bf16* conv_w, bf16* conv_state,
                         int M, int C, int qkv_stride, int K_conv, cudaStream_t st,
                         bf16* conv_snaps = nullptr);

// Batched single-token decode conv1d + SiLU across B sequences (state_ptrs[b] -> [C, K_conv-1]).
void ml5_gdp_conv1d_silu_batch(bf16* mixed_qkv, const bf16* conv_w, bf16* const* state_ptrs,
                               int B, int C, int qkv_stride, int K_conv, cudaStream_t st);

// Batched multi-step verify conv1d + SiLU across S sequences (row_off[s], M[s], state_ptrs[s], snap_ptrs[s]).
void ml5_gdp_conv1d_silu_multi(bf16* mixed_qkv, const bf16* conv_w,
                               bf16* const* state_ptrs, bf16* const* snap_ptrs,
                               const int32_t* row_off_d, const int32_t* row_m_d,
                               int S, int C, int qkv_stride, int K_conv, cudaStream_t st);

// Gated DeltaProduct recurrence (num_householder = 3, qk_dim = 128, v_dim = 64):
//   If ssm_snaps != nullptr, saves post-token FP32 state for m in [0..M-1) at ssm_snaps + m * H * v_dim * qk_dim.
void ml5_gdp_recur(const bf16* mixed_qkv, int qkv_stride, const bf16* decay_beta,
                   const float* A_log, const float* dt_bias,
                   bool has_lower_bound, float lower_bound,
                   float* ssm_state, bf16* out,
                   int M, int H, int num_hh, int qk_dim, int v_dim,
                   cudaStream_t st, float* ssm_snaps = nullptr);

// Batched single-token GDP decode across B sequences (ssm_ptrs[b] -> [H, v_dim, qk_dim] FP32).
void ml5_gdp_recur_batch(const bf16* mixed_qkv, int qkv_stride, const bf16* decay_beta,
                         const float* A_log, const float* dt_bias,
                         bool has_lower_bound, float lower_bound,
                         float* const* ssm_ptrs, bf16* out,
                         int B, int H, int num_hh, int qk_dim, int v_dim,
                         cudaStream_t st);

// Batched multi-step verify GDP recurrence across S sequences (row_off_d[s], row_m_d[s], ssm_ptrs[s], snap_ptrs[s]).
void ml5_gdp_recur_multi(const bf16* mixed_qkv, int qkv_stride, const bf16* decay_beta,
                         const float* A_log, const float* dt_bias,
                         bool has_lower_bound, float lower_bound,
                         float* const* ssm_ptrs, float* const* snap_ptrs,
                         const int32_t* row_off_d, const int32_t* row_m_d,
                         bf16* out, int S, int H, int num_hh, int qk_dim, int v_dim,
                         cudaStream_t st);

// Mamba2 gated per-head RMSNorm (norm_before_gate = False):
//   out = RMSNorm(x * silu(gate), group=v_dim, eps) * weight
//   gate has row stride `gate_stride` (>= H * v_dim), allowing direct read from packed qkv_gate + conv_dim.
void ml5_gdp_o_norm(const bf16* x, const bf16* gate, int gate_stride, const bf16* weight, float eps,
                    int M, int H, int v_dim, bf16* out, cudaStream_t st);

// Pre-allocate GDP chunkwise WY & 2D-conv prefill workspaces at startup so first prefill has zero cudaMalloc stall.
void ml5_gdp_prealloc_ws(int max_M, int H, int conv_dim, int num_hh);

// ---- DSA Sparse MQA + FP8 KV Cache + Lightning Indexer (ml5_dsa.cu) -------------------------------

// FP8 KV row layout: 528 bytes per token = [K_e4m3 (256) | V_e4m3 (256) | 4 x fp32 UE8M0 scales (16)].
static constexpr int kMl5KvRowBytes = 528;
// FP8 Indexer K row layout: 132 bytes per token = [K_e4m3 (128) | 1 x fp32 UE8M0 scale (4)].
static constexpr int kMl5IdxRowBytes = 132;
// FlashDecoding Split-K splits for M <= 8 long-context DSA attention (adaptive up to 32 splits at M=1).
static constexpr int kMl5DsaSplitK = 8;
static constexpr int kMl5DsaMaxSplitK = 32;

// Write M tokens of K [M, 256] and V [M, 256] (from packed QKV [M, (n_heads+2)*256]) into FP8 KV cache at [pos0..pos0+M).
// If pos0_d != nullptr, reads base position from *pos0_d on device (for CUDA Graph capture).
void ml5_dsa_write_kv_fp8(const bf16* qkv, int q_dim, int M, int64_t pos0, const int64_t* pos0_d,
                          uint8_t* kv_cache, cudaStream_t st);

// Batched single-token KV write (kv_ptrs[b] at pos_d[b]).
void ml5_dsa_write_kv_fp8_batch(const bf16* qkv, int q_dim, int B, const int64_t* pos_d,
                                uint8_t* const* kv_ptrs, cudaStream_t st);

// Indexer K LayerNorm + FP8 quant + write into idx_k_cache at [pos0..pos0+M) (or [*pos0_d..*pos0_d+M)).
void ml5_dsa_idx_write_k(const bf16* k_raw, const bf16* ln_w, const bf16* ln_b, float eps,
                         int M, int64_t pos0, const int64_t* pos0_d, uint8_t* idx_k_cache, cudaStream_t st,
                         int k_stride = 128);

// Batched single-token Indexer K write.
void ml5_dsa_idx_write_k_batch(const bf16* k_raw, const bf16* ln_w, const bf16* ln_b, float eps,
                               int B, const int64_t* pos_d, uint8_t* const* idx_k_ptrs, cudaStream_t st,
                               int k_stride = 128);

// Fused parallel 5-slice KV (4 x 128) + optional Indexer K (128) FP8 cache write in 1 kernel launch.
void ml5_dsa_write_kv_and_idx(const bf16* qkv, int q_dim, int M, int64_t pos0, const int64_t* pos0_d,
                              uint8_t* kv_cache, const bf16* k_raw, int k_stride,
                              const bf16* ln_w, const bf16* ln_b, float eps, uint8_t* idx_k_cache,
                              cudaStream_t st);
void ml5_dsa_write_kv_and_idx_batch(const bf16* qkv, int q_dim, int B, const int64_t* pos_d,
                                    uint8_t* const* kv_ptrs, const bf16* k_raw, int k_stride,
                                    const bf16* ln_w, const bf16* ln_b, float eps, uint8_t* const* idx_k_ptrs,
                                    cudaStream_t st);

// Compute causal DSA indexer scores and select top-K indices [M, topk] (int32, -1 padded).
// Single sequence: query m is at causal position (pos0_d ? *pos0_d : pos0) + m; T_stride >= visible_pos + 1.
// When topk_ws != nullptr, uses multi-block 11-bit radix selection for small-M long-context rows (T >= 8192).
// When q_fp8_ws (M * Hi * 128 B) and w_eff_ws (M * Hi * 4 B) are provided, uses SM120 FP8 Tensor Core scorer.
void ml5_dsa_indexer_topk(const bf16* q_idx, const bf16* w_idx, const uint8_t* idx_k_cache,
                          int M, int Hi, int64_t pos0, const int64_t* pos0_d, int T_stride, int topk,
                          float* score_scratch, int32_t* topk_out, cudaStream_t st,
                          void* topk_ws = nullptr, size_t topk_ws_bytes = 0,
                          uint8_t* q_fp8_ws = nullptr, float* w_eff_ws = nullptr,
                          int w_stride = 0);

// Batched single-token indexer top-K across B sequences (T_max known on host -> zero host sync).
void ml5_dsa_indexer_topk_batch(const bf16* q_idx, const bf16* w_idx,
                                const uint8_t* const* idx_k_ptrs, const int64_t* pos_d,
                                int B, int Hi, int T_max, int topk,
                                float* score_scratch, int32_t* topk_out, cudaStream_t st,
                                void* topk_ws = nullptr, size_t topk_ws_bytes = 0,
                                uint8_t* q_fp8_ws = nullptr, float* w_eff_ws = nullptr,
                                int w_stride = 0);

// Sparse MQA attention (n_kv_heads = 1, head_dim = 256, scale = 1/sqrt(256)):
//   If splitk_scratch != nullptr and M <= 4 and (topk_idx != nullptr || pos0 + M >= 256), uses Split-K FlashDecoding.
//   If pos0_d != nullptr, reads base position from *pos0_d on device (for CUDA Graph capture).
void ml5_dsa_sparse_mqa(const bf16* qkv, int qkv_stride, const uint8_t* kv_cache,
                        const int32_t* topk_idx, int topk,
                        int M, int n_heads, int64_t pos0, const int64_t* pos0_d, float scale,
                        bf16* out, float* splitk_scratch, cudaStream_t st);

// Batched single-token Sparse MQA decode across B sequences (with optional Split-K scratch).
void ml5_dsa_sparse_mqa_batch(const bf16* qkv, int qkv_stride,
                              const uint8_t* const* kv_ptrs, const int64_t* pos_d,
                              const int32_t* topk_idx, int topk,
                              int B, int n_heads, float scale,
                              bf16* out, cudaStream_t st,
                              float* splitk_scratch = nullptr, int T_max = 0);

}  // namespace hive::ml5
