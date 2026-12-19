// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Mistral Large 5 (NemoChonk) architecture configuration and dense/trunk weight loader.
// Supports both Nano (95B-A7B, MXFP8 + MXFP4) and Flash (422B-A24B, BF16 + MXFP4) checkpoints.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "hive/common.h"
#include "hive/devbuf.h"
#include "hive/safetensors.h"

namespace hive::ml5 {

enum class MixerKind : uint8_t { GDP = 0, DSA = 1 };
enum class FfnKind : uint8_t { None = 0, Dense = 1, MoE = 2 };

struct Ml5BlockSpec {
  int block_idx = 0;
  int attn_sublayer = -1;     // original sublayer index in params.json (layers.<idx>.*)
  int ffn_sublayer = -1;      // original sublayer index for FFN/MoE, or -1 if none
  MixerKind mixer = MixerKind::GDP;
  FfnKind ffn = FfnKind::None;
  int gdp_idx = -1;           // index among GDP layers (0..n_gdp-1)
  int dsa_idx = -1;           // index among DSA layers (0..n_dsa-1)
  int moe_idx = -1;           // index among MoE layers (0..n_moe-1)
  bool has_indexer = false;   // DSA lightning indexer present (sharing == "full")
  bool use_sparse = false;    // DSA sparse topk enabled
  int kv_share_src = -1;      // if shared indexer/kv, index of source DSA layer (-1 = own)
};

struct Ml5Config {
  int dim = 3072;
  int n_sublayers = 72;
  int head_dim = 256;
  int hidden_dim = 12288;
  int n_heads = 16;
  int n_kv_heads = 1;
  float norm_eps = 1e-5f;
  int vocab_size = 262144;
  bool tied_embeddings = false;
  int64_t max_position_embeddings = 1048576;
  float clamp_scale = 16.0f;

  // Wide residual (3-stream)
  int num_residuals = 3;
  float max_forget = 0.1f;

  // GDP linear attention (Gated DeltaProduct)
  int gdp_n_qk_heads = 24;
  int gdp_n_v_heads = 24;
  int gdp_qk_head_dim = 128;
  int gdp_v_head_dim = 64;
  int gdp_conv_kernel = 4;
  int gdp_num_householder = 3;
  bool gdp_has_decay_lower_bound = false;
  float gdp_decay_lower_bound = -20.0f;

  // DSA sparse MQA
  int dsa_topk = 2048;
  int dsa_n_heads = 4;
  int dsa_head_dim = 128;
  float dsa_norm_eps = 1e-6f;
  bool dsa_fp8_indexer = true;
  bool dsa_fp8_kv_cache = true;

  // Latent Shortcut MoE
  int num_experts = 512;
  int top_k = 10;
  float routed_scale = 3.16f;
  int expert_hidden_dim = 4096;
  int num_shared_experts = 1;
  int expert_latent_dim = 768;
  bool shortcut_moe_pos1 = true;
  bool bias_on_logits = false;  // false for "score" (Nano), true for "logit" (Flash)
  bool use_load_balancing_bias = true;

  // Sequential MTP drafter
  bool has_mtp = false;
  int mtp_n_layers = 1;
  int mtp_depth = 3;
  bool mtp_is_moe = true;
  bool mtp_shortcut_moe = false;
  int mtp_dsa_topk = 2048;
  int mtp_dsa_n_heads = 4;
  int mtp_dsa_head_dim = 128;
  float mtp_dsa_norm_eps = 1e-6f;

  // Pixtral vision encoder
  bool has_vision = false;
  int vis_image_token_id = 10;
  int vis_image_break_token_id = 12;
  int vis_image_end_token_id = 13;
  int vis_hidden_size = 2048;
  int vis_intermediate_size = 6144;
  int vis_num_layers = 30;
  int vis_num_heads = 16;
  int vis_patch_size = 14;
  int vis_spatial_merge_size = 2;
  int vis_max_image_size = 1540;
  float vis_rope_theta = 10000.0f;
  bool vis_pre_norm = true;
  bool vis_gelu_tanh = true;

  std::string hybrid_layer_pattern;
  std::vector<Ml5BlockSpec> blocks;
  int n_gdp = 0;
  int n_dsa = 0;
  int n_moe = 0;

  int gdp_q_dim() const { return gdp_n_qk_heads * gdp_qk_head_dim; }
  int gdp_k_dim() const { return gdp_n_qk_heads * gdp_num_householder * gdp_qk_head_dim; }
  int gdp_v_dim() const { return gdp_n_v_heads * gdp_num_householder * gdp_v_head_dim; }
  int gdp_conv_dim() const { return gdp_q_dim() + gdp_k_dim() + gdp_v_dim(); }
  int gdp_out_dim() const { return gdp_n_v_heads * gdp_v_head_dim; }

  static Ml5Config load_params_json(const std::string& path);
  static Ml5Config parse_params_json(const std::string& json_text);
};

// Linear weight stored either in BF16 or MXFP8 (E4M3 [N, K] + UE8M0 [N, K/32] + optional cuBLASLt 128x4 swizzled scales).
struct LinearW {
  int N = 0;
  int K = 0;
  bool is_mxfp8 = false;
  bf16* w = nullptr;         // BF16 [N, K] if !is_mxfp8
  uint8_t* q = nullptr;      // E4M3 [N, K] if is_mxfp8
  uint8_t* s = nullptr;      // UE8M0 [N, K/32] linear layout (decode GEMV)
  uint8_t* s_swz = nullptr;  // UE8M0 128x4 swizzled layout (cuBLASLt MXFP8 prefill)
};

struct WideConnW {
  float* read_logit = nullptr;       // FP32 [S]
  float* write_logit = nullptr;      // FP32 [S]
  float* retention_logit = nullptr;  // FP32 [S]
};

struct GdpLayerW {
  LinearW wqkv_gate;         // [q_dim + k_dim + v_dim + out_dim, dim]
  LinearW w_decay_beta;      // [n_v_heads * (1 + num_hh), dim] (BF16)
  LinearW wo;                // [dim, out_dim]
  bf16* conv1d = nullptr;    // [conv_dim, conv_kernel]
  float* A_log = nullptr;    // FP32 [n_v_heads]
  float* dt_bias = nullptr;  // FP32 [n_v_heads]
  bf16* o_norm = nullptr;    // BF16 [out_dim] (group size = v_head_dim)
};

struct DsaIndexerW {
  bf16* q_in_norm_w = nullptr;   // [dim]
  bf16* q_in_norm_b = nullptr;   // [dim]
  LinearW wq_b;                  // [dsa_n_heads * 128, dim]
  LinearW wk;                    // [128, dim]
  LinearW weights_proj;          // [dsa_n_heads, dim]
  LinearW wk_wproj;              // [128 + dsa_n_heads, dim] stacked BF16 view (+0 B VRAM)
  bf16* k_norm_w = nullptr;      // [128]
  bf16* k_norm_b = nullptr;      // [128]
};

struct DsaLayerW {
  LinearW qkv;        // [(n_heads + 2) * head_dim, dim]
  LinearW wo;         // [dim, n_heads * head_dim]
  bool has_indexer = false;
  DsaIndexerW idx;
};

struct DenseFfnW {
  LinearW w1;  // [hidden_dim, dim]
  LinearW w2;  // [dim, hidden_dim]
};

struct MoeDenseW {
  float* shortcut_read_logit = nullptr;  // FP32 [S] (null for MTP)
  bf16* shortcut_pre_norm = nullptr;     // BF16 [dim] (null if !has_shortcut)
  float* gate_w = nullptr;               // FP32 [num_experts, dim] (fallback if F32 on disk)
  bf16* gate_w_bf16 = nullptr;           // BF16 [num_experts, dim] (native disk dtype for Nano/Flash)
  float* router_biases = nullptr;        // FP32 [num_experts]
  LinearW down_proj;                     // [latent_dim, dim]
  bool gate_down_stacked = false;        // true when gate_w_bf16 and down_proj.w share a contiguous [E+H_lat, dim] BF16 slab
  bf16* latent_norm = nullptr;           // BF16 [latent_dim]
  LinearW up_proj;                       // [dim, latent_dim]
  LinearW shared_w1;                     // [expert_hidden_dim * n_shared, dim]
  LinearW shared_w2;                     // [dim, expert_hidden_dim * n_shared]
};

struct Ml5BlockW {
  Ml5BlockSpec spec;
  WideConnW attn_conn;
  bf16* attn_norm = nullptr;
  GdpLayerW gdp;
  DsaLayerW dsa;

  WideConnW ffn_conn;
  bf16* ffn_norm = nullptr;
  DenseFfnW dense_ffn;
  MoeDenseW moe;
};

struct Ml5MtpW {
  bool loaded = false;
  bf16* norm_e = nullptr;     // [dim]
  bf16* norm_h = nullptr;     // [dim]
  LinearW linear;             // [dim, 2 * dim]
  bf16* attn_norm = nullptr;  // [dim]
  DsaLayerW dsa;
  bf16* ffn_norm = nullptr;   // [dim]
  bool is_moe = true;
  bool has_shortcut = false;
  DenseFfnW dense_ffn;
  MoeDenseW moe;
  bf16* final_norm = nullptr; // [dim]
};

class Ml5Model {
 public:
  Ml5Model(const std::string& ckpt_dir, int max_blocks = -1);
  ~Ml5Model();

  const Ml5Config& cfg() const { return cfg_; }
  Checkpoint& ckpt() { return ckpt_; }
  const std::string& ckpt_dir() const { return ckpt_dir_; }

  const bf16* tok_embeddings() const { return tok_emb_dev_; }
  const bf16* tok_embeddings_host() const { return tok_emb_host_.data(); }
  bool tok_emb_on_gpu() const { return tok_emb_dev_ != nullptr; }
  const bf16* final_norm() const { return final_norm_; }
  const float* readout_logit() const { return readout_logit_; }
  const bf16* lm_head() const { return lm_head_; }
  bool has_lm_head_q() const { return lm_head_q_ != nullptr && lm_head_s_ != nullptr; }
  const uint8_t* lm_head_q() const { return lm_head_q_; }
  const float* lm_head_s() const { return lm_head_s_; }

  // Optional lossless draft-only INT8 (gs=128) or 4-bit E2M1 (gs=32) head over a compact hybrid
  // vocabulary (top-K + all Hangul) or full vocabulary. Verification always uses main lm_head.
  bool has_draft_head() const { return draft_head_q_ != nullptr && draft_vocab_n_ > 0; }
  const uint8_t* draft_head_q() const { return draft_head_q_; }
  const float* draft_head_s() const { return draft_head_s_; }
  bool has_draft_head_q4() const {
    return draft_head_q4_ != nullptr && draft_head_s4_ != nullptr && draft_vocab_n_ > 0;
  }
  bool has_any_draft_head() const { return has_draft_head() || has_draft_head_q4(); }
  const uint8_t* draft_head_q4() const { return draft_head_q4_; }
  const bf16* draft_head_s4() const { return draft_head_s4_; }
  const int32_t* draft_vocab_ids() const { return draft_vocab_ids_d_; }  // nullptr if full vocab [0..V)
  int draft_vocab_size() const { return draft_vocab_n_; }

  const std::vector<Ml5BlockW>& blocks() const { return blocks_; }
  const Ml5MtpW& mtp() const { return mtp_; }
  size_t dense_vram_bytes() const { return vram_bytes_; }

  void load_mtp();

 private:
  void* alloc_dev(size_t bytes);
  bf16* upload_bf16_tensor(const std::string& name);
  float* upload_f32_tensor(const std::string& name);
  LinearW upload_linear(const std::string& prefix, bool allow_mxfp8 = true);
  LinearW upload_stacked_linear(const std::vector<std::string>& prefixes, bool allow_mxfp8 = true);
  void load_dsa(const std::string& pfx, bool has_indexer, DsaLayerW& out);
  void load_moe_dense(const std::string& pfx, bool has_wide_shortcut, bool has_shortcut_norm, MoeDenseW& out);
  void build_draft_head();

  std::string ckpt_dir_;
  Ml5Config cfg_;
  Checkpoint ckpt_;
  std::vector<DevBuf> slabs_;
  size_t slab_pos_ = 0;
  size_t vram_bytes_ = 0;

  std::vector<bf16> tok_emb_host_;
  bf16* tok_emb_dev_ = nullptr;
  bf16* final_norm_ = nullptr;
  float* readout_logit_ = nullptr;
  bf16* lm_head_ = nullptr;
  uint8_t* lm_head_q_ = nullptr;
  float* lm_head_s_ = nullptr;
  uint8_t* draft_head_q_ = nullptr;
  float* draft_head_s_ = nullptr;
  uint8_t* draft_head_q4_ = nullptr;
  bf16* draft_head_s4_ = nullptr;
  int32_t* draft_vocab_ids_d_ = nullptr;
  int draft_vocab_n_ = 0;

  std::vector<Ml5BlockW> blocks_;
  Ml5MtpW mtp_;
};

}  // namespace hive::ml5
