// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Tencent Hy4 Flash (`hy_v4_flash`, HYV4FlashForConditionalGeneration) configuration and dense/engram/dfly weight container.
//   42 layers: 12 sparse Gated MLA (32 heads, Compressed Indexer 4:1) + 30 SWA Gated MLA (64 heads, window 512),
//   layer 0 dense MLP + layers 1..41 LatentMoE (512 routed experts, top-16, latent 1536, swiglu_limit=10.0),
//   iHC (4-stream identity hyper-connections, FP32, no Sinkhorn), 4 Engram layers (0-based 1, 11, 21, 31),
//   27-layer SigLIP2 ViT (lazy loaded), 5-layer DFly2 speculative drafter (reusing target KV + top-k indices of layers 25,29,33,37,41).
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "hive/common.h"
#include "hive/devbuf.h"
#include "hive/glm/fp8b.h"
#include "hive/hy4/hy4_engram.h"
#include "hive/safetensors.h"

namespace hive::hy4 {

struct Hy4Config {
  int vocab = 120832;
  int hidden = 3072;
  int n_layers = 42;
  int hc_mult = 4;
  float hc_eps = 1e-6f;
  float hc_magnitude = 2.0f;
  float rms_eps = 1e-5f;

  // Attention (Gated MLA: 12 sparse + 30 SWA)
  int q_lora = 1024;
  int kv_lora = 512;
  int qk_nope = 192;
  int qk_rope = 64;
  int qk_head = 256;
  int v_head = 256;
  int sparse_heads = 32;
  int swa_heads = 64;
  int sliding_window = 512;
  float sparse_rope_theta = 10000000.0f;
  float swa_rope_theta = 10000.0f;
  std::array<int, 3> mrope_section = {12, 10, 10};

  // Compressed Indexer (12 sparse layers)
  int index_kpool = 4;
  int index_heads = 16;
  int index_dim = 128;
  int index_topk = 2048;
  int index_group_topk = 512;

  // MLP / LatentMoE
  int dense_inter = 13824;
  int moe_hidden = 1536;
  int moe_inter = 1536;
  int n_routed = 512;
  int n_act = 16;
  float routed_scaling = 3.998f;
  float swiglu_limit = 10.0f;

  // Engram (4 layers: 1-based [2,12,22,32] -> 0-based [1,11,21,31])
  std::vector<int> engram_layer_ids;      // 1-based
  int engram_max_ngram = 3;
  int engram_n_head_per_ngram = 8;
  int engram_n_embed_per_ngram = 768;
  int engram_head_dim = 96;
  int engram_size = 1536;
  int engram_pad_id = 120002;
  int64_t engram_seed = 0;
  std::vector<std::array<int64_t, 16>> engram_primes;  // aligned with engram_layer_ids

  // Multimodal tokens & ViT
  int image_start_id = 120118;
  int image_end_id = 120119;
  int image_token_id = 120120;
  int image_newline_id = 120121;
  int video_token_id = 120124;
  int vit_layers = 27;
  int vit_hidden = 1152;
  int vit_heads = 16;
  int vit_inter = 4304;
  int vit_patch = 16;
  int vit_merge = 2;
  int vit_max_image_size = 2048;
  float vit_rope_theta = 10000.0f;
  float vit_eps = 1e-5f;

  // DFly2 speculative drafter
  int dfly_layers = 5;
  int dfly_block_size = 6;                // 1 anchor + 5 mask tokens
  int dfly_mask_token_id = 120009;
  int dfly_inter = 9216;
  int dfly_hc_inter = 3072;               // hidden_correction intermediate
  int dfly_target_topk = 2048;
  std::vector<int> dfly_target_layers = {25, 29, 33, 37, 41};

  // Per-layer maps
  std::vector<uint8_t> is_swa;            // 1 = sliding_attention (64h), 0 = deepseek_sparse_attention (32h)
  std::vector<uint8_t> is_moe;            // 1 = sparse LatentMoE, 0 = dense MLP
  std::vector<int> sparse_idx;            // layer l -> [0..11] or -1
  std::vector<int> swa_idx;               // layer l -> [0..29] or -1
  std::vector<int> moe_idx;               // layer l -> [0..40] or -1
  std::vector<int> engram_idx;            // layer l -> [0..3] or -1
  int n_sparse = 0;
  int n_swa = 0;
  int n_moe = 0;

  static Hy4Config load(const std::string& ckpt_dir);
};

// Dense linear matrix in VRAM: either BF16 [N, K] or block-128 FP8 E4M3 [N, K] + FP32 scale_inv [ceil(N/128), ceil(K/128)].
struct Hy4Linear {
  DevBuf w_buf;
  DevBuf s_buf;  // FP32 scales when is_fp8 == true (converted from checkpoint BF16 scale_inv at load)
  int N = 0, K = 0;
  bool is_fp8 = false;

  const bf16* bf16_w() const { return w_buf.as<bf16>(); }
  hive::glm::Fp8BMat fp8_mat() const { return {w_buf.as<uint8_t>(), s_buf.as<float>(), N, K}; }
};

struct Hy4HcWeights {
  DevBuf fn;     // F32 [8, 12288]
  DevBuf base;   // F32 [8]
  DevBuf scale;  // F32 [2]
};

struct Hy4HcHeadWeights {
  DevBuf fn;     // F32 [4, 12288]
  DevBuf base;   // F32 [4]
  DevBuf scale;  // F32 [1]
};

struct Hy4IndexerWeights {
  DevBuf q_proj;       // BF16 [2048, 1024]
  DevBuf head_w_proj;  // BF16 [16, 3072]
  DevBuf tok_k_proj;   // BF16 [128, 3072]
  DevBuf tok_k_norm;   // BF16 [128]
  DevBuf kv_proj;      // F32  [128, 128]
  DevBuf kg_proj;      // F32  [128, 128]
  DevBuf ape;          // F32  [4, 128]
  DevBuf key_norm;     // F32  [128]
};

struct Hy4AttnWeights {
  bool is_swa = false;
  int n_heads = 32;
  DevBuf q_a;             // BF16 [1024, 3072]
  DevBuf q_a_norm;        // BF16 [1024]
  Hy4Linear q_b;          // [n_heads * 256, 1024] (BF16 on L0, FP8 on L1..41 & DFly)
  DevBuf kv_a;            // BF16 [576, 3072]
  DevBuf kv_a_norm;       // BF16 [512]
  // kv_b split at load into separate contiguous per-head matrices for fast absorbed MLA:
  //   w_uk [n_heads, 192, 512] BF16 (row-major [n_heads*192, 512])
  //   w_uv [n_heads, 256, 512] BF16 (row-major [n_heads*256, 512])
  DevBuf w_uk;            // BF16 [n_heads, 192, 512]
  DevBuf w_uv;            // BF16 [n_heads, 256, 512]
  Hy4Linear linear_gate;  // [n_heads * 256, 3072]
  Hy4Linear o_proj;       // [3072, n_heads * 256]
  DevBuf post_proj_norm;  // BF16 [3072]
  DevBuf sinks;           // F32  [n_heads]
  std::unique_ptr<Hy4IndexerWeights> indexer;  // non-null for the 12 sparse layers
};

struct Hy4EngramLayerWeights {
  int layer_idx = -1;       // 0-based (1, 11, 21, 31)
  Hy4EngramHashSpec hash;
  // Host RAM (NUMA-interleaved, NOT pinned): BF16 [total_rows, 96] (~29.5 GiB per layer)
  bf16* host_table = nullptr;
  size_t host_bytes = 0;
  int64_t total_rows = 0;
  bool numa_interleaved = false;

  // Device weights (BF16, tiny ~45 MiB per layer)
  DevBuf per_head_norms;    // BF16 [16, 96] (packed from lookup_per_head_norms.0..15)
  DevBuf value_proj_w;      // BF16 [3072, 1536]
  DevBuf value_proj_b;      // BF16 [3072]
  DevBuf key_proj_w;        // BF16 [4, 3072, 1536] (packed from key_projs.0..3)
  DevBuf key_proj_b;        // BF16 [4, 3072]
  DevBuf norm_key;          // BF16 [4, 3072]
  DevBuf norm_query;        // BF16 [4, 3072]
  DevBuf pre_gamma;         // BF16 [3072]
  DevBuf hc_scales;         // BF16 [4, 3072]

  ~Hy4EngramLayerWeights();
  Hy4EngramLayerWeights() = default;
  Hy4EngramLayerWeights(const Hy4EngramLayerWeights&) = delete;
  Hy4EngramLayerWeights& operator=(const Hy4EngramLayerWeights&) = delete;
  Hy4EngramLayerWeights(Hy4EngramLayerWeights&& o) noexcept;
  Hy4EngramLayerWeights& operator=(Hy4EngramLayerWeights&& o) noexcept;
};

struct Hy4LayerWeights {
  int layer_idx = 0;
  bool is_moe = false;
  Hy4HcWeights hc_attn;
  Hy4HcWeights hc_mlp;
  DevBuf in_norm;         // BF16 [3072]
  DevBuf post_attn_norm;  // BF16 [3072]
  Hy4AttnWeights attn;

  // Dense MLP (layer 0 only)
  DevBuf dense_gate;      // BF16 [13824, 3072]
  DevBuf dense_up;        // BF16 [13824, 3072]
  DevBuf dense_down;      // BF16 [3072, 13824]
  DevBuf post_fc2_norm;   // BF16 [3072]

  // LatentMoE non-routed weights (layers 1..41)
  DevBuf router_w;        // F32  [512, 3072] (cast from BF16 at load)
  DevBuf router_bias;     // F32  [512]
  DevBuf routed_down;     // BF16 [1536, 3072]
  DevBuf routed_up;       // BF16 [3072, 1536]
  DevBuf sh_gate;         // BF16 [1536, 3072]
  DevBuf sh_up;           // BF16 [1536, 3072]
  DevBuf sh_down;         // BF16 [3072, 1536]
  DevBuf combine_norm;    // BF16 [3072]
};

struct Hy4DflyLayerWeights {
  DevBuf in_norm;         // BF16 [3072]
  DevBuf post_attn_norm;  // BF16 [3072]
  Hy4AttnWeights attn;    // 32 heads, no indexer, sinks F32 [32], post_proj_norm
  Hy4Linear mlp_gate;     // FP8 [9216, 3072]
  Hy4Linear mlp_up;       // FP8 [9216, 3072]
  Hy4Linear mlp_down;     // FP8 [3072, 9216]
};

struct Hy4DflyWeights {
  bool loaded = false;
  std::vector<Hy4DflyLayerWeights> layers;  // 5 layers
  DevBuf final_norm;        // BF16 [3072]
  // mtp_fusion
  DevBuf fusion_enorm;      // BF16 [3072]
  DevBuf fusion_hnorm;      // BF16 [3072]
  DevBuf fusion_eh_proj;    // BF16 [3072, 6144]
  DevBuf fusion_gate;       // BF16 [3072]
  // hidden_correction
  DevBuf hc_hidden_norm;    // BF16 [3072]
  DevBuf hc_embed_norm;     // BF16 [3072]
  DevBuf hc_gate_proj;      // BF16 [3072, 6144]
  DevBuf hc_up_proj;        // BF16 [3072, 6144]
  DevBuf hc_down_proj;      // BF16 [3072, 3072]
  // confidence_head
  DevBuf conf_w;            // BF16 [1, 3072]
  DevBuf conf_b;            // BF16 [1]
};

class Hy4Model {
 public:
  Hy4Model(const std::string& ckpt_dir, bool load_dfly = true, int load_threads = 16);
  ~Hy4Model() = default;

  const Hy4Config& cfg() const { return cfg_; }
  Checkpoint& ckpt() { return *ckpt_; }
  const Checkpoint& ckpt() const { return *ckpt_; }

  const DevBuf& embed_tokens() const { return embed_tokens_; }
  const DevBuf& norm() const { return norm_; }
  const DevBuf& lm_head() const { return lm_head_; }
  const Hy4HcHeadWeights& hc_head() const { return hc_head_; }
  const Hy4LayerWeights& layer(int l) const { return layers_[l]; }
  const Hy4EngramLayerWeights& engram(int ei) const { return engrams_[ei]; }
  const Hy4DflyWeights& dfly() const { return dfly_; }
  bool has_dfly() const { return dfly_.loaded; }
  size_t engram_host_bytes() const {
    size_t b = 0;
    for (const auto& e : engrams_) b += e.host_bytes;
    return b;
  }

  // Shared loaders (also used by Hy4Vision lazy load)
  DevBuf load_bf16_dev(const std::string& name);
  DevBuf load_f32_dev(const std::string& name);
  Hy4Linear load_linear_dev(const std::string& weight_name);

 private:
  void load_attn(const std::string& prefix, bool is_swa, int n_heads, bool has_indexer, Hy4AttnWeights& dst);
  void load_engrams(int load_threads);
  void load_dfly();

  Hy4Config cfg_;
  std::unique_ptr<Checkpoint> ckpt_;
  DevBuf embed_tokens_;   // BF16 [120832, 3072]
  DevBuf norm_;           // BF16 [3072]
  DevBuf lm_head_;        // BF16 [120832, 3072]
  Hy4HcHeadWeights hc_head_;
  std::vector<Hy4LayerWeights> layers_;
  std::vector<Hy4EngramLayerWeights> engrams_;
  Hy4DflyWeights dfly_;
};

}  // namespace hive::hy4
