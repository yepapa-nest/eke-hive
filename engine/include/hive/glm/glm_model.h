// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// GLM-5.3-Flash (transformers model_type glm5_next) — configuration and non-expert weights.
//   45 decoder layers: 34 KDA linear-attention layers + 11 DSA (MLA without positions + pooled lightning indexer) layers,
//   hyper-connections (hc_mult 4, Sinkhorn), layers 0-2 dense MLP (NVFP4), layers 3-44 MoE (288 routed experts top-8, sigmoid
//   router with correction bias, one BF16 shared expert). Layer 45 is the NextN (MTP) layer. Routed experts are handled by
//   GlmExperts (glm_experts.h); everything else here lives in VRAM, except the embedding table (host, rows gathered per token).
#pragma once
#include <cstdint>
#include <array>
#include <memory>
#include <string>
#include <vector>

#include "hive/common.h"
#include "hive/glm/fp8b.h"
#include "hive/glm/nvfp4.h"
#include "hive/devbuf.h"
#include "hive/safetensors.h"

namespace hive::glm {

struct GlmConfig {
  int hidden = 4096, n_layers = 45, vocab = 154880;
  int n_heads = 64;                          // DSA attention heads
  int q_lora = 1536, kv_lora = 512, qk_head = 256, v_head = 256;
  int kda_heads = 64, kda_dim = 128, conv_k = 4;
  float kda_lower_bound = -5.f;
  int index_heads = 32, index_dim = 128, index_topk = 2048, index_kpool = 4;
  int dense_inter = 12288, moe_inter = 2048, n_routed = 288, n_act = 8, n_shared = 1;
  float routed_scale = 2.5f, swiglu_limit = 10.f, rms_eps = 1e-5f, hc_eps = 1e-6f;
  int hc = 4, sinkhorn_iters = 20;
  int n_mtp = 1;
  int64_t max_position = 1048576;
  std::vector<int> eos_ids{154820, 154827, 154829};
  std::vector<bool> is_kda;     // per layer: linear attention
  std::vector<bool> is_moe;     // per layer: sparse MLP
  std::vector<int> moe_index;   // layer → index among MoE layers (-1 for dense)
  int n_moe = 0;
  // vision (Glm5NextVisionModel)
  int vision_layers = 24, vision_dim = 1024, vision_heads = 16, vision_inter = 4096, vision_patch = 14, vision_merge = 2,
      vision_temporal = 2, vision_out = 4096, vision_proj_inter = 10240;
  int image_token_id = 154854, video_token_id = 154855, image_start_id = 154830, image_end_id = 154831, video_start_id = 154832,
      video_end_id = 154833;
  static GlmConfig load(const std::string& ckpt_dir);
};

// A BF16, block-wise FP8 or MXFP8 matrix in VRAM ([out, in], row-major as stored).
struct Mat {
  DevBuf buf;                 // BF16 weight (empty for quantized matrices)
  DevBuf f8w, f8s;            // E4M3 [out, in] + F32 [ceil(out/128), ceil(in/128)] or UE8M0 [out, in/32]
  bool fp8 = false, mxfp8 = false;
  int out = 0, in = 0;
  const bf16* p() const { return buf.as<bf16>(); }
  Fp8BMat f8() const { return Fp8BMat{f8w.as<uint8_t>(), f8s.as<float>(), out, in}; }
};

struct HcW { DevBuf fn; DevBuf base, scale; };  // fn fp32 [24, 4·hidden] · base fp32 [24] · scale fp32 [3]

struct KdaW {
  Mat qkv;                                // MXFP8 [3*W, H]; owns q/k/v storage when all three shapes match
  Mat q, k, v, f_a, f_b, g_a, g_b, b, o;   // projections
  DevBuf conv_w;                           // fp32 [3·8192, 4] (q, k, v stacked)
  DevBuf A_log, dt_bias;                   // fp32 [64], [8192]
  DevBuf o_norm;                           // bf16 [128]
};
struct DsaW {
  Mat q_a, q_b, kv_a, kv_b, o;             // MLA
  DevBuf q_a_norm, kv_a_norm;              // bf16 [1536], [512]
  Mat idx_wq_b, idx_wk, idx_weights, idx_gate;  // indexer: [4096,1536] [128,4096] [32,4096] [128,4096]
  DevBuf idx_k_norm_w, idx_k_norm_b, idx_ape;    // bf16 [128] [128] [4,128]
};
struct DenseMlpW {
  DevBuf w[3], s[3]; float g[3] = {1, 1, 1};  // legacy NVFP4 gate, up, down
  bool nvfp4 = true;
  Mat proj[3];                              // FP4-Local MXFP8 (also accepts BF16 / block FP8)
};
struct MoeW {
  Mat gate;                                // router [288, 4096]
  DevBuf bias;                             // fp32 [288]
  Mat sh_gate, sh_up, sh_down;             // shared expert BF16
};
struct LayerW {
  bool kda = false, moe = false;
  DevBuf in_norm, post_norm;               // bf16 [4096]
  HcW hc_attn, hc_ffn;
  KdaW kda_w; DsaW dsa_w;
  DenseMlpW dense; MoeW moe_w;
};
struct MtpW {
  DevBuf enorm, hnorm, head_norm, in_norm, post_norm;
  Mat eh_proj;                             // [4096, 8192]: [enorm(embedding) | hnorm(hidden)] → hidden
  DsaW dsa_w; MoeW moe_w;
  // NextN routed experts, all resident in VRAM: native NVFP4 records or Z.ai FP8 with 128x128 block scales.
  bool nvfp4 = false;                       // FP4-Local NextN experts use the main NVFP4 record layout
  DevBuf expert_arena;
  std::vector<std::array<Fp8BMat, 3>> experts;
};

class GlmModel {
 public:
  GlmModel(const std::string& ckpt_dir, bool load_mtp = true);
  ~GlmModel();
  const GlmConfig& cfg() const { return cfg_; }
  Checkpoint& ckpt() { return ckpt_; }
  // A CPU-placed layer being streamed for a prefill (stream_in) returns its staging copy.
  const LayerW& layer(int l) const { return l < n_gpu_ || !active_[l] ? layers_[l] : *active_[l]; }
  // Prefill streaming of CPU-placed layers (HIVE_GLM_STREAM_PREFILL, default on with CPU-placed layers): each such layer's GPU-format
  //   weights are kept in pinned RAM; stream_in(l, st) copies them into a staging layer in VRAM (one per layer kind) on `st`, and layer(l)
  //   returns it until another layer of the same kind is streamed in.
  bool streaming() const { return stream_on_ && n_gpu_ < cfg_.n_layers; }
  void stream_in(int l, cudaStream_t st);
  size_t stream_bytes(int l) const;
  // Layers placed on the GPU: 0 .. n_gpu_layers() − 1 (HIVE_GLM_GPU_LAYERS, or derived from HIVE_VRAM_LIMIT_MB — gpu_layers_for_limit). The
  //   rest run on the CPU (GlmEngine's hybrid path, hive/glm/glm_cpu.h); their weights are not loaded here. = n_layers: everything on the GPU.
  int n_gpu_layers() const { return n_gpu_; }
  const std::string& dir() const { return dir_; }
  const MtpW* mtp() const { return mtp_.get(); }
  MtpW* mtp_mut() { return mtp_.get(); }   // GlmEngine HIVE_GLM_MTP_LEND frees / replaces the routed-expert arena
  const bf16* embed_host() const { return embed_host_.data(); }  // [vocab, hidden] bf16 in host RAM
  const Mat& lm_head() const { return lm_head_; }
  const DevBuf& final_norm() const { return final_norm_; }
  size_t vram_bytes() const { return vram_bytes_; }
  int n_fp8() const { return n_fp8_; }
  // Dense MLP of layers 0-2 as NVFP4 views.
  Nvfp4Mat dense_mat(int l, int which) const;

 private:
  Mat mat(const std::string& name);
  Mat mat_fp8ok(const std::string& name);  // native quantized main weights take precedence over an optional Z.ai BF16 replacement
  DevBuf vec_bf16(const std::string& name);
  DevBuf vec_f32(const std::string& name);  // stored dtype F32 or BF16 → fp32 on device
  void load_kda(const std::string& p, KdaW& w);
  void load_dsa(const std::string& p, DsaW& w);
  void load_moe(const std::string& p, MoeW& w);
  void load_hc(const std::string& p, const char* which, HcW& w);
  GlmConfig cfg_;
  std::string dir_;
  int n_gpu_ = 0;
  int gpu_layers_for_limit(bool load_mtp);
  void load_layer(int l, LayerW& L);
  static void bufs_of(LayerW& L, std::vector<DevBuf*>& out);
  void keep_streamed(int l);
  bool stream_on_ = false;
  struct Streamed { std::vector<std::pair<uint8_t*, size_t>> blobs; float g[3] = {1, 1, 1}; };
  std::vector<Streamed> streamed_;          // per CPU-placed layer: pinned copies of its device buffers (bufs_of order)
  std::unique_ptr<LayerW> staging_[2][2];   // [kda][moe]
  std::vector<const LayerW*> active_;
  size_t layer_bytes(int l);
  Checkpoint ckpt_;
  std::unique_ptr<Checkpoint> fp8_;
  int n_fp8_ = 0;
  std::vector<LayerW> layers_;
  std::unique_ptr<MtpW> mtp_;
  std::vector<bf16> embed_host_;
  Mat lm_head_;
  DevBuf final_norm_;
  size_t vram_bytes_ = 0;
};

}  // namespace hive::glm
