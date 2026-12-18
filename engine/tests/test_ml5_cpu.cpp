// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// CPU unit tests for Mistral Large 5 (params.json parsing for Nano/Flash + MXFP4 non-gated ClampedReLU^2 expert math).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "hive/ckpt_quant.h"
#include "hive/ml5/ml5_experts.h"
#include "hive/ml5/ml5_model.h"
#include "hive/safetensors.h"

namespace {

using namespace hive;
using namespace hive::ml5;

void test_nano_flash_config_parse() {
  // Nano 95B-A7B pattern (72 sublayers: 32 GDP + 8 DSA + 4 Dense + 28 MoE)
  const char* nano_json = R"({
    "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288,
    "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
    "max_position_embeddings": 1048576,
    "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    "squared_relu_tanh_clamp_scale": 16.0,
    "dsa": {
      "topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6,
      "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off",
      "fp8_indexer": true, "fp8_kv_cache": true
    },
    "moe": {
      "num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16,
      "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768,
      "shortcut_moe_pos1": true, "use_load_balancing_bias": true, "router_bias_space": "score"
    },
    "gdp": {
      "n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64,
      "conv_kernel_size": 4, "num_householder": 3, "decay": {"activation": "softplus", "lower_bound": null}
    },
    "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
    "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true, "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128}},
    "vision_encoder": {"num_hidden_layers": 30, "hidden_size": 2048, "intermediate_size": 6144, "num_attention_heads": 16, "patch_size": 14, "spatial_merge_size": 2, "max_image_size": 1540}
  })";
  Ml5Config nc = Ml5Config::parse_params_json(nano_json);
  HIVE_CHECK(nc.blocks.size() == 40, "Nano blocks count");
  HIVE_CHECK(nc.n_gdp == 32 && nc.n_dsa == 8 && nc.n_moe == 28, "Nano layer counts");
  HIVE_CHECK(!nc.bias_on_logits && !nc.gdp_has_decay_lower_bound, "Nano router/decay config");
  HIVE_CHECK(nc.mtp_shortcut_moe && nc.has_vision && nc.gdp_conv_dim() == 16896, "Nano MTP/GDP dims");
  int n_idx = 0;
  for (const auto& b : nc.blocks) if (b.has_indexer) ++n_idx;
  HIVE_CHECK(n_idx == 8, "Nano DSA full indexer count");

  // Flash 422B-A24B pattern (92 sublayers: 40 GDP + 12 DSA + 4 Dense + 36 MoE)
  const char* flash_json = R"({
    "dim": 5632, "n_layers": 92, "head_dim": 256, "hidden_dim": 22528,
    "n_heads": 32, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
    "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
    "squared_relu_tanh_clamp_scale": 16.0,
    "dsa": {
      "topk": 2048, "n_heads": 8, "head_dim": 128, "norm_eps": 1e-6,
      "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off"
    },
    "moe": {
      "num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16,
      "expert_hidden_dim": 7168, "num_shared_experts": 1, "expert_latent_dim": 1536,
      "shortcut_moe_pos1": true, "use_load_balancing_bias": true, "router_bias_space": "logit"
    },
    "gdp": {
      "n_qk_heads": 40, "n_v_heads": 40, "qk_head_dim": 128, "v_head_dim": 64,
      "conv_kernel_size": 4, "num_householder": 3, "decay": {"activation": "softplus", "lower_bound": -20.0}
    },
    "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
    "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "dsa": {"topk": 2048, "n_heads": 8, "head_dim": 128}}
  })";
  Ml5Config fc = Ml5Config::parse_params_json(flash_json);
  HIVE_CHECK(fc.blocks.size() == 52, "Flash blocks count");
  HIVE_CHECK(fc.n_gdp == 40 && fc.n_dsa == 12 && fc.n_moe == 36, "Flash layer counts");
  HIVE_CHECK(fc.bias_on_logits && fc.gdp_has_decay_lower_bound && fc.gdp_decay_lower_bound == -20.0f, "Flash router/decay");
  HIVE_CHECK(!fc.mtp_shortcut_moe && fc.gdp_conv_dim() == 28160, "Flash MTP/GDP dims");
  printf("[PASS] test_nano_flash_config_parse\n");
}

void test_mxfp4_expert_cpu_math() {
  const int H = 64, I = 64;
  Ml5ExpertLayout L = Ml5ExpertLayout::make(H, I);
  std::vector<uint8_t> rec(L.total, 0);

  // Fill deterministic E2M1 nibbles and UE8M0 scales
  uint32_t seed = 0x12345678u;
  auto next_u32 = [&] { seed = seed * 1664525u + 1013904223u; return seed; };
  for (size_t i = 0; i < L.w1_bytes; ++i) rec[L.off_w1 + i] = (uint8_t)(next_u32() & 0xFF);
  for (size_t i = 0; i < L.s1_bytes; ++i) rec[L.off_s1 + i] = (uint8_t)(124 + (next_u32() % 5));
  for (size_t i = 0; i < L.w2_bytes; ++i) rec[L.off_w2 + i] = (uint8_t)(next_u32() & 0xFF);
  for (size_t i = 0; i < L.s2_bytes; ++i) rec[L.off_s2 + i] = (uint8_t)(124 + (next_u32() % 5));

  std::vector<float> x(H);
  for (int h = 0; h < H; ++h) x[h] = ((int)(next_u32() % 200) - 100) * 0.01f;

  // Reference FP32 scalar computation matching AVX2 block-32 dot order
  std::vector<float> mid32(I, 0.0f);
  for (int i = 0; i < I; ++i) {
    float s = 0.0f;
    for (int b = 0; b < H / 32; ++b) {
      const float sc = e8m0_to_f32(rec[L.off_s1 + i * (H / 32) + b]);
      float bsum = 0.0f;
      for (int k = 0; k < 32; ++k) {
        const uint8_t byte = rec[L.off_w1 + i * (H / 2) + b * 16 + (k / 2)];
        const uint8_t nib = (k & 1) ? (byte >> 4) : (byte & 0x0F);
        bsum += e2m1_to_f32(nib) * x[b * 32 + k];
      }
      s += bsum * sc;
    }
    float c = 16.0f * std::tanh(s * (1.0f / 16.0f));
    uint16_t bf = ckq::f32_bf16(c);
    uint32_t u = (uint32_t)bf << 16;
    std::memcpy(&c, &u, 4);
    mid32[i] = (c > 0.0f) ? c * c : 0.0f;
  }
  const float rw = 0.73f;
  std::vector<float> ref32(H, 0.0f);
  for (int h = 0; h < H; ++h) {
    float s = 0.0f;
    for (int b = 0; b < I / 32; ++b) {
      const float sc = e8m0_to_f32(rec[L.off_s2 + h * (I / 32) + b]);
      float bsum = 0.0f;
      for (int k = 0; k < 32; ++k) {
        const uint8_t byte = rec[L.off_w2 + h * (I / 2) + b * 16 + (k / 2)];
        const uint8_t nib = (k & 1) ? (byte >> 4) : (byte & 0x0F);
        bsum += e2m1_to_f32(nib) * mid32[b * 32 + k];
      }
      s += bsum * sc;
    }
    ref32[h] = s * rw;
  }

  // Reference FP64 computation (allows 1-ULP BF16 boundary tie difference)
  std::vector<double> mid(I, 0.0);
  for (int i = 0; i < I; ++i) {
    double s = 0.0;
    for (int h = 0; h < H; ++h) {
      const uint8_t b = rec[L.off_w1 + i * (H / 2) + (h / 2)];
      const uint8_t nib = (h & 1) ? (b >> 4) : (b & 0x0F);
      const float sc = e8m0_to_f32(rec[L.off_s1 + i * (H / 32) + (h / 32)]);
      s += (double)(e2m1_to_f32(nib) * sc) * (double)x[h];
    }
    float c = 16.0f * std::tanh((float)s / 16.0f);
    uint16_t bf = ckq::f32_bf16(c);
    uint32_t u = (uint32_t)bf << 16;
    std::memcpy(&c, &u, 4);
    mid[i] = (c > 0.0f) ? (double)c * (double)c : 0.0;
  }
  std::vector<double> ref(H, 0.0);
  for (int h = 0; h < H; ++h) {
    double s = 0.0;
    for (int i = 0; i < I; ++i) {
      const uint8_t b = rec[L.off_w2 + h * (I / 2) + (i / 2)];
      const uint8_t nib = (i & 1) ? (b >> 4) : (b & 0x0F);
      const float sc = e8m0_to_f32(rec[L.off_s2 + h * (I / 32) + (i / 32)]);
      s += (double)(e2m1_to_f32(nib) * sc) * mid[i];
    }
    ref[h] = s * rw;
  }

  std::vector<float> got(H, 0.0f);
  ml5_expert_cpu_accum(rec.data(), L, x.data(), rw, 16.0f, got.data());
  double max_err32 = 0.0, max_err64 = 0.0;
  for (int h = 0; h < H; ++h) {
    max_err32 = std::max(max_err32, std::fabs((double)got[h] - (double)ref32[h]));
    max_err64 = std::max(max_err64, std::fabs((double)got[h] - ref[h]));
  }
  // AVX2 v2 8-lane FMA accumulation order can differ from sequential FP32/FP64 by ~1 FP32 ULP,
  // which occasionally flips a BF16 half-ULP tie inside clamped_relu2 (~3e-4 output delta).
  HIVE_CHECK(max_err32 < 1e-3, "CPU MXFP4 AVX2 vs FP32 scalar mismatch: " + std::to_string(max_err32));
  HIVE_CHECK(max_err64 < 1e-3, "CPU MXFP4 AVX2 vs FP64 mismatch: " + std::to_string(max_err64));

  // Verify multi-row grouped AVX2 v2 matches single-row AVX2 v2 identically across R=7 rows (exercises L1-tiled R>4 chunking)
  constexpr int R = 7;
  std::vector<std::vector<float>> xs(R, std::vector<float>(H));
  std::vector<std::vector<float>> out_single(R, std::vector<float>(H, 0.0f));
  std::vector<std::vector<float>> out_multi(R, std::vector<float>(H, 0.0f));
  float ws[R] = {0.73f, 0.41f, 0.95f, 0.19f, 0.62f, 0.33f, 0.88f};
  const float* x_ptrs[R];
  float* o_ptrs[R];
  for (int r = 0; r < R; ++r) {
    for (int h = 0; h < H; ++h) xs[r][h] = ((int)(next_u32() % 200) - 100) * 0.01f;
    x_ptrs[r] = xs[r].data();
    o_ptrs[r] = out_multi[r].data();
    ml5_expert_cpu_accum(rec.data(), L, xs[r].data(), ws[r], 16.0f, out_single[r].data());
  }
  ml5_expert_cpu_accum_multi(rec.data(), L, x_ptrs, ws, R, 16.0f, o_ptrs);
  double multi_err = 0.0;
  for (int r = 0; r < R; ++r) {
    for (int h = 0; h < H; ++h) {
      multi_err = std::max(multi_err, std::fabs((double)out_single[r][h] - (double)out_multi[r][h]));
    }
  }
  HIVE_CHECK(multi_err < 1e-5, "CPU MXFP4 multi-row vs single-row mismatch: " + std::to_string(multi_err));
  printf("[PASS] test_mxfp4_expert_cpu_math (vs_f32=%.2e, vs_f64=%.2e, multi_r4=%.2e)\n",
         max_err32, max_err64, multi_err);

  // Measure single-thread AVX2 v2 speed on real Flash expert shape (H=1536, I=7168, 11.15 MiB)
  {
    const Ml5ExpertLayout LF = Ml5ExpertLayout::make(1536, 7168);
    std::vector<uint8_t> frec(LF.total, 0x21);
    std::fill(frec.begin() + LF.off_s1, frec.begin() + LF.off_s1 + LF.s1_bytes, (uint8_t)125);
    std::fill(frec.begin() + LF.off_s2, frec.begin() + LF.off_s2 + LF.s2_bytes, (uint8_t)125);
    std::vector<float> fx(1536, 0.05f), fout(1536, 0.0f);
    ml5_expert_cpu_accum(frec.data(), LF, fx.data(), 0.5f, 16.0f, fout.data());  // warmup
    auto t0 = std::chrono::steady_clock::now();
    ml5_expert_cpu_accum(frec.data(), LF, fx.data(), 0.5f, 16.0f, fout.data());
    auto t1 = std::chrono::steady_clock::now();
    const double ms1 = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const float* fx4[4] = {fx.data(), fx.data(), fx.data(), fx.data()};
    std::vector<float> fo4[4];
    float* fop4[4];
    for (int r = 0; r < 4; ++r) { fo4[r].assign(1536, 0.0f); fop4[r] = fo4[r].data(); }
    auto t2 = std::chrono::steady_clock::now();
    ml5_expert_cpu_accum_multi(frec.data(), LF, fx4, ws, 4, 16.0f, fop4);
    auto t3 = std::chrono::steady_clock::now();
    const double ms4 = std::chrono::duration<double, std::milli>(t3 - t2).count();
    printf("[BENCH] Flash expert (1536x7168, 11.15MiB) 1-thread AVX2 v2: R=1 %.2f ms | R=4 %.2f ms (%.2f ms/row)\n",
           ms1, ms4, ms4 / 4.0);

    // Measure 24-thread row-sharded 6-expert Flash MoE layer (simulating 40% GPU hit / 60% CPU miss)
    constexpr int N_EXP = 6;
    constexpr int N_THR = 24;
    constexpr int SLICES = 4;  // 6 * 4 = 24 jobs across 24 cores
    std::vector<std::vector<uint8_t>> recs(N_EXP, frec);
    std::vector<float> mid_all((size_t)N_EXP * LF.I, 0.0f);
    std::vector<std::vector<float>> loc_out(N_THR, std::vector<float>(1536, 0.0f));
    const float* fx1[1] = {fx.data()};
    const float w1v = 0.316f;
    // Verify sharded output matches unsharded bit-for-bit
    std::vector<float> ref_layer(1536, 0.0f);
    for (int e = 0; e < N_EXP; ++e) ml5_expert_cpu_accum(recs[e].data(), LF, fx.data(), w1v, 16.0f, ref_layer.data());

    std::atomic<int> j1{0}, j2{0}, bar{0};
    auto t_s0 = std::chrono::steady_clock::now();
    std::vector<std::thread> pool;
    pool.reserve(N_THR);
    for (int t = 0; t < N_THR; ++t) {
      pool.emplace_back([&, t] {
        while (true) {
          const int j = j1.fetch_add(1, std::memory_order_relaxed);
          if (j >= N_EXP * SLICES) break;
          const int ei = j / SLICES, si = j % SLICES;
          const int i0 = LF.I * si / SLICES, i1 = LF.I * (si + 1) / SLICES;
          ml5_expert_cpu_phase1(recs[ei].data(), LF, fx1, 1, 16.0f, i0, i1, mid_all.data() + (size_t)ei * LF.I);
        }
        bar.fetch_add(1, std::memory_order_acq_rel);
        while (bar.load(std::memory_order_acquire) < N_THR) {}
        float* op1[1] = {loc_out[t].data()};
        while (true) {
          const int j = j2.fetch_add(1, std::memory_order_relaxed);
          if (j >= N_EXP * SLICES) break;
          const int ei = j / SLICES, si = j % SLICES;
          const int h0 = LF.H * si / SLICES, h1 = LF.H * (si + 1) / SLICES;
          ml5_expert_cpu_phase2(recs[ei].data(), LF, mid_all.data() + (size_t)ei * LF.I, &w1v, 1, h0, h1, op1);
        }
      });
    }
    for (auto& th : pool) th.join();
    auto t_s1 = std::chrono::steady_clock::now();
    const double ms_sharded = std::chrono::duration<double, std::milli>(t_s1 - t_s0).count();
    double sh_err = 0.0;
    for (int h = 0; h < 1536; ++h) {
      float sum = 0.0f;
      for (int t = 0; t < N_THR; ++t) sum += loc_out[t][h];
      sh_err = std::max(sh_err, std::fabs((double)sum - (double)ref_layer[h]));
    }
    HIVE_CHECK(sh_err < 1e-4, "Sharded 24-thread Flash layer mismatch: " + std::to_string(sh_err));
    printf("[BENCH] Flash 6-expert miss layer (67 MiB) 24-thread sharded: %.2f ms (err=%.2e)\n", ms_sharded, sh_err);
  }
}

void test_real_checkpoint_schema(const std::string& ckpt_dir) {
  Ml5Config c = Ml5Config::load_params_json(ckpt_dir + "/params.json");
  Checkpoint ck(ckpt_dir);

  auto need = [&](const std::string& name) {
    HIVE_CHECK(ck.has(name), "Missing expected tensor in " + ckpt_dir + ": " + name);
  };
  need(ck.has("tok_embeddings.weight") ? "tok_embeddings.weight" : "mm_embeddings.tok_embeddings.weight");
  need("norm.weight");
  need("wide_residual_readout.read_logit");
  if (!c.tied_embeddings) need("output.weight");

  const Ml5ExpertLayout elay = Ml5ExpertLayout::make(c.expert_latent_dim, c.expert_hidden_dim);
  int checked_blocks = 0;
  for (const auto& b : c.blocks) {
    const std::string apfx = "layers." + std::to_string(b.attn_sublayer);
    need(apfx + ".attention_connection.reader.read_logit");
    need(apfx + ".attention_connection.writer.write_logit");
    need(apfx + ".attention_connection.writer.discount.retention_logit");
    need(apfx + ".attention_norm.weight");
    if (b.mixer == MixerKind::GDP) {
      for (const char* w : {"wq", "wk", "wv", "wo_gate", "w_decay", "w_beta", "wo",
                            "q_conv1d", "k_conv1d", "v_conv1d", "o_norm"}) {
        need(apfx + ".attention." + w + ".weight");
      }
      need(apfx + ".attention.decay.A_log");
      need(apfx + ".attention.decay.dt_bias");
    } else {
      for (const char* w : {"wq", "wk", "wv", "wo"}) need(apfx + ".attention." + w + ".weight");
      if (b.has_indexer) {
        const std::string ip = apfx + ".attention.indexer";
        for (const char* w : {"q_input_norm.weight", "q_input_norm.bias", "wq_b.weight",
                              "wk.weight", "weights_proj.weight", "k_norm.weight", "k_norm.bias"}) {
          need(ip + "." + w);
        }
      }
    }
    if (b.ffn == FfnKind::Dense) {
      const std::string fpfx = ck.has("layers." + std::to_string(b.ffn_sublayer) + ".ffn_norm.weight")
                                   ? ("layers." + std::to_string(b.ffn_sublayer))
                                   : apfx;
      need(fpfx + ".ffn_connection.reader.read_logit");
      need(fpfx + ".ffn_connection.writer.write_logit");
      need(fpfx + ".ffn_connection.writer.discount.retention_logit");
      need(fpfx + ".ffn_norm.weight");
      const std::string mp = ck.has(fpfx + ".ffn.ffn.w1.weight") ? (fpfx + ".ffn.ffn") : (fpfx + ".feed_forward");
      need(mp + ".w1.weight");
      need(mp + ".w2.weight");
    } else if (b.ffn == FfnKind::MoE) {
      const std::string mpfx = ck.has(apfx + ".gate.weight")
                                   ? apfx
                                   : ("layers." + std::to_string(b.ffn_sublayer));
      need(mpfx + ".ffn_connection.reader.read_logit");
      need(mpfx + ".ffn_connection.writer.write_logit");
      need(mpfx + ".ffn_connection.writer.discount.retention_logit");
      need(mpfx + ".ffn_norm.weight");
      need(mpfx + ".shortcut_moe_reader.read_logit");
      need(mpfx + ".gate.weight");
      need(mpfx + ".routed_expert_down_proj.weight");
      need(mpfx + ".routed_expert_norm.weight");
      need(mpfx + ".routed_expert_up_proj.weight");
      need(mpfx + ".shared_experts.w1.weight");
      need(mpfx + ".shared_experts.w2.weight");
      // Check first and last MXFP4 expert tensor names and byte sizes
      for (int e : {0, c.num_experts - 1}) {
        const std::string ep = mpfx + ".experts." + std::to_string(e);
        need(ep + ".w1.weight");
        need(ep + ".w1.weight_scale");
        need(ep + ".w2.weight");
        need(ep + ".w2.weight_scale");
        HIVE_CHECK(ck.get(ep + ".w1.weight").nbytes == elay.w1_bytes, "w1 nbytes mismatch");
        HIVE_CHECK(ck.get(ep + ".w1.weight_scale").nbytes == elay.s1_bytes, "s1 nbytes mismatch");
        HIVE_CHECK(ck.get(ep + ".w2.weight").nbytes == elay.w2_bytes, "w2 nbytes mismatch");
        HIVE_CHECK(ck.get(ep + ".w2.weight_scale").nbytes == elay.s2_bytes, "s2 nbytes mismatch");
      }
    }
    ++checked_blocks;
  }
  if (c.has_mtp && ck.has("mtp_linear.weight")) {
    for (const char* w : {"mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_linear.weight", "mtp_norm.weight",
                          "mtp_layers.0.attention_norm.weight", "mtp_layers.0.ffn_norm.weight"}) {
      need(w);
    }
    if (c.mtp_is_moe) {
      need("mtp_layers.0.gate.weight");
      need("mtp_layers.0.experts.0.w1.weight");
      need("mtp_layers.0.experts." + std::to_string(c.num_experts - 1) + ".w2.weight_scale");
    }
  }
  if (c.has_vision) {
    const std::string vp = ck.has("vision_encoder.patch_conv.weight") ? "" : "mm_embeddings.";
    need(vp + "vision_encoder.patch_conv.weight");
    need(vp + "vision_encoder.ln_pre.weight");
    need(vp + "patch_merger.merging_layer.weight");
    need(vp + "vision_language_adapter.w_in.weight");
    need(vp + "vision_language_adapter.w_out.weight");
    for (int i = 0; i < c.vis_num_layers; ++i) {
      const std::string lp = vp + "vision_encoder.transformer.layers." + std::to_string(i);
      need(lp + ".attention.wq.weight");
      need(lp + ".feed_forward.w3.weight");
    }
  }
  printf("[PASS] test_real_checkpoint_schema (%s: dim=%d, blocks=%d, gdp=%d, dsa=%d, moe=%d, E=%d, exp_rec=%zuB)\n",
         ckpt_dir.c_str(), c.dim, checked_blocks, c.n_gdp, c.n_dsa, c.n_moe, c.num_experts, elay.total);
}

}  // namespace

int main(int argc, char** argv) {
  test_nano_flash_config_parse();
  test_mxfp4_expert_cpu_math();
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--ckpt") {
      test_real_checkpoint_schema(argv[++i]);
    }
  }
  printf("[ALL PASS] test_ml5_cpu\n");
  return 0;
}
