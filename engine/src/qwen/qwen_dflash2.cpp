// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#include "hive/qwen/qwen_dflash2.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <stdexcept>

#include "hive/glm/glm_kernels.h"
#include "hive/model_kernels.h"
#include "hive/qwen/fn_gemv.h"
#include "hive/safetensors.h"
#include "nlohmann/json.hpp"

namespace hive::qwen {
namespace {
constexpr int H = QwenDFlash2Config::hidden;
constexpr int L = QwenDFlash2Config::layers;
constexpr int Heads = QwenDFlash2Config::heads;
constexpr int KvHeads = QwenDFlash2Config::kv_heads;
constexpr int KV = QwenDFlash2Config::kv_dim;
constexpr int I = QwenDFlash2Config::inter;
constexpr int ConvProj = QwenDFlash2Config::conv_proj;
constexpr int Rank = QwenDFlash2Config::rank;
constexpr int Top = QwenDFlash2Config::top_k;

void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error("QwenDFlash2: " + message);
}

class Weights {
 public:
  Weights(const std::string& dir, cudaStream_t stream) : stream_(stream) {
    std::ifstream index(dir + "/model.safetensors.index.json");
    if (index) index_ = std::make_unique<Checkpoint>(dir);
    else single_ = std::make_unique<SafetensorsFile>(dir + "/model.safetensors");
  }
  DevBuf load(const std::string& name, std::initializer_list<int64_t> shape, size_t& total) {
    const TensorInfo* t = index_ ? &index_->get(name) : single_->find(name);
    require(t && t->dtype == "BF16" && t->shape == std::vector<int64_t>(shape), "missing or invalid BF16 tensor " + name);
    require(t->nbytes == (size_t)t->numel() * sizeof(bf16), "invalid byte count for " + name);
    DevBuf b(t->nbytes);
    // Queue H2D on the engine's non-blocking stream so subsequent fn_quant8 / D2D copies on stream_
    // cannot race with a stream-0 pageable staging DMA under HIVE_SLEEP_VMM=1 (where devmem::alloc does not sync stream 0).
    CUDA_CHECK(cudaMemcpyAsync(b.p, t->data, t->nbytes, cudaMemcpyHostToDevice, stream_));
    total += t->nbytes;
    return b;
  }
 private:
  cudaStream_t stream_ = nullptr;
  std::unique_ptr<Checkpoint> index_;
  std::unique_ptr<SafetensorsFile> single_;
};
}  // namespace

const char* dflash2_dir() {
  const char* dir = getenv("HIVE_QWEN_DFLASH2_DIR");
  return dir && *dir && std::strcmp(dir, "0") != 0 ? dir : nullptr;
}

int dflash2_max_drafts() {
  const char* v = getenv("HIVE_QWEN_DFLASH2_K");
  int k = v && *v ? std::clamp(std::atoi(v), 1, 7) : 7;
  if (const char* m = getenv("HIVE_QWEN_MTP_K"); m && *m) k = std::min(k, std::clamp(std::atoi(m), 0, 7));
  return k;
}

DFlash2CaptureMode dflash2_capture_mode() {
  const char* v = getenv("HIVE_QWEN_DFLASH2_CAPTURE");
  if (!v || !*v) return DFlash2CaptureMode::HcMix;
  if (!std::strcmp(v, "mean") || !std::strcmp(v, "hc_mean")) return DFlash2CaptureMode::HcMean;
  if (!std::strcmp(v, "mix_same") || !std::strcmp(v, "hc_mix_same")) return DFlash2CaptureMode::HcMixSame;
  if (!std::strcmp(v, "mlp_mix") || !std::strcmp(v, "hc_mlp_mix")) return DFlash2CaptureMode::HcMlpMix;
  if (!std::strcmp(v, "mixer") || !std::strcmp(v, "hc_mixer")) return DFlash2CaptureMode::HcMixer;
  if (!std::strcmp(v, "stream0") || !std::strcmp(v, "hc_stream0")) return DFlash2CaptureMode::HcStream0;
  return DFlash2CaptureMode::HcMix;
}

const char* dflash2_capture_mode_name(DFlash2CaptureMode m) {
  switch (m) {
    case DFlash2CaptureMode::HcMean: return "hc_mean";
    case DFlash2CaptureMode::HcMixSame: return "hc_mix_same";
    case DFlash2CaptureMode::HcMlpMix: return "hc_mlp_mix";
    case DFlash2CaptureMode::HcMixer: return "hc_mixer";
    case DFlash2CaptureMode::HcStream0: return "hc_stream0";
    default: return "hc_mix";
  }
}

std::string dflash2_cache_identity() {
  const char* dir = dflash2_dir();
  if (!dir) return {};
  std::map<std::string, std::string> files;
  for (const auto& e : std::filesystem::directory_iterator(dir)) {
    const auto ext = e.path().extension();
    if (e.is_regular_file() && (ext == ".json" || ext == ".safetensors"))
      files[e.path().filename().string()] = std::to_string(e.file_size()) + ":" + std::to_string(e.last_write_time().time_since_epoch().count());
  }
  std::string id = "\nQwenDFlash2-cache-v1:" + std::filesystem::canonical(dir).string() + ":" +
                   dflash2_capture_mode_name(dflash2_capture_mode());
  for (const auto& [name, value] : files) id += "\n" + name + ":" + value;
  return id;
}

QwenDFlash2Config QwenDFlash2Config::load(const std::string& dir) {
  std::ifstream f(dir + "/config.json");
  require(bool(f), "cannot open config.json in " + dir);
  const auto j = nlohmann::json::parse(f);
  const auto& d = j.at("dflash_config");
  for (const auto& [name, expected] : std::map<std::string, int>{
           {"num_hidden_layers", L}, {"hidden_size", H}, {"intermediate_size", I},
           {"num_attention_heads", Heads}, {"num_key_value_heads", KvHeads}, {"head_dim", head_dim}, {"vocab_size", 248320}})
    require(j.at(name).get<int>() == expected, "unsupported " + name);
  for (const auto& [name, expected] : std::map<std::string, int>{
           {"block_size", block}, {"conv_group_size", 16}, {"conv_kernel_size", 2},
           {"selector_rank", Rank}, {"selector_top_k", Top}})
    require(d.at(name).get<int>() == expected, "unsupported " + name);
  QwenDFlash2Config c;
  c.target_layers = d.at("target_layer_ids").get<std::array<int, L>>();
  for (int lid : c.target_layers) require(lid >= 0 && lid < 39, "target_layer_id out of range [0, 38]");
  require(!j.value("attention_bias", false) && j.value("hidden_act", "silu") == "silu", "attention bias or activation is unsupported");
  require(!j.value("use_gemma_norm", false), "gemma norm is unsupported in QwenDFlash2");
  c.is_causal = j.value("is_causal", true);
  if (j.contains("layer_types")) {
    const auto lt = j.at("layer_types").get<std::vector<std::string>>();
    for (const auto& s : lt) require(s == "sliding_attention", "only sliding_attention layers are supported");
  }
  c.window = j.at("sliding_window").get<int>();
  require(c.window > 0 && c.window <= 8192, "sliding_window must be in 1..8192");
  c.mask = d.at("mask_token_id").get<int>();
  require(c.mask >= 0 && c.mask < c.vocab, "mask_token_id outside vocabulary");
  c.eps = j.at("rms_norm_eps").get<float>();
  c.theta = j.value("rope_theta", 10000000.f);
  if (j.contains("rope_parameters") && j.at("rope_parameters").is_object()) {
    const auto& r = j.at("rope_parameters");
    require(r.value("rope_type", "default") == "default", "only default RoPE is supported");
    c.theta = r.value("rope_theta", c.theta);
  }
  if (j.contains("rope_scaling") && j.at("rope_scaling").is_object()) {
    const auto& r = j.at("rope_scaling");
    require(r.value("rope_type", "default") == "default", "only default rope_scaling is supported");
    c.theta = r.value("rope_theta", c.theta);
  }
  auto value = [&](const char* key, float fallback) {
    const auto& src = d.contains(key) ? d : j;
    return src.contains(key) && !src.at(key).is_null() ? src.at(key).get<float>() : fallback;
  };
  c.embedding_scale = value("input_embedding_scale", 1.f);
  c.output_multiplier = value("output_multiplier", 1.f);
  c.softcap = value("final_logit_softcapping", 0.f);
  require(std::isfinite(c.eps) && c.eps > 0 && std::isfinite(c.theta) && c.theta > 0 && std::isfinite(c.embedding_scale) &&
          std::isfinite(c.output_multiplier) && std::isfinite(c.softcap), "non-finite or invalid numeric configuration");
  return c;
}

void QwenDFlash2State::reserve(int64_t sequence_cap, const QwenDFlash2Config& cfg) {
  require(sequence_cap > 0, "sequence capacity must be positive");
  capacity = (int)std::min<int64_t>(sequence_cap, cfg.window + cfg.block);
  length = 0;
  for (int l = 0; l < L; ++l) {
    key[l].reserve((size_t)capacity * KV * 2);
    value[l].reserve((size_t)capacity * KV * 2);
  }
}
size_t QwenDFlash2State::bytes_at(int64_t positions) const { return (size_t)std::clamp<int64_t>(positions, 0, capacity) * KV * 2; }
size_t QwenDFlash2State::grow_cost(int64_t positions) const {
  const size_t b = bytes_at(positions);
  size_t total = 0;
  for (int l = 0; l < L; ++l) total += key[l].grow_cost(b) + value[l].grow_cost(b);
  return total;
}
bool QwenDFlash2State::ensure(int64_t positions) {
  for (int l = 0; l < L; ++l) if (!key[l].ensure(bytes_at(positions)) || !value[l].ensure(bytes_at(positions))) return false;
  return true;
}
void QwenDFlash2State::truncate(int64_t committed) {
  require(committed >= 0 && committed <= length && length - committed <= QwenDFlash2Config::block, "rollback exceeds retained context");
  length = committed;
}
size_t QwenDFlash2State::trim(int64_t positions) {
  size_t freed = 0;
  for (int l = 0; l < L; ++l) freed += key[l].trim(bytes_at(positions)) + value[l].trim(bytes_at(positions));
  return freed;
}

QwenDFlash2::QwenDFlash2(const std::string& dir, cudaStream_t stream, int max_chunk)
    : cfg_(QwenDFlash2Config::load(dir)), cap_mode_(dflash2_capture_mode()), stream_(stream), blas_(stream) {
  require(max_chunk >= 8, "work rows must cover one block");
  const char* qenv = getenv("HIVE_QWEN_DFLASH2_INT8");
  use_int8_ = !(qenv && strcmp(qenv, "0") == 0);
  const char* genv = getenv("HIVE_QWEN_DFLASH2_GRAPH");
  use_graph_ = !(genv && strcmp(genv, "0") == 0);
  Weights w(dir, stream_);
  auto load = [&](const std::string& n, std::initializer_list<int64_t> s) { return w.load(n, s, weight_bytes_); };
  auto make_mat = [&](DevBuf&& bf, int out, int in, bool keep_bf16) {
    DMat m;
    m.out = out; m.in = in;
    const size_t bf_b = bf.n;
    m.bf = std::move(bf);
    if (use_int8_ && fn_gemv8_ok(out, in, 128, 1)) {
      m.q8.alloc((size_t)out * in);
      m.s8.alloc((size_t)out * ((in + 127) / 128) * 4);
      fn_quant8(m.bf.as<bf16>(), out, in, 2, 128, m.q8.as<uint8_t>(), m.s8.as<float>(), stream_);
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      weight_bytes_ += m.q8.n + m.s8.n;
      if (keep_bf16) weight_bytes_ += bf_b;
      else m.bf = DevBuf{};
    } else {
      weight_bytes_ += bf_b;
    }
    return m;
  };
  auto load_mat = [&](const std::string& n, int out, int in, bool keep_bf16) {
    size_t bf_b = 0;
    return make_mat(w.load(n, {out, in}, bf_b), out, in, keep_bf16);
  };
  fc_ = load_mat("fc.weight", H, L * H, true);
  hidden_norm_ = load("hidden_norm.weight", {H});
  norm_ = load("norm.weight", {H});
  for (int l = 0; l < L; ++l) {
    auto& a = layers_[l];
    const std::string p = "layers." + std::to_string(l) + ".", attn = p + "self_attn.";
    a.input_norm = load(p + "input_layernorm.weight", {H});
    a.post_norm = load(p + "post_attention_layernorm.weight", {H});
    size_t qb = 0, kb = 0, vb = 0, gb = 0, ub = 0;
    DevBuf q_bf = w.load(attn + "q_proj.weight", {H, H}, qb);
    DevBuf k_bf = w.load(attn + "k_proj.weight", {KV, H}, kb);
    DevBuf v_bf = w.load(attn + "v_proj.weight", {KV, H}, vb);
    DevBuf qkv_bf, kv_bf;
    qkv_bf.alloc(qb + kb + vb);
    kv_bf.alloc(kb + vb);
    CUDA_CHECK(cudaMemcpyAsync(qkv_bf.as<uint8_t>(), q_bf.p, qb, cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(qkv_bf.as<uint8_t>() + qb, k_bf.p, kb, cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(qkv_bf.as<uint8_t>() + qb + kb, v_bf.p, vb, cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(kv_bf.as<uint8_t>(), k_bf.p, kb, cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(kv_bf.as<uint8_t>() + kb, v_bf.p, vb, cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    q_bf = DevBuf{}; k_bf = DevBuf{}; v_bf = DevBuf{};
    a.qkv = make_mat(std::move(qkv_bf), H + 2 * KV, H, false);
    a.kv = make_mat(std::move(kv_bf), 2 * KV, H, true);
    a.o = load_mat(attn + "o_proj.weight", H, H, false);
    a.q_norm = load(attn + "q_norm.weight", {128});
    a.k_norm = load(attn + "k_norm.weight", {128});
    DevBuf g_bf = w.load(p + "mlp.gate_proj.weight", {I, H}, gb);
    DevBuf u_bf = w.load(p + "mlp.up_proj.weight", {I, H}, ub);
    DevBuf gu_bf;
    gu_bf.alloc(gb + ub);
    CUDA_CHECK(cudaMemcpyAsync(gu_bf.as<uint8_t>(), g_bf.p, gb, cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(gu_bf.as<uint8_t>() + gb, u_bf.p, ub, cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    g_bf = DevBuf{}; u_bf = DevBuf{};
    a.gate_up = make_mat(std::move(gu_bf), 2 * I, H, false);
    a.down = load_mat(p + "mlp.down_proj.weight", H, I, false);
    for (auto [name, conv] : {std::pair{"attention_conv.", &a.attention_conv}, std::pair{"mlp_conv.", &a.mlp_conv}}) {
      conv->base = load(p + name + "base_kernel", {2, 2, H});
      conv->projection = load_mat(p + name + "kernel_projection.weight", ConvProj, H, false);
    }
  }
  selector_projection_ = load_mat("candidate_selector.hidden_projection.weight", Rank, H, false);
  predecessor_ = load("candidate_selector.predecessor_codebook", {cfg_.vocab, Rank});
  successor_ = load("candidate_selector.successor_codebook", {cfg_.vocab, Rank});
  // Complete all async H2D copies from Weights' mmap before w goes out of scope.
  CUDA_CHECK(cudaStreamSynchronize(stream_));

  context_rows_ = cfg_.window + cfg_.block;
  for (auto* b : {&context_, &context_norm_}) b->alloc((size_t)context_rows_ * H * 2);
  context_kv_.alloc((size_t)context_rows_ * (2 * KV) * 2);
  for (auto* b : {&emb_d_, &hidden_, &normed_, &convolved_, &branch_, &finished_, &q_, &attention_, &packed_}) b->alloc((size_t)kMaxBatchRows * H * 2);
  qkv_buf_.alloc((size_t)kMaxBatchRows * (H + 2 * KV) * 2);
  dynamic_.alloc((size_t)kMaxBatchRows * ConvProj * 2);
  for (auto* b : {&k_, &v_}) b->alloc((size_t)kMaxBatchRows * KV * 2);
  gu_buf_.alloc((size_t)kMaxBatchRows * (2 * I) * 2);
  activation_.alloc((size_t)kMaxBatchRows * I * 2);
  partial_.alloc(df2::attention_bytes(cfg_.window + cfg_.block, kMaxBatchRows));
  projected_.alloc((size_t)kMaxBatchRows * Rank * 2);
  logits_.alloc((size_t)32 * cfg_.vocab * 4);
  candidates_.alloc((size_t)kMaxBatchRows * Top * 4);
  const int tk_parts = df2::topk16_parts(cfg_.vocab);
  topk_val_.alloc((size_t)kMaxBatchRows * tk_parts * Top * 4);
  topk_idx_.alloc((size_t)kMaxBatchRows * tk_parts * Top * 4);
  ids_.alloc((size_t)kMaxBatchRows * 4);
  confidence_.alloc((size_t)kMaxBatchRows * 4);
  raw_.alloc((size_t)kMaxBatchRows * 4);
  anchors_d_.alloc(16 * 4);
  params_d_.alloc(sizeof(Df2StepParams));
  bparams_d_.alloc(sizeof(Df2BatchParams));
  q_ids_d_.alloc((size_t)8 * Top * 4);
  q_probs_d_.alloc((size_t)8 * Top * 4);
  CUDA_CHECK(cudaMallocHost(&params_pin_, sizeof(Df2StepParams)));
  CUDA_CHECK(cudaMallocHost(&bparams_pin_, sizeof(Df2BatchParams)));
  CUDA_CHECK(cudaMallocHost(&ids_pin_, kMaxBatchRows * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&conf_pin_, kMaxBatchRows * sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&q_ids_pin_, 8 * Top * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&q_probs_pin_, 8 * Top * sizeof(float)));

  auto c = std::make_unique<Capture>();
  c->hidden.alloc((size_t)context_rows_ * L * H * 2);
  captures_.push_back(std::move(c));

  fprintf(stderr, "[qwen] DFlash2: %.2f GiB %s weights (fused QKV+GateUp, graph %s), window %d, %s block of %d, taps [%d,%d,%d,%d,%d] (%s), selector top-%d rank-%d\n",
          weight_bytes_ / 1073741824.0, use_int8_ ? "INT8+BF16" : "BF16", use_graph_ ? "on" : "off", cfg_.window,
          cfg_.is_causal ? "causal" : "non-causal", QwenDFlash2Config::block,
          cfg_.target_layers[0], cfg_.target_layers[1], cfg_.target_layers[2], cfg_.target_layers[3], cfg_.target_layers[4],
          dflash2_capture_mode_name(cap_mode_), Top, Rank);
}

QwenDFlash2::~QwenDFlash2() {
  for (auto& kv : draft_graphs_) if (kv.second) cudaGraphExecDestroy(kv.second);
  for (auto& kv : batch_graphs_) if (kv.second) cudaGraphExecDestroy(kv.second);
  if (params_pin_) cudaFreeHost(params_pin_);
  if (bparams_pin_) cudaFreeHost(bparams_pin_);
  if (ids_pin_) cudaFreeHost(ids_pin_);
  if (conf_pin_) cudaFreeHost(conf_pin_);
  if (q_ids_pin_) cudaFreeHost(q_ids_pin_);
  if (q_probs_pin_) cudaFreeHost(q_probs_pin_);
}

QwenDFlash2::CaptureLease::~CaptureLease() {
  if (owner && data) owner->captures_.push_back(std::move(data));
}

QwenDFlash2::CaptureLease QwenDFlash2::capture(int rows, const MakeRoom& room) {
  require(rows > 0, "empty target forward");
  std::unique_ptr<Capture> c;
  if (!captures_.empty()) { c = std::move(captures_.back()); captures_.pop_back(); }
  else c = std::make_unique<Capture>();
  c->rows = std::min(rows, context_rows_);
  c->first = rows - c->rows;
  const size_t bytes = (size_t)c->rows * L * H * 2;
  if (bytes > c->hidden.n) { room(bytes); c->hidden.alloc(bytes); }
  return CaptureLease(this, std::move(c));
}

int QwenDFlash2::capture_slot(int layer) const {
  for (int i = 0; i < L; ++i) if (cfg_.target_layers[i] == layer) return i;
  return -1;
}

void QwenDFlash2::capture_mixed(Capture& c, int layer, const bf16* x, int rows, int row_offset) {
  const int slot = capture_slot(layer), first = std::max(c.first, row_offset), end = std::min(c.first + c.rows, row_offset + rows);
  if (slot < 0 || end <= first) return;
  df2::copy_mixed(x + (size_t)(first - row_offset) * H, c.hidden.as<bf16>() + (size_t)(first - c.first) * L * H, end - first, slot, stream_);
}

void QwenDFlash2::capture_mean(Capture& c, int layer, const bf16* streams, int rows, int row_offset) {
  const int slot = capture_slot(layer), first = std::max(c.first, row_offset), end = std::min(c.first + c.rows, row_offset + rows);
  if (slot < 0 || end <= first) return;
  df2::contract_mean(streams + (size_t)(first - row_offset) * 4 * H, c.hidden.as<bf16>() + (size_t)(first - c.first) * L * H, end - first, slot, stream_);
}

void QwenDFlash2::capture_stream0(Capture& c, int layer, const bf16* streams, int rows, int row_offset) {
  const int slot = capture_slot(layer), first = std::max(c.first, row_offset), end = std::min(c.first + c.rows, row_offset + rows);
  if (slot < 0 || end <= first) return;
  df2::copy_stream0(streams + (size_t)(first - row_offset) * 4 * H, c.hidden.as<bf16>() + (size_t)(first - c.first) * L * H, end - first, slot, stream_);
}

void QwenDFlash2::capture_mixed_raw(bf16* dst, int layer, const bf16* x, int rows) {
  const int slot = capture_slot(layer);
  if (slot < 0 || rows <= 0) return;
  df2::copy_mixed(x, dst, rows, slot, stream_);
}

void QwenDFlash2::capture_mean_raw(bf16* dst, int layer, const bf16* streams, int rows) {
  const int slot = capture_slot(layer);
  if (slot < 0 || rows <= 0) return;
  df2::contract_mean(streams, dst, rows, slot, stream_);
}

void QwenDFlash2::capture_stream0_raw(bf16* dst, int layer, const bf16* streams, int rows) {
  const int slot = capture_slot(layer);
  if (slot < 0 || rows <= 0) return;
  df2::copy_stream0(streams, dst, rows, slot, stream_);
}

void QwenDFlash2::linear(const DMat& w, const bf16* x, bf16* y, int rows) {
  if (w.q8.p && rows <= kMaxBatchRows && fn_gemv8_ok(w.out, w.in, 128, rows) && ((uintptr_t)x & 15) == 0 && ((uintptr_t)y & 15) == 0) {
    fn_gemv8(w.q8.as<uint8_t>(), w.s8.as<float>(), 2, 128, w.out, w.in, x, w.in, rows, y, w.out, stream_);
    return;
  }
  if (w.bf.p && rows <= 8 && w.in % 32 == 0 && ((uintptr_t)x & 15) == 0 && ((uintptr_t)y & 15) == 0) {
    fn_gemv_tc(w.bf.as<bf16>(), w.out, w.in, x, w.in, rows, y, w.out, nullptr, stream_);
    return;
  }
  require(w.bf.p != nullptr, "missing bf16 weight for large rows");
  blas_.gemm_bf16(x, w.bf.as<bf16>(), y, rows, w.out, w.in);
}

void QwenDFlash2::ensure_logits(int rows, int vocab) {
  const size_t need = (size_t)rows * vocab * 4;
  if (need > logits_.n) {
    for (auto& kv : draft_graphs_) if (kv.second) cudaGraphExecDestroy(kv.second);
    draft_graphs_.clear();
    draft_graph_seen_.clear();
    for (auto& kv : batch_graphs_) if (kv.second) cudaGraphExecDestroy(kv.second);
    batch_graphs_.clear();
    batch_graph_seen_.clear();
    logits_.alloc(need);
  }
}

void QwenDFlash2::append(QwenDFlash2State& s, int64_t start, const bf16* features, int rows) {
  require(rows > 0 && rows <= context_rows_ && rows <= s.capacity && start >= 0, "invalid context append");
  require(start == s.length || (start > s.length && rows >= s.capacity), "noncontiguous target features");
  require(s.key[0].mapped >= s.bytes_at(start + rows), "unmapped context cache");
  linear(fc_, features, context_.as<bf16>(), rows);
  df2::norm(context_.as<bf16>(), hidden_norm_.as<bf16>(), context_norm_.as<bf16>(), rows, H, cfg_.eps, stream_);
  for (int l = 0; l < L; ++l) {
    const auto& a = layers_[l];
    linear(a.kv, context_norm_.as<bf16>(), context_kv_.as<bf16>(), rows);
    df2::kv_norm_rope_cache(context_kv_.as<bf16>(), a.k_norm.as<bf16>(), s.key[l].as<bf16>(), s.value[l].as<bf16>(),
                            rows, start, s.capacity, cfg_.eps, cfg_.theta, stream_);
  }
  s.length = start + rows;
}

void QwenDFlash2::prepare(const Conv& c, const bf16* x, int rows, int block_rows) {
  linear(c.projection, x, dynamic_.as<bf16>(), rows);
  df2::convolve(x, dynamic_.as<bf16>(), c.base.as<bf16>(), convolved_.as<bf16>(), rows, block_rows, 0, stream_);
}

void QwenDFlash2::forward_indirect_body(int rows, int parts_bucket) {
  df2::scale_embedding(emb_d_.as<bf16>(), hidden_.as<bf16>(), rows * H, cfg_.embedding_scale, stream_);
  const Df2StepParams* p = params_d_.as<Df2StepParams>();
  for (const auto& a : layers_) {
    const int l = (int)(&a - layers_.data());
    df2::norm(hidden_.as<bf16>(), a.input_norm.as<bf16>(), normed_.as<bf16>(), rows, H, cfg_.eps, stream_);
    prepare(a.attention_conv, normed_.as<bf16>(), rows, rows);
    linear(a.qkv, convolved_.as<bf16>(), qkv_buf_.as<bf16>(), rows);
    df2::qkv_split_norm_rope(qkv_buf_.as<bf16>(), a.q_norm.as<bf16>(), a.k_norm.as<bf16>(),
                             q_.as<bf16>(), k_.as<bf16>(), v_.as<bf16>(), rows, 0, p, cfg_.eps, cfg_.theta, stream_);
    df2::attention_indirect(q_.as<bf16>(), k_.as<bf16>(), v_.as<bf16>(), p, l, rows, parts_bucket,
                            cfg_.window, cfg_.is_causal, partial_.as<float>(), attention_.as<bf16>(), stream_);
    linear(a.o, attention_.as<bf16>(), branch_.as<bf16>(), rows);
    df2::convolve(branch_.as<bf16>(), dynamic_.as<bf16>(), a.attention_conv.base.as<bf16>(), finished_.as<bf16>(), rows, rows, 1, stream_);
    glm::add_bf16(hidden_.as<bf16>(), finished_.as<bf16>(), rows * H, hidden_.as<bf16>(), stream_);
    df2::norm(hidden_.as<bf16>(), a.post_norm.as<bf16>(), normed_.as<bf16>(), rows, H, cfg_.eps, stream_);
    prepare(a.mlp_conv, normed_.as<bf16>(), rows, rows);
    linear(a.gate_up, convolved_.as<bf16>(), gu_buf_.as<bf16>(), rows);
    df2::silu_mul_gu(gu_buf_.as<bf16>(), activation_.as<bf16>(), rows, I, stream_);
    linear(a.down, activation_.as<bf16>(), branch_.as<bf16>(), rows);
    df2::convolve(branch_.as<bf16>(), dynamic_.as<bf16>(), a.mlp_conv.base.as<bf16>(), finished_.as<bf16>(), rows, rows, 1, stream_);
    glm::add_bf16(hidden_.as<bf16>(), finished_.as<bf16>(), rows * H, hidden_.as<bf16>(), stream_);
  }
  df2::norm(hidden_.as<bf16>(), norm_.as<bf16>(), hidden_.as<bf16>(), rows, H, cfg_.eps, stream_);
}

void QwenDFlash2::draft_single_graphed(const QwenDFlash2State& s, const bf16* emb_host_pinned, int rows, int32_t anchor,
                                       const Head& head, int head_vocab, const int32_t* vocab_map, int32_t* drafts, float* confidence,
                                       const Df2SampleSpec* sample, int32_t* q_ids_out, float* q_probs_out) {
  const int rps = rows - 1;
  const int V = head_vocab > 0 ? head_vocab : cfg_.vocab;
  require(rows >= 2 && rows <= 8 && s.capacity > 0 && anchor >= 0 && anchor < cfg_.vocab, "invalid graphed draft");
  ensure_logits(rps, V);

  const bool do_sample = (sample != nullptr && sample->temperature > 0.f);
  params_pin_->length = s.length;
  params_pin_->anchor = anchor;
  params_pin_->capacity = s.capacity;
  params_pin_->inv_temp = do_sample ? (1.f / sample->temperature) : 0.f;
  params_pin_->top_p = do_sample ? sample->top_p : 1.f;
  params_pin_->top_k = do_sample ? sample->top_k : 0;
  params_pin_->min_p = do_sample ? sample->min_p : 0.f;
  for (int i = 0; i < 7; ++i) params_pin_->u[i] = do_sample ? sample->u[i] : 0.f;
  for (int l = 0; l < L; ++l) {
    params_pin_->ck[l] = s.key[l].as<bf16>();
    params_pin_->cv[l] = s.value[l].as<bf16>();
  }
  CUDA_CHECK(cudaMemcpyAsync(params_d_.p, params_pin_, sizeof(Df2StepParams), cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(emb_d_.p, emb_host_pinned, (size_t)rows * H * 2, cudaMemcpyHostToDevice, stream_));

  const int context = (int)std::min<int64_t>(s.length, cfg_.window - 1);
  const int need_parts = std::max(1, (context + rows + 255) / 256);
  const int max_parts = std::max(1, (cfg_.window + 8 + 255) / 256);
  const int parts_bucket = need_parts <= 1 ? 1 : need_parts <= 2 ? 2 : need_parts <= 4 ? 4 : max_parts;

  auto body = [&] {
    forward_indirect_body(rows, parts_bucket);
    const bf16* h_pred = hidden_.as<bf16>() + H;
    head(h_pred, rps, logits_.as<float>());
    df2::logits_transform(logits_.as<float>(), rps * V, cfg_.output_multiplier, cfg_.softcap, stream_);
    linear(selector_projection_, h_pred, projected_.as<bf16>(), rps);
    df2::topk16(logits_.as<float>(), rps, V, topk_val_.as<float>(), topk_idx_.as<int32_t>(), candidates_.as<int32_t>(), stream_);
    df2::select_batch(projected_.as<bf16>(), predecessor_.as<bf16>(), successor_.as<bf16>(), logits_.as<float>(),
                      candidates_.as<int32_t>(), vocab_map, 1, rps, V, &params_d_.as<Df2StepParams>()->anchor,
                      ids_.as<int32_t>(), confidence_.as<float>(), stream_,
                      params_d_.as<Df2StepParams>(), q_ids_d_.as<int32_t>(), q_probs_d_.as<float>());
    CUDA_CHECK(cudaMemcpyAsync(ids_pin_, ids_.p, (size_t)rps * 4, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(conf_pin_, confidence_.p, (size_t)rps * 4, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(q_ids_pin_, q_ids_d_.p, (size_t)rps * Top * 4, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(q_probs_pin_, q_probs_d_.p, (size_t)rps * Top * 4, cudaMemcpyDeviceToHost, stream_));
  };

  if (use_graph_) {
    const uint64_t key = ((uint64_t)rows << 32) | ((uint64_t)parts_bucket << 24) | (uint64_t)(V & 0xffffffu) |
                         (vocab_map ? (1ULL << 63) : 0ULL);
    auto it = draft_graphs_.find(key);
    if (it == draft_graphs_.end() && draft_graph_seen_[key]++ >= 1) {
      cudaGraph_t g = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
      try { body(); } catch (...) {
        cudaGraph_t bad = nullptr; cudaStreamEndCapture(stream_, &bad); if (bad) cudaGraphDestroy(bad); cudaGetLastError(); throw;
      }
      CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
      cudaGraphExec_t ex = nullptr;
      CUDA_CHECK(cudaGraphInstantiate(&ex, g, 0));
      CUDA_CHECK(cudaGraphDestroy(g));
      it = draft_graphs_.emplace(key, ex).first;
    }
    if (it != draft_graphs_.end()) {
      CUDA_CHECK(cudaGraphLaunch(it->second, stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      std::memcpy(drafts, ids_pin_, (size_t)rps * 4);
      std::memcpy(confidence, conf_pin_, (size_t)rps * 4);
      if (do_sample && q_ids_out && q_probs_out) {
        std::memcpy(q_ids_out, q_ids_pin_, (size_t)rps * Top * 4);
        std::memcpy(q_probs_out, q_probs_pin_, (size_t)rps * Top * 4);
      }
      return;
    }
  }
  body();
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  std::memcpy(drafts, ids_pin_, (size_t)rps * 4);
  std::memcpy(confidence, conf_pin_, (size_t)rps * 4);
  if (do_sample && q_ids_out && q_probs_out) {
    std::memcpy(q_ids_out, q_ids_pin_, (size_t)rps * Top * 4);
    std::memcpy(q_probs_out, q_probs_pin_, (size_t)rps * Top * 4);
  }
}

void QwenDFlash2::forward_batch_indirect_body(int S, int block_rows, int parts_bucket) {
  const int rows = S * block_rows;
  df2::scale_embedding(emb_d_.as<bf16>(), hidden_.as<bf16>(), rows * H, cfg_.embedding_scale, stream_);
  const Df2BatchParams* p = bparams_d_.as<Df2BatchParams>();
  for (const auto& a : layers_) {
    const int l = (int)(&a - layers_.data());
    df2::norm(hidden_.as<bf16>(), a.input_norm.as<bf16>(), normed_.as<bf16>(), rows, H, cfg_.eps, stream_);
    prepare(a.attention_conv, normed_.as<bf16>(), rows, block_rows);
    linear(a.qkv, convolved_.as<bf16>(), qkv_buf_.as<bf16>(), rows);
    df2::qkv_split_norm_rope_batch(qkv_buf_.as<bf16>(), a.q_norm.as<bf16>(), a.k_norm.as<bf16>(),
                                   q_.as<bf16>(), k_.as<bf16>(), v_.as<bf16>(), S, block_rows, p, cfg_.eps, cfg_.theta, stream_);
    df2::attention_batch_indirect(q_.as<bf16>(), k_.as<bf16>(), v_.as<bf16>(), p, l, S, block_rows, parts_bucket,
                                  cfg_.window, cfg_.is_causal, partial_.as<float>(), attention_.as<bf16>(), stream_);
    linear(a.o, attention_.as<bf16>(), branch_.as<bf16>(), rows);
    df2::convolve(branch_.as<bf16>(), dynamic_.as<bf16>(), a.attention_conv.base.as<bf16>(), finished_.as<bf16>(), rows, block_rows, 1, stream_);
    glm::add_bf16(hidden_.as<bf16>(), finished_.as<bf16>(), rows * H, hidden_.as<bf16>(), stream_);
    df2::norm(hidden_.as<bf16>(), a.post_norm.as<bf16>(), normed_.as<bf16>(), rows, H, cfg_.eps, stream_);
    prepare(a.mlp_conv, normed_.as<bf16>(), rows, block_rows);
    linear(a.gate_up, convolved_.as<bf16>(), gu_buf_.as<bf16>(), rows);
    df2::silu_mul_gu(gu_buf_.as<bf16>(), activation_.as<bf16>(), rows, I, stream_);
    linear(a.down, activation_.as<bf16>(), branch_.as<bf16>(), rows);
    df2::convolve(branch_.as<bf16>(), dynamic_.as<bf16>(), a.mlp_conv.base.as<bf16>(), finished_.as<bf16>(), rows, block_rows, 1, stream_);
    glm::add_bf16(hidden_.as<bf16>(), finished_.as<bf16>(), rows * H, hidden_.as<bf16>(), stream_);
  }
  df2::norm(hidden_.as<bf16>(), norm_.as<bf16>(), hidden_.as<bf16>(), rows, H, cfg_.eps, stream_);
}

void QwenDFlash2::draft_batch_graphed(const QwenDFlash2State* const* states, int S, const bf16* emb_host_pinned, int block_rows,
                                      const int32_t* anchors, const Head& head, int head_vocab, const int32_t* vocab_map,
                                      int32_t* drafts, float* confidence) {
  const int rps = block_rows - 1, total = S * rps, rows = S * block_rows;
  const int V = head_vocab > 0 ? head_vocab : cfg_.vocab;
  require(S >= 1 && S <= 16 && block_rows >= 2 && block_rows <= 8 && rows <= kMaxBatchRows, "invalid batched graphed draft");
  ensure_logits(total, V);

  int max_ctx = 0;
  for (int b = 0; b < S; ++b) {
    const QwenDFlash2State& s = *states[b];
    require(s.capacity > 0, "unreserved DFlash2 state");
    bparams_pin_->length[b] = s.length;
    bparams_pin_->capacity[b] = s.capacity;
    bparams_pin_->anchor[b] = anchors[b];
    for (int l = 0; l < L; ++l) {
      bparams_pin_->ck[b][l] = s.key[l].as<bf16>();
      bparams_pin_->cv[b][l] = s.value[l].as<bf16>();
    }
    max_ctx = std::max(max_ctx, (int)std::min<int64_t>(s.length, cfg_.window - 1));
  }
  CUDA_CHECK(cudaMemcpyAsync(bparams_d_.p, bparams_pin_, sizeof(Df2BatchParams), cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(emb_d_.p, emb_host_pinned, (size_t)rows * H * 2, cudaMemcpyHostToDevice, stream_));

  const int need_parts = std::max(1, (max_ctx + block_rows + 255) / 256);
  const int max_parts = std::max(1, (cfg_.window + 8 + 255) / 256);
  const int parts_bucket = need_parts <= 1 ? 1 : need_parts <= 2 ? 2 : need_parts <= 4 ? 4 : max_parts;

  auto body = [&] {
    forward_batch_indirect_body(S, block_rows, parts_bucket);
    const bf16* h_in = nullptr;
    if (S == 1) {
      h_in = hidden_.as<bf16>() + H;
    } else {
      const size_t width = (size_t)rps * H * 2;
      const size_t spitch = (size_t)block_rows * H * 2;
      CUDA_CHECK(cudaMemcpy2DAsync(packed_.p, width, hidden_.as<bf16>() + H, spitch, width, S, cudaMemcpyDeviceToDevice, stream_));
      h_in = packed_.as<bf16>();
    }
    head(h_in, total, logits_.as<float>());
    df2::logits_transform(logits_.as<float>(), total * V, cfg_.output_multiplier, cfg_.softcap, stream_);
    linear(selector_projection_, h_in, projected_.as<bf16>(), total);
    df2::topk16(logits_.as<float>(), total, V, topk_val_.as<float>(), topk_idx_.as<int32_t>(), candidates_.as<int32_t>(), stream_);
    df2::select_batch(projected_.as<bf16>(), predecessor_.as<bf16>(), successor_.as<bf16>(), logits_.as<float>(),
                      candidates_.as<int32_t>(), vocab_map, S, rps, V, bparams_d_.as<Df2BatchParams>()->anchor,
                      ids_.as<int32_t>(), confidence_.as<float>(), stream_);
    CUDA_CHECK(cudaMemcpyAsync(ids_pin_, ids_.p, (size_t)total * 4, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(conf_pin_, confidence_.p, (size_t)total * 4, cudaMemcpyDeviceToHost, stream_));
  };

  if (use_graph_) {
    const uint64_t key = ((uint64_t)S << 40) | ((uint64_t)block_rows << 32) | ((uint64_t)parts_bucket << 24) |
                         (uint64_t)(V & 0xffffffu) | (vocab_map ? (1ULL << 63) : 0ULL);
    auto it = batch_graphs_.find(key);
    if (it == batch_graphs_.end() && batch_graph_seen_[key]++ >= 1) {
      cudaGraph_t g = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
      try { body(); } catch (...) {
        cudaGraph_t bad = nullptr; cudaStreamEndCapture(stream_, &bad); if (bad) cudaGraphDestroy(bad); cudaGetLastError(); throw;
      }
      CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
      cudaGraphExec_t ex = nullptr;
      CUDA_CHECK(cudaGraphInstantiate(&ex, g, 0));
      CUDA_CHECK(cudaGraphDestroy(g));
      it = batch_graphs_.emplace(key, ex).first;
    }
    if (it != batch_graphs_.end()) {
      CUDA_CHECK(cudaGraphLaunch(it->second, stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      std::memcpy(drafts, ids_pin_, (size_t)total * 4);
      std::memcpy(confidence, conf_pin_, (size_t)total * 4);
      return;
    }
  }
  body();
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  std::memcpy(drafts, ids_pin_, (size_t)total * 4);
  std::memcpy(confidence, conf_pin_, (size_t)total * 4);
}

const bf16* QwenDFlash2::forward_batch(const QwenDFlash2State* const* states, int S, const bf16* embeddings, int block_rows) {
  const int rows = S * block_rows;
  require(S >= 1 && block_rows >= 2 && block_rows <= 8 && rows <= kMaxBatchRows, "invalid draft batch");
  df2::scale_embedding(embeddings, hidden_.as<bf16>(), rows * H, cfg_.embedding_scale, stream_);
  for (const auto& a : layers_) {
    const int l = (int)(&a - layers_.data());
    df2::norm(hidden_.as<bf16>(), a.input_norm.as<bf16>(), normed_.as<bf16>(), rows, H, cfg_.eps, stream_);
    prepare(a.attention_conv, normed_.as<bf16>(), rows, block_rows);
    linear(a.qkv, convolved_.as<bf16>(), qkv_buf_.as<bf16>(), rows);
    for (int b = 0; b < S; ++b) {
      const QwenDFlash2State& s = *states[b];
      require(s.capacity > 0, "unreserved DFlash2 state");
      const bf16* qkvb = qkv_buf_.as<bf16>() + (size_t)b * block_rows * (H + 2 * KV);
      bf16* qb = q_.as<bf16>() + (size_t)b * block_rows * H;
      bf16* kb = k_.as<bf16>() + (size_t)b * block_rows * KV;
      bf16* vb = v_.as<bf16>() + (size_t)b * block_rows * KV;
      bf16* ab = attention_.as<bf16>() + (size_t)b * block_rows * H;
      df2::qkv_split_norm_rope(qkvb, a.q_norm.as<bf16>(), a.k_norm.as<bf16>(), qb, kb, vb,
                               block_rows, s.length, nullptr, cfg_.eps, cfg_.theta, stream_);
      df2::attention(qb, kb, vb, s.key[l].as<bf16>(), s.value[l].as<bf16>(), block_rows,
                     s.length, s.capacity, cfg_.window, cfg_.is_causal, partial_.as<float>(), ab, stream_);
    }
    linear(a.o, attention_.as<bf16>(), branch_.as<bf16>(), rows);
    df2::convolve(branch_.as<bf16>(), dynamic_.as<bf16>(), a.attention_conv.base.as<bf16>(), finished_.as<bf16>(), rows, block_rows, 1, stream_);
    glm::add_bf16(hidden_.as<bf16>(), finished_.as<bf16>(), rows * H, hidden_.as<bf16>(), stream_);
    df2::norm(hidden_.as<bf16>(), a.post_norm.as<bf16>(), normed_.as<bf16>(), rows, H, cfg_.eps, stream_);
    prepare(a.mlp_conv, normed_.as<bf16>(), rows, block_rows);
    linear(a.gate_up, convolved_.as<bf16>(), gu_buf_.as<bf16>(), rows);
    df2::silu_mul_gu(gu_buf_.as<bf16>(), activation_.as<bf16>(), rows, I, stream_);
    linear(a.down, activation_.as<bf16>(), branch_.as<bf16>(), rows);
    df2::convolve(branch_.as<bf16>(), dynamic_.as<bf16>(), a.mlp_conv.base.as<bf16>(), finished_.as<bf16>(), rows, block_rows, 1, stream_);
    glm::add_bf16(hidden_.as<bf16>(), finished_.as<bf16>(), rows * H, hidden_.as<bf16>(), stream_);
  }
  df2::norm(hidden_.as<bf16>(), norm_.as<bf16>(), hidden_.as<bf16>(), rows, H, cfg_.eps, stream_);
  return hidden_.as<bf16>();
}

const bf16* QwenDFlash2::forward(const QwenDFlash2State& s, const bf16* embeddings, int rows) {
  const QwenDFlash2State* ptr = &s;
  return forward_batch(&ptr, 1, embeddings, rows);
}

void QwenDFlash2::propose_batch(const bf16* hidden_blocks, int S, int block_rows, const int32_t* anchors, const Head& head,
                                int head_vocab, const int32_t* vocab_map, int32_t* drafts, float* confidence) {
  const int rps = block_rows - 1, total = S * rps;
  const int V = head_vocab > 0 ? head_vocab : cfg_.vocab;
  require(S >= 1 && S <= 16 && rps >= 1 && rps <= 7 && total <= kMaxBatchRows, "invalid batched selector input");
  const bf16* h_in = nullptr;
  if (S == 1) {
    h_in = hidden_blocks + H;
  } else {
    const size_t width = (size_t)rps * H * 2;
    const size_t spitch = (size_t)block_rows * H * 2;
    CUDA_CHECK(cudaMemcpy2DAsync(packed_.p, width, hidden_blocks + H, spitch, width, S, cudaMemcpyDeviceToDevice, stream_));
    h_in = packed_.as<bf16>();
  }
  ensure_logits(total, V);
  head(h_in, total, logits_.as<float>());
  df2::logits_transform(logits_.as<float>(), total * V, cfg_.output_multiplier, cfg_.softcap, stream_);
  linear(selector_projection_, h_in, projected_.as<bf16>(), total);
  df2::topk16(logits_.as<float>(), total, V, topk_val_.as<float>(), topk_idx_.as<int32_t>(), candidates_.as<int32_t>(), stream_);
  CUDA_CHECK(cudaMemcpyAsync(anchors_d_.p, anchors, (size_t)S * 4, cudaMemcpyHostToDevice, stream_));
  df2::select_batch(projected_.as<bf16>(), predecessor_.as<bf16>(), successor_.as<bf16>(), logits_.as<float>(),
                    candidates_.as<int32_t>(), vocab_map, S, rps, V, anchors_d_.as<int32_t>(),
                    ids_.as<int32_t>(), confidence_.as<float>(), stream_);
  CUDA_CHECK(cudaMemcpyAsync(drafts, ids_.p, (size_t)total * 4, cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaMemcpyAsync(confidence, confidence_.p, (size_t)total * 4, cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void QwenDFlash2::propose(const bf16* hidden, int rows, int32_t anchor, const Head& head, bool skip,
                          int32_t* drafts, float* confidence, int32_t* raw_top1,
                          int head_vocab, const int32_t* vocab_map) {
  const int V = head_vocab > 0 ? head_vocab : cfg_.vocab;
  require(rows >= 1 && rows <= 7 && anchor >= 0 && anchor < cfg_.vocab, "invalid selector input");
  ensure_logits(rows, V);
  head(hidden, rows, logits_.as<float>());
  df2::logits_transform(logits_.as<float>(), rows * V, cfg_.output_multiplier, cfg_.softcap, stream_);
  if (skip || raw_top1) k::argmax_rows(logits_.as<float>(), rows, V, raw_.as<int32_t>(), stream_);
  if (skip) {
    CUDA_CHECK(cudaMemcpyAsync(ids_.p, raw_.p, (size_t)rows * 4, cudaMemcpyDeviceToDevice, stream_));
    df2::raw_confidence(logits_.as<float>(), ids_.as<int32_t>(), rows, V, confidence_.as<float>(), stream_);
  } else {
    linear(selector_projection_, hidden, projected_.as<bf16>(), rows);
    df2::topk16(logits_.as<float>(), rows, V, topk_val_.as<float>(), topk_idx_.as<int32_t>(), candidates_.as<int32_t>(), stream_);
    CUDA_CHECK(cudaMemcpyAsync(anchors_d_.p, &anchor, 4, cudaMemcpyHostToDevice, stream_));
    df2::select_batch(projected_.as<bf16>(), predecessor_.as<bf16>(), successor_.as<bf16>(), logits_.as<float>(),
                      candidates_.as<int32_t>(), vocab_map, 1, rows, V, anchors_d_.as<int32_t>(),
                      ids_.as<int32_t>(), confidence_.as<float>(), stream_);
  }
  CUDA_CHECK(cudaMemcpyAsync(drafts, ids_.p, (size_t)rows * 4, cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaMemcpyAsync(confidence, confidence_.p, (size_t)rows * 4, cudaMemcpyDeviceToHost, stream_));
  if (raw_top1) CUDA_CHECK(cudaMemcpyAsync(raw_top1, raw_.p, (size_t)rows * 4, cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}
}  // namespace hive::qwen
