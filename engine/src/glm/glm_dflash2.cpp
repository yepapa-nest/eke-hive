// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#include "hive/glm/glm_dflash2.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <stdexcept>

#include "hive/glm/glm_engine.h"
#include "hive/glm/glm_kernels.h"
#include "hive/model_kernels.h"
#include "hive/safetensors.h"
#include "nlohmann/json.hpp"

namespace hive::glm {
namespace {
constexpr int H = DFlash2Config::hidden, L = DFlash2Config::layers, KV = DFlash2Config::kv_dim;
constexpr int I = 12288, Rank = 256, Top = 16;
void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error("DFlash2: " + message);
}
// Unlike the target Checkpoint reader, draft releases can be a single unindexed safetensors file.
class Weights {
 public:
  explicit Weights(const std::string& dir) {
    std::ifstream index(dir + "/model.safetensors.index.json");
    if (index) index_ = std::make_unique<Checkpoint>(dir);
    else single_ = std::make_unique<SafetensorsFile>(dir + "/model.safetensors");
  }
  DevBuf load(const std::string& name, std::initializer_list<int64_t> shape, size_t& total) {
    const TensorInfo* t = index_ ? &index_->get(name) : single_->find(name);
    require(t && t->dtype == "BF16" && t->shape == std::vector<int64_t>(shape), "missing or invalid BF16 tensor " + name);
    require(t->nbytes == (size_t)t->numel() * sizeof(bf16), "invalid byte count for " + name);
    DevBuf b(t->nbytes);
    CUDA_CHECK(cudaMemcpy(b.p, t->data, t->nbytes, cudaMemcpyHostToDevice));
    total += t->nbytes;
    return b;
  }
 private:
  std::unique_ptr<Checkpoint> index_;
  std::unique_ptr<SafetensorsFile> single_;
};
}  // namespace

const char* dflash2_dir() {
  const char* dir = getenv("HIVE_GLM_DFLASH2_DIR");
  return dir && *dir && std::strcmp(dir, "0") != 0 ? dir : nullptr;
}
int dflash2_max_drafts() {
  const char* v = getenv("HIVE_GLM_DFLASH2_K");
  int k = v && *v ? std::clamp(std::atoi(v), 1, 7) : 7;
  if (const char* m = getenv("HIVE_GLM_MTP_K"); m && *m) k = std::min(k, std::clamp(std::atoi(m), 0, 7));
  return k;
}

// Session images include projected context, so changing draft weights must select a different store.
std::string dflash2_cache_identity() {
  const char* dir = dflash2_dir();
  if (!dir) return {};
  std::map<std::string, std::string> files;
  for (const auto& e : std::filesystem::directory_iterator(dir)) {
    const auto ext = e.path().extension();
    if (e.is_regular_file() && (ext == ".json" || ext == ".safetensors"))
      files[e.path().filename().string()] = std::to_string(e.file_size()) + ":" + std::to_string(e.last_write_time().time_since_epoch().count());
  }
  std::string id = "\nDFlash2-cache-v1:" + std::filesystem::canonical(dir).string();
  for (const auto& [name, value] : files) id += "\n" + name + ":" + value;
  return id;
}

DFlash2Config DFlash2Config::load(const std::string& dir) {
  std::ifstream f(dir + "/config.json");
  require(bool(f), "cannot open config.json in " + dir);
  const auto j = nlohmann::json::parse(f);
  const auto& d = j.at("dflash_config");
  for (const auto& [name, expected] : std::map<std::string, int>{{"num_hidden_layers", L}, {"hidden_size", H}, {"intermediate_size", I},
       {"num_attention_heads", 32}, {"num_key_value_heads", 8}, {"head_dim", 128}, {"vocab_size", 154880}})
    require(j.at(name).get<int>() == expected, "unsupported " + name);
  for (const auto& [name, expected] : std::map<std::string, int>{{"block_size", 8}, {"conv_group_size", 16}, {"conv_kernel_size", 2},
       {"selector_rank", Rank}, {"selector_top_k", Top}})
    require(d.at(name).get<int>() == expected, "unsupported " + name);
  DFlash2Config c;
  require(d.at("target_layer_ids").get<std::array<int, L>>() == c.target_layers, "unsupported target_layer_ids");
  require(!j.value("attention_bias", false) && j.value("hidden_act", "silu") == "silu", "attention bias or activation is unsupported");
  require(j.contains("is_causal") && !j.at("is_causal").get<bool>(), "expected explicit non-causal block attention");
  require(j.at("layer_types").get<std::vector<std::string>>() == std::vector<std::string>(L, "sliding_attention"), "expected five sliding attention layers");
  c.window = j.at("sliding_window").get<int>();
  require(c.window > 0 && c.window <= 8192, "sliding_window must be in 1..8192");
  c.mask = d.at("mask_token_id").get<int>();
  require(c.mask >= 0 && c.mask < c.vocab, "mask_token_id outside vocabulary");
  c.eps = j.at("rms_norm_eps").get<float>();
  c.theta = j.value("rope_theta", 10000.f);
  if (j.contains("rope_parameters")) {
    const auto& r = j.at("rope_parameters");
    require(r.value("rope_type", "default") == "default", "only default RoPE is supported");
    c.theta = r.value("rope_theta", c.theta);
  }
  require(!j.contains("rope_scaling") || j.at("rope_scaling").is_null(), "rope_scaling is unsupported");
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

void DFlash2State::reserve(int64_t sequence_cap, const DFlash2Config& cfg) {
  require(sequence_cap > 0, "sequence capacity must be positive");
  capacity = (int)std::min<int64_t>(sequence_cap, cfg.window + cfg.block);
  length = 0;
  for (int l = 0; l < L; ++l) {
    key[l].reserve((size_t)capacity * KV * 2);
    value[l].reserve((size_t)capacity * KV * 2);
  }
}
size_t DFlash2State::bytes_at(int64_t positions) const { return (size_t)std::clamp<int64_t>(positions, 0, capacity) * KV * 2; }
size_t DFlash2State::grow_cost(int64_t positions) const {
  const size_t b = bytes_at(positions);
  size_t total = 0;
  for (int l = 0; l < L; ++l) total += key[l].grow_cost(b) + value[l].grow_cost(b);
  return total;
}
bool DFlash2State::ensure(int64_t positions) {
  for (int l = 0; l < L; ++l) if (!key[l].ensure(bytes_at(positions)) || !value[l].ensure(bytes_at(positions))) return false;
  return true;
}
void DFlash2State::truncate(int64_t committed) {
  require(committed >= 0 && committed <= length && length - committed <= DFlash2Config::block, "rollback exceeds retained context");
  length = committed;
}
size_t DFlash2State::trim(int64_t positions) {
  size_t freed = 0;
  for (int l = 0; l < L; ++l) freed += key[l].trim(bytes_at(positions)) + value[l].trim(bytes_at(positions));
  return freed;
}

DFlash2::DFlash2(const std::string& dir, cudaStream_t stream, int max_chunk)
    : cfg_(DFlash2Config::load(dir)), stream_(stream), blas_(stream) {
  require(max_chunk >= 8, "work rows must cover one block");
  Weights w(dir);
  auto load = [&](const std::string& n, std::initializer_list<int64_t> s) { return w.load(n, s, weight_bytes_); };
  fc_ = load("fc.weight", {H, L * H});
  hidden_norm_ = load("hidden_norm.weight", {H}); norm_ = load("norm.weight", {H});
  for (int l = 0; l < L; ++l) {
    auto& a = layers_[l];
    const std::string p = "layers." + std::to_string(l) + ".", attn = p + "self_attn.";
    a.input_norm = load(p + "input_layernorm.weight", {H}); a.post_norm = load(p + "post_attention_layernorm.weight", {H});
    a.q = load(attn + "q_proj.weight", {H, H}); a.k = load(attn + "k_proj.weight", {KV, H});
    a.v = load(attn + "v_proj.weight", {KV, H}); a.o = load(attn + "o_proj.weight", {H, H});
    a.q_norm = load(attn + "q_norm.weight", {128}); a.k_norm = load(attn + "k_norm.weight", {128});
    a.gate = load(p + "mlp.gate_proj.weight", {I, H}); a.up = load(p + "mlp.up_proj.weight", {I, H});
    a.down = load(p + "mlp.down_proj.weight", {H, I});
    for (auto [name, conv] : {std::pair{"attention_conv.", &a.attention_conv}, std::pair{"mlp_conv.", &a.mlp_conv}}) {
      conv->base = load(p + name + "base_kernel", {2, 2, H});
      conv->projection = load(p + name + "kernel_projection.weight", {1024, H});
    }
  }
  selector_projection_ = load("candidate_selector.hidden_projection.weight", {Rank, H});
  predecessor_ = load("candidate_selector.predecessor_codebook", {cfg_.vocab, Rank});
  successor_ = load("candidate_selector.successor_codebook", {cfg_.vocab, Rank});
  context_rows_ = cfg_.window + cfg_.block;
  for (auto* b : {&context_, &context_norm_}) b->alloc((size_t)context_rows_ * H * 2);
  for (auto* b : {&context_k_, &context_v_}) b->alloc((size_t)context_rows_ * KV * 2);
  for (auto* b : {&hidden_, &normed_, &convolved_, &branch_, &finished_, &q_, &attention_}) b->alloc(8 * H * 2);
  for (auto* b : {&dynamic_, &k_, &v_}) b->alloc(8 * KV * 2);
  for (auto* b : {&gate_, &up_, &activation_}) b->alloc(8 * I * 2);
  partial_.alloc(df2::attention_bytes(cfg_.window + cfg_.block));
  projected_.alloc(8 * Rank * 2); logits_.alloc((size_t)8 * cfg_.vocab * 4);
  candidates_.alloc(8 * Top * 4); ids_.alloc(8 * 4); confidence_.alloc(8 * 4); raw_.alloc(8 * 4);
  auto c = std::make_unique<Capture>();
  c->hidden.alloc((size_t)context_rows_ * L * H * 2);
  captures_.push_back(std::move(c));
  fprintf(stderr, "[glm] DFlash2: %.2f GiB BF16 weights, window %d, non-causal block of 8, selector top-16 rank-256\n",
          weight_bytes_ / 1073741824.0, cfg_.window);
}

DFlash2::CaptureLease::~CaptureLease() {
  if (owner && data) owner->captures_.push_back(std::move(data));
}
DFlash2::CaptureLease DFlash2::capture(int rows, const MakeRoom& room) {
  require(rows > 0, "empty target forward");
  std::unique_ptr<Capture> c;
  if (!captures_.empty()) { c = std::move(captures_.back()); captures_.pop_back(); }
  else c = std::make_unique<Capture>();
  c->rows = std::min(rows, context_rows_); c->first = rows - c->rows;
  const size_t bytes = (size_t)c->rows * L * H * 2;
  if (bytes > c->hidden.n) { room(bytes); c->hidden.alloc(bytes); }
  return CaptureLease(this, std::move(c));
}
int DFlash2::capture_slot(int layer) const {
  for (int i = 0; i < L; ++i) if (cfg_.target_layers[i] == layer) return i;
  return -1;
}
void DFlash2::capture_layer(Capture& c, int layer, const bf16* streams, int rows, int row_offset) {
  const int slot = capture_slot(layer), first = std::max(c.first, row_offset), end = std::min(c.first + c.rows, row_offset + rows);
  if (slot < 0 || end <= first) return;
  df2::contract(streams + (size_t)(first - row_offset) * 4 * H, c.hidden.as<bf16>() + (size_t)(first - c.first) * L * H,
                end - first, slot, stream_);
}
void DFlash2::capture_cpu(Capture& c, int layer, const float* streams, int rows) {
  const int slot = capture_slot(layer);
  if (slot < 0) return;
  require(rows == c.rows + c.first, "CPU capture row count");
  cpu_capture_.resize((size_t)c.rows * H);
  for (int r = 0; r < c.rows; ++r)
    for (int d = 0; d < H; ++d) {
      float sum = 0;
      for (int h = 0; h < 4; ++h) sum += streams[((size_t)(r + c.first) * 4 + h) * H + d];
      cpu_capture_[(size_t)r * H + d] = f2bf(sum * .25f);
    }
  CUDA_CHECK(cudaMemcpy2DAsync(c.hidden.as<bf16>() + slot * H, L * H * 2, cpu_capture_.data(), H * 2, H * 2, c.rows,
                               cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}
void DFlash2::linear(const DevBuf& w, const bf16* x, bf16* y, int rows, int out, int in) {
  blas_.gemm_bf16(x, w.as<bf16>(), y, rows, out, in);
}
void DFlash2::append(DFlash2State& s, int64_t start, const bf16* features, int rows) {
  require(rows > 0 && rows <= context_rows_ && rows <= s.capacity && start >= 0, "invalid context append");
  require(start == s.length || (start > s.length && rows >= s.capacity), "noncontiguous target features");
  require(s.key[0].mapped >= s.bytes_at(start + rows), "unmapped context cache");
  linear(fc_, features, context_.as<bf16>(), rows, H, L * H);
  df2::norm(context_.as<bf16>(), hidden_norm_.as<bf16>(), context_norm_.as<bf16>(), rows, H, cfg_.eps, stream_);
  for (int l = 0; l < L; ++l) {
    const auto& a = layers_[l];
    linear(a.k, context_norm_.as<bf16>(), context_k_.as<bf16>(), rows, KV, H);
    linear(a.v, context_norm_.as<bf16>(), context_v_.as<bf16>(), rows, KV, H);
    df2::norm(context_k_.as<bf16>(), a.k_norm.as<bf16>(), context_k_.as<bf16>(), rows * 8, 128, cfg_.eps, stream_);
    df2::rope(context_k_.as<bf16>(), rows, 8, start, cfg_.theta, stream_);
    df2::cache_write(context_k_.as<bf16>(), s.key[l].as<bf16>(), rows, start, s.capacity, stream_);
    df2::cache_write(context_v_.as<bf16>(), s.value[l].as<bf16>(), rows, start, s.capacity, stream_);
  }
  s.length = start + rows;
}
void DFlash2::prepare(const Conv& c, const bf16* x, int rows) {
  linear(c.projection, x, dynamic_.as<bf16>(), rows, 1024, H);
  df2::convolve(x, dynamic_.as<bf16>(), c.base.as<bf16>(), convolved_.as<bf16>(), rows, 0, stream_);
}
const bf16* DFlash2::forward(const DFlash2State& s, const bf16* embeddings, int rows) {
  require(rows >= 2 && rows <= 8 && s.capacity > 0, "invalid draft block");
  df2::scale_embedding(embeddings, hidden_.as<bf16>(), rows * H, cfg_.embedding_scale, stream_);
  for (const auto& a : layers_) {
    const int l = (int)(&a - layers_.data());
    df2::norm(hidden_.as<bf16>(), a.input_norm.as<bf16>(), normed_.as<bf16>(), rows, H, cfg_.eps, stream_);
    prepare(a.attention_conv, normed_.as<bf16>(), rows);
    linear(a.q, convolved_.as<bf16>(), q_.as<bf16>(), rows, H, H);
    linear(a.k, convolved_.as<bf16>(), k_.as<bf16>(), rows, KV, H);
    linear(a.v, convolved_.as<bf16>(), v_.as<bf16>(), rows, KV, H);
    df2::norm(q_.as<bf16>(), a.q_norm.as<bf16>(), q_.as<bf16>(), rows * 32, 128, cfg_.eps, stream_);
    df2::norm(k_.as<bf16>(), a.k_norm.as<bf16>(), k_.as<bf16>(), rows * 8, 128, cfg_.eps, stream_);
    df2::rope(q_.as<bf16>(), rows, 32, s.length, cfg_.theta, stream_);
    df2::rope(k_.as<bf16>(), rows, 8, s.length, cfg_.theta, stream_);
    df2::attention(q_.as<bf16>(), k_.as<bf16>(), v_.as<bf16>(), s.key[l].as<bf16>(), s.value[l].as<bf16>(), rows,
                   s.length, s.capacity, cfg_.window, partial_.as<float>(), attention_.as<bf16>(), stream_);
    linear(a.o, attention_.as<bf16>(), branch_.as<bf16>(), rows, H, H);
    df2::convolve(branch_.as<bf16>(), dynamic_.as<bf16>(), a.attention_conv.base.as<bf16>(), finished_.as<bf16>(), rows, 1, stream_);
    add_bf16(hidden_.as<bf16>(), finished_.as<bf16>(), rows * H, hidden_.as<bf16>(), stream_);
    df2::norm(hidden_.as<bf16>(), a.post_norm.as<bf16>(), normed_.as<bf16>(), rows, H, cfg_.eps, stream_);
    prepare(a.mlp_conv, normed_.as<bf16>(), rows);
    linear(a.gate, convolved_.as<bf16>(), gate_.as<bf16>(), rows, I, H);
    linear(a.up, convolved_.as<bf16>(), up_.as<bf16>(), rows, I, H);
    df2::silu_mul(gate_.as<bf16>(), up_.as<bf16>(), activation_.as<bf16>(), rows * I, stream_);
    linear(a.down, activation_.as<bf16>(), branch_.as<bf16>(), rows, H, I);
    df2::convolve(branch_.as<bf16>(), dynamic_.as<bf16>(), a.mlp_conv.base.as<bf16>(), finished_.as<bf16>(), rows, 1, stream_);
    add_bf16(hidden_.as<bf16>(), finished_.as<bf16>(), rows * H, hidden_.as<bf16>(), stream_);
  }
  df2::norm(hidden_.as<bf16>(), norm_.as<bf16>(), hidden_.as<bf16>(), rows, H, cfg_.eps, stream_);
  return hidden_.as<bf16>();
}
void DFlash2::propose(const bf16* hidden, int rows, int32_t anchor, const Head& head, bool skip,
                      int32_t* drafts, float* confidence, int32_t* raw_top1) {
  require(rows >= 1 && rows <= 7 && anchor >= 0 && anchor < cfg_.vocab, "invalid selector input");
  head(hidden, rows, logits_.as<float>());
  df2::logits_transform(logits_.as<float>(), rows * cfg_.vocab, cfg_.output_multiplier, cfg_.softcap, stream_);
  k::argmax_rows(logits_.as<float>(), rows, cfg_.vocab, raw_.as<int32_t>(), stream_);
  if (skip) {
    CUDA_CHECK(cudaMemcpyAsync(ids_.p, raw_.p, (size_t)rows * 4, cudaMemcpyDeviceToDevice, stream_));
    df2::raw_confidence(logits_.as<float>(), ids_.as<int32_t>(), rows, cfg_.vocab, confidence_.as<float>(), stream_);
  } else {
    linear(selector_projection_, hidden, projected_.as<bf16>(), rows, Rank, H);
    k::topk_select_rows(logits_.as<float>(), rows, cfg_.vocab, Top, cfg_.vocab, candidates_.as<int32_t>(), Top, stream_);
    df2::select(projected_.as<bf16>(), predecessor_.as<bf16>(), successor_.as<bf16>(), logits_.as<float>(), candidates_.as<int32_t>(),
                rows, cfg_.vocab, anchor, ids_.as<int32_t>(), confidence_.as<float>(), stream_);
  }
  CUDA_CHECK(cudaMemcpyAsync(drafts, ids_.p, rows * 4, cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaMemcpyAsync(confidence, confidence_.p, rows * 4, cudaMemcpyDeviceToHost, stream_));
  if (raw_top1) CUDA_CHECK(cudaMemcpyAsync(raw_top1, raw_.p, rows * 4, cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void GlmEngine::head_logits(const bf16* hidden, int rows, float* logits) {
  lin_f32(m_.lm_head(), hidden, c_.hidden, rows, logits, c_.vocab);
}

void GlmEngine::dflash2_after_forward(DFlash2::Capture& capture, GlmSeq* const* seqs, int M, int T, bool prefill) {
  if (prefill) {
    GlmSeq& s = *seqs[0];
    dflash2_->append(*s.dflash2, s.pos + capture.first, capture.hidden.as<bf16>(), capture.rows);
  } else if (verify_) {
    for (const VPart& part : vparts_)
      dflash2_->append(*part.s->dflash2, part.pos0, capture.hidden.as<bf16>() + (size_t)part.r0 * 5 * c_.hidden, part.M);
  } else {
    for (int r = 0; r < M; ++r)
      dflash2_->append(*seqs[r]->dflash2, seqs[r]->pos, capture.hidden.as<bf16>() + (size_t)r * 5 * c_.hidden, 1);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  (void)T;
}

int GlmEngine::dflash2_draft(GlmSeq& s, int32_t token, int k, int32_t* drafts, float* confidence) {
  if (!draft_ready(s) || k <= 0) return 0;
  k = (int)std::min<int64_t>(std::min(k, mtp_k_), s.cap - s.pos - 1);
  if (k <= 0) return 0;
  HIVE_CHECK(token >= 0 && token < c_.vocab, "DFlash2 anchor outside vocabulary");
  // The shared pinned target-embedding rows are already mapped for GPU reads.
  for (int r = 0; r <= k; ++r) {
    const int id = r == 0 ? token : dflash2_->config().mask;
    std::memcpy(emb_pin_ + (size_t)r * c_.hidden, m_.embed_host() + (size_t)id * c_.hidden, (size_t)c_.hidden * 2);
  }
  const bf16* hidden = dflash2_->forward(*s.dflash2, emb_pin_, k + 1);
  const char* skip = getenv("HIVE_GLM_DFLASH2_SKIP_SELECTOR");
  dflash2_->propose(hidden + c_.hidden, k, token, [this](const bf16* h, int rows, float* logits) { head_logits(h, rows, logits); },
                     skip && std::strcmp(skip, "1") == 0, drafts, confidence);
  return k;
}
}  // namespace hive::glm
