// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// End-to-end forward validation CLI for Hy4 Flash (`hy4_check --ckpt <dir> --ids 120000,123,... [--decode N] [--dfly]`).
// Prints top-5 next-token logits and timing; optionally compares against a binary FP32 logits dump (`--ref <path>`).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "hive/clock.h"
#include "hive/hy4/hived_family.h"

// Keep this driver usable against e45277d's library when generating references.
template <class R>
bool check_graph_telemetry(const R& rt, long regions) {
  if constexpr (requires { rt.graph_replays(); rt.timing_warmup_samples(); }) {
    printf("[hy4_check] graphs: captures=%ld eager_regions=%ld launches=%ld warmup_samples=%ld\n",
           rt.graph_captures(), rt.graph_eager_runs(), rt.graph_replays(), rt.timing_warmup_samples());
    const char* no_graph = getenv("HIVE_NO_GRAPH");
    const bool off = no_graph && strcmp(no_graph, "0") != 0;
    const bool ok = off ? rt.graph_captures() == 0 && rt.graph_replays() == 0 && rt.graph_eager_runs() == 3 * regions
                        : rt.graph_captures() == regions && rt.graph_replays() == 2 * regions && rt.graph_eager_runs() == regions;
    if (!ok) fprintf(stderr, "DFly capture/replay counts FAILED\n");
    return ok;
  } else {
    printf("[hy4_check] legacy runtime: real graph telemetry unavailable\n");
    return true;
  }
}

int main(int argc, char** argv) {
  std::string ckpt, ids_str = "120000", ref_bin, dump_bin, ids_file;
  double max_abs = 0.05, min_cos = 0.99999;
  bool bitwise = false;
  int chunk_size = 2048, dfly_batch = 1;
  int decode_steps = 8;
  int cache_mb = 60000;
  int cpu_threads = 32;
  bool use_dfly = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--ckpt" && i + 1 < argc) ckpt = argv[++i];
    else if (a == "--ids" && i + 1 < argc) ids_str = argv[++i];
    else if (a == "--ref" && i + 1 < argc) ref_bin = argv[++i];
    else if (a == "--ids-file" && i + 1 < argc) ids_file = argv[++i];
    else if (a == "--max-chunk" && i + 1 < argc) chunk_size = atoi(argv[++i]);
    else if (a == "--dfly-batch" && i + 1 < argc) { dfly_batch = atoi(argv[++i]); use_dfly = true; }
    else if (a == "--dump" && i + 1 < argc) dump_bin = argv[++i];
    else if ((a == "--max-abs" || a == "--min-cos") && i + 1 < argc) {
      char* end = nullptr;
      const char* value = argv[++i];
      const double v = strtod(value, &end);
      if (!end || end == value || *end || !std::isfinite(v) || v < 0 || (a == "--min-cos" && v > 1)) {
        fprintf(stderr, "invalid threshold for %s\n", a.c_str()); return 1;
      }
      if (a == "--max-abs") max_abs = v; else min_cos = v;
    }
    else if (a == "--bitwise") bitwise = true;
    else if (a == "--decode" && i + 1 < argc) decode_steps = atoi(argv[++i]);
    else if (a == "--cache-mb" && i + 1 < argc) cache_mb = atoi(argv[++i]);
    else if (a == "--cpu-threads" && i + 1 < argc) cpu_threads = atoi(argv[++i]);
    else if (a == "--dfly") use_dfly = true;
    else { fprintf(stderr, "unknown or incomplete option: %s\n", a.c_str()); return 1; }
  }
  if (ckpt.empty()) {
    fprintf(stderr, "Usage: hy4_check --ckpt <dir> [--ids id1,id2,... | --ids-file file.csv] [--max-chunk 2048] [--decode N] [--cache-mb MB] [--dfly] [--dfly-batch 1..8] [--ref file.f32] [--dump file.f32] [--max-abs 0.05] [--min-cos 0.99999] [--bitwise]\n");
    return 1;
  }

  if (chunk_size < 64 || dfly_batch < 1 || dfly_batch > 8) {
    fprintf(stderr, "max-chunk must be >=64 and dfly-batch must be in [1,8]\n"); return 1;
  }
  if (!ids_file.empty()) {
    std::ifstream in(ids_file);
    if (!in) { fprintf(stderr, "cannot read token file\n"); return 1; }
    std::ostringstream text;
    text << in.rdbuf(); ids_str = text.str();
  }
  std::vector<int32_t> ids;
  std::stringstream ss(ids_str);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (!tok.empty()) ids.push_back(atoi(tok.c_str()));
  }
  if (ids.empty()) ids.push_back(120000);

  using namespace hive::hy4::fam;
  const double t0 = hive::mono_ms();
  Model model(ckpt, -1, 16384);
  ExpertStore store(model.cfg(), model.cfg().n_layers, (size_t)cache_mb << 20, cpu_threads, 0, false);
  store.ensure_loaded();
  model.ckpt().release_all();

  RuntimeOptions opt;
  opt.max_chunk = chunk_size;
  opt.max_batch = 8;
  opt.max_ctx = std::max<int64_t>(16384, (int64_t)ids.size() + std::max(0, decode_steps) + 64);
  opt.vision = true;
  opt.mtp = use_dfly;
  Runtime rt(model, store, nullptr, opt);
  if (use_dfly && !rt.mtp_enabled()) {
    fprintf(stderr, "DFly requested but unavailable; check checkpoint and HIVE_HY4_MTP_K\n"); return 1;
  }
  printf("[hy4_check] loaded in %.1f s · cache slots %d · engram RAM %.1f GiB · expert RAM %.1f GiB\n",
         (hive::mono_ms() - t0) / 1e3, store.n_slots(),
         store.engram_host_bytes() / 1073741824.0, store.experts_host_bytes() / 1073741824.0);

  auto seq = rt.new_seq();
  std::vector<float> logits;
  ForwardStats st;
  int32_t next = rt.forward(*seq, ids.data(), (int)ids.size(), &logits, &st);
  printf("[hy4_check] prefill %zu tokens in %.1f ms · next=%d\n", ids.size(), st.ms_total, next);

  // Print top-5 logits
  std::vector<int> ord(logits.size());
  std::iota(ord.begin(), ord.end(), 0);
  std::partial_sort(ord.begin(), ord.begin() + 5, ord.end(), [&](int a, int b) { return logits[a] > logits[b]; });
  printf("[hy4_check] top-5:");
  for (int i = 0; i < 5; ++i) printf(" %d(%.4f)", ord[i], logits[ord[i]]);
  printf("\n");

  if (!dump_bin.empty()) {
    FILE* f = fopen(dump_bin.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", dump_bin.c_str()); return 1; }
    const size_t nw = fwrite(logits.data(), sizeof(float), logits.size(), f);
    const int status = fclose(f);
    if (nw != logits.size() || status != 0) return 1;
  }

  if (!ref_bin.empty()) {
    FILE* f = fopen(ref_bin.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", ref_bin.c_str()); return 1; }
    std::vector<float> ref(logits.size());
    const size_t nr = fread(ref.data(), sizeof(float), ref.size(), f);
    const bool extra = fgetc(f) != EOF;
    const bool io_error = ferror(f);
    fclose(f);
    if (extra || io_error) { fprintf(stderr, "invalid reference length or read failure\n"); return 1; }
    if (nr != ref.size()) { fprintf(stderr, "short read %zu != %zu\n", nr, ref.size()); return 1; }
    double dot = 0, na = 0, nb = 0, mad = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
      if (!std::isfinite(logits[i]) || !std::isfinite(ref[i])) {
        fprintf(stderr, "non-finite logit at %zu\n", i); return 2;
      }
      dot += (double)logits[i] * ref[i];
      na += (double)logits[i] * logits[i];
      nb += (double)ref[i] * ref[i];
      mad = std::max(mad, std::fabs((double)logits[i] - ref[i]));
    }
    const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    int ref_top = (int)(std::max_element(ref.begin(), ref.end()) - ref.begin());
    printf("[hy4_check] vs ref: cosine=%.6f max_abs_diff=%.4f top1_match=%d (got %d ref %d)\n",
           cos, mad, (int)(next == ref_top), next, ref_top);
    const bool same_bytes = std::memcmp(logits.data(), ref.data(), logits.size() * sizeof(float)) == 0;
    if (next != ref_top || mad > max_abs || !std::isfinite(cos) || cos < min_cos || (bitwise && !same_bytes)) {
      fprintf(stderr, "reference FAILED: max_abs<=%.9g cosine>=%.9g top1 required bitwise=%d\n", max_abs, min_cos, (int)bitwise);
      return 2;
    }
  }

  // Greedy decode steps
  std::vector<int32_t> gen = {next};
  const double td0 = hive::mono_ms();
  for (int step = 1; step < decode_steps; ++step) {
    std::vector<Seq*> batch = {seq.get()};
    std::vector<int32_t> out_next;
    rt.forward_batch(batch, &next, out_next, nullptr, &st);
    next = out_next[0];
    gen.push_back(next);
  }
  const double td = hive::mono_ms() - td0;
  printf("[hy4_check] decoded %d tokens in %.1f ms (%.1f tok/s):", (int)gen.size(), td,
         decode_steps > 1 ? (decode_steps - 1) * 1000.0 / std::max(0.1, td) : 0.0);
  for (int32_t id : gen) printf(" %d", id);
  printf("\n");

  if (use_dfly && rt.mtp_enabled()) {
    std::vector<int32_t> drafts;
    std::vector<float> conf;
    rt.mtp_draft(*seq, next, drafts, conf, &st);
    if (drafts.empty()) { fprintf(stderr, "DFly produced no drafts\n"); return 2; }
    printf("[hy4_check] dfly draft (%zu tokens in %.1f ms):", drafts.size(), st.ms_total);
    for (size_t i = 0; i < drafts.size(); ++i) printf(" %d(%.2f)", drafts[i], conf[i]);
    printf("\n");
    // Repeated identical state exercises eager, capture and replay without advancing KV.
    for (int repeat = 0; repeat < 2; ++repeat) {
      std::vector<int32_t> check;
      std::vector<float> confidence;
      rt.mtp_draft(*seq, next, check, confidence, &st);
      if (check != drafts || confidence.size() != conf.size() ||
          (!conf.empty() && std::memcmp(confidence.data(), conf.data(), conf.size() * sizeof(float)) != 0)) {
        fprintf(stderr, "DFly eager/capture/replay parity FAILED\n"); return 2;
      }
    }
    if (dfly_batch > 1) {
      // Repeated pointers are safe here: drafting only reads the target snapshot.
      std::vector<Seq*> seqs(dfly_batch, seq.get());
      std::vector<int32_t> anchors(dfly_batch, next);
      std::vector<std::vector<int32_t>> tokens, first_tokens;
      std::vector<std::vector<float>> confidence, first_confidence;
      for (int repeat = 0; repeat < 3; ++repeat) {
        rt.mtp_draft_batch(seqs, anchors, tokens, confidence, &st);
        if (repeat == 0) { first_tokens = tokens; first_confidence = confidence; }
        else {
          if (tokens != first_tokens || confidence.size() != first_confidence.size()) return 2;
          for (size_t i = 0; i < confidence.size(); ++i)
            if (confidence[i].size() != first_confidence[i].size() ||
                (!confidence[i].empty() && std::memcmp(confidence[i].data(), first_confidence[i].data(), confidence[i].size() * sizeof(float)))) {
              fprintf(stderr, "batched DFly graph parity FAILED\n"); return 2;
            }
        }
      }
    }
    const long regions = (2 * model.hy4().cfg().dfly_layers + 2) * (dfly_batch > 1 ? 2 : 1);
    if (!check_graph_telemetry(rt, regions)) return 2;
  }
  return 0;
}
