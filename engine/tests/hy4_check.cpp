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
    const bool ok = off ? rt.graph_captures() == 0 && rt.graph_replays() == 0 && rt.graph_eager_runs() >= 3 * regions
                        : rt.graph_captures() >= regions && rt.graph_replays() >= 2 * regions && rt.graph_eager_runs() >= regions;
    if (!ok) fprintf(stderr, "DFly capture/replay counts FAILED\n");
    return ok;
  } else {
    printf("[hy4_check] legacy runtime: real graph telemetry unavailable\n");
    return true;
  }
}

int main(int argc, char** argv) {
  std::string ckpt, ids_str = "120000", ref_bin, dump_bin, ids_file, capture_in, capture_out;
  double max_abs = 0.05, min_cos = 0.99999;
  std::vector<int> append_rows;
  int restore_steps = 0;  // --restore-check N: save a session image, decode N tokens, restore it three ways and decode again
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
    else if (a == "--restore-check" && i + 1 < argc) restore_steps = atoi(argv[++i]);
    else if (a == "--append" && i + 1 < argc) {  // "64,512,2048": warm follow-up prefills of these sizes on the same sequence
      std::stringstream as(argv[++i]);
      std::string part;
      while (std::getline(as, part, ',')) if (atoi(part.c_str()) > 0) append_rows.push_back(atoi(part.c_str()));
    }
    else if (a == "--cache-mb" && i + 1 < argc) cache_mb = atoi(argv[++i]);
    else if (a == "--cpu-threads" && i + 1 < argc) cpu_threads = atoi(argv[++i]);
    else if (a == "--dfly") use_dfly = true;
    else if (a == "--capture-dfly" && i + 2 < argc) { capture_in = argv[++i]; capture_out = argv[++i]; use_dfly = true; }
    else { fprintf(stderr, "unknown or incomplete option: %s\n", a.c_str()); return 1; }
  }
  if (ckpt.empty()) {
    fprintf(stderr, "Usage: hy4_check --ckpt <dir> [--ids id1,id2,... | --ids-file file.csv] [--max-chunk 2048] [--decode N] [--restore-check N] [--append n1,n2,...] [--cache-mb MB] [--dfly] [--dfly-batch 1..8] [--ref file.f32] [--dump file.f32] [--max-abs 0.05] [--min-cos 0.99999] [--bitwise]\n");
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
  int64_t append_total = 0;
  for (int n : append_rows) append_total += n;
  opt.max_ctx = std::max<int64_t>(16384, (int64_t)ids.size() + std::max(0, decode_steps) + std::max(0, restore_steps) + append_total + 64);
  opt.vision = true;
  opt.mtp = use_dfly;
  Runtime rt(model, store, nullptr, opt);
  if (use_dfly && !rt.mtp_enabled()) {
    fprintf(stderr, "DFly requested but unavailable; check checkpoint and HIVE_HY4_MTP_K\n"); return 1;
  }
  printf("[hy4_check] loaded in %.1f s · cache slots %d · engram RAM %.1f GiB · expert RAM %.1f GiB\n",
         (hive::mono_ms() - t0) / 1e3, store.n_slots(),
         store.engram_host_bytes() / 1073741824.0, store.experts_host_bytes() / 1073741824.0);

  if (!capture_in.empty()) {
    FILE* fin = fopen(capture_in.c_str(), "rb");
    if (!fin) { fprintf(stderr, "cannot open %s\n", capture_in.c_str()); return 1; }
    uint32_t n_seqs = 0;
    if (fread(&n_seqs, 4, 1, fin) != 1) return 1;
    std::vector<std::vector<int32_t>> seqs(n_seqs);
    for (uint32_t s = 0; s < n_seqs; ++s) {
      uint32_t L = 0;
      if (fread(&L, 4, 1, fin) != 1) return 1;
      seqs[s].resize(L);
      if (fread(seqs[s].data(), 4, L, fin) != L) return 1;
    }
    fclose(fin);

    FILE* fout = fopen(capture_out.c_str(), "wb");
    if (!fout) { fprintf(stderr, "cannot open %s\n", capture_out.c_str()); return 1; }
    const auto& cfg = model.hy4().cfg();
    const uint32_t hdr[5] = {0x31464448u, n_seqs, (uint32_t)cfg.hidden, (uint32_t)cfg.dfly_layers, (uint32_t)(cfg.kv_lora + cfg.qk_rope)};
    fwrite(hdr, 4, 5, fout);
    auto seq = rt.new_seq();

    // Parity check on seq 0 at pos=64 using C++ Hy4Dfly before capturing!
    if (n_seqs > 0 && seqs[0].size() >= 72 && rt.mtp_enabled()) {
      ForwardStats pst;
      rt.reset_seq(*seq);
      rt.forward(*seq, seqs[0].data(), 64, nullptr, &pst);
      std::vector<int32_t> drf;
      std::vector<float> cf;
      rt.mtp_draft(*seq, seqs[0][64], drf, cf, &pst);
      printf("[capture-parity] pos=64 anchor=%d drafts=", seqs[0][64]);
      for (size_t i = 0; i < drf.size(); ++i) printf("%s%d", i ? "," : "", drf[i]);
      printf(" conf=");
      for (size_t i = 0; i < cf.size(); ++i) printf("%s%.4f", i ? "," : "", cf[i]);
      printf("\n");
      fflush(stdout);
    }

    std::vector<hive::bf16> h_buf, kv_buf;
    int64_t tot_tok = 0;
    const double tc0 = hive::mono_ms();
    for (uint32_t s = 0; s < n_seqs; ++s) {
      const uint32_t L = (uint32_t)seqs[s].size();
      rt.engine().capture_prefill(*seq, seqs[s].data(), (int)L, h_buf, kv_buf);
      fwrite(&L, 4, 1, fout);
      fwrite(seqs[s].data(), 4, L, fout);
      fwrite(h_buf.data(), 2, h_buf.size(), fout);
      fwrite(kv_buf.data(), 2, kv_buf.size(), fout);
      tot_tok += L;
      if ((s + 1) % 100 == 0 || s + 1 == n_seqs) {
        const double sec = (hive::mono_ms() - tc0) / 1e3;
        printf("[capture] %u/%u seqs · %lld tok · %.1f s (%.0f tok/s)\n",
               s + 1, n_seqs, (long long)tot_tok, sec, tot_tok / std::max(0.1, sec));
        fflush(stdout);
      }
    }
    fclose(fout);
    return 0;
  }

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

  if (restore_steps > 0) {
    // The image is taken here; N greedy tokens later (more than the 528-slot ring when N > 528) the sequence returns to it
    // by the rings-only restore, by the full copy, and by the rings-only restore of an image recorded by that full load.
    // All three must continue with exactly the tokens the sequence produced the first time.
    SeqImage img;
    rt.save_image(*seq, img, nullptr);
    const int32_t anchor = next;
    auto run = [&](int n) {
      std::vector<int32_t> out;
      int32_t t = anchor;
      for (int i = 0; i < n; ++i) {
        std::vector<Seq*> batch = {seq.get()};
        std::vector<int32_t> out_next;
        rt.forward_batch(batch, &t, out_next, nullptr, &st);
        t = out_next[0];
        out.push_back(t);
      }
      return out;
    };
    const std::vector<int32_t> first = run(restore_steps);
    bool same = true;
    for (const char* mode : {"1", "0", "1"}) {
      setenv("HIVE_HY4_RESTORE_RINGS", mode, 1);
      const double tr = hive::mono_ms();
      rt.load_image(*seq, img);
      const double ms = hive::mono_ms() - tr;
      const bool ok = run(restore_steps) == first;
      same &= ok;
      printf("[hy4_check] restore at %lld (%s): %.1f ms · %d tokens after it %s\n", (long long)img.pos,
             mode[0] == '1' ? "rings only" : "full copy", ms, restore_steps, ok ? "identical" : "DIFFERENT");
    }
    unsetenv("HIVE_HY4_RESTORE_RINGS");
    if (!same) { fprintf(stderr, "restore check FAILED\n"); return 2; }
  }

  // Warm follow-up prefills: what a conversation's next turns cost once the process is warm (the first prefill above also
  // pays one-time initialization). The rows are taken from the start of the prompt again.
  for (int n : append_rows) {
    std::vector<int32_t> more((size_t)n);
    for (int i = 0; i < n; ++i) more[(size_t)i] = ids[(size_t)i % ids.size()];
    const int64_t at = seq->pos;
    std::vector<float> lg;
    rt.forward(*seq, more.data(), n, &lg, &st);
    printf("[hy4_check] append %d rows at %lld: %.1f ms (%.0f tok/s)\n", n, (long long)at, st.ms_total, n * 1000.0 / std::max(0.1, st.ms_total));
  }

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
    const long single_regions = model.hy4().cfg().dfly_enable_logit_correction && model.hy4().cfg().dfly_sample_from_anchor
                                    ? 1L
                                    : (2L * model.hy4().cfg().dfly_layers + 2L);
    const long regions = single_regions + (dfly_batch > 1 ? 1L : 0L);
    if (!check_graph_telemetry(rt, regions)) return 2;
  }
  return 0;
}
