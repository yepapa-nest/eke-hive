// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// hive/sampler.h CPU test — checks the distributions (lossless). Built and run by tools/test_sampler_cpu.py (including negative controls).
//   (1) sample(): TV distance between the theoretical distribution computed by an independent implementation (full sort) and the sampled distribution —
//       combinations of temperature, top_p, top_k and min_p; V = 3000 so both the 1024-candidate partial-sort path and the "candidate mass < top_p →
//       full sort" fallback path are exercised.
//   (2) sample_cands(): GPU candidates (top NC values and indices + row max and Σexp with temperature) built on the CPU give the same theoretical
//       distribution — including the fallbacks (insufficient mass, top_k > NC).
//   (3) Speculative (MTP) acceptance rule — the same rule as the single and batched paths of hived.cpp decode_step (accept if row i's sample t equals the
//       draft d_{i+1}; otherwise t is the correction token; if all are accepted, row k's sample is the bonus): the joint distribution of the emitted token
//       sequence == sampling the target model one token at a time (whatever the draft — correct, wrong or context-dependent drafts). Negative control:
//       the rule "accept the draft without sampling if the target probability is above a threshold" is caught by the same TV test (test sensitivity).
//   (4) Explains sample collapse: if the top token's probability after temperature is >= top_p, top_p truncation keeps only the top token
//       (deterministic) — the mechanism behind 64/64 identical answers in an evaluation sampled at T 0.7, top_p 0.9. With the same logits the serving
//       settings (T 1.0, top_p 0.95) give varied answers.
//   (5) request_seed: 0 = a different seed per call (even for back-to-back calls), non-zero seed = that value (reproducible).
//   (8) Block verification (hive/spec_sample.h block_accept / block_residual_draw — the HIVE_MTP_BLOCK_VERIFY rule of hived.cpp): the emitted
//       sequence distribution == AR sampling of the target for sampled drafts and for point-mass (copied) drafts; the mean number of drafts
//       kept is not below the token-wise rule's; a negative control (the prefix weight used as its survival probability) is caught. On fixed
//       three-token tables, chosen so that a kept prefix carries a weight well below 1, the first two emitted tokens match the exact target
//       probabilities (this is the test that catches a residual drawn without the prefix weight).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <vector>

#include "hive/sampler.h"
#include "hive/spec_sample.h"
#include "hive/spec_ze.h"

using namespace hive::sampling;
static int fails = 0;
#define EXPECT(c, ...) do { if (!(c)) { ++fails; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } } while (0)

// Independent implementation (straight from the definition): softmax(l/T) → full descending sort → top_k → min_p (p >= p_max·min_p) → top_p (up to where the cumulative sum first reaches top_p) → renormalize
static std::vector<double> theory(const std::vector<float>& l, float T, float top_p, int top_k, float min_p) {
  const int V = (int)l.size();
  std::vector<double> out(V, 0.0);
  if (T <= 0.f) { out[std::max_element(l.begin(), l.end()) - l.begin()] = 1.0; return out; }
  double mx = -1e300;
  for (float v : l) mx = std::max(mx, (double)v);
  std::vector<std::pair<double, int>> p(V);
  double s = 0;
  for (int i = 0; i < V; ++i) { p[i] = {std::exp(((double)l[i] - mx) / T), i}; s += p[i].first; }
  for (auto& x : p) x.first /= s;
  std::stable_sort(p.begin(), p.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  int keep = V;
  if (top_k > 0) keep = std::min(keep, top_k);
  if (min_p > 0.f) { int k2 = 0; while (k2 < keep && p[k2].first >= p[0].first * min_p) ++k2; keep = std::max(1, k2); }
  if (top_p > 0.f && top_p < 1.f) { double c = 0; int k2 = 0; while (k2 < keep) { c += p[k2].first; ++k2; if (c >= top_p) break; } keep = std::max(1, k2); }
  double t = 0;
  for (int i = 0; i < keep; ++i) t += p[i].first;
  for (int i = 0; i < keep; ++i) out[p[i].second] = p[i].first / t;
  return out;
}
// Rank-bucket TV: split the tokens by theoretical probability rank into B buckets (within the support, equal rank counts) and compare bucket mass — noise
//   relative to sample count stays small even for flat distributions with thousands of supported tokens, and it is sensitive to the "mass per rank" that
//   temperature and truncation change. Samples outside the support are counted separately (must be 0).
static double tv_binned(const std::vector<double>& a, const std::map<int, long>& cnt, long n, long* outside) {
  std::vector<int> ord;
  for (int i = 0; i < (int)a.size(); ++i) if (a[i] > 0) ord.push_back(i);
  std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return a[x] > a[y]; });
  const int K = (int)ord.size(), B = std::min(K, 40);
  std::vector<int> bin(a.size(), -1);
  for (int r = 0; r < K; ++r) bin[ord[r]] = (int)((long)r * B / K);
  std::vector<double> pa(B, 0.0), pe(B, 0.0);
  for (int i = 0; i < (int)a.size(); ++i) if (bin[i] >= 0) pa[bin[i]] += a[i];
  *outside = 0;
  for (auto& [k, c] : cnt) { if (bin[k] >= 0) pe[bin[k]] += (double)c / n; else *outside += c; }
  double d = 0;
  for (int b = 0; b < B; ++b) d += std::fabs(pa[b] - pe[b]);
  return d / 2 + (double)*outside / n / 2;
}
// GPU candidates on the CPU: top NC (ascending index — runtime convention), row max, Σexp((l − max)·inv_temp)
static Cands make_cands(const std::vector<float>& l, int NC, float T) {
  Cands c;
  const int V = (int)l.size();
  std::vector<int> idx(V);
  for (int i = 0; i < V; ++i) idx[i] = i;
  std::partial_sort(idx.begin(), idx.begin() + std::min(NC, V), idx.end(), [&l](int a, int b) { return l[a] > l[b]; });
  idx.resize(std::min(NC, V));
  std::sort(std::begin(idx), std::end(idx));
  c.idx.assign(NC, -1); c.val.assign(NC, -INFINITY);
  for (size_t i = 0; i < idx.size(); ++i) { c.idx[i] = idx[i]; c.val[i] = l[idx[i]]; }
  c.mx = *std::max_element(l.begin(), l.end());
  const float it = T > 0.f ? 1.f / T : 1.f;
  double s = 0;
  for (float v : l) s += std::exp((double)(v - c.mx) * it);
  c.sum = (float)s;
  c.argmax = (int)(std::max_element(l.begin(), l.end()) - l.begin());
  c.valid = true;
  return c;
}
static std::vector<float> logits_peaked(int V, uint64_t seed, float spread) {
  std::mt19937_64 g(seed);
  std::normal_distribution<float> N(0.f, spread);
  std::vector<float> l(V);
  for (auto& x : l) x = N(g);
  return l;
}

static void test_sample_paths() {
  struct Case { float T, top_p; int top_k; float min_p; float spread; const char* what; };
  const Case cases[] = {
      {1.0f, 0.95f, 0, 0.f, 3.0f, "service T1.0 top_p 0.95 (1024-candidate path)"},
      {0.7f, 0.90f, 0, 0.f, 3.0f, "gap_eval T0.7 top_p 0.9"},
      {1.0f, 0.95f, 0, 0.f, 1.2f, "flat logits — candidate mass < top_p → full-sort fallback"},
      {1.3f, 1.0f, 40, 0.f, 2.0f, "top_k 40"},
      {0.8f, 0.99f, 0, 0.05f, 2.5f, "min_p 0.05"},
      {1.0f, 1.0f, 0, 0.f, 1.2f, "no truncation, wide"},
      {1.0f, 1.0f, 0, 0.f, 3.0f, "no truncation, peaked (a chat client default: T 1.0 · top_p 1.0)"},
      {0.6f, 0.f, 0, 0.f, 3.0f, "no truncation, top_p unset, T 0.6"},
      {1.0f, 1.0f, 0, 0.05f, 2.5f, "min_p 0.05 without top_p (order-free path)"},
      {0.7f, 1.0f, 0, 0.f, 1.0f, "no truncation, flat, T 0.7 (two-stage path leaves the candidates often)"},
  };
  const int V = 3000;
  const long N = 80000;
  for (const auto& cs : cases) {
    const auto l = logits_peaked(V, 1234 + (uint64_t)(cs.T * 100) + cs.top_k, cs.spread);
    const auto th = theory(l, cs.T, cs.top_p, cs.top_k, cs.min_p);
    std::mt19937_64 rng(7);
    std::map<int, long> a, b;
    const Cands c = make_cands(l, 1024, cs.T);
    if (strstr(cs.what, "fallback")) {  // in this case the mass of the 1024 candidates must fall short of top_p (the fallback path is really taken)
      double m = 0;
      for (int i = 0; i < 1024; ++i) if (c.idx[i] >= 0) m += std::exp((double)(c.val[i] - c.mx) / cs.T) / c.sum;
      EXPECT(m < cs.top_p, "fallback case: candidate mass %.3f >= top_p — the full-sort path is not exercised", m);
    }
    for (long i = 0; i < N; ++i) {
      std::vector<float> lc = l;
      ++a[sample(lc, cs.T, cs.top_p, cs.top_k, cs.min_p, rng)];
      ++b[sample_cands(c, lc, cs.T, cs.top_p, cs.top_k, cs.min_p, rng)];
    }
    long na = 0, nb = 0;
    for (auto& [k, v] : a) na += v;
    for (auto& [k, v] : b) nb += v;
    long oa = 0, ob = 0, orf = 0, obad = 0;
    const double da = tv_binned(th, a, na, &oa), db = tv_binned(th, b, nb, &ob);
    // Noise floor: the same metric for samples drawn directly from the theoretical distribution
    std::discrete_distribution<int> ref(th.begin(), th.end());
    std::mt19937_64 rr(99);
    std::map<int, long> rc;
    for (long i = 0; i < na; ++i) ++rc[ref(rr)];
    const double floor_tv = tv_binned(th, rc, na, &orf);
    // Negative control: a distribution with a 30 % wrong temperature (same sample count) — evidence that the test sees a difference of that size
    const auto th_bad = theory(l, cs.T * 1.3f, cs.top_p, cs.top_k, cs.min_p);
    std::discrete_distribution<int> bad(th_bad.begin(), th_bad.end());
    std::map<int, long> bc;
    for (long i = 0; i < na; ++i) ++bc[bad(rr)];
    const double dbad = tv_binned(th, bc, na, &obad);
    const double tol = 2.0 * floor_tv + 0.004;
    int support = 0;
    for (double x : th) support += x > 0;
    EXPECT(oa == 0 && ob == 0, "%s: %ld / %ld samples outside the truncated support", cs.what, oa, ob);
    EXPECT(da < tol && db < tol, "%s: TV(sample) %.4f · TV(sample_cands) %.4f > %.4f (noise floor %.4f, support %d)", cs.what, da, db, tol, floor_tv, support);
    EXPECT(dbad > tol, "%s: negative control (temperature x1.3) TV %.4f not above tol %.4f — test too weak", cs.what, dbad, tol);
    printf("  %-58s support %4d · binned TV sample %.4f · cands %.4f · noise floor %.4f · wrong-T control %.4f\n", cs.what, support, da, db, floor_tv, dbad);
  }
  // Temperature 0: argmax (both paths)
  {
    auto l = logits_peaked(V, 99, 2.f);
    std::mt19937_64 rng(1);
    const Cands c = make_cands(l, 1024, 0.f);
    const int am = (int)(std::max_element(l.begin(), l.end()) - l.begin());
    EXPECT(sample(l, 0.f, 0.95f, 0, 0.f, rng) == am && sample_cands(c, l, 0.f, 0.95f, 0, 0.f, rng) == am, "temperature 0 must be argmax");
    // Hy4's greedy extraction has no candidate arrays or full-logit row.
    Cands only_argmax;
    only_argmax.valid = true; only_argmax.argmax = am;
    const auto before = rng;
    EXPECT(sample_cands(only_argmax, nullptr, 0, 0.f, 0.95f, 20, 0.1f, rng) == am,
           "argmax-only candidates must work without logits or top-k arrays");
    EXPECT(rng == before, "greedy candidate sampling must not consume random numbers");
  }
  // Two-stage rest pass at high temperature with small NC (NC=8, V=256, T=2.5): >85% of mass lies outside the candidates,
  // directly exercising temperature scaling in the rest pass on every standard library implementation.
  {
    const int Vt = 256, NCt = 8;
    const float Tt = 2.5f;
    const auto lt = logits_peaked(Vt, 20261230ULL, 2.2f);
    const auto th = theory(lt, Tt, 1.0f, 0, 0.f);
    const Cands ct = make_cands(lt, NCt, Tt);
    std::mt19937_64 rng(12345);
    std::map<int, long> bt;
    const long Nt = 30000;
    for (long i = 0; i < Nt; ++i) ++bt[sample_cands(ct, lt, Tt, 1.0f, 0, 0.f, rng)];
    long obt = 0;
    const double dbt = tv_binned(th, bt, Nt, &obt);
    EXPECT(obt == 0 && dbt < 0.035, "two-stage high-T rest pass TV %.4f >= 0.035", dbt);
  }
}

// (3) Speculative acceptance rule — target model: a small-vocabulary (V=7) distribution determined by the context (preceding tokens). Draft model: a deterministic function (context-dependent, sometimes right).
static std::vector<float> target_logits(const std::vector<int>& ctx) {
  uint64_t h = 1469598103934665603ull;
  for (int t : ctx) { h ^= (uint64_t)t + 0x9E37; h *= 1099511628211ull; }
  std::mt19937_64 g(h);
  std::normal_distribution<float> N(0.f, 1.6f);
  std::vector<float> l(7);
  for (auto& x : l) x = N(g);
  return l;
}
static int draft_of(const std::vector<int>& ctx, int mode) {  // 0 = target argmax (a good draft), 1 = a fixed token that is usually wrong, 2 = context hash
  if (mode == 0) { auto l = target_logits(ctx); return (int)(std::max_element(l.begin(), l.end()) - l.begin()); }
  if (mode == 1) return 6;
  return (int)((ctx.empty() ? 3 : ctx.back() * 5 + (int)ctx.size()) % 7);
}
// Same rule as the acceptance loop in hived.cpp (single: for i<k { t = sample_row(i); if (t != drafts[i]) { nxt = t; break; } emit(t) }; if all are accepted, nxt = sample_row(k)).
//   wrong = negative control (no sampling: "accept the draft if the target probability >= 0.25").
static std::vector<int> spec_generate(int L, int k, int mode, float T, float top_p, std::mt19937_64& rng, bool wrong) {
  std::vector<int> out;
  int pending = -1;
  auto row = [&](const std::vector<int>& ctx) { auto l = target_logits(ctx); return l; };
  // First token (after prefill, normally sampled)
  { auto l = row(out); out.push_back(sample(l, T, top_p, 0, 0.f, rng)); }
  while ((int)out.size() < L) {
    if (pending >= 0) { out.push_back(pending); pending = -1; if ((int)out.size() >= L) break; }
    // Drafts d1..dk (the draft model chains its own predictions)
    std::vector<int> ctx = out, drafts;
    for (int i = 0; i < k; ++i) { const int d = draft_of(ctx, mode); drafts.push_back(d); ctx.push_back(d); }
    int nxt = -1, n_keep = 1;
    bool cont = true;
    std::vector<int> pre = out;
    for (int i = 0; i < k; ++i) {
      auto l = row(pre);  // row i = logits after seeing [last token, d1..di]
      int t;
      if (wrong) {
        const auto th = theory(l, T, top_p, 0, 0.f);
        t = th[drafts[i]] >= 0.25 ? drafts[i] : sample(l, T, top_p, 0, 0.f, rng);
      } else {
        t = sample(l, T, top_p, 0, 0.f, rng);
      }
      if (t != drafts[i]) { nxt = t; break; }
      ++n_keep;
      out.push_back(t); pre.push_back(t);
      cont = (int)out.size() < L;
      if (!cont) break;
    }
    if (nxt < 0 && cont && n_keep == k + 1) { auto l = row(pre); nxt = sample(l, T, top_p, 0, 0.f, rng); }
    pending = cont ? nxt : -1;
  }
  out.resize(L);
  return out;
}
static std::vector<int> ar_generate(int L, float T, float top_p, std::mt19937_64& rng) {
  std::vector<int> out;
  while ((int)out.size() < L) { auto l = target_logits(out); out.push_back(sample(l, T, top_p, 0, 0.f, rng)); }
  return out;
}
static double seq_tv(const std::map<std::vector<int>, long>& a, const std::map<std::vector<int>, long>& b, long n) {
  std::set<std::vector<int>> keys;
  for (auto& [k, v] : a) keys.insert(k);
  for (auto& [k, v] : b) keys.insert(k);
  double d = 0;
  for (auto& k : keys) {
    const auto ia = a.find(k), ib = b.find(k);
    d += std::fabs((ia == a.end() ? 0.0 : (double)ia->second) - (ib == b.end() ? 0.0 : (double)ib->second)) / n;
  }
  return d / 2;
}
static void test_speculative() {
  const int L = 4;
  const long N = 400000;
  struct Case { int k, mode; float T, top_p; };
  const Case cases[] = {{3, 0, 1.0f, 0.95f}, {3, 1, 1.0f, 0.95f}, {2, 2, 0.7f, 0.9f}, {5, 0, 0.7f, 1.0f}, {1, 2, 1.0f, 1.0f}};
  for (const auto& cs : cases) {
    std::mt19937_64 r1(11), r2(22), r3(33), r4(44);
    std::map<std::vector<int>, long> spec, ar, ar2, bad;
    for (long i = 0; i < N; ++i) {
      ++spec[spec_generate(L, cs.k, cs.mode, cs.T, cs.top_p, r1, false)];
      ++ar[ar_generate(L, cs.T, cs.top_p, r2)];
      ++ar2[ar_generate(L, cs.T, cs.top_p, r3)];
      if (i < N / 4) ++bad[spec_generate(L, cs.k, cs.mode, cs.T, cs.top_p, r4, true)];
    }
    const double noise = seq_tv(ar, ar2, N), d = seq_tv(spec, ar, N);
    std::map<std::vector<int>, long> ar_q;  // the negative control uses N/4 samples — compared against an AR sample of the same size
    { long c = 0; std::mt19937_64 r5(55); for (; c < N / 4; ++c) ++ar_q[ar_generate(L, cs.T, cs.top_p, r5)]; }
    const double dbad = seq_tv(bad, ar_q, N / 4);
    std::map<std::vector<int>, long> ar_q2;
    { std::mt19937_64 r6(66); for (long c = 0; c < N / 4; ++c) ++ar_q2[ar_generate(L, cs.T, cs.top_p, r6)]; }
    const double noise_q = seq_tv(ar_q2, ar_q, N / 4);
    // Verdict: speculative ≈ AR (within 1.5× the noise between two same-size AR samples + 0.003); the negative control must be >= 3× the noise (the test can see the difference)
    EXPECT(d < 1.5 * noise + 0.003, "spec k %d draft mode %d T %.1f top_p %.2f: TV(spec, AR) %.4f vs noise %.4f", cs.k, cs.mode, cs.T, cs.top_p, d, noise);
    EXPECT(cs.mode == 1 || dbad > 3 * noise_q, "negative control not detected (k %d mode %d): TV %.4f vs noise %.4f", cs.k, cs.mode, dbad, noise_q);
    printf("  spec k %d draft %-14s T %.1f top_p %.2f: TV(spec,AR) %.4f · AR noise %.4f · wrong rule TV %.4f (noise %.4f)\n", cs.k,
           cs.mode == 0 ? "target-argmax" : cs.mode == 1 ? "fixed token" : "context hash", cs.T, cs.top_p, d, noise, dbad, noise_q);
  }
}

static void test_peaked_truncation() {
  // Top probability 0.80 (T=1), the other 9 share 0.2 (vocabulary 10 — answers like "one of 1–10")
  std::vector<float> l(10, 0.f);
  const double p1 = 0.80, rest = (1 - p1) / 9;
  for (int i = 0; i < 10; ++i) l[i] = (float)std::log(i == 6 ? p1 : rest);
  const auto a = theory(l, 0.7f, 0.9f, 0, 0.f), b = theory(l, 1.0f, 0.95f, 0, 0.f);
  int sa = 0, sb = 0;
  for (double x : a) sa += x > 0;
  for (double x : b) sb += x > 0;
  EXPECT(sa == 1 && a[6] == 1.0, "T0.7/top_p0.9 on a 0.80-peaked distribution should keep only the top token (kept %d)", sa);
  EXPECT(sb > 1 && b[6] < 0.9, "T1.0/top_p0.95 should keep several tokens (kept %d, p_top %.3f)", sb, b[6]);
  std::mt19937_64 rng(5);
  std::set<int> seen;
  for (int i = 0; i < 2000; ++i) { auto x = l; seen.insert(sample(x, 0.7f, 0.9f, 0, 0.f, rng)); }
  EXPECT(seen.size() == 1, "T0.7/top_p0.9 sampled %zu distinct tokens", seen.size());
  // Threshold: the minimum p1 at which only the top token survives at T=0.7, top_p 0.9 (other 9 uniform) — reported in the table
  double lo = 0.3, hi = 1.0;
  for (int it = 0; it < 50; ++it) {
    const double m = (lo + hi) / 2, r = (1 - m) / 9;
    std::vector<float> q(10);
    for (int i = 0; i < 10; ++i) q[i] = (float)std::log(i == 6 ? m : r);
    const auto t = theory(q, 0.7f, 0.9f, 0, 0.f);
    int s = 0;
    for (double x : t) s += x > 0;
    (s == 1 ? hi : lo) = m;
  }
  printf("  peaked: T0.7/top_p0.9 keeps only the top token once p_top(T=1) >= %.3f (9 equal rivals) — same logits at T1.0/top_p0.95 keep %d tokens\n", hi, sb);
}

static void test_seed() {
  std::set<uint64_t> s;
  for (int i = 0; i < 1000; ++i) s.insert(request_seed(0));
  EXPECT(s.size() == 1000, "request_seed(0) repeated within the same instant: %zu distinct of 1000", s.size());
  EXPECT(request_seed(42) == 42 && request_seed(-1) == (uint64_t)-1, "explicit seeds must be used as given");
}

// (6) + (7) HIVE_MTP_SAMPLE_DRAFTS (hive/spec_sample.h) — (7) Dist == the sampler's distribution (dist_full / dist_cands against theory(),
//   draw() against prob()); (6) sampled drafts + min(1, p/q) acceptance + residual correction: the emitted sequence distribution == AR sampling
//   of the target, with the draft model a perturbed target (context-dependent, correlated but different) drawn through dist_full or CPU-built
//   candidates (small NC → the fallbacks run). Negative controls: the correction drawn from p instead of max(0, p − q); every draft accepted.
static void test_spec_dist(bool quick) {
  std::mt19937_64 g(777);
  std::normal_distribution<float> N(0.f, 2.0f);
  struct S { float T, top_p; int top_k; float min_p; int NC; };
  const S settings[] = {{1.0f, 0.95f, 0, 0.f, 64}, {0.7f, 0.9f, 0, 0.f, 16}, {1.0f, 1.0f, 0, 0.f, 64}, {1.0f, 1.0f, 0, 0.05f, 64}, {1.2f, 1.0f, 40, 0.f, 64},
                        {1.0f, 0.99f, 0, 0.f, 8}, {0.9f, 0.95f, 0, 0.02f, 64}, {1.0f, 1.0f, 200, 0.f, 64}};
  const int V = 3000;
  for (const auto& s : settings) {
    for (int rep = 0; rep < 3; ++rep) {
      std::vector<float> l(V);
      for (auto& x : l) x = N(g);
      if (rep == 1) l[17] += 6.f;   // one dominant token
      const auto th = theory(l, s.T, s.top_p, s.top_k, s.min_p);
      const hive::spec::Dist df = hive::spec::dist_full(l.data(), V, s.T, s.top_p, s.top_k, s.min_p);
      const Cands c = make_cands(l, s.NC, s.T);
      const hive::spec::Dist dc = hive::spec::dist_cands(c, l.data(), V, s.T, s.top_p, s.top_k, s.min_p);
      double e1 = 0, e2 = 0;
      for (int t = 0; t < V; ++t) { e1 = std::max(e1, std::fabs(df.prob(t) - th[t])); e2 = std::max(e2, std::fabs(dc.prob(t) - th[t])); }
      EXPECT(e1 < 2e-5, "dist_full T %.1f top_p %.2f top_k %d min_p %.2f: max |prob − theory| %.2e", s.T, s.top_p, s.top_k, s.min_p, e1);
      EXPECT(e2 < 2e-5, "dist_cands NC %d T %.1f top_p %.2f top_k %d min_p %.2f: max |prob − theory| %.2e", s.NC, s.T, s.top_p, s.top_k, s.min_p, e2);
      if (quick || rep > 0) continue;
      // draw(): the empirical distribution of 200K draws against prob() — TV within 1.5× the noise of two same-size exact samples
      const long Nd = 200000;
      std::vector<double> cnt(V, 0.0), ref1(V, 0.0), ref2(V, 0.0);
      std::vector<double> cum(V, 0.0);
      { double a = 0; for (int t = 0; t < V; ++t) { a += dc.prob(t); cum[t] = a; } }
      std::uniform_real_distribution<double> U(0.0, 1.0);
      for (long i = 0; i < Nd; ++i) {
        ++cnt[hive::spec::draw(dc, g)];
        ++ref1[(int)(std::lower_bound(cum.begin(), cum.end(), U(g) * cum[V - 1]) - cum.begin())];
        ++ref2[(int)(std::lower_bound(cum.begin(), cum.end(), U(g) * cum[V - 1]) - cum.begin())];
      }
      double tv = 0, noise = 0;
      for (int t = 0; t < V; ++t) { tv += std::fabs(cnt[t] - ref1[t]); noise += std::fabs(ref1[t] - ref2[t]); }
      tv /= 2.0 * Nd; noise /= 2.0 * Nd;
      EXPECT(tv < 1.5 * noise + 0.003, "draw() NC %d T %.1f top_p %.2f top_k %d min_p %.2f: TV %.4f vs noise %.4f", s.NC, s.T, s.top_p, s.top_k, s.min_p, tv, noise);
    }
  }
  printf("  spec dist: dist_full / dist_cands == theory, draw() == prob() (8 settings)\n");
}
static std::vector<float> draft_logits(const std::vector<int>& ctx) {  // the draft model: the target plus a context-dependent perturbation
  std::vector<float> l = target_logits(ctx);
  uint64_t h = 1099511628211ull;
  for (int t : ctx) { h ^= (uint64_t)t * 31 + 7; h *= 1469598103934665603ull; }
  std::mt19937_64 g(h ^ 0xABCDEF);
  std::normal_distribution<float> N(0.f, 0.9f);
  for (auto& x : l) x += N(g);
  return l;
}
// mode: 0 = dist_full · 1 = CPU candidates (NC 4 of V 7 — the fallbacks run) · bad 0 = the real rule · 1 = correction from p · 2 = accept everything
static std::vector<int> spec_generate_sampled(int L, int k, int mode, float T, float top_p, std::mt19937_64& rng, int bad) {
  std::vector<int> out;
  int pending = -1;
  auto dist_of = [&](const std::vector<float>& l) {
    if (mode == 0) return hive::spec::dist_full(l.data(), (int)l.size(), T, top_p, 0, 0.f);
    const Cands c = make_cands(l, 4, T);
    return hive::spec::dist_cands(c, l.data(), (int)l.size(), T, top_p, 0, 0.f);
  };
  { auto l = target_logits(out); out.push_back(sample(l, T, top_p, 0, 0.f, rng)); }
  while ((int)out.size() < L) {
    if (pending >= 0) { out.push_back(pending); pending = -1; if ((int)out.size() >= L) break; }
    std::vector<int> ctx = out, drafts;
    std::vector<std::vector<float>> dl;       // the draft rows (a dense Dist references its row)
    std::vector<hive::spec::Dist> q;
    for (int i = 0; i < k; ++i) {
      dl.push_back(draft_logits(ctx));
      q.push_back(dist_of(dl.back()));
      const int d = hive::spec::draw(q.back(), rng);
      drafts.push_back(d); ctx.push_back(d);
    }
    int nxt = -1, n_keep = 1;
    bool cont = true;
    std::vector<int> pre = out;
    for (int i = 0; i < k; ++i) {
      const auto l = target_logits(pre);
      const hive::spec::Dist p = dist_of(l);
      bool ok;
      if (bad == 2) ok = p.prob(drafts[i]) > 0;
      else ok = hive::spec::accept(p, q[i], drafts[i], rng);
      if (!ok) { nxt = bad == 1 ? hive::spec::draw(p, rng) : hive::spec::residual_draw(p, q[i], rng); break; }
      ++n_keep;
      out.push_back(drafts[i]); pre.push_back(drafts[i]);
      cont = (int)out.size() < L;
      if (!cont) break;
    }
    if (nxt < 0 && cont && n_keep == k + 1) { const auto l = target_logits(pre); nxt = hive::spec::draw(dist_of(l), rng); }
    pending = cont ? nxt : -1;
  }
  out.resize(L);
  return out;
}
static void test_spec_sampled(bool quick) {
  const int L = 4;
  const long N = quick ? 120000 : 400000;
  struct Case { int k, mode; float T, top_p; };
  const Case cases[] = {{3, 0, 1.0f, 0.95f}, {2, 0, 0.7f, 0.9f}, {5, 0, 1.0f, 1.0f}, {3, 1, 1.0f, 1.0f}, {2, 1, 1.0f, 0.95f}};
  for (const auto& cs : cases) {
    if (quick && cs.mode == 0 && cs.k == 2) continue;
    std::mt19937_64 r1(101), r2(202), r3(303), r4(404), r5(505);
    std::map<std::vector<int>, long> spec, ar, ar2, bad1, bad2, ar_q, ar_q2;
    for (long i = 0; i < N; ++i) {
      ++spec[spec_generate_sampled(L, cs.k, cs.mode, cs.T, cs.top_p, r1, 0)];
      ++ar[ar_generate(L, cs.T, cs.top_p, r2)];
      ++ar2[ar_generate(L, cs.T, cs.top_p, r3)];
      if (i < N / 4) { ++bad1[spec_generate_sampled(L, cs.k, cs.mode, cs.T, cs.top_p, r4, 1)]; ++bad2[spec_generate_sampled(L, cs.k, cs.mode, cs.T, cs.top_p, r5, 2)]; }
    }
    const double noise = seq_tv(ar, ar2, N), d = seq_tv(spec, ar, N);
    { std::mt19937_64 r6(606), r7(707); for (long c = 0; c < N / 4; ++c) { ++ar_q[ar_generate(L, cs.T, cs.top_p, r6)]; ++ar_q2[ar_generate(L, cs.T, cs.top_p, r7)]; } }
    const double noise_q = seq_tv(ar_q2, ar_q, N / 4), d1 = seq_tv(bad1, ar_q, N / 4), d2 = seq_tv(bad2, ar_q, N / 4);
    EXPECT(d < 1.5 * noise + 0.003, "sampled drafts k %d mode %d T %.1f top_p %.2f: TV(spec, AR) %.4f vs noise %.4f", cs.k, cs.mode, cs.T, cs.top_p, d, noise);
    EXPECT(d1 > 3 * noise_q, "negative control (correction from p) not detected (k %d mode %d): TV %.4f vs noise %.4f", cs.k, cs.mode, d1, noise_q);
    EXPECT(d2 > 3 * noise_q, "negative control (accept everything) not detected (k %d mode %d): TV %.4f vs noise %.4f", cs.k, cs.mode, d2, noise_q);
    printf("  sampled drafts k %d %-10s T %.1f top_p %.2f: TV(spec,AR) %.4f · AR noise %.4f · wrong correction TV %.4f · accept-all TV %.4f (noise %.4f)\n", cs.k,
           cs.mode == 0 ? "dist_full" : "cands NC 4", cs.T, cs.top_p, d, noise, d1, d2, noise_q);
  }
}

// (8) Block verification. draft: 0 = sampled from the perturbed target (draft_logits) · 1 = point mass on the draft model's argmax (a copied
//   continuation). bad: 0 = the rule · 2 = prefix i survives with probability w_i (residual mass ignored) · 3 = the token-wise rule (the
//   reference for the kept count). kept/steps: accepted drafts.
static std::vector<int> spec_generate_block(int L, int k, int draft, float T, float top_p, int top_k, std::mt19937_64& rng, int bad, long* kept, long* steps) {
  std::vector<int> out;
  int pending = -1;
  auto dist_of = [&](const std::vector<float>& l) { return hive::spec::dist_full(l.data(), (int)l.size(), T, top_p, top_k, 0.f); };
  { auto l = target_logits(out); out.push_back(sample(l, T, top_p, top_k, 0.f, rng)); }
  while ((int)out.size() < L) {
    if (pending >= 0) { out.push_back(pending); pending = -1; if ((int)out.size() >= L) break; }
    std::vector<int> ctx = out;
    std::vector<int32_t> drafts;
    std::vector<hive::spec::Dist> q, p;
    for (int i = 0; i < k; ++i) {
      const auto dl = draft_logits(ctx);
      int d;
      if (draft == 1) { d = (int)(std::max_element(dl.begin(), dl.end()) - dl.begin()); q.push_back(hive::spec::dist_point(d)); }
      else { q.push_back(dist_of(dl)); d = hive::spec::draw(q.back(), rng); }
      drafts.push_back(d); ctx.push_back(d);
    }
    std::vector<int> pre = out;
    for (int i = 0; i < k; ++i) { p.push_back(dist_of(target_logits(pre))); pre.push_back(drafts[i]); }
    for (int i = 0; i < k; ++i) EXPECT(hive::spec::block_ok(p[i]) && hive::spec::block_ok(q[i]), "block test needs sparse distributions");
    int tau = 0, nxt = -1;
    double w = 1.0;
    if (bad == 3) {
      for (; tau < k; ++tau) if (!hive::spec::accept(p[tau], q[tau], drafts[tau], rng)) { nxt = hive::spec::residual_draw(p[tau], q[tau], rng); break; }
    } else if (bad == 2) {
      std::uniform_real_distribution<double> U(0.0, 1.0);
      double wi = 1.0;
      for (int i = 1; i <= k; ++i) {
        const double px = p[i - 1].prob(drafts[i - 1]), qx = q[i - 1].prob(drafts[i - 1]);
        wi = (px > 0 && wi > 0) ? (qx > 0 ? std::min(1.0, wi * px / qx) : 1.0) : 0.0;
        if (U(rng) < wi) { tau = i; w = wi; }
      }
    } else {
      tau = hive::spec::block_accept(p.data(), q.data(), drafts.data(), k, rng, w);
    }
    if (kept) { *kept += tau; ++*steps; }
    bool cont = true;
    for (int i = 0; i < tau && cont; ++i) { out.push_back(drafts[i]); cont = (int)out.size() < L; }
    if (cont && nxt < 0) {
      std::vector<int> c2 = out;
      if (tau == k) nxt = hive::spec::draw(dist_of(target_logits(c2)), rng);
      else nxt = hive::spec::block_residual_draw(p[tau], q[tau], w, rng);
    }
    pending = cont ? nxt : -1;
  }
  out.resize(L);
  return out;
}
static void test_spec_block(bool quick) {
  const int L = 4, Lc = 3;   // Lc: the negative controls on a shorter sequence (fewer outcomes — a lower noise floor for the smaller of the two errors)
  const long N = quick ? 120000 : 400000;
  struct Case { int k, draft; float T, top_p; int top_k; };
  const Case cases[] = {{3, 0, 1.0f, 0.95f, 0}, {4, 0, 1.0f, 1.0f, 5}, {2, 0, 0.7f, 0.9f, 0}, {3, 1, 1.0f, 0.95f, 0}, {4, 1, 1.0f, 1.0f, 5}};
  for (const auto& cs : cases) {
    if (quick && cs.k == 2) continue;
    std::mt19937_64 r1(111), r2(222), r3(333), r4(444), r5(555), r6(666);
    std::map<std::vector<int>, long> blk, ar, ar2, bad2, ar_q, ar_q2;
    long kb = 0, sb = 0, kt = 0, st = 0;
    auto ar_gen = [&](std::mt19937_64& g, int len) {
      std::vector<int> out;
      while ((int)out.size() < len) { auto l = target_logits(out); out.push_back(sample(l, cs.T, cs.top_p, cs.top_k, 0.f, g)); }
      return out;
    };
    std::mt19937_64 r7(777), r8(888);
    for (long i = 0; i < N; ++i) {
      ++blk[spec_generate_block(L, cs.k, cs.draft, cs.T, cs.top_p, cs.top_k, r1, 0, &kb, &sb)];
      ++ar[ar_gen(r2, L)];
      ++ar2[ar_gen(r3, L)];
      ++bad2[spec_generate_block(Lc, cs.k, cs.draft, cs.T, cs.top_p, cs.top_k, r5, 2, nullptr, nullptr)];
      ++ar_q[ar_gen(r7, Lc)];
      ++ar_q2[ar_gen(r8, Lc)];
      if (i < N / 4) spec_generate_block(L, cs.k, cs.draft, cs.T, cs.top_p, cs.top_k, r6, 3, &kt, &st);
    }
    const double noise = seq_tv(ar, ar2, N), d = seq_tv(blk, ar, N);
    const double noise_q = seq_tv(ar_q2, ar_q, N), d2 = seq_tv(bad2, ar_q, N);
    const double mb = (double)kb / std::max(1L, sb), mt = (double)kt / std::max(1L, st);
    EXPECT(d < 1.5 * noise + 0.003, "block verification k %d draft %d T %.1f top_p %.2f top_k %d: TV(block, AR) %.4f vs noise %.4f", cs.k, cs.draft, cs.T, cs.top_p, cs.top_k, d, noise);
    EXPECT(d2 > 3 * noise_q, "negative control (prefix weight as survival probability) not detected (k %d draft %d): TV %.4f vs noise %.4f", cs.k, cs.draft, d2, noise_q);
    EXPECT(mb > mt - 0.01, "block verification keeps fewer drafts than the token-wise rule (k %d draft %d): %.4f vs %.4f", cs.k, cs.draft, mb, mt);
    printf("  block verify k %d %-7s T %.1f top_p %.2f top_k %d: TV(block,AR) %.4f · AR noise %.4f · wrong survival TV %.4f (noise %.4f) · kept/step %.3f vs token-wise %.3f\n",
           cs.k, cs.draft == 0 ? "sampled" : "point", cs.T, cs.top_p, cs.top_k, d, noise, d2, noise_q, mb, mt);
  }
}
// (8) on fixed tables: V = 3, k = 2. q over-proposes token 0 (p0 0.2 against q0 0.6), so a chain starting with it carries w_1 = 1/3 and its
//   residual max(0, w_1 · p1 − q1) differs from max(0, p1 − q1); after token 2 the two models agree (the "p = q" branch of block_accept).
static hive::spec::Dist table_dist(const std::vector<double>& pr) {
  hive::spec::Dist d;
  double best = -1;
  for (int t = 0; t < (int)pr.size(); ++t) if (pr[t] > 0) { d.kept.push_back({t, (float)pr[t]}); d.total += (float)pr[t]; if (pr[t] > best) { best = pr[t]; d.argmax = t; } }
  return d;
}
static void test_spec_block_exact(bool quick) {
  const std::vector<double> p0 = {0.2, 0.5, 0.3}, q0 = {0.6, 0.3, 0.1};
  const std::vector<std::vector<double>> p1 = {{0.5, 0.5, 0.0}, {0.1, 0.6, 0.3}, {0.3, 0.3, 0.4}}, q1 = {{0.2, 0.0, 0.8}, {0.4, 0.4, 0.2}, {0.3, 0.3, 0.4}};
  const long N = quick ? 200000 : 600000;
  std::mt19937_64 rng(4242);
  const hive::spec::Dist P0 = table_dist(p0), Q0 = table_dist(q0);
  std::vector<hive::spec::Dist> P1, Q1;
  for (int t = 0; t < 3; ++t) { P1.push_back(table_dist(p1[t])); Q1.push_back(table_dist(q1[t])); }
  double cnt[3][3] = {};
  long kept = 0;
  for (long i = 0; i < N; ++i) {
    int32_t x[2];
    x[0] = hive::spec::draw(Q0, rng);
    x[1] = hive::spec::draw(Q1[x[0]], rng);
    const hive::spec::Dist p[2] = {P0, P1[x[0]]}, q[2] = {Q0, Q1[x[0]]};
    double w = 1.0;
    const int tau = hive::spec::block_accept(p, q, x, 2, rng, w);
    kept += tau;
    int a, b;
    if (tau == 2) { a = x[0]; b = x[1]; }
    else if (tau == 1) { a = x[0]; b = hive::spec::block_residual_draw(p[1], q[1], w, rng); }
    else { a = hive::spec::block_residual_draw(p[0], q[0], w, rng); b = hive::spec::draw(P1[a], rng); }   // the next step starts from the target's own state
    cnt[a][b] += 1;
  }
  double tv = 0;
  for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) tv += std::fabs(cnt[a][b] / N - p0[a] * p1[a][b]);
  tv /= 2;
  const double tol = 4.0 / std::sqrt((double)N);
  EXPECT(tv < tol, "block verification on fixed tables: TV(emitted pair, target) %.5f (tolerance %.5f)", tv, tol);
  printf("  block verify fixed tables (V 3, k 2): TV(emitted pair, target) %.5f (tolerance %.5f) · kept/step %.3f\n", tv, tol, (double)kept / N);
}

// (8b) Dense p (top_p=1, top_k=0, lazy row=nullptr via Cands) + sparse q (top-k or point-mass):
//   verifies O(|q.kept|) block_residual_mass_lazy exactness, zero-bias O(1) rejection block_residual_draw_lazy,
//   and exact target joint distribution while skipping unnecessary full-row fetches.
static void test_spec_block_dense_lazy(bool quick) {
  constexpr int V = 8, NC = 4;
  const std::vector<float> lp0 = {2.1f, 1.8f, 1.2f, 0.7f, 0.1f, -0.3f, -0.8f, -1.5f};
  const std::vector<float> lq0 = {2.5f, 1.4f, 1.5f, 0.4f, -0.2f, -0.6f, -1.0f, -2.0f};
  auto exact_probs = [](const std::vector<float>& lg, float T) {
    float mx = *std::max_element(lg.begin(), lg.end());
    std::vector<double> p(lg.size());
    double s = 0;
    for (size_t i = 0; i < lg.size(); ++i) { p[i] = std::exp((lg[i] - mx) / T); s += p[i]; }
    for (double& x : p) x /= s;
    return p;
  };
  const float T = 1.0f;
  const auto ep0 = exact_probs(lp0, T);
  const Cands c0 = make_cands(lp0, NC, T);
  auto q0_sparse = hive::spec::dist_full(lq0.data(), V, T, 1.0f, 3, 0.f);
  // 1) Exact O(|q|) residual mass parity vs brute-force O(V) for several weights w
  for (double w : {0.25, 0.5, 0.75, 1.0}) {
    long fetches = 0;
    auto p_lazy = hive::spec::dist_cands(c0, nullptr, V, T, 1.0f, 0, 0.f);
    EXPECT(p_lazy.valid() && p_lazy.dense && p_lazy.row == nullptr, "lazy dense p must be valid without row");
    EXPECT(hive::spec::block_ok_pair(p_lazy, q0_sparse), "block_ok_pair must accept dense p + sparse q");
    const double got = hive::spec::block_residual_mass_lazy(p_lazy, q0_sparse, w, [&]() -> const float* { ++fetches; return lp0.data(); });
    double ref = 0.0;
    for (int t = 0; t < V; ++t) ref += std::max(0.0, w * ep0[t] - q0_sparse.prob(t));
    EXPECT(std::fabs(got - ref) < 1e-5, "dense block_residual_mass_lazy mismatch w=%.2f: got %.6f ref %.6f", w, got, ref);
    EXPECT(fetches == 0, "top-3 q subset of NC=4 cands should require 0 lazy row fetches (got %ld)", fetches);
  }
  // 2) Monte Carlo verification of block_accept_lazy + block_residual_draw_lazy with dense p (lazy) + sparse q (top-3)
  const int L = 4;
  const long N = quick ? 80000 : 240000;
  std::mt19937_64 r1(9001), r2(9002), r3(9003);
  std::map<std::vector<int>, long> blk, ar, ar2;
  long lazy_fetches = 0, total_rows = 0, kept = 0, steps = 0;
  auto ar_gen = [&](std::mt19937_64& g) {
    std::vector<int> out;
    while ((int)out.size() < L) { auto l = target_logits(out); out.push_back(sample(l, T, 1.0f, 0, 0.f, g)); }
    return out;
  };
  for (long n = 0; n < N; ++n) {
    std::vector<int> out;
    int pending = -1;
    { auto l = target_logits(out); out.push_back(sample(l, T, 1.0f, 0, 0.f, r1)); }
    while ((int)out.size() < L) {
      if (pending >= 0) { out.push_back(pending); pending = -1; if ((int)out.size() >= L) break; }
      constexpr int k = 3;
      std::vector<int> ctx = out;
      std::vector<int32_t> drafts;
      std::vector<hive::spec::Dist> q, p;
      std::vector<std::vector<float>> plog(k);
      for (int i = 0; i < k; ++i) {
        const auto dl = draft_logits(ctx);
        q.push_back(hive::spec::dist_full(dl.data(), (int)dl.size(), T, 1.0f, 3, 0.f));
        const int d = hive::spec::draw(q.back(), r1);
        drafts.push_back(d); ctx.push_back(d);
      }
      std::vector<int> pre = out;
      for (int i = 0; i < k; ++i) {
        plog[i] = target_logits(pre);
        const Cands ci = make_cands(plog[i], 4, T);
        p.push_back(hive::spec::dist_cands(ci, nullptr, (int)plog[i].size(), T, 1.0f, 0, 0.f));
        pre.push_back(drafts[i]);
        ++total_rows;
      }
      double w = 1.0;
      auto fetch_i = [&](int idx) -> const float* { ++lazy_fetches; return plog[idx].data(); };
      const int tau = hive::spec::block_accept_lazy(p.data(), q.data(), drafts.data(), k, r1, w, fetch_i);
      kept += tau; ++steps;
      bool cont = true;
      for (int i = 0; i < tau && cont; ++i) { out.push_back(drafts[i]); cont = (int)out.size() < L; }
      if (cont) {
        if (tau == k) {
          auto bl = target_logits(out);
          const Cands bc = make_cands(bl, 4, T);
          auto bp = hive::spec::dist_cands(bc, nullptr, (int)bl.size(), T, 1.0f, 0, 0.f);
          pending = hive::spec::draw_lazy(bp, r1, [&]() -> const float* { ++lazy_fetches; return bl.data(); });
        } else {
          pending = hive::spec::block_residual_draw_lazy(p[tau], q[tau], w, r1, [&]() -> const float* { return fetch_i(tau); });
        }
      }
    }
    out.resize(L);
    ++blk[out];
    ++ar[ar_gen(r2)];
    ++ar2[ar_gen(r3)];
  }
  const double noise = seq_tv(ar, ar2, N), d = seq_tv(blk, ar, N);
  EXPECT(d < 1.5 * noise + 0.004, "dense lazy block verification: TV(block, AR) %.4f vs noise %.4f", d, noise);
  printf("  dense lazy block verify (T 1.0 top_p 1.0 top_k 0 · q top-3): TV %.4f · noise %.4f · kept/step %.3f · lazy_fetch %.1f%%\n",
         d, noise, (double)kept / std::max(1L, steps), 100.0 * (double)lazy_fetches / std::max(1L, total_rows));
}

// Candidate ordering affects which token a fixed uniform draw selects. Exercise
// ties inside the prefix and across its boundary, including both fast-path limits.
static void test_candidate_prefix() {
  std::mt19937 rng(20261212);
  for (int size : {20, 255, 256, 1024, 2048}) {
    for (int k : {1, 2, 20, 32, 64, 65, 100, 2048}) {
      const int n = std::min(size, k);
      for (int i = 0; i < 12; ++i) {
        std::vector<std::pair<float, int>> p;
        for (int j = 0; j < size; ++j) p.emplace_back(float(size - j), j);
        if (i % 3 == 1 && n < size) p[n].first = p[n - 1].first;
        if (i % 3 == 2) for (auto& v : p) v.first = float(rng() % 20);
        std::shuffle(p.begin(), p.end(), rng);
        auto ref = p;
        std::sort(ref.begin(), ref.end(), ByProbDesc{});
        sort_candidate_prefix(p, n);
        EXPECT(std::equal(ref.begin(), ref.begin() + n, p.begin()), "candidate order size=%d k=%d case=%d", size, k, i);
      }
    }
  }
  // Verify sort_nucleus_prefix bit-identical prefix extraction and tie/flat fallback
  for (int trial = 0; trial < 24; ++trial) {
    std::vector<std::pair<float, int>> p(1024);
    double s = 0;
    for (int j = 0; j < 1024; ++j) {
      float w = (trial % 3 == 0) ? std::exp(-0.22f * j) : ((trial % 3 == 1) ? 1.0f : (j < 40 ? 10.0f : 0.01f));
      p[j] = {w, j};
      s += w;
    }
    for (auto& kv : p) kv.first = (float)(kv.first / s);
    std::shuffle(p.begin(), p.end(), rng);
    auto ref = p;
    std::sort(ref.begin(), ref.end(), ByProbDesc{});
    const float tp = 0.92f;
    const int cgot = sort_nucleus_prefix(p, (int)p.size(), tp);
    if (cgot < (int)p.size()) {
      EXPECT(std::equal(ref.begin(), ref.begin() + cgot, p.begin()), "nucleus fast prefix mismatch trial=%d", trial);
    }
  }
  // Verify large-V (32768) block-max SIMD heap parity on dist_full (both no-nucleus top-k and nucleus top-p, with ties across 64-element blocks)
  {
    constexpr int VL = 32768;
    auto lg = logits_peaked(VL, 20261229ULL, 2.4f);
    lg[13] = 11.5f; lg[200] = 11.5f; lg[4099] = 11.5f; lg[32001] = 11.2f;
    const auto th_k = theory(lg, 0.8f, 1.0f, 32, 0.05f);
    const auto dk = hive::spec::dist_full(lg.data(), VL, 0.8f, 1.0f, 32, 0.05f);
    for (int i = 0; i < VL; ++i) {
      if (th_k[i] > 0 || dk.prob(i) > 0) EXPECT(std::fabs(th_k[i] - dk.prob(i)) < 1e-5, "large-V top_k dist_full mismatch at %d", i);
    }
    const auto th_p = theory(lg, 0.8f, 0.90f, 0, 0.f);
    const auto dp = hive::spec::dist_full(lg.data(), VL, 0.8f, 0.90f, 0, 0.f);
    for (int i = 0; i < VL; ++i) {
      if (th_p[i] > 0 || dp.prob(i) > 0) EXPECT(std::fabs(th_p[i] - dp.prob(i)) < 1e-5, "large-V top_p dist_full mismatch at %d", i);
    }
  }
}

// Batch verification can omit the full row only when top-k fits in the
// candidate array. Check the bonus draw and speculative distribution together.
static void test_candidates_without_logits() {
  constexpr int V = 3000;
  std::mt19937_64 rng(7349);
  std::normal_distribution<float> normal(0.f, 2.f);
  std::vector<float> logits(V);
  for (auto& x : logits) x = normal(rng);
  for (float temp : {0.7f, 1.f}) {
    const Cands c = make_cands(logits, 1024, temp);
    for (int k : {1, 20, 64, 1024}) for (float top_p : {0.8f, 1.f}) for (float min_p : {0.f, 0.03f}) {
      auto ref = hive::spec::dist_cands(c, logits.data(), V, temp, top_p, k, min_p);
      auto got = hive::spec::dist_cands(c, nullptr, V, temp, top_p, k, min_p);
      EXPECT(!ref.dense && !got.dense && !got.kept.empty() && ref.kept == got.kept && ref.total == got.total,
             "sparse verify k=%d T=%f", k, temp);
      auto a = rng, b = rng;
      for (int i = 0; i < 32; ++i) {
        int x = sample_cands(c, logits.data(), V, temp, top_p, k, min_p, a);
        int y = sample_cands(c, nullptr, 0, temp, top_p, k, min_p, b);
        EXPECT(x == y && a == b, "bonus token k=%d T=%f", k, temp);
      }
    }
  }
}

// Verify two-stage competing-exponentials ZE draw on dense Dist with GPU candidates:
// (1) Empirical distribution across head (in cands) and tail (outside cands) matches exact target p_t.
// (2) ensure_row() is skipped completely whenever a candidate wins (zero D2H copy on head draws).
static void test_ze_dense_cands_exact(bool quick) {
  const int V = 64, NC = 8;
  const long N = quick ? 40000 : 120000;
  std::mt19937_64 g(20261226);
  std::normal_distribution<float> norm(0.f, 1.4f);
  std::vector<float> logits(V);
  for (int i = 0; i < V; ++i) logits[i] = norm(g);
  logits[0] += 2.2f; logits[1] += 1.8f; logits[2] += 1.4f;
  const float T = 1.0f;
  const Cands c = make_cands(logits, NC, T);
  auto d_ref = hive::spec::dist_full(logits.data(), V, T, 1.0f, 0, 0.f);
  long ensure_calls = 0;
  std::vector<long> cnt(V, 0), cnt_full(V, 0);
  double p_tail_theory = 0.0;
  {
    auto d0 = hive::spec::dist_cands(c, nullptr, V, T, 1.0f, 0, 0.f);
    EXPECT(d0.dense && d0.cands.valid && d0.cands_nvalid == NC, "ze dense cands setup");
    p_tail_theory = std::max(0.0, 1.0 - d0.cands_mass / d0.total);
  }
  for (long s = 0; s < N; ++s) {
    auto dc = hive::spec::dist_cands(c, nullptr, V, T, 1.0f, 0, 0.f);
    const int32_t win = hive::ze::exp_race_draw_lazy(dc, (uint64_t)(s + 1), (int64_t)(s & 31), [&] {
      ++ensure_calls;
      return logits.data();
    });
    EXPECT(win >= 0 && win < V, "ze draw bounds");
    ++cnt[win];
    auto dr = d_ref;
    dr.cands.valid = false;
    ++cnt_full[hive::ze::exp_race_draw_lazy(dr, (uint64_t)(s + 1), (int64_t)(s & 31), [&] { return logits.data(); })];
  }
  double tv = 0.0, tv_full = 0.0;
  for (int t = 0; t < V; ++t) {
    const double pt = d_ref.prob(t);
    tv += std::fabs((double)cnt[t] / (double)N - pt);
    tv_full += std::fabs((double)cnt_full[t] / (double)N - pt);
  }
  tv *= 0.5; tv_full *= 0.5;
  const double ensure_rate = (double)ensure_calls / (double)N;
  EXPECT(tv < 1.5 * tv_full + 0.005, "ze dense cands TV %.5f vs full %.5f (N=%ld)", tv, tv_full, N);
  EXPECT(std::fabs(ensure_rate - p_tail_theory) < 0.015,
         "ze ensure_row rate %.4f vs p_tail %.4f", ensure_rate, p_tail_theory);
  printf("  ze dense cands: TV %.5f vs full %.5f · ensure_row rate %.4f (theory p_tail %.4f) · 100%% lossless\n",
         tv, tv_full, ensure_rate, p_tail_theory);
}

int main(int argc, char** argv) {
  const bool quick = argc > 1 && !strcmp(argv[1], "--quick");  // for mutation checks of sampler.h (skips the speculative tests)
  const bool spec = argc > 1 && !strcmp(argv[1], "--spec");    // for mutation checks of spec_sample.h (its tests only, smaller samples)
  if (spec) {
    test_spec_dist(true);
    test_spec_sampled(true);
    test_spec_block(true);
    test_spec_block_exact(true);
    test_spec_block_dense_lazy(true);
    test_ze_dense_cands_exact(true);
    if (fails) { fprintf(stderr, "sampler CPU (spec): %d failures\n", fails); return 1; }
    printf("sampler CPU (spec): ok\n");
    return 0;
  }
  test_candidate_prefix();
  test_candidates_without_logits();
  test_sample_paths();
  if (!quick) test_speculative();
  if (!quick) { test_spec_dist(false); test_spec_sampled(false); test_spec_block(false); test_spec_block_exact(false); test_spec_block_dense_lazy(false); test_ze_dense_cands_exact(false); }
  test_peaked_truncation();
  test_seed();
  if (fails) { fprintf(stderr, "sampler CPU: %d failures\n", fails); return 1; }
  printf("sampler CPU: sample/sample_cands match the definition · speculative acceptance preserves the target distribution · top_p truncation explains "
         "identical samples · per-request seeds distinct\n");
  return 0;
}
