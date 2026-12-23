// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// hive/token_mask.h on the CPU: the thinking-span state machine, the verify-row flags (row i = state after inputs[1..i]), and the host
//   masked sampler: never a listed token, and the distribution of the rest = the unmasked rule's renormalized (chi-square-free check:
//   frequencies within 4 standard errors) for greedy, top-k, top-p and plain temperature sampling. Negative control: the unmasked sampler
//   does draw listed tokens on the same rows.
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <map>
#include <random>
#include <vector>

#include "hive/token_mask.h"

using namespace hive;
static int fails = 0;
#define EXPECT(c, m) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, m); ++fails; } } while (0)

int main() {
  // 1. state machine: thinking span closed by </think> (9), reopened by <think> (8)
  tmask::State s; s.on = true; s.in_think = true; s.end = 9; s.start = 8;
  EXPECT(!s.active(), "inside the thinking span");
  s.feed(5); EXPECT(!s.active(), "still thinking");
  s.feed(9); EXPECT(s.active(), "answer after </think>");
  s.feed(8); EXPECT(!s.active(), "<think> reopens");
  tmask::State off; off.feed(9); EXPECT(!off.active(), "a request without the filter is never active");
  // 2. verify flags: inputs [tok, d0, d1, d2] with d1 = </think>
  tmask::State v; v.on = true; v.in_think = true; v.end = 9; v.start = 8;
  const int32_t in[4] = {3, 4, 9, 7};
  std::vector<float> f;
  tmask::verify_flags(v, in, 4, f);
  EXPECT(f.size() == 4 && f[0] == 0 && f[1] == 0 && std::isinf(f[2]) && std::isinf(f[3]), "verify flags follow the drafts");
  tmask::State a; a.on = true; a.in_think = false;
  f.clear(); tmask::verify_flags(a, in, 4, f);
  EXPECT(f.size() == 4 && f[0] && f[1] && f[2] && f[3], "non-thinking: every row");
  a.penalty = 5.f; f.clear(); tmask::verify_flags(a, in, 4, f);
  EXPECT(f.size() == 4 && f[0] == 5.f && f[3] == 5.f, "finite penalty carried per row");
  // 3. masked sampling
  const int V = 64;
  std::mt19937_64 rng(11);
  std::normal_distribution<float> nd(0.f, 2.f);
  std::vector<float> row(V);
  for (auto& x : row) x = nd(rng);
  // mask the three most likely tokens and a few others
  std::vector<int> order(V);
  for (int i = 0; i < V; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](int x, int y) { return row[x] > row[y]; });
  std::vector<int32_t> masked = {order[0], order[1], order[2], 17, 33};
  std::vector<char> is_m(V, 0);
  for (int32_t t : masked) is_m[t] = 1;
  struct Cfg { float T, top_p; int top_k; const char* name; };
  for (float pen : {INFINITY, 3.f})
  for (const Cfg& c : {Cfg{0.f, 1.f, 0, "greedy"}, Cfg{0.6f, 0.95f, 20, "T0.6 top_p0.95 top_k20"}, Cfg{1.f, 1.f, 0, "T1"}, Cfg{0.8f, 0.9f, 0, "top_p0.9"}}) {
    // reference: the unmasked rule over the row with the masked logits at −inf, computed exactly
    std::vector<double> p(V, 0.0);
    {
      std::vector<std::pair<double, int>> e;
      double mx = -1e30;
      std::vector<double> sh(V);   // the shifted row (−inf for removed)
      for (int i = 0; i < V; ++i) sh[i] = is_m[i] ? (std::isinf(pen) ? -1e300 : (double)(row[i] - pen)) : (double)row[i];
      for (int i = 0; i < V; ++i) mx = std::max(mx, sh[i]);
      if (c.T <= 0.f) { for (int i = 0; i < V; ++i) if (sh[i] == mx) { p[i] = 1; break; } }
      else {
        double sum = 0;
        for (int i = 0; i < V; ++i) if (sh[i] > -1e299) { const double x = std::exp((sh[i] - mx) / c.T); e.push_back({x, i}); sum += x; }
        std::sort(e.begin(), e.end(), [](auto& x, auto& y) { return x.first > y.first; });
        int keep = (int)e.size();
        if (c.top_k > 0) keep = std::min(keep, c.top_k);
        if (c.top_p < 1.f) { double cum = 0; int k2 = 0; while (k2 < keep) { cum += e[k2].first / sum; ++k2; if (cum >= c.top_p) break; } keep = k2; }
        double tot = 0;
        for (int i = 0; i < keep; ++i) tot += e[i].first;
        for (int i = 0; i < keep; ++i) p[e[i].second] = e[i].first / tot;
      }
    }
    const int N = 200000;
    std::vector<int> cnt(V, 0), cnt_plain(V, 0);
    std::mt19937_64 r2(99);
    for (int n = 0; n < N; ++n) ++cnt[tmask::sample_masked(row, masked, pen, c.T, c.top_p, c.top_k, 0.f, r2)];
    for (int n = 0; n < N; ++n) { std::vector<float> l = row; ++cnt_plain[sampling::sample(l, c.T, c.top_p, c.top_k, 0.f, r2)]; }
    bool none = true, close = true;
    for (int i = 0; i < V; ++i) {
      if (std::isinf(pen) && is_m[i] && cnt[i]) none = false;
      const double se = std::sqrt(std::max(p[i] * (1 - p[i]), 1e-12) / N);
      if (std::fabs(cnt[i] / (double)N - p[i]) > 4 * se + 1e-9) close = false;
    }
    int plain_masked = 0;
    for (int t : masked) plain_masked += cnt_plain[t];
    EXPECT(none, "removed tokens drawn");
    EXPECT(close, "shifted distribution != the rule over the shifted row");
    EXPECT(plain_masked > 0, "negative control: the unmasked sampler should draw masked tokens on this row");
    int listed = 0;
    for (int t : masked) listed += cnt[t];
    printf("token_mask Δ %-4s %-24s: listed draws %d · frequencies within 4 SE of the shifted rule · unshifted sampler drew listed tokens %d/%d times\n",
           std::isinf(pen) ? "inf" : "3", c.name, listed, plain_masked, N);
  }
  // Context lists (hive/token_mask.h). Class bytes: bits 0–1 = 1 Korean context · 2 ends it · 3 ends it and begins a foreign passage ·
  //   0 keeps the state; +4 last character is Hangul; +8 ideograph token; +16 a Latin letter after the last Hangul.
  {
    // tokens: 0 a Hangul word · 1 " " · 2 "(" · 3 Cyrillic / kana (foreign) · 4 "\n" · 5 "," · 6 Hangul + space · 7 " later" (Latin) · 8 an ideograph · 9 </think>
    const uint8_t cls[10] = {1 | 4, 0, 2, 3, 2, 0, 1, 16, 8, 0};
    tmask::State c; c.on = true; c.penalty = 5.f; c.cls = cls; c.n_cls = 10; c.eng_cap = 5.f;
    EXPECT(c.row() == 5.f && c.row_kor() == 0.f && c.row_glue() == 0.f && c.row_eng() == 0.f, "context: before the first Korean token only the unconditional list");
    c.feed(0); EXPECT(c.row_kor() == 5.f && c.row_glue() == 5.f && c.row_eng() == 5.f, "context: right after a Hangul token every list applies");
    c.feed(1); EXPECT(c.row_kor() == 5.f && c.row_glue() == 5.f && c.row_eng() == 5.f, "context: a space keeps the Korean context");
    c.feed(5); EXPECT(c.row_kor() == 5.f && c.row_eng() == 5.f, "context: a comma keeps the Korean context");
    c.feed(7); EXPECT(c.row_kor() == 5.f && c.row_eng() == 0.f && c.row_glue() == 0.f && c.row() == 5.f, "context: an English word (or a number) ends the eng / glue context only (the words after it, a unit after a number are free)");
    c.feed(8); c.feed(8); EXPECT(c.row_kor() == 5.f && c.row() == 5.f && !c.foreign, "context: ideographs keep a Korean context (a run that broke through stays shifted)");
    c.feed(0); EXPECT(c.row_eng() == 5.f, "context: Hangul restores the eng context");
    c.feed(2); EXPECT(c.row_kor() == 0.f && c.row_eng() == 0.f && c.row() == 5.f, "context: an opening bracket ends it; the unconditional list still applies (a reading pays where it begins)");
    c.feed(8); EXPECT(c.foreign && c.row() == 0.f && c.row_kor() == 0.f, "context: an ideograph outside the Korean context begins a foreign passage: nothing is shifted");
    c.feed(4); c.feed(1); EXPECT(c.foreign && c.row() == 0.f, "context: the passage goes on across line breaks");
    c.feed(0); EXPECT(!c.foreign && c.row() == 5.f && c.row_kor() == 5.f, "context: the next Hangul syllable ends the passage");
    c.feed(3); EXPECT(c.foreign && c.row() == 0.f && c.row_kor() == 0.f && c.row_eng() == 0.f, "context: kana / another script after Hangul: the passage has begun");
    c.feed(6); EXPECT(c.row_kor() == 5.f && c.row_glue() == 5.f && c.row_eng() == 5.f, "context: Hangul then a space inside one token — Korean context");
    { tmask::State l = c; const uint8_t cl2[2] = {1 | 16, 0}; l.cls = cl2; l.n_cls = 2; l.feed(0); EXPECT(l.row_kor() == 5.f && l.row_eng() == 0.f, "context: a token with a Latin letter after its Hangul"); }
    { tmask::State e0 = c; e0.eng_cap = 0.f; EXPECT(e0.row_eng() == 0.f && e0.row_kor() == 5.f, "context: eng cap 0 = that list is off"); }
    { tmask::State e3 = c; e3.eng_cap = 3.f; EXPECT(e3.row_eng() == 3.f && e3.row_kor() == 5.f, "context: the eng list has its own cap"); }
    tmask::State th = c; th.end = 9; th.in_think = true; th.kor = th.kor_eng = th.foreign = false;
    th.feed(0); EXPECT(th.row() == 0.f && th.row_kor() == 0.f && th.row_glue() == 0.f && th.row_eng() == 0.f, "context: nothing inside the thinking span");
    th.feed(3); th.feed(9); EXPECT(th.active() && th.row() == 5.f && th.row_kor() == 0.f && !th.foreign, "context: </think> clears the context of the thinking text");
    tmask::State none; none.on = true; none.penalty = 5.f;
    none.feed(0); none.feed(2); none.feed(8); EXPECT(none.row() == 5.f && none.row_kor() == 0.f && none.row_glue() == 0.f && none.row_eng() == 0.f, "context: a request without the class table is the unconditional list only");
    // the context shift is finite whatever the request's Δ: min(Δ, cap); Δ = ∞ keeps its removal in a foreign passage
    tmask::State inf; inf.on = true; inf.cls = cls; inf.n_cls = 10; inf.eng_cap = 5.f; inf.feed(0);
    EXPECT(std::isinf(inf.row()) && inf.row_kor() == tmask::kCtxMaxShift && inf.row_glue() == tmask::kCtxMaxShift && inf.row_eng() == 5.f, "context: Δ = ∞ removes the unconditional list only");
    { tmask::State f = inf; f.feed(2); f.feed(8); EXPECT(f.foreign && std::isinf(f.row()), "context: Δ = ∞ is a removal inside a foreign passage as well"); }
    tmask::State lo = inf; lo.penalty = 3.f; EXPECT(lo.row_kor() == 3.f && lo.row_glue() == 3.f && lo.row_eng() == 3.f, "context: a smaller Δ applies as is");
    tmask::State hi = inf; hi.penalty = 8.f; EXPECT(hi.row() == 8.f && hi.row_kor() == tmask::kCtxMaxShift, "context: a larger Δ is capped for the context lists");
    { tmask::State o = inf; o.feed(12345); EXPECT(o.kor && o.kor_eng, "context: an id outside the class table leaves the context as it was"); }
    // verify rows: row i predicts the token after inputs[i]; inputs[0] is already fed
    tmask::State v; v.on = true; v.penalty = 5.f; v.cls = cls; v.n_cls = 10; v.eng_cap = 5.f; v.feed(0);
    const int32_t in[8] = {0, 7, 0, 2, 8, 0, 3, 1};
    std::vector<float> mf, mc[tmask::kCtxLists];
    tmask::verify_flags(v, in, 8, mf);
    tmask::verify_flags_ctx(v, in, 8, mc);
    const float want_a[8] = {5, 5, 5, 5, 0, 5, 0, 0}, want_k[8] = {5, 5, 5, 0, 0, 5, 0, 0}, want_g[8] = {5, 0, 5, 0, 0, 5, 0, 0} /* the same condition as the eng list */, want_e[8] = {5, 0, 5, 0, 0, 5, 0, 0}, want_o[8] = {5, 5, 5, 0, 0, 5, 0, 0};
    bool rows_ok = mf.size() == 8 && mc[0].size() == 8 && mc[1].size() == 8 && mc[2].size() == 8 && mc[3].size() == 8;
    for (int i = 0; rows_ok && i < 8; ++i) rows_ok = mf[i] == want_a[i] && mc[0][i] == want_k[i] && mc[1][i] == want_g[i] && mc[2][i] == want_e[i] && mc[3][i] == want_o[i];
    EXPECT(rows_ok, "context: verify rows follow the drafts (all five lists)");
    // the sequential state reaches the same flags as the verify rows
    tmask::State q = v; bool same = true;
    for (int i = 0; i < 8; ++i) { if (i > 0) q.feed(in[i]); same = same && q.row() == mf[i] && q.row_kor() == mc[0][i] && q.row_glue() == mc[1][i] && q.row_eng() == mc[2][i] && q.row_other() == mc[3][i]; }
    EXPECT(same, "context: verify rows == the state fed token by token");
    // a verify call whose inputs cross </think>: rows inside thinking untouched, the first answer row starts without context
    { tmask::State t2; t2.on = true; t2.penalty = 5.f; t2.cls = cls; t2.n_cls = 10; t2.eng_cap = 5.f; t2.end = 9; t2.in_think = true; t2.feed(0);
      const int32_t in2[4] = {0, 9, 1, 0}; std::vector<float> a2, c2[tmask::kCtxLists]; tmask::verify_flags(t2, in2, 4, a2); tmask::verify_flags_ctx(t2, in2, 4, c2);
      EXPECT(a2[0] == 0.f && a2[1] == 5.f && c2[0][0] == 0.f && c2[1][0] == 0.f && c2[0][1] == 0.f && c2[1][1] == 0.f && c2[2][1] == 0.f && c2[0][2] == 0.f && c2[0][3] == 5.f && c2[1][3] == 5.f && c2[2][3] == 5.f,
             "context: verify rows across </think>"); }
    // brackets: the closing bracket restores the context the bracket was opened in (one level; a line break drops it)
    {
      // tokens: 0 a Hangul word · 1 "(" (open, ends) · 2 ")" (close) · 3 an ideograph · 4 "\n" (line, ends) · 5 ":" (ends) · 6 ")(" (close, open, ends)
      const uint8_t cb[7] = {1 | 4, 2 | 32, 64, 8, 2 | 128, 2, 2 | 32 | 64};
      tmask::State b; b.on = true; b.penalty = 5.f; b.cls = cb; b.n_cls = 7; b.eng_cap = 5.f;
      b.feed(0); b.feed(1); EXPECT(!b.kor && b.row() == 5.f && b.depth == 1, "brackets: an opening bracket ends the Korean context");
      b.feed(3); EXPECT(b.foreign && b.row() == 0.f, "brackets: the reading inside is a foreign passage");
      b.feed(2); EXPECT(b.kor && b.kor_eng && !b.foreign && b.row() == 5.f && b.row_kor() == 5.f && b.depth == 0, "brackets: the closing bracket brings the Korean sentence back");
      b.feed(2); EXPECT(b.kor && b.depth == 0, "brackets: a closing bracket without an opening one changes nothing");
      b.feed(5); b.feed(3); b.feed(1); b.feed(0); b.feed(2); EXPECT(!b.kor && b.foreign && b.row() == 0.f, "brackets: … or the foreign passage the bracket was opened in (ideograph, Korean reading in brackets, ideograph)");
      b.feed(0); b.feed(1); b.feed(1); b.feed(3); b.feed(2); EXPECT(b.depth == 1 && b.foreign, "brackets: the inner closing bracket of a nested pair keeps the inner state");
      b.feed(2); EXPECT(b.depth == 0 && b.kor && !b.foreign, "brackets: the outermost one restores");
      b.feed(1); b.feed(3); b.feed(4); b.feed(2); EXPECT(b.depth == 0 && !b.kor && b.foreign, "brackets: a line break drops the open bracket");
      b.feed(0); b.feed(1); b.feed(3); b.feed(6); EXPECT(b.depth == 1 && !b.kor && !b.foreign && b.row() == 5.f, "brackets: close and open in one token");
      b.feed(2); EXPECT(b.kor && b.depth == 0, "brackets: … and its closing bracket");
      // verify rows copy the bracket state with the rest
      tmask::State v2; v2.on = true; v2.penalty = 5.f; v2.cls = cb; v2.n_cls = 7; v2.eng_cap = 5.f; v2.feed(0);
      const int32_t in3[5] = {0, 1, 3, 2, 3}; std::vector<float> a3, c3[tmask::kCtxLists]; tmask::verify_flags(v2, in3, 5, a3); tmask::verify_flags_ctx(v2, in3, 5, c3);
      EXPECT(a3[1] == 5.f && a3[2] == 0.f && a3[3] == 5.f && c3[0][3] == 5.f && c3[0][4] == 5.f && a3[4] == 5.f && v2.depth == 0, "brackets: verify rows");
    }
    // a request that begins in a foreign passage: nothing is shifted until the first Hangul syllable; the thinking span does not change that
    {
      tmask::State f0; f0.on = true; f0.penalty = 5.f; f0.cls = cls; f0.n_cls = 10; f0.eng_cap = 5.f; f0.foreign = f0.foreign0 = true;
      EXPECT(f0.row() == 0.f, "foreign start: the first token is not shifted");
      f0.feed(8); f0.feed(4); EXPECT(f0.row() == 0.f, "foreign start: the passage goes on");
      f0.feed(0); EXPECT(f0.row() == 5.f && f0.row_kor() == 5.f, "foreign start: Hangul ends it");
      tmask::State f1 = f0; f1.kor = f1.kor_eng = false; f1.foreign = true; f1.end = 9; f1.in_think = true;
      f1.feed(0); f1.feed(9); EXPECT(f1.active() && f1.foreign && !f1.kor && f1.row() == 0.f, "foreign start: restored at </think> whatever the thinking text was");
      tmask::State f2 = f0; f2.penalty = INFINITY; f2.kor = false; f2.foreign = true; EXPECT(std::isinf(f2.row()), "foreign start: Δ = ∞ stays a removal");
    }
    // Korean-prompt paragraph continuation, dialogue quotes, and fenced code blocks (2026-12-05)
    {
      // tokens: 0 Hangul (1|4) · 1 "\n\n" (2|128) · 2 "The" (16) · 3 '"' (2|4=6) · 4 "```" (2|8=10) · 5 ":" (2) · 6 "啥" (8) · 7 "...." (0)
      const uint8_t pb[8] = {1 | 4, 2 | 128, 16, 2 | 4, 2 | 8, 2, 8, 0};
      tmask::State p; p.on = true; p.penalty = 5.f; p.cls = pb; p.n_cls = 8; p.eng_cap = 5.f; p.para_cap = 3.5f; p.kor_prompt = true;
      p.feed(0); p.feed(1);
      EXPECT(p.para_eng && p.para_kor && p.row_glue() == 3.5f && p.row_eng() == 3.5f && p.row_kor() == 5.f, "para: fresh line after Korean prose shifts glue/eng/kor");
      p.feed(2);
      EXPECT(!p.para_eng && p.row_glue() == 0.f && p.row_eng() == 0.f, "para: first ASCII word turns off para_eng");
      // dialogue quote keeps kor/para_kor across newline
      p.feed(0); p.feed(3); EXPECT(p.kor && !p.kor_eng && p.row_kor() == 5.f && p.row_glue() == 0.f, "quote: keeps kor for ideographs, drops kor_eng");
      p.feed(1); p.feed(3); p.feed(7);
      EXPECT(p.para_kor && p.row_kor() == 5.f, "quote: ideograph at start of dialogue after newline stays shifted");
      // fenced code block suppresses paragraph shift
      p.feed(0); p.feed(1); p.feed(4); p.feed(1);
      EXPECT(p.in_code && !p.para_eng && !p.para_kor && p.row_glue() == 0.f && p.row_kor() == 0.f, "fence: code block suppresses para shift");
      p.feed(4); EXPECT(!p.in_code, "fence: closing fence exits code block");
      // colon before newline disables para continuation
      p.feed(0); p.feed(5); p.feed(1);
      EXPECT(!p.para_eng && !p.para_kor, "colon: hard reset before newline disables para continuation");
      // verify_flags_ctx matches sequential feed
      tmask::State pv; pv.on = true; pv.penalty = 5.f; pv.cls = pb; pv.n_cls = 8; pv.eng_cap = 5.f; pv.para_cap = 3.5f; pv.kor_prompt = true; pv.feed(0);
      const int32_t pin[5] = {0, 1, 3, 7, 2};
      std::vector<float> pa, pc[tmask::kCtxLists]; tmask::verify_flags(pv, pin, 5, pa); tmask::verify_flags_ctx(pv, pin, 5, pc);
      tmask::State pq = pv; bool pok = true;
      for (int i = 0; i < 5; ++i) { if (i > 0) pq.feed(pin[i]); pok = pok && pq.row() == pa[i] && pq.row_kor() == pc[0][i] && pq.row_glue() == pc[1][i] && pq.row_eng() == pc[2][i] && pq.row_other() == pc[3][i]; }
      EXPECT(pok, "para: verify_flags_ctx == sequential feed");
    }
    // markdown table bar '|' keeps line_kor for newline para_* recovery and row_other() stays active across table bars in Korean answers (2026-12-17)
    {
      // 0: Hangul (1|4) · 1: "|" (2|4|8=14) · 2: "\n\n" (2|128) · 3: "Name" (16) · 4: "(" (2|32) · 5: "При" (3) · 6: "```" (2|8) · 7: ":" (2)
      const uint8_t tb[8] = {1 | 4, 2 | 4 | 8, 2 | 128, 16, 2 | 32, 3, 2 | 8, 2};
      tmask::State t; t.on = true; t.penalty = 5.f; t.cls = tb; t.n_cls = 8; t.eng_cap = 5.f; t.para_cap = 3.5f; t.kor_prompt = true;
      t.feed(1); t.feed(0); t.feed(1);
      EXPECT(!t.kor && t.line_kor && t.row_kor() == 0.f && t.row_other() == 5.f, "table: bar clears row_kor (ideograph cell allowed) but keeps line_kor and row_other");
      t.feed(2);
      EXPECT(t.para_eng && t.para_kor && !t.line_kor && t.row_eng() == 3.5f && t.row_other() == 5.f, "table: newline after Korean table row restores para_eng/para_kor");
      // pure English table row does not trigger para_eng after newline
      t.feed(1); t.feed(3); t.feed(1); t.feed(2);
      EXPECT(!t.para_eng && !t.para_kor && t.row_eng() == 0.f, "table: pure English table row leaves para_eng off after newline");
      // colon still suppresses para_eng after newline
      t.feed(0); t.feed(7); t.feed(2);
      EXPECT(!t.para_eng && !t.para_kor, "table: colon clears line_kor so newline does not enable para_eng");
      // brackets, code fences, and foreign passage all disable row_other
      t.feed(0); t.feed(4); EXPECT(t.row_other() == 0.f, "other: inside brackets row_other is 0");
      t.feed(2); t.feed(0); t.feed(6); EXPECT(t.in_code && t.row_other() == 0.f, "other: inside code fence row_other is 0");
      t.feed(6); t.feed(0); t.feed(5); EXPECT(t.foreign && t.row_other() == 0.f, "other: foreign token enters foreign passage and clears row_other");
      // Δ = ∞ keeps row_other finite (Russian word after Korean text stays writable)
      tmask::State tinf = t; tinf.penalty = INFINITY; tinf.feed(0); tinf.feed(1);
      EXPECT(tinf.row_other() == tmask::kCtxMaxShift, "other: Δ = ∞ caps row_other at kCtxMaxShift");
    }
    // split Hangul UTF-8 byte fragments (e==0 && kCtxGlue): completing a 3-byte syllable restores kor & kor_eng after ASCII letters
    {
      // 0: Hangul · 1: "ACES" (Latin) · 2: trail_kor_1B (0x14, 2 bytes left) · 3: pure_cont_1B (0x04) · 4: pure_cont_2B (0x0C) · 5: trail_kor_2B (0x1C, 1 byte left) · 6: Han lead (0x08)
      const uint8_t fb[7] = {1 | 4, 16, 4 | 16, 4, 4 | 8, 4 | 8 | 16, 8};
      tmask::State f; f.on = true; f.penalty = 5.f; f.cls = fb; f.n_cls = 7; f.eng_cap = 5.f;
      f.feed(0); f.feed(1); EXPECT(f.kor && !f.kor_eng && f.row_glue() == 0.f, "u8-frag: ASCII ends kor_eng");
      f.feed(2); EXPECT(!f.kor_eng && f.kor_u8 == 2, "u8-frag: 1B Hangul lead sets kor_u8=2");
      f.feed(3); EXPECT(!f.kor_eng && f.kor_u8 == 1, "u8-frag: first cont byte decrements kor_u8=1");
      f.feed(3); EXPECT(f.kor && f.kor_eng && f.kor_u8 == 0 && f.row_glue() == 5.f && f.row_eng() == 5.f, "u8-frag: second cont byte completes Hangul and restores kor_eng");
      f.feed(1); f.feed(5); EXPECT(!f.kor_eng && f.kor_u8 == 1, "u8-frag: 2B Hangul lead sets kor_u8=1");
      f.feed(3); EXPECT(f.kor && f.kor_eng && f.kor_u8 == 0 && f.row_glue() == 5.f, "u8-frag: 2B+1B completes Hangul");
      f.feed(1); f.feed(2); f.feed(4); EXPECT(f.kor && f.kor_eng && f.kor_u8 == 0 && f.row_glue() == 5.f, "u8-frag: 1B+2B completes Hangul");
      f.feed(1); f.feed(6); f.feed(3); f.feed(3); EXPECT(!f.kor_eng && f.kor_u8 == 0 && f.row_glue() == 0.f, "u8-frag: ideograph lead + cont bytes stays non-Hangul");
    }
    // inline double-quote parity, opening-quote leading-space English guard, and multi-token answer-channel header (2026-12-21)
    {
      // 0: Hangul (1|4) · 1: '"' (2|4=6) · 2: '"<Hangul>' (1|4|8=13, odd quote + ends in Hangul) · 3: "\n" (2|128) · 4: "hello" (16)
      const uint8_t qb[5] = {1 | 4, 2 | 4, 1 | 4 | 8, 2 | 128, 16};
      tmask::State q; q.on = true; q.penalty = 5.f; q.cls = qb; q.n_cls = 5; q.eng_cap = 5.f; q.para_cap = 3.5f; q.kor_prompt = true;
      q.reset_answer_span();
      EXPECT(q.ans_eng && q.row_eng() == 3.5f && q.row_glue() == 0.f, "ans_eng: leading-space English shifted at answer start, capitalized glue unshifted");
      q.feed(0); q.feed(1);  // Hangul then opening '"'
      EXPECT(q.in_quote && !q.kor_eng && q.quote_eng && q.row_eng() == 3.5f && q.row_glue() == 0.f, "quote: opening quote shifts leading-space eng, keeps glue unshifted");
      q.feed(0); q.feed(1);  // Hangul inside quote then closing '"'
      EXPECT(!q.in_quote && q.kor && q.kor_eng && q.row_eng() == 5.f && q.row_glue() == 5.f, "quote: closing quote after Hangul preserves kor_eng");
      q.feed(1); q.feed(4); q.feed(1);  // '"hello"'
      EXPECT(!q.in_quote && !q.kor_eng && q.row_eng() == 0.f, "quote: closing quote after English keeps kor_eng off");
      q.feed(2); q.feed(0); q.feed(1);  // '"<Hangul>' + Hangul + '"'
      EXPECT(!q.in_quote && q.kor_eng && q.row_eng() == 5.f, "quote: odd quote inside Hangul token pairs with closing quote");
      // Multi-token answer-open sequence (e.g. " to=user<|message|>" = [10, 11, 12], closed by "<|eom|>" = 20)
      tmask::State ms; ms.on = true; ms.penalty = 5.f; ms.cls = qb; ms.n_cls = 5; ms.eng_cap = 5.f; ms.kor_prompt = true;
      ms.in_think = true; ms.end_seq[0] = 10; ms.end_seq[1] = 11; ms.end_seq[2] = 12; ms.end_len = 3; ms.start = 20;
      ms.feed(10); ms.feed(10); ms.feed(11); EXPECT(!ms.active(), "end_seq: partial / overlapped prefix stays in_think");
      ms.feed(12); EXPECT(ms.active() && ms.ans_eng, "end_seq: full match enters answer span");
      ms.feed(0); EXPECT(ms.row_eng() == 5.f, "end_seq: Korean context active in answer span");
      ms.feed(20); EXPECT(!ms.active(), "end_seq: start token (<|eom|>) closes answer span again");
      // Secondary answer-open sequence (e.g. " to=commentary<|message|>" = [10, 13, 12]) and multi-token tool re-entry ("<atem:function_calls>" = [30, 31])
      ms.end_seq2[0] = 10; ms.end_seq2[1] = 13; ms.end_seq2[2] = 12; ms.end_len2 = 3;
      ms.start_seq[0] = 30; ms.start_seq[1] = 31; ms.start_len = 2;
      ms.feed(10); ms.feed(13); EXPECT(!ms.active(), "end_seq2: partial prefix stays in_think");
      ms.feed(12); EXPECT(ms.active() && ms.ans_eng, "end_seq2: commentary channel activates filter");
      ms.feed(0); ms.feed(30); EXPECT(ms.active(), "start_seq: first token of tool tag stays active until tag completes");
      ms.feed(31); EXPECT(!ms.active(), "start_seq: full <atem:function_calls> exits masking");
      const int32_t seq_v[7] = {5, 10, 13, 12, 0, 30, 31};
      tmask::State mv = ms;
      std::vector<float> va, vc[tmask::kCtxLists];
      tmask::verify_flags(mv, seq_v, 7, va);
      tmask::verify_flags_ctx(mv, seq_v, 7, vc);
      tmask::State mq = mv; bool seq_same = true;
      for (int i = 0; i < 7; ++i) {
        if (i > 0) mq.feed(seq_v[i]);
        seq_same = seq_same && mq.row() == va[i] && mq.row_kor() == vc[0][i] && mq.row_glue() == vc[1][i] && mq.row_eng() == vc[2][i];
      }
      EXPECT(seq_same && va[2] == 0.f && va[3] == 5.f && va[5] == 5.f && va[6] == 0.f, "end_seq2/start_seq: verify rows match sequential feed");
    }
    printf("token_mask context lists: state and verify rows ok\n");
  }
  if (fails) { fprintf(stderr, "test_token_mask_cpu: %d failure(s)\n", fails); return 1; }
  printf("test_token_mask_cpu: passed\n");
  return 0;
}
