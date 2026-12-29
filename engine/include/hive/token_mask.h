// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Answer-span token penalty (FN "hanja filter", docs/qwen.md): a request may ask that a fixed set of vocabulary tokens (the runtime's list —
//   HIVE_QWEN_TOKEN_MASK, tools/build_cjk_mask.py: multi-ideograph and kana tokens) is penalized in the answer span, i.e. after </think> (the
//   whole output of a non-thinking request): their logits are lowered by the request's penalty Δ (∞ = never sampled). The sampled
//   distribution is the model's own with those logits shifted, under the request's temperature / top_k / top_p / min_p: the shift is applied
//   before the candidate selection (the runtime, on the device) or before the host sampler (rows the device did not touch — the first token
//   after a prefill). Speculative verification samples each verify row from its shifted distribution and accepts a draft only when it equals
//   that sample, so the output distribution is the shifted one with or without MTP; the drafts themselves are not shifted.
// Host side only — no CUDA (tests/test_token_mask_cpu.cpp).
#pragma once
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "hive/sampler.h"

namespace hive::tmask {

// Context lists (2026-12-04): beside the unconditional list three more token lists are shifted only where the output so far is Korean
//   text, so that an ideograph, a glued Latin word or a stray English word inside a Korean sentence (examples: docs/qwen.md,
//   tools/test_cjk_mask_cpu.py) is penalized while a reading in parentheses, a table cell, a quoted or translated passage is left to the model:
//     · "kor" list (single ideographs, other scripts, ideograph lead bytes): shifted while the output is in Korean context — after a
//       Hangul syllable, through spaces, punctuation, sentence ends, Latin letters, digits and ideographs (so a run of ideographs that
//       broke through stays shifted — measured: one ideograph repeated 298 times after an English word); a line break, an opening bracket or quote, a colon, an equals sign, a
//       table bar, an arrow, kana or a letter of another script ends the Korean context;
//     · "glue" list (Latin word pieces without a leading space: "staging", "-simple", ".help") and "eng" list (lowercase English
//       words with a leading space): shifted while the last letter or digit of the output is a Hangul syllable — the Korean context
//       above, ended by an ASCII letter or digit as well: the first English word after Korean text pays (glued, behind a
//       hyphen or a period, or after a space), the words after it ("git status", "I am a student") and a unit after a number
//       ("5kg") do not.
//   Foreign passages: once the output has left the Korean context and an ideograph, kana or a letter of another script has been written
//   (a reading in parentheses, a translation after a colon or an arrow, an answer in Japanese), the unconditional list is no longer
//   shifted until the next Hangul syllable — the passage pays the shift once, where it begins, not on every token (measured 2026-12-04:
//   with every kana / multi-ideograph token shifted, requested Japanese and Chinese answers fell apart mid-sentence). A request with
//   Δ = ∞ keeps its removal everywhere.
//   Brackets: an opening bracket ends the context for what it holds (a reading, a gloss), its closing bracket brings back the context
//   the bracket was opened in — after a reading in parentheses the text is the Korean sentence again (measured 2026-12-04: ideographs
//   right after a reading in parentheses were the largest group the first context rules left). One level is kept; a line break drops it.
//   Start of the answer: a request may begin in a foreign passage ("mask_foreign_start" — the server sets it when the user's message
//   holds ideographs or kana and no Hangul: "用中文回答…" is answered in Chinese without paying the shift on its first token).
//   The runtime's class table gives each token its effect (tools/build_cjk_mask.py --context): bits 0–1 = 1 the token leaves the output
//   in Korean context · 2 it ends the context · 3 it ends the context and begins a foreign passage · 0 it keeps the state; bit 2 = its
//   last character is a Hangul syllable; bit 3 = it holds an ideograph (keeps a Korean context, begins a foreign passage outside one);
//   bit 4 = it holds an ASCII letter or digit after its last Hangul syllable; bit 5 = it opens a bracket; bit 6 = it closes one (before anything
//   else it holds); bit 7 = it holds a line break. The shift of the context lists is finite: min(Δ, cap) — a heuristic over the output
//   so far never removes a token (a single ideograph a Korean sentence talks about, a Russian word after Korean text stay writable
//   under Δ = ∞).
constexpr uint8_t kCtxKor = 1, kCtxEnd = 2, kCtxForeign = 3, kCtxGlue = 4, kCtxHan = 8, kCtxLatin = 16, kCtxOpen = 32, kCtxClose = 64, kCtxLine = 128;
constexpr int kCtxLists = 4;   // 0 "kor" (ideographs) · 1 "glue" · 2 "eng" · 3 "other" (other scripts: Cyrillic, Thai, Arabic, ...)
constexpr float kCtxMaxShift = 5.f;   // the measured operating point (2026-12-04, docs/qwen.md)
constexpr float kCtxParaShift = 3.5f; // gentle paragraph-start shift against English drift inside Korean answers (2026-12-05)

// Per-request state: whether the request asked for the filter and whether its next token lies inside a thinking span.
struct State {
  bool on = false;         // the request asked for the filter (and the runtime has a list)
  float penalty = INFINITY;   // Δ subtracted from the listed logits (∞ = removed)
  bool in_think = false;   // inside <think> … </think> (or before a multi-token answer-channel header such as Muse Glimmer's " to=user<|message|>")
  int32_t end = -1, start = -1;   // </think> and <think> ids (start −1: a later <think> does not reopen the span)
  int32_t end_seq[8] = {};        // optional multi-token answer-open sequence (when end_len > 0, overrides single-token `end`)
  uint8_t end_len = 0, end_pos = 0;
  int32_t end_seq2[8] = {};       // optional secondary answer-open sequence (e.g. Muse Glimmer user-visible " to=commentary<|message|>")
  uint8_t end_len2 = 0, end_pos2 = 0;
  int32_t start_seq[8] = {};      // optional multi-token tool/thinking re-entry sequence (e.g. "<atem:function_calls>")
  uint8_t start_len = 0, start_pos = 0;
  // context lists: the runtime's per-token class table (nullptr = none: the unconditional list only), the shift cap of the "eng" list
  //   (0 = that list is off) and the state of the output so far
  const uint8_t* cls = nullptr;
  int32_t n_cls = 0;
  float eng_cap = 0.f;
  float para_cap = kCtxParaShift;   // shift cap at a fresh paragraph start after Korean prose (0 = off)
  bool kor = false;       // Korean context (the "kor" list)
  bool kor_eng = false;   // … and no ASCII letter or digit since the last Hangul syllable (the "glue" and "eng" lists)
  bool kor_prompt = false; // the last user message holds Hangul ("mask_kor_prompt")
  bool kor_seen = false;  // the answer itself has emitted at least one Hangul syllable
  bool line_kor = false;  // the current line has emitted Hangul (kept across table bars '|' so a Korean table row restores para_* after newline)
  bool para_eng = false;  // fresh line start after Korean prose: gentle shift on glue/eng until the first ASCII letter/digit
  bool para_kor = false;  // fresh line/quote start after Korean prose: keep single-ideograph/other-script shift active
  bool in_code = false;   // inside a fenced code block (``` ... ```)
  bool in_quote = false;  // inside an inline straight double-quote pair ("...") on the current line
  bool quote_eng = false; // right after an opening '"' in Korean prose: gentle shift on leading-space English words (" masses") while leaving '"hello"' free
  bool ans_eng = false;   // at the very first token of an answer to a Korean prompt: gentle shift on leading-space English words (" recent") while leaving "The ..." free
  bool foreign = false;   // a foreign passage has begun outside the Korean context
  bool foreign0 = false;  // … the answer begins in one (request "mask_foreign_start")
  uint8_t depth = 0, saved = 0;   // open brackets, and the context the outermost one was opened in (bit 0 kor · 1 kor_eng · 2 foreign)
  uint8_t kor_u8 = 0;             // remaining UTF-8 continuation bytes to complete a split Hangul syllable (e==0 && kCtxGlue fragments)
  void reset_answer_span() {
    kor = kor_eng = kor_seen = line_kor = para_eng = para_kor = in_code = in_quote = quote_eng = false;
    foreign = foreign0;
    depth = 0;
    kor_u8 = 0;
    ans_eng = kor_prompt && !foreign0;
  }
  void feed(int32_t t) {
    if (!on) return;
    if (in_think) {
      bool opened = false;
      if (end_len > 0) {
        if (t == end_seq[end_pos]) {
          if (++end_pos >= end_len) opened = true;
        } else {
          end_pos = (t == end_seq[0]) ? 1 : 0;
        }
      } else if (end >= 0 && t == end) {
        opened = true;
      }
      if (!opened && end_len2 > 0) {
        if (t == end_seq2[end_pos2]) {
          if (++end_pos2 >= end_len2) opened = true;
        } else {
          end_pos2 = (t == end_seq2[0]) ? 1 : 0;
        }
      }
      if (opened) {
        in_think = false;
        end_pos = end_pos2 = start_pos = 0;
        reset_answer_span();
      }
      return;
    }
    if (start >= 0 && t == start) {
      in_think = true;
      end_pos = end_pos2 = start_pos = 0;
      return;
    }
    if (start_len > 0) {
      if (t == start_seq[start_pos]) {
        if (++start_pos >= start_len) {
          in_think = true;
          end_pos = end_pos2 = start_pos = 0;
          return;
        }
      } else {
        start_pos = (t == start_seq[0]) ? 1 : 0;
      }
    }
    ans_eng = false;
    quote_eng = false;
    if (cls && t >= 0 && t < n_cls) {
      const uint8_t c = cls[t], e = c & 3;
      const bool is_kor_frag = (e == 0) && (c & kCtxGlue);
      if (is_kor_frag) {
        if (c & kCtxLatin) {
          // Hangul UTF-8 lead fragment (1-byte EA..ED -> 2 continuation bytes left; 2-byte -> 1 byte left)
          kor_u8 = (c & kCtxHan) ? 1 : 2;
        } else if (kor_u8 > 0) {
          // Pure UTF-8 continuation bytes (1 or 2 bytes) completing a split Hangul syllable
          const uint8_t step = (c & kCtxHan) ? 2 : 1;
          kor_u8 = (kor_u8 <= step) ? 0 : (uint8_t)(kor_u8 - step);
          if (kor_u8 == 0) {
            kor = true; kor_seen = true; line_kor = true; foreign = false; para_eng = para_kor = false;
            kor_eng = true;
          }
        }
      } else {
        kor_u8 = 0;
        const bool is_pipe = (e == kCtxEnd) && (c & kCtxGlue) && (c & kCtxHan);
        const bool is_fence = (e == kCtxEnd) && (c & kCtxHan) && !(c & kCtxGlue);
        const bool is_quote = (e == kCtxEnd) && (c & kCtxGlue) && !(c & kCtxHan);
        const bool was_kor = kor || para_kor;
        if (c & kCtxLine) { depth = 0; in_quote = false; }
        if ((c & kCtxClose) && depth > 0 && --depth == 0) { kor = saved & 1; kor_eng = saved & 2; foreign = saved & 4; para_eng = para_kor = false; }
        if (c & kCtxOpen) { if (depth == 0) saved = (uint8_t)((kor ? 1 : 0) | (kor_eng ? 2 : 0) | (foreign ? 4 : 0)); if (depth < 255) ++depth; }
        if (is_fence) {
          in_code = !in_code;
          kor = kor_eng = para_eng = para_kor = line_kor = in_quote = false;
        } else if (e == kCtxKor) {
          if (c & kCtxHan) in_quote = !in_quote;  // odd number of inline '"' inside a token ending in Hangul
          kor = true; kor_seen = true; line_kor = true; foreign = false; para_eng = para_kor = false;
          kor_eng = !(c & kCtxLatin);
        } else if (is_quote) {
          if (c & kCtxLatin) {
            // Even number of inline '"' ending in an opening '"' (e.g. JSON separator '": "' or '", "'): parity stays unchanged, fresh quote opens
            kor_eng = false;
            para_eng = false;
            if (in_quote && kor_prompt && kor_seen && !foreign && !in_code) quote_eng = true;
          } else if (!in_quote) {
            // Odd opening quote: let a direct English quote ('"hello"') start unpenalized, while guarding against leading-space leaks ('" masses')
            in_quote = true;
            kor_eng = false;
            if (kor_prompt && kor_seen && !foreign && !in_code) quote_eng = true;
          } else {
            // Odd closing quote: if the quoted span ended in Hangul (kor_eng == true, e.g. '"<Hangul>"'), keep kor_eng active afterwards
            in_quote = false;
          }
        } else {
          if (e == kCtxEnd) {
            kor = kor_eng = false;
            if (c & kCtxLine) {
              const bool was_prose = was_kor || line_kor;
              line_kor = false;
              if (kor_prompt && kor_seen && was_prose && !foreign && !in_code && depth == 0) {
                para_eng = true;
                para_kor = true;
              } else {
                para_eng = para_kor = false;
              }
            } else {
              if (!is_pipe) line_kor = false;
              para_eng = para_kor = false;
            }
          } else if (e == kCtxForeign) {
            kor = kor_eng = para_eng = para_kor = line_kor = false; foreign = true;
          } else if ((c & kCtxHan) && !kor && !para_kor) {
            foreign = true;
          }
          if (c & kCtxLatin) { kor_eng = false; para_eng = false; }
        }
      }
    }
  }
  bool active() const { return on && !in_think; }
  float row() const { return active() && !(foreign && std::isfinite(penalty)) ? penalty : 0.f; }   // the unconditional list's shift (0 = untouched)
  float ctx_shift(float cap = kCtxMaxShift) const { return penalty < cap ? penalty : cap; }
  float row_kor() const { return active() && (kor || para_kor) ? ctx_shift() : 0.f; }
  float row_other() const {
    if (!active()) return 0.f;
    if (kor || para_kor) return ctx_shift();
    // Outside brackets/code/foreign passages, a Korean answer keeps non-CJK foreign scripts (Cyrillic, Thai, Arabic, ...) shifted across table bars and punctuation
    if (kor_prompt && kor_seen && !foreign && !in_code && depth == 0) return ctx_shift();
    return 0.f;
  }
  float row_glue() const {
    if (!active()) return 0.f;
    if (kor_eng) return ctx_shift();
    if (para_eng && para_cap > 0.f) return ctx_shift(para_cap);
    return 0.f;
  }
  float row_eng() const {
    if (!active()) return 0.f;
    if (kor_eng && eng_cap > 0.f) return ctx_shift(eng_cap);
    if ((para_eng || quote_eng || ans_eng) && para_cap > 0.f && eng_cap > 0.f) return ctx_shift(para_cap < eng_cap ? para_cap : eng_cap);
    return 0.f;
  }
};

// Row shifts of a verify call: row 0 predicts the token after `inputs[0]` (already fed into s), row i the token after inputs[i] —
//   the state after feeding inputs[1..i]. Appends inputs.size() values (0 = untouched).
inline void verify_flags(State s, const int32_t* inputs, int n, std::vector<float>& out) {
  if (n > 0) out.reserve(out.size() + (size_t)n);
  for (int i = 0; i < n; ++i) {
    if (i > 0) s.feed(inputs[i]);
    out.push_back(s.row());
  }
}

// Row shifts of the context lists for a verify call (rows as in verify_flags: row i predicts the token after inputs[i]).
inline void verify_flags_ctx(State s, const int32_t* inputs, int n, std::vector<float> out[kCtxLists]) {
  if (n > 0) {
    for (int k = 0; k < kCtxLists; ++k) out[k].reserve(out[k].size() + (size_t)n);
  }
  for (int i = 0; i < n; ++i) {
    if (i > 0) s.feed(inputs[i]);
    out[0].push_back(s.row_kor());
    out[1].push_back(s.row_glue());
    out[2].push_back(s.row_eng());
    out[3].push_back(s.row_other());
  }
}

// Host path: the request's rule over the full logit row with the listed logits lowered by `penalty` (∞ → −inf; the row is copied).
inline int32_t sample_masked(const std::vector<float>& row, const std::vector<int32_t>& masked, float penalty, float temperature, float top_p,
                             int top_k, float min_p, std::mt19937_64& rng) {
  static thread_local std::vector<float> l;
  l = row;
  const int V = (int)l.size();
  for (int32_t t : masked) if (t >= 0 && t < V) l[t] = std::isinf(penalty) ? -INFINITY : l[t] - penalty;
  return sampling::sample(l, temperature, top_p, top_k, min_p, rng);
}

}  // namespace hive::tmask
