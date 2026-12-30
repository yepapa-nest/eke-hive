#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""CPU unit test for hive/json_mask.h (native OpenAI response_format json_object / json_schema)."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent

SRC = r'''
#include <cassert>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include "hive/json_mask.h"

static std::string decode_seq(const hive::jsonmask::Vocab& v, const std::vector<int32_t>& ids, int32_t eos) {
  std::string s;
  for (int32_t t : ids) {
    if (t == eos) break;
    s.append(v.tok(t));
  }
  return s;
}

int main(int argc, char** argv) {
  assert(argc == 2);
  using namespace hive::jsonmask;
  // Test padded model vocab > tokenizer vocab (expect_vocab = 256)
  auto vocab = Vocab::load_file(argv[1], 256);
  assert(vocab && vocab->size > 20 && vocab->size < 256);
  const int32_t kEos = 0, kThinkStart = 1, kThinkEnd = 2, kFence = 3, kBraceL = 4;
  const int V = vocab->size;

  // 1. json_object with adversarial argmax on markdown fence + Thinking ON
  {
    Schema sc;
    sc.root_mask = kValObj;
    State st;
    st.init(vocab, sc, {kEos}, kThinkStart, kThinkEnd, /*start_in_think=*/true);
    assert(st.on && st.in_think && !st.active());
    // During thinking, arbitrary tokens (including markdown fence) are untouched
    st.feed(kFence);
    assert(st.in_think && !st.active());
    st.feed(kThinkEnd);
    assert(!st.in_think && st.active());

    // Now model strongly prefers markdown fence, then prose, etc. -> must pick '{'
    std::vector<float> logits(V, -5.0f);
    logits[kFence] = 20.0f;
    logits[kBraceL] = 1.0f;
    std::mt19937_64 rng(42);
    int32_t t0 = st.sample(logits.data(), V, 0.0f, 1.0f, 0, 0.0f, rng);
    assert(t0 == kBraceL);
    st.feed(t0);

    // Drive explicit adversarial logits through {"name":"ok","score":42} + trailing chatter attempt -> EOS
    auto pick = [&](std::initializer_list<std::pair<int32_t, float>> prefs) {
      std::vector<float> lg(V, -10.0f);
      lg[kFence] = 25.0f;  // always adversarially boost markdown fence
      for (auto [id, v] : prefs) lg[id] = v;
      int32_t tok = st.sample(lg.data(), V, 0.0f, 1.0f, 0, 0.0f, rng);
      st.feed(tok);
      return tok;
    };
    std::vector<int32_t> gen = {t0};
    // Try EOS prematurely (blocked), then '"', 'name', '"', ':', '"', 'ok', '"', ',', '"', 'score', '"', ':', '42', '}'
    int32_t seq[] = {6, 21, 6, 7, 6, 12, 6, 8, 6, 11, 6, 7, 13, 5};
    for (int32_t want : seq) {
      int32_t got = pick({{kEos, 20.0f}, {want, 5.0f}});
      assert(got == want);
      gen.push_back(got);
    }
    // After root '}', even with high logits on prose/brace/comma, EOS must be forced!
    int32_t end_tok = pick({{4, 30.0f}, {8, 30.0f}, {12, 30.0f}, {kEos, -2.0f}});
    assert(end_tok == kEos);
    gen.push_back(end_tok);
    std::string out = decode_seq(*vocab, gen, kEos);
    std::cout << "OBJ:" << out << "\n";
  }

  // 2. json_schema with required=["status", "score"], strict_props=true, types: status=string, score=integer
  {
    Schema sc;
    sc.root_mask = kValObj;
    sc.strict_props = true;
    sc.required = {"status", "score"};
    sc.prop_types["status"] = kValStr;
    sc.prop_types["score"] = kValInt;
    State st;
    st.init(vocab, sc, {kEos}, kThinkStart, kThinkEnd, /*start_in_think=*/false);
    assert(st.active());
    std::mt19937_64 rng(123);
    auto pick = [&](std::initializer_list<std::pair<int32_t, float>> prefs, float temp = 0.0f) {
      std::vector<float> lg(V, -20.0f);
      lg[kFence] = 50.0f;
      for (auto [id, v] : prefs) lg[id] = v;
      int32_t tok = st.sample(lg.data(), V, temp, 0.95f, 20, 0.0f, rng);
      st.feed(tok);
      return tok;
    };
    std::vector<int32_t> gen;
    // '{' forced over '[' and fence
    gen.push_back(pick({{17, 40.0f}, {4, 2.0f}}));
    assert(gen.back() == 4);
    // '}' blocked because required keys not seen yet -> must pick '"'
    gen.push_back(pick({{5, 40.0f}, {6, 2.0f}}));
    assert(gen.back() == 6);
    // "badkey" (15) blocked by strict_props -> must pick "status" (10)
    gen.push_back(pick({{15, 40.0f}, {10, 2.0f}}));
    assert(gen.back() == 10);
    // close key '"' (6), ':' (7)
    gen.push_back(pick({{6, 5.0f}})); assert(gen.back() == 6);
    gen.push_back(pick({{7, 5.0f}})); assert(gen.back() == 7);
    // status must be string: number '42' (13) and 'true' (14) blocked -> must pick '"' (6)
    gen.push_back(pick({{13, 40.0f}, {14, 40.0f}, {6, 2.0f}}));
    assert(gen.back() == 6);
    gen.push_back(pick({{12, 5.0f}}, 0.7f)); assert(gen.back() == 12);
    gen.push_back(pick({{6, 5.0f}})); assert(gen.back() == 6);
    // '}' still blocked because "score" is required -> must pick ',' (8)
    gen.push_back(pick({{5, 40.0f}, {8, 2.0f}}));
    assert(gen.back() == 8);
    gen.push_back(pick({{6, 5.0f}})); assert(gen.back() == 6);
    // duplicate "status" (10) and "badkey" (15) blocked -> must pick "score" (11)
    gen.push_back(pick({{10, 40.0f}, {15, 40.0f}, {11, 2.0f}}));
    assert(gen.back() == 11);
    gen.push_back(pick({{6, 5.0f}})); assert(gen.back() == 6);
    gen.push_back(pick({{7, 5.0f}})); assert(gen.back() == 7);
    // score must be integer: '"' (6) and 'true' (14) blocked -> must pick '42' (13)
    gen.push_back(pick({{6, 40.0f}, {14, 40.0f}, {13, 2.0f}}));
    assert(gen.back() == 13);
    // '.' (16) blocked for integer, ',' (8) blocked because no remaining properties -> must pick '}' (5)
    gen.push_back(pick({{16, 40.0f}, {8, 40.0f}, {5, 2.0f}}));
    assert(gen.back() == 5);
    // EOS forced
    gen.push_back(pick({{12, 40.0f}, {kEos, -1.0f}}));
    assert(gen.back() == kEos);
    std::string out = decode_seq(*vocab, gen, kEos);
    std::cout << "SCHEMA:" << out << "\n";
  }

  // 3. Structural whitespace runaway cap: adversarial +50 logit on ' ' / '\n' cannot loop forever
  {
    Schema sc;
    sc.root_mask = kValObj;
    State st;
    st.init(vocab, sc, {kEos}, kThinkStart, kThinkEnd, /*start_in_think=*/false);
    std::mt19937_64 rng(777);
    auto pick_ws_adv = [&](int32_t fallback_tok) {
      std::vector<float> lg(V, -20.0f);
      lg[9] = 50.0f;   // ' '
      lg[22] = 49.0f;  // '\n'
      lg[23] = 48.0f;  // "    " (4 spaces)
      lg[fallback_tok] = 1.0f;
      int32_t tok = st.sample(lg.data(), V, 0.0f, 1.0f, 0, 0.0f, rng);
      st.feed(tok);
      return tok;
    };
    int ws_toks = 0;
    int32_t got = -1;
    for (int step = 0; step < 40; ++step) {
      got = pick_ws_adv(kBraceL);
      if (got == kBraceL) break;
      assert(got == 9 || got == 22 || got == 23);
      ++ws_toks;
    }
    assert(got == kBraceL);
    assert(ws_toks <= Parser::kMaxStructuralWs);
    assert(st.parser.ws_run == 0);  // reset after '{'
    // Inside object before '}', structural ws is again bounded by kMaxStructuralWs
    int ws_in_obj = 0;
    for (int step = 0; step < 40; ++step) {
      got = pick_ws_adv(5);  // '}'
      if (got == 5) break;
      ++ws_in_obj;
    }
    assert(got == 5);
    assert(ws_in_obj <= Parser::kMaxStructuralWs);
    // Inside a JSON string literal, > kMaxStructuralWs spaces remain permitted
    State st2;
    st2.init(vocab, sc, {kEos}, kThinkStart, kThinkEnd, false);
    for (int32_t t : {4, 6, 21, 6, 7, 6}) st2.feed(t);  // {"name":"
    for (int i = 0; i < 40; ++i) {
      assert(accepts_token(st2.parser, st2.schema, *vocab, st2.eos_ids, 9));
      st2.feed(9);
    }
  }

  return 0;
}
'''

def write_hvoc(path: Path, tokens: list[tuple[bytes, bool]]):
    n = len(tokens)
    special = bytearray(1 if sp else 0 for _, sp in tokens)
    offs = bytearray(struct.pack('<I', 0))
    payload = bytearray()
    cur = 0
    for b, _ in tokens:
        payload.extend(b)
        cur += len(b)
        offs.extend(struct.pack('<I', cur))
    with open(path, 'wb') as f:
        f.write(b'HVOC')
        f.write(struct.pack('<II', 1, n))
        f.write(special)
        f.write(offs)
        f.write(payload)

def main():
    tokens = [
        (b'<|im_end|>', True),   # 0 EOS
        (b'<think>', True),      # 1 think_start
        (b'</think>', True),     # 2 think_end
        (b'```json\n', False),   # 3 markdown fence
        (b'{', False),           # 4
        (b'}', False),           # 5
        (b'"', False),           # 6
        (b':', False),           # 7
        (b',', False),           # 8
        (b' ', False),           # 9
        (b'status', False),      # 10
        (b'score', False),       # 11
        (b'ok', False),          # 12
        (b'42', False),          # 13
        (b'true', False),        # 14
        (b'badkey', False),      # 15
        (b'.', False),           # 16
        (b'[', False),           # 17
        (b']', False),           # 18
        (b'0', False),           # 19
        (b'\\n', False),         # 20
        (b'name', False),        # 21
        (b'\n', False),          # 22 real newline
        (b'    ', False),        # 23 4-space indent
    ]
    with tempfile.TemporaryDirectory(prefix='hive-jmask-') as td:
        hvoc = Path(td) / 'vocab.bin'
        write_hvoc(hvoc, tokens)
        cpp = Path(td) / 'test.cpp'
        exe = Path(td) / 'test'
        cpp.write_text(SRC)
        subprocess.run(['g++', '-std=c++20', '-O2', f'-I{ROOT}/engine/include', str(cpp), '-o', str(exe)], check=True)
        res = subprocess.run([str(exe), str(hvoc)], check=True, capture_output=True, text=True)
        lines = dict(line.split(':', 1) for line in res.stdout.strip().splitlines() if ':' in line)
        obj = json.loads(lines['OBJ'])
        assert isinstance(obj, dict), f'Expected dict, got {obj}'
        sch = json.loads(lines['SCHEMA'])
        assert isinstance(sch, dict), f'Expected dict, got {sch}'
        assert set(sch.keys()) == {'status', 'score'}, f'Schema keys mismatch: {sch}'
        assert isinstance(sch['status'], str), f'status must be str: {sch}'
        assert isinstance(sch['score'], int) and not isinstance(sch['score'], bool), f'score must be int: {sch}'
        print(f'test_json_mask_cpu: PASS (OBJ={lines["OBJ"]}, SCHEMA={lines["SCHEMA"]})')

if __name__ == '__main__':
    main()
