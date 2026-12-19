#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""CPU unit tests for the Mistral Large 5 (ml5) server adapter, Tekken v15 tokenizer,
chat serialization, reasoning/tool parsing, and Pixtral image preprocessing."""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "server"))

from families import ml5  # noqa: E402


def _make_mini_tekken(tmpdir: str) -> str:
    # Minimal valid Tekken v15 json with all 256 single bytes + a few merged tokens + special tokens
    specials = [
        {"rank": 0, "token_str": "<unk>", "is_control": True},
        {"rank": 1, "token_str": "<s>", "is_control": True},
        {"rank": 2, "token_str": "</s>", "is_control": True},
        {"rank": 3, "token_str": "[INST]", "is_control": True},
        {"rank": 4, "token_str": "[/INST]", "is_control": True},
        {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": True},
        {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": True},
        {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": True},
        {"rank": 10, "token_str": "[IMG]", "is_control": True},
        {"rank": 11, "token_str": "<pad>", "is_control": True},
        {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": True},
        {"rank": 13, "token_str": "[IMG_END]", "is_control": True},
        {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": True},
        {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": True},
        {"rank": 19, "token_str": "[TOOL_CONTENT]", "is_control": True},
        {"rank": 32, "token_str": "[ARGS]", "is_control": True},
        {"rank": 33, "token_str": "[CALL_ID]", "is_control": True},
        {"rank": 34, "token_str": "[THINK]", "is_control": False},
        {"rank": 35, "token_str": "[/THINK]", "is_control": False},
        {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": True},
        {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": True},
    ]
    vocab = [
        {"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode("ascii"), "token_str": chr(i) if i < 128 else ""}
        for i in range(256)
    ]
    merges = [b"he", b"ll", b"lo", b"hel", b"hell", b"hello"]
    for idx, m in enumerate(merges, start=256):
        vocab.append({"rank": idx, "token_bytes": base64.b64encode(m).decode("ascii"), "token_str": m.decode("ascii")})
    data = {
        "config": {
            "version": "v15",
            "default_num_special_tokens": 1000,
            "default_vocab_size": 1000 + len(vocab),
            "num_vocab_tokens": 1000 + len(vocab),
            "pattern": r"\w+|[^\w\s]+|\s+",
        },
        "special_tokens": specials,
        "vocab": vocab,
        "model_settings_builder": {
            "reasoning_effort": {"type": "enum", "default": "high", "values": ["low", "high", "max"]}
        },
    }
    p = os.path.join(tmpdir, "tekken.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return p


def test_tekken_and_chat():
    with tempfile.TemporaryDirectory() as td:
        _make_mini_tekken(td)
        tok = ml5.load_tokenizer(td)
        ml5.init(tok, {"vision_encoder": {"patch_size": 14, "spatial_merge_size": 2, "max_image_size": 1540}}, td)

        # Round-trip UTF-8 + special tokens
        s = '<s>[MODEL_SETTINGS]{"reasoning_effort":"high"}[/MODEL_SETTINGS][INST]hello \ud55c\uad6d\uc5b4![/INST]'
        ids = tok.encode(s)
        assert ids[0] == 1, f"expected BOS 1, got {ids[0]}"
        assert 36 in ids and 37 in ids and 3 in ids and 4 in ids
        # "hello" should merge to single rank 261 -> token id 1261
        assert 1261 in ids, f"expected BPE merged token 1261 in {ids}"
        assert tok.decode(ids, skip_special_tokens=False) == s
        assert "hello \ud55c\uad6d\uc5b4!" in tok.decode(ids, skip_special_tokens=True)

        # __call__ offset mapping parity & TokenCache cut-point compatibility
        enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
        assert enc["input_ids"] == ids
        assert len(enc["offset_mapping"]) == len(ids)
        prev_end = 0
        for tid, (st, en) in zip(enc["input_ids"], enc["offset_mapping"]):
            assert 0 <= st <= en <= len(s) and st >= prev_end - 1
            if tid in tok.added_tokens_decoder:
                assert s[st:en] == tok.added_tokens_decoder[tid].content
            prev_end = max(prev_end, en)

        import hive_server
        old_tok, old_enc, old_fam = hive_server.TOK, hive_server.ENC, hive_server.FAMILY
        try:
            hive_server.TOK = tok
            hive_server.ENC = ml5
            hive_server.FAMILY = "mistral_large5"
            tc = hive_server.TokenCache()
            assert tc.usable(), "TokenCache must be enabled for TekkenTokenizer"
            p1 = '<s>[MODEL_SETTINGS]{"reasoning_effort":"high"}[/MODEL_SETTINGS][INST]hello[/INST]world</s>'
            p2 = p1 + "[INST]hello \ud55c\uad6d\uc5b4![/INST]"
            ids1, _ = tc.tokenize("conv1", p1)
            ids2, _ = tc.tokenize("conv1", p2)
            assert ids1 == tok.encode(p1)
            assert ids2 == tok.encode(p2)
            assert tc.hits == 1, f"expected incremental TokenCache hit, got {tc.hits}"
        finally:
            hive_server.TOK, hive_server.ENC, hive_server.FAMILY = old_tok, old_enc, old_fam

        # Reasoning effort mapping
        assert ml5.effort_from_request({}) == ("thinking", "high")
        assert ml5.effort_from_request({"reasoning_effort": "max"}) == ("thinking", "max")
        assert ml5.effort_from_request({"reasoning_effort": "low"}) == ("thinking", "low")
        assert ml5.effort_from_request({"enable_thinking": False}) == ("thinking", "low")

        # Chat serialization (official InstructTokenizerV15 format: no [CALL_ID] or [TOOL_CONTENT])
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Weather lookup",
                    "strict": True,
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ]
        msgs = [
            {"role": "system", "content": "Be brief.", "tools": tools},
            {"role": "user", "content": "Weather in Seoul?"},
            {
                "role": "assistant",
                "reasoning_content": "Check Seoul.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-uuid-1234",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"Seoul"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-uuid-1234", "content": '{"temp": 12}'},
            {"role": "assistant", "reasoning_content": "Done.", "content": "12C"},
            {"role": "user", "content": "And Tokyo?"},
        ]
        prompt = ml5.encode_messages(msgs, reasoning_effort="max")
        assert prompt.startswith("<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]")
        assert '"strict"' not in prompt
        assert '[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]Weather in Seoul?[/INST]' in prompt
        assert '[THINK]Check Seoul.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Seoul"}</s>' in prompt
        assert '[TOOL_RESULTS]{"temp": 12}[/TOOL_RESULTS]' in prompt
        assert "[CALL_ID]" not in prompt and "[TOOL_CONTENT]" not in prompt
        assert "[THINK]Done.[/THINK]12C</s>[INST]And Tokyo?[/INST]" in prompt

        # Completion parser: thinking + content + multiple v15 tool calls (with and without legacy [CALL_ID])
        comp_v15 = (
            "[THINK]Need weather in Paris and Seoul.[/THINK]"
            "Let me check."
            '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
            '[TOOL_CALLS]get_weather[ARGS]{"city": "Seoul"}</s>'
        )
        parsed = ml5.parse_message_from_completion_text(comp_v15)
        assert parsed["reasoning_content"] == "Need weather in Paris and Seoul."
        assert parsed["content"] == "Let me check."
        assert len(parsed["tool_calls"]) == 2
        assert parsed["tool_calls"][0]["function"]["name"] == "get_weather"
        assert json.loads(parsed["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}
        assert json.loads(parsed["tool_calls"][1]["function"]["arguments"]) == {"city": "Seoul"}

        comp_legacy = '[TOOL_CALLS]get_weather[CALL_ID]call_01[ARGS]{"city":"Paris"}</s>'
        parsed_legacy = ml5.parse_message_from_completion_text(comp_legacy)
        assert parsed_legacy["tool_calls"][0]["id"] == "call_01"
        assert json.loads(parsed_legacy["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}

        # Pixtral image preprocessing (if PIL + numpy installed)
        try:
            import numpy  # noqa: F401
            from PIL import Image

            buf = io.BytesIO()
            Image.new("RGB", (60, 40), (128, 64, 32)).save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            prompt_mm, mm = ml5.encode_messages(
                [{"role": "user", "content": [{"type": "text", "text": "Look:"}, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}],
                return_multi_modal_data=True,
            )
            ids_mm, metas, blob = ml5.prepare_inputs(prompt_mm, mm["images"], tok)
            assert len(metas) == 1
            gh, gw = metas[0]["n_vit_h"], metas[0]["n_vit_w"]
            assert gh % 2 == 0 and gw % 2 == 0
            assert len(blob) == gh * gw * 3 * 14 * 14 * 2
            span = ids_mm[metas[0]["start"] : metas[0]["start"] + ml5.image_token_count(gh, gw)]
            assert span[-1] == 13  # [IMG_END]
            assert span.count(10) == (gh // 2) * (gw // 2)  # [IMG]
            assert span == ml5.image_span_ids(gh, gw, tok)

            # Verify 3x256 BF16 LUT is bit-exact against float32 reference across all 256 uint8 values x 3 channels
            import numpy as np
            vals = np.arange(256, dtype=np.float32) * np.float32(ml5._RESCALE_FACTOR)
            lut = ml5._get_pixtral_bf16_lut()
            for c in range(3):
                ref = ml5._bf16_bytes((vals - np.float32(ml5._IMAGE_MEAN[c])) / np.float32(ml5._IMAGE_STD[c]))
                assert lut[c].tobytes() == ref, f"BF16 LUT mismatch on channel {c}"

            # Verify MediaTokens fast path matches ml5.prepare_inputs byte-for-byte
            old_tok, old_enc, old_fam = hive_server.TOK, hive_server.ENC, hive_server.FAMILY
            try:
                hive_server.TOK = tok
                hive_server.ENC = ml5
                hive_server.FAMILY = "mistral_large5"
                hive_server.TOKCACHE._bind(tok)
                mt = hive_server.MediaTokens()
                assert mt.usable(), "MediaTokens must be enabled for mistral_large5"
                m_ids, _, m_metas, m_blob, _, _ = mt.prepare("mm_conv", prompt_mm, mm["images"])
                assert m_ids == ids_mm
                assert m_metas == metas
                assert m_blob == blob
            finally:
                hive_server.TOK, hive_server.ENC, hive_server.FAMILY = old_tok, old_enc, old_fam
        except ImportError:
            pass
    print("[PASS] test_tekken_and_chat")


def test_ml5_sampling_defaults_and_tok_think():
    import asyncio
    import hive_server
    from families import ml5

    # 1. Text fallback parser handles delayed and multiple [THINK] blocks
    delayed = "prefix[THINK]step1[/THINK]mid[THINK]step2[/THINK]final</s>"
    p_del = ml5.parse_message_from_completion_text(delayed)
    assert p_del["reasoning_content"] == "step1\nstep2", f"unexpected reasoning: {p_del}"
    assert p_del["content"] == "prefixmidfinal", f"unexpected content: {p_del}"

    with tempfile.TemporaryDirectory() as td:
        _make_mini_tekken(td)
        tok = ml5.load_tokenizer(td)
        ml5.init(tok, {"vision_encoder": {"patch_size": 14, "spatial_merge_size": 2, "max_image_size": 1540}}, td)

        # Helpers to encode plain ASCII bytes (ordinary BPE tokens, never special token ids 34/35)
        def raw_bytes_ids(s: str) -> list[int]:
            return [1000 + b for b in s.encode("utf-8")]

        class _FakeDaemon:
            def __init__(self, seq: list[int]):
                self.seq = list(seq)
                self.calls: list[dict] = []

            async def generate(self, session, ids, images, blob, **kw):
                self.calls.append({"session": session, "ids": list(ids), **kw})
                for tid in self.seq:
                    yield {"id": tid}
                yield {"done": True, "n": len(self.seq), "finish": "stop", "prefill_ms": 1.0, "decode_ms": 1.0, "cached_prefix": 0}

            def cancel(self, session, rid=None):
                return None

        class _Req:
            headers = {}
            def __init__(self, body: dict):
                self._body = body
            async def json(self):
                return self._body
            async def is_disconnected(self):
                return False

        old = (hive_server.TOK, hive_server.ENC, hive_server.FAMILY, hive_server.DAEMON,
               hive_server.STOP_IDS, hive_server.EOS_TEXTS, hive_server._THINK_IDS)
        try:
            hive_server.TOK = tok
            hive_server.ENC = ml5
            hive_server.FAMILY = "mistral_large5"
            hive_server.STOP_IDS = [2]
            hive_server.EOS_TEXTS = ["</s>"]
            hive_server._THINK_IDS = None

            async def _run():
                # 2. Sampling defaults: min_p=0.005 flows through family_default for both OpenAI & Anthropic paths
                seq_basic = [34] + raw_bytes_ids("plan") + [35] + raw_bytes_ids("ok") + [2]
                d = _FakeDaemon(seq_basic)
                hive_server.DAEMON = d
                res = await hive_server.chat(_Req({"messages": [{"role": "user", "content": "hi"}]}))
                assert d.calls[-1]["temperature"] == 1.0
                assert d.calls[-1]["top_p"] == 1.0
                assert d.calls[-1]["min_p"] == 0.005, f"expected min_p=0.005, got {d.calls[-1]}"
                assert res["choices"][0]["message"]["reasoning_content"] == "plan"
                assert res["choices"][0]["message"]["content"] == "ok"

                # Explicit min_p=0 overrides family default
                await hive_server.chat(_Req({"messages": [{"role": "user", "content": "hi"}], "min_p": 0}))
                assert d.calls[-1]["min_p"] == 0.0

                # Anthropic /v1/messages inherits family defaults when sampling fields are omitted
                res_a = await hive_server.anthropic_messages(_Req({"messages": [{"role": "user", "content": "hi"}]}))
                assert d.calls[-1]["temperature"] == 1.0
                assert d.calls[-1]["top_p"] == 1.0
                assert d.calls[-1]["min_p"] == 0.005
                assert any(b.get("type") == "thinking" and b.get("thinking") == "plan" for b in res_a["content"])
                assert any(b.get("type") == "text" and b.get("text") == "ok" for b in res_a["content"])

                # 3. Delayed [THINK] after spurious prefix + literal "[/THINK]" inside reasoning + literal "[THINK]" in answer
                seq_complex = (
                    raw_bytes_ids("err ")
                    + [34]
                    + raw_bytes_ids("note [/THINK] still thinking")
                    + [35]
                    + raw_bytes_ids("say [THINK] literally")
                    + [2]
                )
                # 3a. Streaming
                d_s = _FakeDaemon(seq_complex)
                hive_server.DAEMON = d_s
                resp = await hive_server.chat(_Req({"messages": [{"role": "user", "content": "hi"}], "stream": True}))
                s_reason, s_content = [], []
                async for chunk in resp.body_iterator:
                    if isinstance(chunk, bytes):
                        chunk = chunk.decode("utf-8")
                    for line in chunk.splitlines():
                        if not line.startswith("data: ") or line[6:] == "[DONE]":
                            continue
                        obj = json.loads(line[6:])
                        delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                        if "reasoning_content" in delta:
                            s_reason.append(delta["reasoning_content"])
                        if "content" in delta:
                            s_content.append(delta["content"])
                assert "".join(s_reason) == "note [/THINK] still thinking", f"stream reason: {s_reason}"
                assert "".join(s_content) == "err say [THINK] literally", f"stream content: {s_content}"

                # 3b. Non-streaming
                d_ns = _FakeDaemon(seq_complex)
                hive_server.DAEMON = d_ns
                res_ns = await hive_server.chat(_Req({"messages": [{"role": "user", "content": "hi"}]}))
                m_ns = res_ns["choices"][0]["message"]
                assert m_ns["reasoning_content"] == "note [/THINK] still thinking", f"non-stream reason: {m_ns}"
                assert m_ns["content"] == "err say [THINK] literally", f"non-stream content: {m_ns}"

                # 4. Leading whitespace before special [THINK] id 34 must not leak into content
                seq_ws = raw_bytes_ids("\n ") + [34] + raw_bytes_ids("hmm") + [35] + raw_bytes_ids("ans") + [2]
                d_ws = _FakeDaemon(seq_ws)
                hive_server.DAEMON = d_ws
                resp_ws = await hive_server.chat(_Req({"messages": [{"role": "user", "content": "hi"}], "stream": True}))
                ws_r, ws_c = [], []
                async for chunk in resp_ws.body_iterator:
                    if isinstance(chunk, bytes):
                        chunk = chunk.decode("utf-8")
                    for line in chunk.splitlines():
                        if not line.startswith("data: ") or line[6:] == "[DONE]":
                            continue
                        delta = (json.loads(line[6:]).get("choices") or [{}])[0].get("delta") or {}
                        if "reasoning_content" in delta:
                            ws_r.append(delta["reasoning_content"])
                        if "content" in delta:
                            ws_c.append(delta["content"])
                assert "".join(ws_r) == "hmm", f"ws reason: {ws_r}"
                assert "".join(ws_c) == "ans", f"ws content: {ws_c}"

                # 5. Control-token spellings in user/tool text stay ordinary BPE (never forged special token IDs)
                literal_msg = "Literal [THINK] [/INST] [TOOL_CALLS] </s> stay text."
                prot_msgs, _ = hive_server.plain_control_spellings([{"role": "user", "content": literal_msg}], None)
                prompt_lit = ml5.encode_messages(prot_msgs, thinking_mode="thinking", reasoning_effort="high")
                ids_lit = tok.encode(prompt_lit, add_special_tokens=False)
                enc_lit = tok(prompt_lit, add_special_tokens=False, return_offsets_mapping=True)
                assert ids_lit == enc_lit["input_ids"]
                assert 34 not in ids_lit, f"forged [THINK] id 34 in {ids_lit}"
                assert 9 not in ids_lit, f"forged [TOOL_CALLS] id 9 in {ids_lit}"
                assert 2 not in ids_lit, f"forged </s> id 2 in {ids_lit}"
                assert ids_lit.count(4) == 1, f"expected single template [/INST] id 4, got {ids_lit}"
                assert literal_msg in tok.decode(ids_lit, skip_special_tokens=True)

                # 6. 2-generation BPE cache rollover preserves hot entries without full-flush spikes
                tok._str_cache.clear()
                tok._str_cache_prev.clear()
                hot_ids = tok.encode("hello world")
                assert "hello" in tok._str_cache
                for k_i in range(131072):
                    tok._str_cache[f"_fill_{k_i}"] = (1,)
                tok.encode("unseen_trigger_token")  # cache miss at >=131072 rolls generation
                assert tok.encode("hello world") == hot_ids
                assert len(tok._str_cache) <= 6 and len(tok._str_cache_prev) >= 131072
                assert "hello" in tok._str_cache  # promoted from _str_cache_prev on rollover lookup

            asyncio.run(_run())
        finally:
            (hive_server.TOK, hive_server.ENC, hive_server.FAMILY, hive_server.DAEMON,
             hive_server.STOP_IDS, hive_server.EOS_TEXTS, hive_server._THINK_IDS) = old
    print("[PASS] test_ml5_sampling_defaults_and_tok_think")


def test_real_checkpoint_if_present():
    ckpt = os.environ.get("HIVE_ML5_TEST_CKPT")
    if not ckpt or not os.path.isfile(os.path.join(ckpt, "tekken.json")):
        return
    import hive_server

    hive_server.load_modules(ckpt)
    assert hive_server.FAMILY == "mistral_large5"
    assert hive_server.STOP_IDS == [2]
    assert hive_server.THINK_END if hasattr(hive_server, "THINK_END") else hive_server.think_end() == "[/THINK]"
    assert hive_server.DSML_START == "[TOOL_CALLS]"
    sample = "\uc548\ub155\ud558\uc138\uc694! Mistral 5 Nano & Flash \u2014 2026-12-18 (def foo(x): return x * 2)"
    ids = hive_server.TOK.encode(sample)
    assert len(ids) > 5 and hive_server.TOK.decode(ids, skip_special_tokens=False) == sample
    print(f"[PASS] test_real_checkpoint ({os.path.basename(ckpt)}, vocab={len(hive_server.TOK)}, tokens={len(ids)})")


if __name__ == "__main__":
    test_tekken_and_chat()
    test_ml5_sampling_defaults_and_tok_think()
    test_real_checkpoint_if_present()
    print("[ALL PASS] test_ml5_cpu.py")
