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
    test_real_checkpoint_if_present()
    print("[ALL PASS] test_ml5_cpu.py")
