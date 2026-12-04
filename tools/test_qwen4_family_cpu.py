#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Qwen4-35B-A3B family rules (server/families/qwen4.py), no model and no tokenizer download."""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from families import qwen4  # noqa: E402

fails = 0


def ok(cond, what):
    global fails
    fails += not cond
    print(f"{'ok  ' if cond else 'FAIL'} {what}")


def check(body, want):
    got = qwen4.effort_from_request(body)
    ok(got == want, f"{body} -> {got}" + ("" if got == want else f" (want {want})"))


# ---- effort ----
check({}, ("thinking", "high"))
check({"reasoning_effort": "weird"}, ("thinking", "high"))
check({"reasoning_effort": "none"}, ("chat", "off"))
check({"reasoning_effort": "off"}, ("chat", "off"))
check({"reasoning_effort": "minimal"}, ("chat", "off"))
check({"chat_template_kwargs": {"enable_thinking": False}}, ("chat", "off"))
check({"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"}}, ("thinking", "low"))
check({"reasoning_effort": "low"}, ("thinking", "low"))
check({"reasoning_effort": "medium"}, ("thinking", "high"))
check({"reasoning_effort": "high"}, ("thinking", "high"))
check({"reasoning_effort": "xhigh"}, ("thinking", "xhigh"))
check({"reasoning_effort": "max"}, ("thinking", "xhigh"))
check({"reasoning": {"effort": "xhigh"}}, ("thinking", "xhigh"))
check({"reasoning_effort": 10}, ("thinking", "low"))
check({"reasoning_effort": "50"}, ("thinking", "high"))
check({"reasoning_effort": 90}, ("thinking", "xhigh"))
check({"reasoning_effort": True}, ("thinking", "high"))


class FakeTok:
    SPECIAL = {"<|endoftext|>": 248044, "<|im_end|>": 248046, "<|vision_start|>": 248053, "<|vision_end|>": 248054,
               "<|image_pad|>": 248056, "<|video_pad|>": 248057}

    def __init__(self):
        self.calls = []
        self.eos_token_id = 248046
        self.rev = {v: k for k, v in self.SPECIAL.items()}

    def apply_chat_template(self, msgs, **kw):
        self.calls.append((msgs, kw))
        return "PROMPT"

    def convert_ids_to_tokens(self, i):
        return self.rev.get(i)

    def convert_tokens_to_ids(self, t):
        return self.SPECIAL[t]

    def encode(self, text):
        return [ord(c) for c in text]


tok = FakeTok()
with tempfile.TemporaryDirectory() as d:
    with open(os.path.join(d, "generation_config.json"), "w") as f:
        json.dump({"eos_token_id": [248046, 248044]}, f)
    qwen4.init(tok, {"text_config": {"eos_token_id": 248044}}, d)
ok(qwen4.STOP_IDS == [248046, 248044], f"stop ids from generation_config.json {qwen4.STOP_IDS}")
ok(qwen4.EOS_TEXTS == ["<|im_end|>", "<|endoftext|>"], f"eos texts {qwen4.EOS_TEXTS}")
ok(qwen4.FAMILY == "qwen4_moe", f"family {qwen4.FAMILY}")

tools = [{"type": "function", "function": {"name": "f", "parameters": {"properties": {"a": {"type": "string"}}}}}]
qwen4.encode_messages([{"role": "system", "content": "", "tools": tools}, {"role": "user", "content": "hi"}], thinking_mode="chat")
msgs, kw = tok.calls[-1]
ok(kw.get("reasoning_effort") == "off" and kw.get("preserve_thinking") is True and kw.get("tools") == tools and msgs[0]["role"] == "user",
   f"chat mode kwargs ({kw})")

qwen4.encode_messages([{"role": "user", "content": "hi"}], thinking_mode="thinking", reasoning_effort="low")
ok(tok.calls[-1][1].get("reasoning_effort") == "low" and tok.calls[-1][1].get("preserve_thinking") is True, "thinking low")

qwen4.encode_messages([{"role": "user", "content": "hi"}], thinking_mode="thinking", reasoning_effort="xhigh")
ok(tok.calls[-1][1].get("reasoning_effort") == "xhigh", "thinking xhigh")

qwen4.encode_messages([{"role": "user", "content": "hi"}], thinking_mode="thinking", reasoning_effort="unknown")
ok(tok.calls[-1][1].get("reasoning_effort") == "high", "unknown effort -> high")

# ---- parsing ----
m1 = qwen4.parse_message_from_completion_text("step 1\n</think>\nanswer", "thinking")
ok(m1.get("reasoning_content") == "step 1" and m1.get("content") == "answer", f"parse thinking ({m1!r})")
m2 = qwen4.parse_message_from_completion_text("plain answer", "chat")
ok(m2.get("reasoning_content") is None and m2.get("content") == "plain answer", f"parse chat ({m2!r})")
m3 = qwen4.parse_message_from_completion_text(
    'think here\n</think>\n<tool_call>\n<function=f>\n<parameter=a>\nhello\n</parameter>\n</function>\n</tool_call>',
    "thinking",
)
ok(m3.get("reasoning_content") == "think here" and len(m3.get("tool_calls", [])) == 1
   and m3["tool_calls"][0]["function"]["name"] == "f"
   and json.loads(m3["tool_calls"][0]["function"]["arguments"]) == {"a": "hello"},
   f"parse thinking + tool_call ({m3!r})")

sys.exit(1 if fails else 0)
