# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""CPU unit tests for the Muse Glimmer 1.5 family adapter and launcher detection."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "server"))

from families import glimmer  # noqa: E402


def test_effort_mapping() -> None:
    assert glimmer.effort_from_request({}) == ("thinking", "xhigh")
    assert glimmer.effort_from_request({"reasoning_effort": "low"}) == ("thinking", "low")
    assert glimmer.effort_from_request({"reasoning_effort": "medium"}) == ("thinking", "medium")
    assert glimmer.effort_from_request({"reasoning_effort": "high"}) == ("thinking", "high")
    assert glimmer.effort_from_request({"reasoning_effort": "xhigh"}) == ("thinking", "xhigh")
    assert glimmer.effort_from_request({"thinking": {"type": "disabled"}}) == ("thinking", "low")


def test_parse_channels_and_tools() -> None:
    raw = (
        " to=self<|message|>Let me check the files.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking now.<|eom|>"
        "<|start|>assistant to=read_file<|message|>"
        '<atem:function_calls>\n<atem:invoke name="read_file">\n'
        '<atem:parameter name="path">/tmp/a.txt</atem:parameter>\n'
        '<atem:parameter name="limit">42</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>"
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
                },
            },
        }
    ]
    parsed = glimmer.parse_message_from_completion_text(raw, tools=tools)
    assert parsed["reasoning_content"] == "Let me check the files."
    assert parsed["content"] == "Checking now."
    assert len(parsed["tool_calls"]) == 1
    tc = parsed["tool_calls"][0]
    assert tc["function"]["name"] == "read_file"
    args = json.loads(tc["function"]["arguments"])
    assert args == {"path": "/tmp/a.txt", "limit": 42}

    ans = " to=self<|message|>2+2=4.<|eom|><|start|>assistant to=user<|message|>4<|eot|>"
    p2 = glimmer.parse_message_from_completion_text(ans)
    assert p2["reasoning_content"] == "2+2=4."
    assert p2["content"] == "4"
    assert "tool_calls" not in p2


def test_image_preprocess() -> None:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (128, 64, 255)).save(buf, format="PNG")
    raw, gh, gw = glimmer.image_part_patches(buf.getvalue())
    assert gh % 2 == 0 and gw % 2 == 0
    assert len(raw) == gh * gw * 2 * 3 * 14 * 14 * 2
    assert glimmer.image_token_count(gh, gw) == (gh // 2) * (gw // 2)


def test_launcher_dry_run() -> None:
    with tempfile.TemporaryDirectory() as d:
        ckpt = os.path.join(d, "Muse-Glimmer-1.5-30B-NVFP4")
        os.makedirs(ckpt)
        with open(os.path.join(ckpt, "config.json"), "w") as f:
            json.dump({"model_type": "muse_glimmer"}, f)
        env = os.environ.copy()
        env["HIVE_CKPT"] = ckpt
        env["HIVE_DRY_RUN"] = "1"
        env["HIVE_STATE_DIR"] = os.path.join(d, "state")
        env.pop("HIVE_MODEL_FAMILY", None)
        env.pop("HIVE_CONFIG", None)
        r = subprocess.run(
            ["bash", os.path.join(ROOT, "scripts", "hive-start.sh")],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "HIVE_MODEL_FAMILY=glimmer" in r.stdout
        assert "hived_glimmer" in r.stdout


def test_encode_messages_contract() -> None:
    class FakeTok:
        def __init__(self):
            self.last_msgs = None
            self.last_kwargs = None

        def apply_chat_template(self, msgs, **kw):
            self.last_msgs = msgs
            self.last_kwargs = kw
            return "<|begin_of_text|><|patch|>hi"

    old = glimmer.TOK
    try:
        ft = FakeTok()
        glimmer.TOK = ft
        msgs = [
            {"role": "system", "content": "", "tools": [{"type": "function", "function": {"name": "get_weather"}}]},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}, {"type": "text", "text": "hi"}]},
        ]
        prompt, media = glimmer.encode_messages(msgs, reasoning_effort="high", return_multi_modal_data=True)
        assert prompt == "<|begin_of_text|><|patch|>hi"
        assert isinstance(media, dict) and len(media["images"]) == 1
        assert len(ft.last_kwargs["tools"]) == 1
        assert ft.last_msgs[0]["role"] == "user"
    finally:
        glimmer.TOK = old


def test_streaming_think_end_tool_recipient() -> None:
    sample = " to=self<|message|>Need weather.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Seoul</atem:parameter></atem:invoke></atem:function_calls><|eot|>"
    m = glimmer.THINK_END_FULL_RE.search(sample)
    assert m is not None
    assert m.group(1) == "get_weather"
    assert sample[m.end():].startswith("<atem:function_calls>")
    parsed = glimmer.parse_message_from_completion_text(sample[m.end():])
    assert parsed["tool_calls"][0]["function"]["name"] == "get_weather"
    assert json.loads(parsed["tool_calls"][0]["function"]["arguments"]) == {"city": "Seoul"}


def _sim_glimmer_stream(raw: str, chunk_size: int = 1) -> tuple[str, str, str]:
    """Simulate hive_server.py sse_body() Glimmer channel state machine at arbitrary chunk boundaries."""
    import hive_server as hs

    old_enc, old_fam = hs.ENC, hs.FAMILY
    try:
        hs.ENC = glimmer
        hs.FAMILY = "muse_glimmer"
        buf = ""
        wait_think = True
        in_think = False
        in_tool = False
        reasoning, content, tool_buf = [], [], []

        for i in range(0, len(raw), chunk_size):
            buf += raw[i : i + chunk_size]
            while buf:
                if wait_think:
                    om = glimmer.OPEN_HEADER_RE.match(buf)
                    if om:
                        recip = om.group(1)
                        buf = buf[om.end():]
                        wait_think = False
                        in_think = (recip == "self")
                        continue
                    if glimmer.may_be_open_header(buf):
                        break
                    wait_think = False
                if in_think:
                    j, end, recip = hs._find_think_end_recip(buf)
                    if j < 0:
                        h = hs._think_end_hold(buf)
                        safe = buf[:-h] if h else buf
                        if safe:
                            reasoning.append(safe)
                            buf = buf[len(safe):]
                        break
                    if j > 0:
                        reasoning.append(buf[:j])
                    buf = buf[end:]
                    if recip != "self":
                        in_think = False
                    continue
                if in_tool:
                    tool_buf.append(buf)
                    buf = ""
                    break
                j, _ = hs._find_tool_start(buf)
                cj, cend, crecip = hs._find_think_end_recip(buf)
                if cj >= 0 and (j < 0 or cj < j):
                    if cj > 0:
                        content.append(buf[:cj])
                    buf = buf[cend:]
                    if crecip == "self":
                        in_think = True
                    continue
                if j >= 0:
                    pre = buf[:j].rstrip("\n")
                    if pre:
                        content.append(pre)
                    buf = buf[j:]
                    in_tool = True
                    continue
                h = max(hs._tool_tag_hold(buf), hs._think_end_hold(buf))
                safe = buf if not h else buf[:-h]
                safe = safe[: len(safe.rstrip("\n"))]
                if safe:
                    content.append(safe)
                    buf = buf[len(safe):]
                break
        if buf:
            buf = glimmer.strip_stream_tail(buf)
        if buf:
            (reasoning if in_think else content).append(buf)
        return "".join(reasoning), "".join(content), "".join(tool_buf)
    finally:
        hs.ENC = old_enc
        hs.FAMILY = old_fam


def test_streaming_no_tag_leaks() -> None:
    cases = [
        # 1. Direct to=user with leading space (skipped thinking)
        (" to=user<|message|>\uc548\ub155\ud558\uc138\uc694!", "", "\uc548\ub155\ud558\uc138\uc694!", ""),
        # 2. Direct to=user without leading space
        ("to=user<|message|>\ubc14\ub85c \ub2f5\ud569\ub2c8\ub2e4.<|eom|>", "", "\ubc14\ub85c \ub2f5\ud569\ub2c8\ub2e4.", ""),
        # 3. Normal to=self -> to=user + trailing <|eom|>
        (" to=self<|message|>\uc0dd\uac01 \uc911<|eom|><|start|>assistant to=user<|message|>\ucd5c\uc885 \ub2f5\ubcc0<|eom|>", "\uc0dd\uac01 \uc911", "\ucd5c\uc885 \ub2f5\ubcc0", ""),
        # 4. Multi-segment: to=self -> to=commentary -> to=user
        (" to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>\uc911\uac04 \uc548\ub0b4<|eom|><|start|>assistant to=user<|message|>\uc644\ub8cc", "plan", "\uc911\uac04 \uc548\ub0b4\uc644\ub8cc", ""),
        # 5. Direct tool call without thinking
        (" to=load_tools<|message|><atem:function_calls><atem:invoke name=\"load_tools\"></atem:invoke></atem:function_calls>", "", "", "<atem:function_calls><atem:invoke name=\"load_tools\"></atem:invoke></atem:function_calls>"),
        # 6. Plain text without any header
        ("\uadf8\ub0e5 \ud14d\uc2a4\ud2b8", "", "\uadf8\ub0e5 \ud14d\uc2a4\ud2b8", ""),
    ]
    for raw, exp_r, exp_c, exp_t in cases:
        for step in (1, 3, 7, 100):
            r, c, t = _sim_glimmer_stream(raw, chunk_size=step)
            assert (r, c, t) == (exp_r, exp_c, exp_t), f"step={step} raw={raw!r} got={(r, c, t)!r}"
            assert "to=user" not in c and "<|message|>" not in c and "<|eom|>" not in c


if __name__ == "__main__":
    test_effort_mapping()
    test_parse_channels_and_tools()
    test_image_preprocess()
    test_encode_messages_contract()
    test_streaming_think_end_tool_recipient()
    test_streaming_no_tag_leaks()
    test_launcher_dry_run()
    print("test_glimmer_cpu: PASS")
