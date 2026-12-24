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


def test_template_cache_glimmer_parity():
    import hive_server as hs

    class FakeGlimmerTemplateTok:
        def apply_chat_template(self, msgs, **kw):
            if not msgs:
                raise ValueError("empty")
            eff = kw.get("reasoning_effort", "xhigh")
            tools = kw.get("tools")
            out = ["<|begin_of_text|><|start|>system<|message|>Reasoning strength: " + eff + "."]
            rest = msgs
            if msgs and msgs[0]["role"] in ("system", "developer"):
                out.append("\n\n" + str(msgs[0].get("content") or ""))
                rest = msgs[1:]
            if tools:
                out.append("\n\n<tools>" + json.dumps(tools, sort_keys=True) + "</tools>")
            out.append("<|eot|>")
            for idx, m in enumerate(rest):
                role = m["role"]
                end_tok = "<|eom|>" if (idx + 1 < len(rest) and rest[idx + 1]["role"] == role) else "<|eot|>"
                if role == "user":
                    out.append("<|start|>user<|message|>" + str(m.get("content") or "") + "<|eot|>")
                elif role == "tool":
                    tname = m.get("name")
                    if not tname:
                        tcid = m.get("tool_call_id")
                        for pm in msgs:
                            for tc in pm.get("tool_calls") or []:
                                if tc.get("id") == tcid:
                                    tname = tc["function"]["name"]
                    if not tname:
                        raise ValueError("missing tool name")
                    out.append(f"<|start|>tool {tname}<|message|>{m.get('content') or ''}<|eot|>")
                elif role == "assistant":
                    if m.get("reasoning_content"):
                        out.append("<|start|>assistant to=self<|message|>" + m["reasoning_content"] + "<|eom|>")
                    if m.get("tool_calls"):
                        for ti, tc in enumerate(m["tool_calls"]):
                            tail_e = end_tok if ti == len(m["tool_calls"]) - 1 else "<|eom|>"
                            out.append(f"<|start|>assistant to={tc['function']['name']}<|message|>{json.dumps(tc['function']['arguments'], sort_keys=True)}{tail_e}")
                    else:
                        out.append("<|start|>assistant to=user<|message|>" + str(m.get("content") or "") + "<|eot|>")
            if kw.get("add_generation_prompt"):
                out.append("<|start|>assistant")
            return "".join(out)

    tools = [{"type": "function", "function": {"name": "search", "parameters": {"properties": {"q": {"type": "string"}}}}}]
    ftok = FakeGlimmerTemplateTok()
    prev = (hs.FAMILY, hs.ENC, hs.TOK, glimmer.TOK)
    try:
        hs.FAMILY = "muse_glimmer"
        hs.ENC = glimmer
        hs.TOK = ftok
        glimmer.TOK = ftok
        tc = hs.TemplateCache()
        assert tc.usable(), "TemplateCache must be usable for muse_glimmer"

        conv = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "turn 1"},
            {"role": "assistant", "reasoning_content": "plan 1", "content": "reply 1"},
            {"role": "user", "content": "turn 2"},
        ]
        full1, _ = hs._encode_prompt_full(conv, tools, "thinking", "high")
        tc.observe(conv, tools, "thinking", "high", full1, [])

        conv2 = conv + [
            {"role": "assistant", "reasoning_content": "plan 2", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "search", "arguments": '{"q":"hive"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": '{"ok":true}'},
            {"role": "user", "content": "turn 3"},
        ]
        got2 = tc.render(conv2, tools, "thinking", "high", store=True)
        full2, _ = hs._encode_prompt_full(conv2, tools, "thinking", "high")
        assert got2 is not None and got2[0] == full2 and tc.hits == 1

        # Effort change must miss cleanly
        assert tc.render(conv2, tools, "thinking", "low", store=False) is None

        # Consecutive assistant after tool_calls changes end_token (<|eot|> -> <|eom|>): must not reuse across that boundary
        conv_consec = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c9", "function": {"name": "search", "arguments": '{"q":"a"}'}}]},
            {"role": "assistant", "content": "follow"},
        ]
        full_c, _ = hs._encode_prompt_full(conv_consec, tools, "thinking", "high")
        got_c = tc.render(conv_consec, tools, "thinking", "high", store=False)
        assert got_c is None or got_c[0] == full_c

        # Inline probe hits for boundary_hints
        assert tc.can_hit_jobs(conv2, [(len(conv2) - 1, [{"role": "user", "content": "probe"}])], tools, "thinking", "high")

        # 2-message one-shot requests ([system+tools, user]) must cache and reuse the system+tools prefix block (P=1)
        tc2 = hs.TemplateCache()
        one_a = [{"role": "system", "content": "Long rules."}, {"role": "user", "content": "item A"}]
        one_b = [{"role": "system", "content": "Long rules."}, {"role": "user", "content": "item B"}]
        full_a, _ = hs._encode_prompt_full(one_a, tools, "thinking", "high")
        tc2.observe(one_a, tools, "thinking", "high", full_a, [])
        got_b = tc2.render(one_b, tools, "thinking", "high", store=True)
        full_b, _ = hs._encode_prompt_full(one_b, tools, "thinking", "high")
        assert got_b is not None and got_b[0] == full_b and tc2.hits == 1

        # Deep (>24 messages) multi-round tool loops must still hit the earlier anchor within the 96-message lookback window
        long_conv = list(conv)
        for step_idx in range(16):  # +32 tool messages (>24)
            cid = f"loop_{step_idx}"
            long_conv.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "function": {"name": "search", "arguments": '{"q":"x"}'}}]})
            long_conv.append({"role": "tool", "tool_call_id": cid, "content": '{"ok":1}'})
        long_conv.append({"role": "user", "content": "after 32 tool messages"})
        got_long = tc.render(long_conv, tools, "thinking", "high", store=False)
        full_long, _ = hs._encode_prompt_full(long_conv, tools, "thinking", "high")
        assert got_long is not None and got_long[0] == full_long

        # Language-mixing filter mode & multi-token answer-channel span fields for muse_glimmer
        class FakeSpanTok:
            def encode(self, s, add_special_tokens=False):
                if s == " to=user<|message|>":
                    return [328, 76976, 200023]
                if s == " to=commentary<|message|>":
                    return [328, 91234, 200023]
                if s == "<atem:function_calls>":
                    return [150001, 150002]
                if s == "<|eom|>":
                    return [200007]
                return []
        hs.TOK = FakeSpanTok()
        hs._GLIMMER_MASK_SPAN_IDS = None
        assert hs.hanja_filter_mode({"hanja_filter": True, "hanja_penalty": 5}, None) == ("on", 5.0)
        sp = hs.glimmer_mask_span_fields()
        assert sp == {
            "mask_think_end_seq": [328, 76976, 200023],
            "mask_think_end_seq2": [328, 91234, 200023],
            "mask_think_start_seq": [150001, 150002],
            "mask_in_think": True,
            "mask_think_start": 200007,
        }

        # List-of-text-blocks content (/v1/messages & multimodal text blocks) must hit TemplateCache cleanly
        hs.TOK = ftok
        glimmer.TOK = ftok
        tc_list = hs.TemplateCache()
        list_a = [
            {"role": "system", "content": [{"type": "text", "text": "System block."}]},
            {"role": "user", "content": [{"type": "text", "text": "First list question"}]},
        ]
        list_b = [
            {"role": "system", "content": [{"type": "text", "text": "System block."}]},
            {"role": "user", "content": [{"type": "text", "text": "Second list question"}]},
        ]
        full_la, _ = hs._encode_prompt_full(list_a, tools, "thinking", "high")
        tc_list.observe(list_a, tools, "thinking", "high", full_la, [])
        got_lb = tc_list.render(list_b, tools, "thinking", "high", store=True)
        full_lb, _ = hs._encode_prompt_full(list_b, tools, "thinking", "high")
        assert got_lb is not None and got_lb[0] == full_lb and tc_list.hits == 1
        # Image block must still reject TemplateCache
        img_msg = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}
        assert not hs.TemplateCache._is_plain_msg(img_msg)
    finally:
        hs.FAMILY, hs.ENC, hs.TOK, glimmer.TOK = prev


def test_glimmer_rewinds_prerender_and_lead_only():
    import asyncio
    import hive_server as hs

    class _LeadTok:
        def apply_chat_template(self, msgs, **kw):
            out = ["<|bos|><|start|>developer<|message|>hdr<|eot|>"]
            for m in msgs:
                out.append(f"<|start|>{m.get('role')}<|message|>{m.get('content') or ''}<|eot|>")
            if kw.get("add_generation_prompt"):
                out.append("<|start|>assistant")
            return "".join(out)

    assert glimmer.REWINDS is True
    prev = (hs.FAMILY, hs.ENC, hs.TOK, glimmer.TOK, hs.TURN_PRERENDER)
    try:
        hs.FAMILY = "muse_glimmer"
        hs.ENC = glimmer
        hs.TOK = _LeadTok()
        glimmer.TOK = hs.TOK
        hs.TURN_PRERENDER = True

        assert hs.rewinding_family() is True

        # Rewinding families must not schedule "<sid>~next" turn-prerender tasks.
        async def _check_no_prerender():
            before = len(hs.PRERENDER_TASKS)
            hs.schedule_prerender(
                [{"role": "user", "content": "hi"}],
                None,
                "thinking",
                "high",
                "sess-rw",
                " to=self<|message|>thought<|eom|><|start|>assistant to=user<|message|>answer",
                "test-client",
            )
            assert len(hs.PRERENDER_TASKS) == before

        asyncio.run(_check_no_prerender())

        # boundary_hints_start(..., lead_only=True) must probe only fixed leading blocks, skipping turn ends.
        msgs = [
            {"role": "system", "content": "System instructions."},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "q3"},
        ]
        prompt, _ = hs.encode_prompt(msgs, None, "thinking", "high")
        st_full = hs.boundary_hints_start(msgs, None, "thinking", "high", prompt, gen_cut=False, lead_only=False)
        st_lead = hs.boundary_hints_start(msgs, None, "thinking", "high", prompt, gen_cut=False, lead_only=True)
        # st layout: (prompt, gen, j_done, plan, cache, ftools, n_lead, pending)
        assert st_full[6] == 1 and len(st_full[3]) == 3, f"expected 1 lead + 2 turn ends, got {st_full[6]}/{len(st_full[3])}"
        assert st_lead[6] == 1 and len(st_lead[3]) == 1, f"expected lead_only=1 probe, got {st_lead[6]}/{len(st_lead[3])}"
        hs.render_probes_drop(st_full[-1])
        hs.render_probes_drop(st_lead[-1])
    finally:
        hs.FAMILY, hs.ENC, hs.TOK, glimmer.TOK, hs.TURN_PRERENDER = prev


def test_glimmer_dynamic_swa_keep_contract() -> None:
    eng_src = open(os.path.join(ROOT, "engine", "src", "glimmer", "glimmer_engine.cpp"), encoding="utf-8").read()
    rt_src = open(os.path.join(ROOT, "engine", "src", "glimmer", "glimmer_runtime.cpp"), encoding="utf-8").read()
    for needle in (
        'env_int("HIVE_GLIMMER_SWA_KEEP_MAX", 0)',
        'env_int("HIVE_GLIMMER_SWA_KEEP_FREE_MB", 6144)',
        "effective_swa_keep_pages",
        "bool GlimmerEngine::reclaim_excess_swa()",
        "owner->unregister_seq(*this);",
        "register_seq(s);",
    ):
        assert needle in eng_src, f"missing dynamic SWA keep contract in glimmer_engine.cpp: {needle}"
    light_body = rt_src[rt_src.index("bool Runtime::reclaim_light_vram") :]
    assert "model_.eng().reclaim_excess_swa()" in light_body, "reclaim_light_vram must reclaim excess SWA pages first"
    idx_swa = light_body.index("reclaim_excess_swa()")
    idx_pfx = light_body.index("evict_one_vram_prefix()")
    assert idx_swa < idx_pfx, "excess SWA pages must be reclaimed before evicting VRAM prefix cache"
    reclaim_body = rt_src[rt_src.index("void Runtime::set_kv_reclaim") :]
    assert "reclaim_light_vram()" in reclaim_body, "set_kv_reclaim must delegate light reclaim first"
    hived_src = open(os.path.join(ROOT, "engine", "src", "hived.cpp"), encoding="utf-8").read()
    assert "rt_reclaim_light(rt)" in hived_src, "idle KV reclaim must attempt light reclaim before host eviction"
    assert "L.vram_bytes = rt_seq_vram_bytes<" in hived_src, "op:where must report real per-session VRAM bytes"


def test_hint_cache_date_clock_and_rag_query_distill() -> None:
    import hive_server as hs

    class _ClockTok:
        chat_template = "{{ strftime_now('%Y-%m-%d') }} {{ messages[0]['content'] }}"

    prev_tok = hs.TOK
    prev_enc = hs.ENC
    prev_env = os.environ.get("HIVE_GLIMMER_TEMPLATE_DATE")
    try:
        hc = hs.HintProbeCache()
        hs.TOK = _ClockTok()
        hs.ENC = None
        assert hc.usable() is False, "strftime_now templates stay out of HintProbeCache (handled by date-keyed TemplateCache)"

        # Glimmer adapter with HIVE_GLIMMER_TEMPLATE_DATE=0 omits current_date and unlocks HintProbeCache
        import families.glimmer as gl

        seen_kwargs: list[dict] = []

        class _FakeTok:
            chat_template = "{{ strftime_now('%Y-%m-%d') }}"

            def apply_chat_template(self, msgs, **kw):
                seen_kwargs.append(dict(kw))
                return "rendered"

        prev_gl_tok = gl.TOK
        try:
            gl.TOK = _FakeTok()
            hs.ENC = gl
            hs.TOK = gl.TOK

            os.environ["HIVE_GLIMMER_TEMPLATE_DATE"] = "1"
            assert gl.template_reads_clock() is True
            assert hc.usable() is False
            gl.encode_messages([{"role": "user", "content": "hi"}])
            assert "current_date" not in seen_kwargs[-1]

            os.environ["HIVE_GLIMMER_TEMPLATE_DATE"] = "0"
            assert gl.template_reads_clock() is False
            assert hc.usable() is True
            gl.encode_messages([{"role": "user", "content": "hi"}])
            assert seen_kwargs[-1].get("current_date") == ""
        finally:
            gl.TOK = prev_gl_tok
    finally:
        hs.TOK = prev_tok
        hs.ENC = prev_enc
        if prev_env is None:
            os.environ.pop("HIVE_GLIMMER_TEMPLATE_DATE", None)
        else:
            os.environ["HIVE_GLIMMER_TEMPLATE_DATE"] = prev_env

    # Superseded conversation head tracking
    cs = hs.ConvSessions()
    assert cs.note("room-x", "aaaa1111bbbb2222") is None
    assert cs.note("room-x", "cccc3333dddd4444") == "aaaa1111bbbb2222"
    assert cs.pop_key_all("room-x") == ["cccc3333dddd4444", "aaaa1111bbbb2222"]

    # RAG query distillation & CoT enrichment
    long_prompt = (
        "[Current time: 2026-12-23 14:00 KST]\n"
        "[\uc815\uae30\uc870\uc0ac: \uacfc\ud559 \ube0c\ub9ac\ud551]\n"
        "\ucd08\uc804\ub3c4\uccb4 \ub9c8\uc774\uc2a4\ub108 \ud6a8\uacfc\uc640 \ub7f0\ub358 \ubc29\uc815\uc2dd\uc758 \ubb3c\ub9ac\uc801 \uc6d0\ub9ac\ub294 \ubb34\uc5c7\uc778\uac00\uc694?\n"
        "\ucd9c\ub825 \ud615\uc2dd: \ub9c8\ud06c\ub2e4\uc6b4 \ud45c\uc640 \ubd88\ub9bf \uc911\uc2ec\uc73c\ub85c 3\uc904 \uc774\ub0b4\ub85c \uac04\uacb0\ud558\uac8c \uc791\uc131\ud558\uc138\uc694.\n"
        "\uc8fc\uc758 \uc0ac\ud56d: \ucd9c\ucc98\ub97c \ubc18\ub4dc\uc2dc \uba85\uc2dc\ud558\uace0 \ubd88\ud544\uc694\ud55c \uc11c\ub860\uc744 \uc0dd\ub7b5\ud558\uc138\uc694."
    )
    idx, q = hs._extract_rag_query([{"role": "user", "content": long_prompt}])
    assert idx == 0 and "\ub9c8\uc774\uc2a4\ub108 \ud6a8\uacfc" in q and "\ucd9c\ub825 \ud615\uc2dd" not in q and "[Current time" not in q
    enriched = hs._enrich_rag_query_from_cot(
        "\uadf8 \ud504\ub85c\ud1a0\ucf5c \ud45c\uc900 \ubc88\ud638\uc640 \ud575\uc2ec \ubcc0\uacbd\uc810\uc774 \ubb50\uc57c?",
        " to=self<|message|>The user is asking about 'RFC 9114' HTTP/3 QUIC transport framing.",
    )
    assert "RFC 9114" in enriched


def test_parallel_prose_and_deepconf_sse() -> None:
    import asyncio
    import json
    import hive_server as hs

    assert hs._parse_skeleton_sections("SINGLE") == []
    secs = hs._parse_skeleton_sections(
        "1. Architecture Overview\n2. Memory Bandwidth Limits\n3. **Parallel Execution**\n4. Summary\n",
        max_sections=3,
    )
    assert secs == ["Architecture Overview", "Memory Bandwidth Limits", "Parallel Execution"]

    resp = {
        "id": "chatcmpl-test",
        "created": 123456,
        "model": "glimmer",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello parallel"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        "parallel_prose": {"sections": 3, "e2e_tok_s": 325.0},
    }
    sr = hs._json_completion_to_sse(resp)

    async def _collect():
        chunks = []
        async for ch in sr.body_iterator:
            chunks.append(ch.decode() if isinstance(ch, bytes) else ch)
        return "".join(chunks)

    raw = asyncio.run(_collect())
    assert "data: [DONE]" in raw
    lines = [ln[6:] for ln in raw.splitlines() if ln.startswith("data: ") and ln != "data: [DONE]"]
    objs = [json.loads(ln) for ln in lines]
    assert objs[0]["choices"][0]["delta"]["role"] == "assistant"
    assert objs[1]["choices"][0]["delta"]["content"] == "Hello parallel"
    assert objs[-1]["choices"][0]["finish_reason"] == "stop"
    assert objs[-1]["parallel_prose"]["sections"] == 3


if __name__ == "__main__":
    test_effort_mapping()
    test_parse_channels_and_tools()
    test_image_preprocess()
    test_encode_messages_contract()
    test_streaming_think_end_tool_recipient()
    test_streaming_no_tag_leaks()
    test_launcher_dry_run()
    test_template_cache_glimmer_parity()
    test_glimmer_rewinds_prerender_and_lead_only()
    test_glimmer_dynamic_swa_keep_contract()
    test_hint_cache_date_clock_and_rag_query_distill()
    test_parallel_prose_and_deepconf_sse()
    print("test_glimmer_cpu: PASS")
