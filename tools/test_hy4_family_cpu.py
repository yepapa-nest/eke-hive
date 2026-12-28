#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Tencent Hy4 Flash family CPU tests (server/families/hy4.py, server/hive_server.py, config/hy4.env, scripts/).

No GPU, no model weights, and no torch required:
- structural token suffix detection (':opensource' and unsuffixed '')
- effort_from_request across OpenAI / Anthropic / chat_template_kwargs variants
- encode_messages with Jinja2 template rendering, tool carrier handling, history tool_calls safety, and multimodal parts
- parse_message_from_completion_text and parse_tool_calls (wrapped & bare tool calls, schema coercion, non-finite JSON)
- smart_resize, image_token_count, row-major patchify, BF16 RNE encoding, image_part_patches, and prepare_inputs
- hive_server.py integration (ADAPTER_FAMILIES, think_token_ids, _prepare_adapter, VisibleStop, StageText, defaults)
- scripts/hive-start.sh dry-run auto-detection without /out/engram
"""
from __future__ import annotations

import asyncio
import base64
import copy
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from jinja2 import Environment
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from families import hy4  # noqa: E402

fails = 0


def ok(cond: bool, what: str) -> None:
    global fails
    fails += not cond
    print(f"{'ok  ' if cond else 'FAIL'} {what}")


def _strict_json(s: str):
    return json.loads(s, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def _png_bytes(width: int, height: int, rgb: tuple[int, int, int] | np.ndarray) -> bytes:
    if isinstance(rgb, np.ndarray):
        img = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    else:
        img = Image.new("RGB", (width, height), color=rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _png_data_url(width: int, height: int, rgb: tuple[int, int, int] | np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(_png_bytes(width, height, rgb)).decode("ascii")


def _bf16_bytes_to_f32(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


# Minimal Jinja2 chat template matching the Hy4 chat_template.jinja control flow and markers.
_HY4_JINJA_TPL = """\
{%- set hy_start = '<\uff5chy_start' ~ sfx ~ '\uff5c>' -%}
{%- set hy_mid = '<\uff5chy_middle' ~ sfx ~ '\uff5c>' -%}
{%- set hy_end = '<\uff5chy_end' ~ sfx ~ '\uff5c>' -%}
{%- set img_s = '<\uff5chy_image\u2581start' ~ sfx ~ '\uff5c>' -%}
{%- set img_p = '<\uff5chy_image\u2581pad' ~ sfx ~ '\uff5c>' -%}
{%- set img_e = '<\uff5chy_image\u2581end' ~ sfx ~ '\uff5c>' -%}
{%- set vid_s = '<\uff5chy_video\u2581start' ~ sfx ~ '\uff5c>' -%}
{%- set vid_p = '<\uff5chy_video\u2581pad' ~ sfx ~ '\uff5c>' -%}
{%- set vid_e = '<\uff5chy_video\u2581end' ~ sfx ~ '\uff5c>' -%}
{%- set think_s = '<think' ~ sfx ~ '>' -%}
{%- set think_e = '</think' ~ sfx ~ '>' -%}
{%- set tcs_s = '<tool_calls' ~ sfx ~ '>' -%}
{%- set tcs_e = '</tool_calls' ~ sfx ~ '>' -%}
{%- set tc_s = '<tool_call' ~ sfx ~ '>' -%}
{%- set tc_e = '</tool_call' ~ sfx ~ '>' -%}
{%- set ak_s = '<arg_key' ~ sfx ~ '>' -%}
{%- set ak_e = '</arg_key' ~ sfx ~ '>' -%}
{%- set av_s = '<arg_value' ~ sfx ~ '>' -%}
{%- set av_e = '</arg_value' ~ sfx ~ '>' -%}
{%- set tr_s = '<tool_response' ~ sfx ~ '>' -%}
{%- set tr_e = '</tool_response' ~ sfx ~ '>' -%}
{%- set rmode = '<\uff5creasoning_mode' ~ sfx ~ '\uff5c>' -%}
{%- if reasoning_effort not in ['no_think', 'high'] -%}
    {{- raise_exception('bad reasoning_effort: ' ~ (reasoning_effort | string)) -}}
{%- endif -%}
{%- set has_sys = messages and messages[0]['role'] == 'system' -%}
{%- if not has_sys -%}
    {{- hy_start ~ 'system' ~ hy_mid -}}
    {%- if tools -%}{{- '<tools>' ~ (tools | tojson) ~ '</tools>' -}}{%- endif -%}
    {{- rmode ~ 'reasoning_effort:' ~ reasoning_effort ~ hy_end -}}
{%- endif -%}
{%- for m in messages -%}
    {%- if m['role'] == 'system' -%}
        {{- hy_start ~ 'system' ~ hy_mid -}}
        {%- if loop.first -%}
            {%- if tools -%}{{- '<tools>' ~ (tools | tojson) ~ '</tools>\n\n' -}}{%- endif -%}
            {{- m['content'] ~ rmode ~ 'reasoning_effort:' ~ reasoning_effort -}}
        {%- else -%}
            {{- m['content'] -}}
        {%- endif -%}
        {{- hy_end -}}
    {%- elif m['role'] == 'user' -%}
        {{- hy_start ~ 'user' ~ hy_mid -}}
        {%- if m['content'] is string -%}
            {{- m['content'] -}}
        {%- else -%}
            {%- for item in m['content'] -%}
                {%- if item['type'] == 'text' -%}{{- item['text'] -}}
                {%- elif item['type'] == 'image' -%}{{- img_s ~ img_p ~ img_e -}}
                {%- elif item['type'] == 'video' -%}{{- vid_s ~ vid_p ~ vid_e -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {{- hy_end -}}
    {%- elif m['role'] == 'assistant' -%}
        {{- hy_start ~ 'assistant' ~ hy_mid ~ think_s ~ think_e ~ (m['content'] or '') -}}
        {%- if m['tool_calls'] is defined and m['tool_calls'] -%}
            {{- tcs_s -}}
            {%- for tc in m['tool_calls'] -%}
                {%- set fn = tc['function'] if 'function' in tc else tc -%}
                {{- tc_s ~ fn['name'] -}}
                {%- for k, v in fn['arguments'].items() -%}
                    {{- ak_s ~ k ~ ak_e ~ av_s ~ (v if v is string else (v | tojson)) ~ av_e -}}
                {%- endfor -%}
                {{- tc_e -}}
            {%- endfor -%}
            {{- tcs_e -}}
        {%- endif -%}
        {{- hy_end -}}
    {%- elif m['role'] == 'tool' -%}
        {{- hy_start ~ 'tool' ~ hy_mid ~ tr_s ~ (m['content'] or '') ~ tr_e ~ hy_end -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {%- if reasoning_effort == 'no_think' -%}
        {{- hy_start ~ 'assistant' ~ hy_mid ~ think_s ~ think_e -}}
    {%- else -%}
        {{- hy_start ~ 'assistant' ~ hy_mid ~ think_s -}}
    {%- endif -%}
{%- endif -%}
"""


class FakeAddedToken:
    def __init__(self, content: str, special: bool = True):
        self.content = content
        self.special = special
        self.lstrip = False
        self.rstrip = False


class FakeHy4Tok:
    """Mock tokenizer supporting vocab lookup, Jinja2 chat template, offsets, and single-token structural markers."""

    def __init__(self, sfx: str = ":opensource"):
        self.sfx = sfx
        self.calls: list[tuple[list[dict], dict]] = []
        self.eos_token_id = 120025
        self.eos_token = f"<\uff5chy_end{sfx}\uff5c>"
        self.unk_token_id = 0
        self.unk_token = "<unk>"
        self.special: dict[str, int] = {
            f"<\uff5chy_start{sfx}\uff5c>": 120023,
            f"<\uff5chy_middle{sfx}\uff5c>": 120024,
            f"<\uff5chy_end{sfx}\uff5c>": 120025,
            f"<think{sfx}>": 120026,
            f"</think{sfx}>": 120027,
            f"<tool_calls{sfx}>": 120028,
            f"</tool_calls{sfx}>": 120029,
            f"<tool_call{sfx}>": 120030,
            f"</tool_call{sfx}>": 120031,
            f"<arg_key{sfx}>": 120032,
            f"</arg_key{sfx}>": 120033,
            f"<arg_value{sfx}>": 120034,
            f"</arg_value{sfx}>": 120035,
            f"<tool_response{sfx}>": 120036,
            f"</tool_response{sfx}>": 120037,
            f"<\uff5creasoning_mode{sfx}\uff5c>": 120038,
            f"<\uff5chy_image\u2581start{sfx}\uff5c>": 120118,
            f"<\uff5chy_image\u2581end{sfx}\uff5c>": 120119,
            f"<\uff5chy_image\u2581pad{sfx}\uff5c>": 120120,
            f"<\uff5chy_video\u2581start{sfx}\uff5c>": 120122,
            f"<\uff5chy_video\u2581end{sfx}\uff5c>": 120123,
            f"<\uff5chy_video\u2581pad{sfx}\uff5c>": 120124,
        }
        self.rev = {v: k for k, v in self.special.items()}
        self.added_tokens_decoder = {v: FakeAddedToken(k, special=True) for k, v in self.special.items()}
        env = Environment()

        def _raise_exc(msg):
            raise ValueError(msg)

        env.globals["raise_exception"] = _raise_exc
        self._tpl = env.from_string(_HY4_JINJA_TPL)
        self._sorted_special = sorted(self.special.items(), key=lambda kv: -len(kv[0]))

    def get_vocab(self) -> dict[str, int]:
        return dict(self.special)

    def convert_ids_to_tokens(self, i: int):
        return self.rev.get(i)

    def convert_tokens_to_ids(self, t: str):
        return self.special.get(t, self.unk_token_id)

    def decode(self, ids: list[int], skip_special_tokens: bool = False, **_) -> str:
        if skip_special_tokens:
            return "".join("" if i in self.rev else chr(i) for i in ids)
        return "".join(self.rev[i] if i in self.rev else chr(i) for i in ids)

    def _tokenize_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids: list[int] = []
        offs: list[tuple[int, int]] = []
        i = 0
        while i < len(text):
            for s, tid in self._sorted_special:
                if text.startswith(s, i):
                    ids.append(tid)
                    offs.append((i, i + len(s)))
                    i += len(s)
                    break
            else:
                ids.append(ord(text[i]))
                offs.append((i, i + 1))
                i += 1
        return ids, offs

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids, _ = self._tokenize_with_offsets(text)
        return ids

    def __call__(self, text: str, add_special_tokens: bool = True, return_offsets_mapping: bool = False):
        ids, offs = self._tokenize_with_offsets(text)
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out

    def apply_chat_template(self, msgs: list[dict], **kw) -> str:
        self.calls.append((msgs, kw))
        return self._tpl.render(
            messages=msgs,
            sfx=self.sfx,
            tools=kw.get("tools"),
            add_generation_prompt=kw.get("add_generation_prompt", False),
            reasoning_effort=kw.get("reasoning_effort", "high"),
        )


# ---- 1. Suffix detection, init(), generation_config.json, and processor_config.json ----
cfg_hy4 = {
    "model_type": "hy_v4_flash",
    "image_start_token_id": 120118,
    "image_end_token_id": 120119,
    "image_token_id": 120120,
    "video_start_token_id": 120122,
    "video_end_token_id": 120123,
    "video_token_id": 120124,
    "spatial_merge_size": 2,
    "text_config": {"eos_token_id": 120025},
    "vision_config": {"patch_size": 16, "spatial_merge_size": 2},
}

tok_os = FakeHy4Tok(":opensource")
with tempfile.TemporaryDirectory() as d:
    Path(d, "generation_config.json").write_text(json.dumps({
        "bos_token_id": 120000, "eos_token_id": 120025, "temperature": 0.9, "top_p": 1, "top_k": -1,
    }))
    Path(d, "processor_config.json").write_text(json.dumps({
        "image_processor": {
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "patch_size": 16,
            "merge_size": 2,
            "min_pixels": 4096,
            "max_pixels": 4194304,
            "size": {"shortest_edge": 4096, "longest_edge": 4194304},
        }
    }))
    hy4.init(tok_os, cfg_hy4, d)

ok(hy4.FAMILY == "hy_v4_flash", f"FAMILY == {hy4.FAMILY!r}")
ok(hy4.TOKEN_SUFFIX == ":opensource", f"detected suffix ':opensource' (got {hy4.TOKEN_SUFFIX!r})")
ok(hy4.THINK_START == "<think:opensource>" and hy4.THINK_END == "</think:opensource>", "suffixed think tags")
ok(hy4.TOOL_CALLS_START == "<tool_calls:opensource>" and hy4.TOOL_CALLS_END == "</tool_calls:opensource>", "suffixed tool_calls tags")
ok(hy4.TOOL_START == "<tool_calls:opensource>", "TOOL_START matches TOOL_CALLS_START")
ok(hy4.TOOL_CALL_START == "<tool_call:opensource>" and hy4.TOOL_CALL_END == "</tool_call:opensource>", "suffixed tool_call tags")
ok(hy4.ARG_KEY_START == "<arg_key:opensource>" and hy4.ARG_KEY_END == "</arg_key:opensource>", "suffixed arg_key tags")
ok(hy4.ARG_VAL_START == "<arg_value:opensource>" and hy4.ARG_VAL_END == "</arg_value:opensource>", "suffixed arg_value tags")
ok(hy4.IMAGE_PAD == "<\uff5chy_image\u2581pad:opensource\uff5c>", f"IMAGE_PAD={hy4.IMAGE_PAD!r}")
ok(hy4.IMAGE_START == "<\uff5chy_image\u2581start:opensource\uff5c>" and hy4.IMAGE_END == "<\uff5chy_image\u2581end:opensource\uff5c>", "IMAGE_START/END")
ok(hy4.VIDEO_PAD == "<\uff5chy_video\u2581pad:opensource\uff5c>", f"VIDEO_PAD={hy4.VIDEO_PAD!r}")
ok(hy4.STOP_IDS == [120025] and hy4.EOS_TEXTS == ["<\uff5chy_end:opensource\uff5c>"], f"stop ids {hy4.STOP_IDS} eos {hy4.EOS_TEXTS}")
ok(hy4.defaults() == {"temperature": 0.6, "top_p": 0.95, "top_k": 20}, f"defaults {hy4.defaults()}")
os.environ["HIVE_HY4_SAMPLING"] = "model"
ok(hy4.defaults() == {"temperature": 0.9, "top_p": 1.0}, f"model defaults {hy4.defaults()}")
del os.environ["HIVE_HY4_SAMPLING"]
ok(hy4.nothink_mode() == "no_think", f"nothink_mode {hy4.nothink_mode()!r}")

# Unsuffixed vocab + fallback image pad when tokenizer lacks id mapping.
tok_plain = FakeHy4Tok("")
hy4.init(tok_plain, {"text_config": {"eos_token_id": 120025}})
ok(hy4.TOKEN_SUFFIX == "", "unsuffixed vocab -> empty suffix")
ok(hy4.THINK_START == "<think>" and hy4.THINK_END == "</think>", "unsuffixed think tags")
ok(hy4.TOOL_CALLS_START == "<tool_calls>" and hy4.TOOL_CALL_START == "<tool_call>", "unsuffixed tool tags")
ok(hy4.IMAGE_PAD == "<\uff5chy_image\u2581pad\uff5c>", "unsuffixed IMAGE_PAD")
ok(hy4.STOP_IDS == [120025], "stop id fallback to text_config.eos_token_id")


class MinimalTok:
    eos_token_id = 42
    eos_token = "<eos>"

    def get_vocab(self):
        return {"<think:v2>": 1}

    def convert_ids_to_tokens(self, i):
        return "<eos>" if i == 42 else None


hy4.init(MinimalTok(), {})
ok(hy4.TOKEN_SUFFIX == ":v2" and hy4.IMAGE_PAD == "<\uff5chy_image\u2581pad:v2\uff5c>", "fallback IMAGE_PAD uses detected suffix")
ok(hy4.STOP_IDS == [42] and hy4.EOS_TEXTS == ["<eos>"], "fallback stop id uses tok.eos_token_id")

# Re-init with :opensource tokenizer for the rest of the tests.
hy4.init(tok_os, cfg_hy4)


# ---- 2. effort_from_request ----
for body, want in [
    ({}, ("thinking", "high")),
    ({"reasoning_effort": "high"}, ("thinking", "high")),
    ({"reasoning_effort": "low"}, ("thinking", "high")),
    ({"reasoning_effort": "medium"}, ("thinking", "high")),
    ({"reasoning_effort": "xhigh"}, ("thinking", "high")),
    ({"reasoning_effort": "max"}, ("thinking", "high")),
    ({"reasoning_effort": 75}, ("thinking", "high")),
    ({"reasoning_effort": True}, ("thinking", "high")),
    ({"reasoning_effort": "none"}, ("chat", "no_think")),
    ({"reasoning_effort": "minimal"}, ("chat", "no_think")),
    ({"reasoning_effort": "no_think"}, ("chat", "no_think")),
    ({"reasoning_effort": "off"}, ("chat", "no_think")),
    ({"reasoning_effort": "disabled"}, ("chat", "no_think")),
    ({"reasoning_effort": "NO_THINK"}, ("chat", "no_think")),
    ({"chat_template_kwargs": {"enable_thinking": False}}, ("chat", "no_think")),
    ({"chat_template_kwargs": {"thinking": False}}, ("chat", "no_think")),
    ({"chat_template_kwargs": {"reasoning_effort": "no_think"}}, ("chat", "no_think")),
    ({"chat_template_kwargs": {"enable_thinking": True}}, ("thinking", "high")),
    ({"enable_thinking": False}, ("chat", "no_think")),
    ({"thinking": False}, ("chat", "no_think")),
    ({"thinking": {"type": "disabled"}}, ("chat", "no_think")),
    ({"thinking": {"type": "enabled", "budget_tokens": 4096}}, ("thinking", "high")),
    ({"reasoning": {"effort": "none"}}, ("chat", "no_think")),
    ({"reasoning": {"effort": "minimal"}}, ("chat", "no_think")),
    ({"reasoning": {"effort": "high"}}, ("thinking", "high")),
]:
    got = hy4.effort_from_request(body)
    ok(got == want, f"effort_from_request({body}) -> {got}" + ("" if got == want else f" (want {want})"))

saved_hy4_def_eff = os.environ.get("HIVE_HY4_DEFAULT_EFFORT")
try:
    os.environ["HIVE_HY4_DEFAULT_EFFORT"] = "no_think"
    ok(hy4.effort_from_request({}) == ("chat", "no_think"), "HIVE_HY4_DEFAULT_EFFORT=no_think maps empty request to no_think")
    ok(hy4.effort_from_request({"reasoning_effort": "high"}) == ("thinking", "high"),
       "explicit reasoning_effort overrides HIVE_HY4_DEFAULT_EFFORT")
    ok(hy4.effort_from_request({"thinking": {"type": "enabled", "budget_tokens": 2048}}) == ("thinking", "high"),
       "explicit thinking.enabled overrides HIVE_HY4_DEFAULT_EFFORT")
finally:
    if saved_hy4_def_eff is None:
        os.environ.pop("HIVE_HY4_DEFAULT_EFFORT", None)
    else:
        os.environ["HIVE_HY4_DEFAULT_EFFORT"] = saved_hy4_def_eff


# ---- 3. encode_messages ----
TOOLS = [{
    "type": "function",
    "function": {
        "name": "job_wait",
        "parameters": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "code": {"type": ["string", "null"]},
                "timeout_seconds": {"type": "number"},
                "retries": {"type": "integer"},
                "flag": {"type": "boolean"},
                "ids": {"type": "array"},
                "meta": {"type": "object"},
                "alias_int": {"type": "int64"},
                "alias_float": {"type": "float"},
                "alias_bool": {"type": "bool"},
                "alias_str": {"type": "str"},
                "alias_list": {"type": "list"},
                "alias_dict": {"type": "dict"},
            },
        },
    },
}]

p_think = hy4.encode_messages(
    [{"role": "system", "content": "", "tools": TOOLS}, {"role": "user", "content": "hi"}],
    thinking_mode="thinking",
    reasoning_effort="high",
)
msgs_last, kw_last = tok_os.calls[-1]
ok(kw_last["reasoning_effort"] == "high" and kw_last["tools"] == TOOLS and msgs_last[0]["role"] == "user",
   "thinking encode: reasoning_effort='high', tools forwarded, empty carrier dropped")
ok(p_think.endswith("<think:opensource>") and "reasoning_effort:high" in p_think, "thinking prompt ends with <think:opensource>")

p_chat = hy4.encode_messages(
    [{"role": "system", "content": "Be brief.", "tools": TOOLS}, {"role": "user", "content": "hi"}],
    thinking_mode="chat",
    reasoning_effort="no_think",
)
msgs_last, kw_last = tok_os.calls[-1]
ok(kw_last["reasoning_effort"] == "no_think" and msgs_last[0]["role"] == "system" and msgs_last[0]["content"] == "Be brief.",
   "chat encode: non-empty system kept, reasoning_effort='no_think'")
ok(p_chat.endswith("<think:opensource></think:opensource>") and "reasoning_effort:no_think" in p_chat,
   "chat prompt ends with empty think tags")

# History tool_calls normalization without mutating caller messages.
_MISSING = object()
for bad in ("null", "[1,2]", '"x"', "3", "{oops", "", None, [1, 2], 7, _MISSING):
    fn = {"name": "f"} if bad is _MISSING else {"name": "f", "arguments": bad}
    sent = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": fn},
                {"id": "c2", "type": "function", "function": {"name": "g", "arguments": '{"k": [1, {"z": null}]}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "r"},
    ]
    before = copy.deepcopy(sent)
    prompt_hist = hy4.encode_messages(sent, thinking_mode="thinking")
    got_tcs = tok_os.calls[-1][0][1]["tool_calls"]
    ok(
        got_tcs[0]["function"] == {"name": "f", "arguments": {}}
        and got_tcs[1]["function"]["arguments"] == {"k": [1, {"z": None}]}
        and sent == before
        and "<tool_call:opensource>f</tool_call:opensource>" in prompt_hist,
        f"history tool_calls bad arguments {'(missing)' if bad is _MISSING else repr(bad)} normalized safely",
    )

# Multimodal content normalization.
img_url = _png_data_url(64, 64, (255, 0, 0))
mm_msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_url}}, {"type": "text", "text": "describe"}]}]
mm_before = copy.deepcopy(mm_msgs)
try:
    hy4.encode_messages(mm_msgs, thinking_mode="chat", return_multi_modal_data=False)
    ok(False, "multimodal message without return_multi_modal_data rejected")
except ValueError:
    ok(True, "multimodal message without return_multi_modal_data rejected")
p_mm, mm_data = hy4.encode_messages(mm_msgs, thinking_mode="chat", return_multi_modal_data=True)
ok(mm_msgs == mm_before, "multimodal caller messages untouched")
ok(len(mm_data["images"]) == 1 and p_mm.count(hy4.IMAGE_PAD) == 1 and f"{hy4.IMAGE_START}{hy4.IMAGE_PAD}{hy4.IMAGE_END}" in p_mm,
   "multimodal prompt has single image placeholder wrapped in start/end")


# ---- 4. Completion & tool-call parsing ----
m = hy4.parse_message_from_completion_text(
    "step 1\nstep 2</think:opensource>Final answer.<\uff5chy_end:opensource\uff5c>",
    thinking_mode="thinking",
)
ok(m == {"content": "Final answer.", "reasoning_content": "step 1\nstep 2"}, f"thinking + content split: {m}")

m_lead = hy4.parse_message_from_completion_text(
    "<think:opensource>with start tag</think:opensource>Answer.",
    thinking_mode="thinking",
)
ok(m_lead == {"content": "Answer.", "reasoning_content": "with start tag"}, f"optional leading THINK_START stripped: {m_lead}")

m_trunc = hy4.parse_message_from_completion_text("still thinking...", thinking_mode="thinking")
ok(m_trunc == {"reasoning_content": "still thinking...", "content": ""}, f"truncated thinking: {m_trunc}")

m_chat = hy4.parse_message_from_completion_text("Direct reply.<\uff5chy_end:opensource\uff5c>", thinking_mode="chat")
ok(m_chat == {"content": "Direct reply."}, f"no_think direct reply: {m_chat}")

# Wrapped <tool_calls:opensource> with multi-tool calls + reasoning + content.
wrapped_out = (
    "checking</think:opensource>Sure.\n"
    "<tool_calls:opensource>"
    "<tool_call:opensource>job_wait"
    "<arg_key:opensource>job_id</arg_key:opensource><arg_value:opensource>3e382151</arg_value:opensource>"
    "<arg_key:opensource>code</arg_key:opensource><arg_value:opensource>0123</arg_value:opensource>"
    "<arg_key:opensource>timeout_seconds</arg_key:opensource><arg_value:opensource>600</arg_value:opensource>"
    "<arg_key:opensource>retries</arg_key:opensource><arg_value:opensource>3</arg_value:opensource>"
    "<arg_key:opensource>flag</arg_key:opensource><arg_value:opensource>true</arg_value:opensource>"
    "<arg_key:opensource>ids</arg_key:opensource><arg_value:opensource>[\"a\", 1]</arg_value:opensource>"
    "<arg_key:opensource>meta</arg_key:opensource><arg_value:opensource>{\"k\": 2}</arg_value:opensource>"
    "</tool_call:opensource>"
    "<tool_call:opensource>ping</tool_call:opensource>"
    "</tool_calls:opensource><\uff5chy_end:opensource\uff5c>"
)
m_tc = hy4.parse_message_from_completion_text(wrapped_out, thinking_mode="thinking", tools=TOOLS)
ok(m_tc.get("reasoning_content") == "checking" and m_tc.get("content") == "Sure.", "wrapped tool calls: reasoning & content")
ok(len(m_tc.get("tool_calls", [])) == 2, f"wrapped tool calls count: {len(m_tc.get('tool_calls', []))}")
args0 = _strict_json(m_tc["tool_calls"][0]["function"]["arguments"])
ok(
    args0 == {
        "job_id": "3e382151",
        "code": "0123",
        "timeout_seconds": 600,
        "retries": 3,
        "flag": True,
        "ids": ["a", 1],
        "meta": {"k": 2},
    }
    and isinstance(args0["job_id"], str)
    and isinstance(args0["code"], str)
    and isinstance(args0["flag"], bool),
    f"schema-aware coercion: {args0}",
)
ok(m_tc["tool_calls"][1]["function"] == {"name": "ping", "arguments": "{}"}, "zero-arg second tool call")

# Bare <tool_call:opensource> without outer <tool_calls:opensource> wrapper.
bare_out = (
    "Checking now."
    "<tool_call:opensource>job_wait"
    "<arg_key:opensource>job_id</arg_key:opensource><arg_value:opensource>true</arg_value:opensource>"
    "<arg_key:opensource>code</arg_key:opensource><arg_value:opensource>null</arg_value:opensource>"
    "</tool_call:opensource>"
)
m_bare = hy4.parse_message_from_completion_text(bare_out, thinking_mode="chat", tools=TOOLS)
args_bare = _strict_json(m_bare["tool_calls"][0]["function"]["arguments"])
ok(m_bare["content"] == "Checking now." and args_bare == {"job_id": "true", "code": None},
   f"bare tool_call recovered, string keeps 'true', nullable string parses 'null': {args_bare}")

# Type aliases & non-finite JSON rejection.
alias_xml = (
    "<tool_call:opensource>job_wait"
    "<arg_key:opensource>alias_int</arg_key:opensource><arg_value:opensource>42</arg_value:opensource>"
    "<arg_key:opensource>alias_float</arg_key:opensource><arg_value:opensource>3.5</arg_value:opensource>"
    "<arg_key:opensource>alias_bool</arg_key:opensource><arg_value:opensource>False</arg_value:opensource>"
    "<arg_key:opensource>alias_str</arg_key:opensource><arg_value:opensource>12345</arg_value:opensource>"
    "<arg_key:opensource>alias_list</arg_key:opensource><arg_value:opensource>[1, 2]</arg_value:opensource>"
    "<arg_key:opensource>alias_dict</arg_key:opensource><arg_value:opensource>{\"a\": true}</arg_value:opensource>"
    "<arg_key:opensource>timeout_seconds</arg_key:opensource><arg_value:opensource>1e999</arg_value:opensource>"
    "</tool_call:opensource>"
)
args_alias = _strict_json(hy4.parse_tool_calls(alias_xml, TOOLS)[0]["function"]["arguments"])
ok(
    args_alias == {
        "alias_int": 42,
        "alias_float": 3.5,
        "alias_bool": False,
        "alias_str": "12345",
        "alias_list": [1, 2],
        "alias_dict": {"a": True},
        "timeout_seconds": "1e999",
    },
    f"type aliases & overflow safety: {args_alias}",
)

for bad_val in ("NaN", "Infinity", "-Infinity", "1e999", "3e382151", "[1, Infinity]", "[1, 1e999]"):
    xml = f"<tool_call:opensource>f<arg_key:opensource>x</arg_key:opensource><arg_value:opensource>{bad_val}</arg_value:opensource></tool_call:opensource>"
    got = _strict_json(hy4.parse_tool_calls(xml, None)[0]["function"]["arguments"])
    ok(got == {"x": bad_val}, f"non-finite / untyped overflow kept as string: {bad_val!r} -> {got}")

# ---- 5. Image preprocessing & prepare_inputs ----
ok(hy4.smart_resize(64, 96) == (64, 96), "smart_resize exact multiples of 32")
ok(hy4.smart_resize(360, 640) == (352, 640), f"smart_resize 360x640 -> {hy4.smart_resize(360, 640)}")
h_big, w_big = hy4.smart_resize(4000, 6000)
ok(h_big % 32 == 0 and w_big % 32 == 0 and h_big * w_big <= 4194304, f"smart_resize 4000x6000 -> {h_big}x{w_big}")
h_small, w_small = hy4.smart_resize(16, 16)
ok(h_small % 32 == 0 and w_small % 32 == 0 and h_small * w_small >= 4096, f"smart_resize 16x16 -> {h_small}x{w_small}")
for bad_args in ((0, 64), (10, 3000), (64, 64, 32, 8192, 4096)):
    try:
        hy4.smart_resize(*bad_args)
        ok(False, f"smart_resize{bad_args} rejected")
    except ValueError:
        ok(True, f"smart_resize{bad_args} rejected")

# image_token_count: (gh // 2) * (gw // 2 + 1)
for gh, gw, want_n in [(2, 2, 2), (4, 6, 8), (6, 8, 15), (16, 16, 72)]:
    got_n = hy4.image_token_count(gh, gw)
    ok(got_n == want_n, f"image_token_count({gh}, {gw}) == {got_n} (want {want_n})")

# Row-major patchify layout verification.
H, W = 64, 96
arr = np.arange(3 * H * W, dtype=np.float32).reshape(3, H, W)
patches, gh, gw = hy4.patchify(arr, 16)
ok(patches.shape == (24, 768) and (gh, gw) == (4, 6), f"patchify 64x96 -> {patches.shape}, grid {(gh, gw)}")
py, px = 2, 4
want_patch = arr[:, py * 16:(py + 1) * 16, px * 16:(px + 1) * 16].reshape(-1)
ok(np.array_equal(patches[py * gw + px], want_patch), "patchify row-major order (py * gw + px, C, 16, 16)")

# BF16 RNE conversion verification (exact values, ties to even, inf, NaN).
test_u32 = np.array([0x3F800000, 0x3F808000, 0x3F818000, 0x3F808001, 0xBF800000, 0x7F800000, 0xFF800000, 0x7FC00001], dtype=np.uint32)
bf_u16 = np.frombuffer(hy4._bf16_bytes(test_u32.view(np.float32)), dtype=np.uint16)
ok(
    list(bf_u16[:7]) == [0x3F80, 0x3F80, 0x3F82, 0x3F81, 0xBF80, 0x7F80, 0xFF80] and (int(bf_u16[7]) & 0x7FC0) == 0x7FC0,
    f"bf16 RNE conversion: {[hex(int(x)) for x in bf_u16]}",
)

# image_part_patches normalization (mean=0.5, std=0.5): R=0 -> -1.0, G=255 -> +1.0, B=128 -> ~0.0039
raw_img = _png_bytes(96, 64, (0, 255, 128))
raw_patches, gh, gw = hy4.image_part_patches(raw_img)
ok((gh, gw) == (4, 6) and len(raw_patches) == 24 * 768 * 2, f"image_part_patches 96x64 -> grid {(gh, gw)}, {len(raw_patches)} bytes")
vals = _bf16_bytes_to_f32(raw_patches).reshape(24, 3, 16, 16)
ok(np.allclose(vals[:, 0], -1.0, atol=1e-3) and np.allclose(vals[:, 1], 1.0, atol=1e-3) and np.allclose(vals[:, 2], (128 / 255.0 - 0.5) / 0.5, atol=1e-2),
   "image_part_patches normalization with mean=0.5, std=0.5")

# Undecodable image error message.
try:
    hy4.image_part_patches(b"not-an-image")
    ok(False, "undecodable image rejected")
except ValueError as e:
    ok("12 bytes" in str(e), f"undecodable image error message: {e}")

# prepare_inputs with 2 images (different shapes) + Anthropic source style.
img1_url = _png_data_url(96, 64, (255, 255, 255))  # 64x96 -> gh=4, gw=6 -> n=8
img2_b64 = base64.b64encode(_png_bytes(64, 64, (0, 0, 0))).decode("ascii")  # 64x64 -> gh=4, gw=4 -> n=6
media2 = [
    {"type": "image_url", "image_url": {"url": img1_url}},
    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img2_b64}},
]
prompt2, mm2 = hy4.encode_messages(
    [{"role": "user", "content": [media2[0], {"type": "text", "text": " vs "}, media2[1]]}],
    thinking_mode="chat",
    return_multi_modal_data=True,
)
ids2, metas2, blob2 = hy4.prepare_inputs(prompt2, mm2["images"], tok_os)
pad_id = tok_os.convert_tokens_to_ids(hy4.IMAGE_PAD)
ok(len(metas2) == 2, f"prepare_inputs produced {len(metas2)} metas")
ok(
    metas2[0]["n_vit_h"] == 4 and metas2[0]["n_vit_w"] == 6 and len(metas2[0]["types"]) == 8
    and metas2[1]["n_vit_h"] == 4 and metas2[1]["n_vit_w"] == 4 and len(metas2[1]["types"]) == 6,
    f"prepare_inputs grid & token counts: {[(m['n_vit_h'], m['n_vit_w'], len(m['types'])) for m in metas2]}",
)
ok(
    all(ids2[metas2[0]["start"] + j] == pad_id for j in range(8))
    and all(ids2[metas2[1]["start"] + j] == pad_id for j in range(6))
    and len(blob2) == metas2[0]["nbytes"] + metas2[1]["nbytes"],
    "prepare_inputs spans align with IMAGE_PAD ids and blob sizes",
)

try:
    hy4.prepare_inputs(prompt2, [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA=="}}], tok_os)
    ok(False, "video part rejected cleanly")
except ValueError:
    ok(True, "video part rejected cleanly")


# Every value that changes pixels must participate in the image-cache identity.
saved_rescale = hy4._RESCALE_FACTOR
try:
    cache_key = hy4.image_cache_key()
    hy4._RESCALE_FACTOR = saved_rescale * 0.5
    ok(hy4.image_cache_key() != cache_key, "image cache key includes rescale factor")
finally:
    hy4._RESCALE_FACTOR = saved_rescale

# ---- 6. hive_server.py integration ----
spec = importlib.util.spec_from_file_location("hive_server_under_test", ROOT / "server/hive_server.py")
srv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(srv)

ok(srv.ADAPTER_FAMILIES.get("hy_v4_flash") == "hy4", f"ADAPTER_FAMILIES['hy_v4_flash'] == {srv.ADAPTER_FAMILIES.get('hy_v4_flash')!r}")

saved_srv = (srv.FAMILY, srv.ENC, srv.TOK, srv.DSML_START, srv.STOP_IDS, srv.EOS_TEXTS, srv._THINK_IDS)
try:
    srv.FAMILY = hy4.FAMILY
    srv.ENC = hy4
    srv.TOK = tok_os
    srv.DSML_START = hy4.TOOL_START
    srv.STOP_IDS = list(hy4.STOP_IDS)
    srv.EOS_TEXTS = list(hy4.EOS_TEXTS)
    srv._THINK_IDS = None

    ok(srv.hanja_filter_mode({}, {}) == ("off", "default"), "Hy4 filter is off by default")
    ok(srv.hanja_filter_mode({"hanja_filter": True}, {})[0] == "on", "Hy4 body opt-in enables filter request")
    ok(srv.hanja_filter_mode({"hanja_filter": False}, {"x-hanja-filter": "1"}) == ("off", "request"), "explicit off wins over header")
    ok(srv.hanja_filter_mode({"chat_template_kwargs": {"hanja_filter": True, "hanja_penalty": 3}}, {}) == ("on", 3.0),
       "Hy4 template kwargs carry finite penalty")

    ok(srv.adapter_family() is True, "srv.adapter_family() True for hy_v4_flash")
    ok(srv.think_end() == "</think:opensource>", f"srv.think_end() == {srv.think_end()!r}")
    ok(srv.family_default("temperature", 1.0, "thinking") == 0.6 and srv.family_default("top_p", 1.0, "chat") == 0.95 and
       srv.family_default("top_k", 0, "chat") == 20, "srv.family_default uses hy4.defaults()")

    t_start, t_end = srv.think_token_ids()
    ok((t_start, t_end) == (120026, 120027), f"srv.think_token_ids() for :opensource -> {(t_start, t_end)}")
    p_ids = tok_os.encode(p_think)
    ok(srv.think_open_at_end(p_ids, t_start) is True, "srv.think_open_at_end detects <think:opensource>")
    p_chat_ids = tok_os.encode(p_chat)
    ok(srv.think_open_at_end(p_chat_ids, t_start) is False, "srv.think_open_at_end False for no_think prompt")

    # MediaTokens._prepare_adapter must produce the exact same (ids, metas, blob) as hy4.prepare_inputs!
    mt = srv.MediaTokens()
    ok(mt.usable() is True, "MediaTokens.usable() True for hy4")
    a_ids, a_ends, a_metas, a_blob, a_spans, a_pos = mt._prepare_adapter("conv-hy4", prompt2, mm2["images"])
    ok(a_ids == ids2 and a_metas == metas2 and a_blob == blob2,
       "MediaTokens._prepare_adapter matches hy4.prepare_inputs byte-for-byte (with image_newline count)")
    ok(a_spans == [(metas2[0]["start"], 8), (metas2[1]["start"], 6)], f"MediaTokens spans: {a_spans}")

    # Streaming helpers: VisibleStop, StageText, content_before_tools, tool_starts
    ok(srv.tool_starts() == ("<tool_calls:opensource>", "<tool_call:opensource>"), f"srv.tool_starts(): {srv.tool_starts()}")
    vs = srv.VisibleStop(["STOP"], thinking=True)
    out_vs = vs.push("thinking STOP here</think:opensource>hello ") + vs.push("STOP ignored after")
    ok(vs.stopped and out_vs == "thinking STOP here</think:opensource>hello ", f"VisibleStop ignores stop inside </think:opensource>: {out_vs!r}")

    st_wrap = srv.StageText(thinking=True)
    st_wrap.feed("reasoning</think:opensource>hi<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>")
    ok(st_wrap.stage == "tool_call" and st_wrap.tool == "get_weather", f"StageText wrapped: {(st_wrap.stage, st_wrap.tool)}")

    st_bare = srv.StageText(thinking=True)
    st_bare.feed("reasoning</think:opensource>hi<tool_call:opensource>lookup<arg_key:opensource>")
    ok(st_bare.stage == "tool_call" and st_bare.tool == "lookup", f"StageText bare: {(st_bare.stage, st_bare.tool)}")

    ok(
        srv.content_before_tools("r</think:opensource>hi<tool_calls:opensource>x", "thinking") == "hi"
        and srv.content_before_tools("r</think:opensource>hi<tool_call:opensource>x", "thinking") == "hi",
        "content_before_tools splits at </think:opensource> and wrapped/bare tool start",
    )

    # End-to-end SSE streaming & non-streaming chat() with partial tag chunking.
    class _FakeReq:
        headers: dict = {}

        def __init__(self, body: dict):
            self._body = body

        async def json(self):
            return self._body

        async def is_disconnected(self):
            return False

    class _CharStreamDaemon:
        """Yields one UTF-8 character (unicode codepoint) per token to exercise partial-tag buffering."""

        def __init__(self, text: str, mask_loaded: bool = False):
            self.mask_loaded = mask_loaded
            self.requested = False
            self.ids = [ord(ch) for ch in text]

        async def generate(self, session, *args, **kw):
            self.requested = bool(kw.get("token_mask"))
            for tid in self.ids:
                yield {"id": tid}
            yield {"done": True, "n": len(self.ids), "finish": "stop", **({"token_mask": True} if self.mask_loaded and self.requested else {})}

    async def _check_filter_status():
        saved_daemon = srv.DAEMON
        try:
            for stream in (False, True):
                for requested in (False, True):
                    for loaded in (False, True):
                        daemon = _CharStreamDaemon("Answer.", mask_loaded=loaded)
                        srv.DAEMON = daemon
                        response = await srv.chat(_FakeReq({
                            "messages": [{"role": "user", "content": "test"}], "reasoning_effort": "no_think",
                            "stream": stream, "hanja_filter": requested,
                        }))
                        if stream:
                            chunks = [c async for c in response.body_iterator]
                            objects = [json.loads(c[6:]) for c in chunks if c.startswith("data: ") and c.strip() != "data: [DONE]"]
                            result = objects[-1]
                        else:
                            result = response
                        ok(daemon.requested == requested, f"filter request forwarded stream={stream} requested={requested}")
                        expected = loaded if requested else None
                        ok(result.get("hanja_filter_served") is expected,
                           f"truthful filter status stream={stream} requested={requested} loaded={loaded}")
                        if not requested:
                            ok("hanja_filter_served" not in result, "off response shape unchanged")
        finally:
            srv.DAEMON = saved_daemon

    asyncio.run(_check_filter_status())

    async def _run_stream(gen_text: str, body: dict):
        saved_daemon = srv.DAEMON
        srv.DAEMON = _CharStreamDaemon(gen_text)
        try:
            resp = await srv.chat(_FakeReq({**body, "stream": True}))
            chunks = [c async for c in resp.body_iterator]
        finally:
            srv.DAEMON = saved_daemon
        reasoning_parts, content_parts, tool_calls, finish = [], [], [], None
        for line in chunks:
            if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                continue
            obj = json.loads(line[6:])
            ch = obj["choices"][0]
            delta = ch.get("delta") or {}
            if "reasoning_content" in delta:
                reasoning_parts.append(delta["reasoning_content"])
            if "content" in delta:
                content_parts.append(delta["content"])
            if "tool_calls" in delta:
                tool_calls.extend(delta["tool_calls"])
            if ch.get("finish_reason") is not None:
                finish = ch["finish_reason"]
        return "".join(reasoning_parts), "".join(content_parts), tool_calls, finish

    stream_wrapped = (
        "plan</think:opensource>Calling tool."
        "<tool_calls:opensource><tool_call:opensource>job_wait"
        "<arg_key:opensource>job_id</arg_key:opensource><arg_value:opensource>3e382151</arg_value:opensource>"
        "<arg_key:opensource>retries</arg_key:opensource><arg_value:opensource>2</arg_value:opensource>"
        "</tool_call:opensource></tool_calls:opensource>"
    )
    r_s, c_s, tc_s, fin_s = asyncio.run(_run_stream(
        stream_wrapped,
        {"messages": [{"role": "user", "content": "wait"}], "tools": TOOLS},
    ))
    ok(
        r_s == "plan" and c_s == "Calling tool." and fin_s == "tool_calls"
        and len(tc_s) == 1 and _strict_json(tc_s[0]["function"]["arguments"]) == {"job_id": "3e382151", "retries": 2},
        f"SSE streaming wrapped tool call (char-by-char): r={r_s!r}, c={c_s!r}, fin={fin_s!r}, tc={tc_s}",
    )

    stream_bare = (
        "Bare call."
        "<tool_call:opensource>job_wait"
        "<arg_key:opensource>job_id</arg_key:opensource><arg_value:opensource>0123</arg_value:opensource>"
        "</tool_call:opensource>"
    )
    r_b, c_b, tc_b, fin_b = asyncio.run(_run_stream(
        stream_bare,
        {"messages": [{"role": "user", "content": "wait"}], "tools": TOOLS, "reasoning_effort": "no_think"},
    ))
    ok(
        r_b == "" and c_b == "Bare call." and fin_b == "tool_calls"
        and len(tc_b) == 1 and _strict_json(tc_b[0]["function"]["arguments"]) == {"job_id": "0123"},
        f"SSE streaming bare tool call (no_think, char-by-char): c={c_b!r}, fin={fin_b!r}, tc={tc_b}",
    )
finally:
    srv.FAMILY, srv.ENC, srv.TOK, srv.DSML_START, srv.STOP_IDS, srv.EOS_TEXTS, srv._THINK_IDS = saved_srv


# ---- 7. Launcher dry-run (scripts/lib.sh + scripts/hive-start.sh + config/hy4.env) ----
with tempfile.TemporaryDirectory() as td:
    ckpt_dir = Path(td, "Hy4-Flash")
    state_dir = Path(td, "state")  # intentionally no engram/ subdirectory
    ckpt_dir.mkdir()
    state_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps({"model_type": "hy_v4_flash"}))
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": td,
        "HIVE_CKPT": str(ckpt_dir),
        "HIVE_STATE_DIR": str(state_dir),
        "HIVE_DRY_RUN": "1",
        "HIVE_TEST_MEMTOTAL_GB": "1024",
        "HIVE_TEST_MEMAVAIL_GB": "1000",
    }
    res = subprocess.run(
        ["bash", str(ROOT / "scripts/hive-start.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    ok(res.returncode == 0, f"hive-start.sh dry-run rc={res.returncode} (stderr={res.stderr.strip()!r})")
    lines = {
        line.strip().split("=", 1)[0]: line.strip().split("=", 1)[1]
        for line in res.stdout.splitlines()
        if line.startswith("  HIVE_") and "=" in line
    }
    ok(lines.get("HIVE_MODEL_FAMILY") == "hy4" and lines.get("HIVE_DAEMON_BIN") == "hived_hy4",
       f"launcher detected hy4 / hived_hy4 ({lines.get('HIVE_MODEL_FAMILY')}, {lines.get('HIVE_DAEMON_BIN')})")
    ok(
        lines.get("HIVE_CACHE_FIT") == "1"
        and lines.get("HIVE_CACHE_MB") == "70000"
        and lines.get("HIVE_MAX_CHUNK") == "8192"
        and lines.get("HIVE_MAX_CTX") == "1048576"
        and lines.get("HIVE_MAX_BATCH") == "8"
        and lines.get("HIVE_RAM_WAIT_GB") == "210",
        "launcher loaded config/hy4.env defaults",
    )
    ok("daemon: engine/build/hived_hy4" in res.stdout, "launcher dry-run targets engine/build/hived_hy4")

print("ALL OK" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
