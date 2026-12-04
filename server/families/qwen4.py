# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Qwen4-35B-A3B family adapter (config.json model_type "qwen4_moe") for hive_server.py.

Prompt: the checkpoint's Qwen4Tokenizer (encoding_qwen4.py / tiktoken, or tokenizer-compat fallback) via apply_chat_template.
Thinking: Qwen4 supports reasoning_effort in ("off", "low", "high", "xhigh") with enable_thinking True/False:
  enable_thinking false, reasoning_effort none / minimal / off -> ("chat", "off")
  low -> ("thinking", "low") · medium / high -> ("thinking", "high") · xhigh / max -> ("thinking", "xhigh")
  numbers 0-33 / 34-66 / 67+ -> low / high / xhigh · unset or unknown -> ("thinking", "high")
Stop ids: generation_config.json eos_token_id (<|im_end|>, <|endoftext|>), else config.json's eos.
Tool calls and multimodal preprocessing follow the Qwen4 XML and 16x16 / 2x2-merge vision contract (shared with server/families/qwen.py).
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from families import qwen as _qwen

TOK = None
THINK_END = "</think>"
TOOL_START = "<tool_call>"
FAMILY = "qwen4_moe"

STOP_IDS: list[int] = []
EOS_TEXTS: list[str] = []

MEDIA_TYPES = _qwen.MEDIA_TYPES
IMAGE_PAD = _qwen.IMAGE_PAD
VIDEO_PAD = _qwen.VIDEO_PAD
VISION_START = _qwen.VISION_START
VISION_END = _qwen.VISION_END

DEFAULTS_BY_MODE = True
_DEFAULTS = {
    "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
    "chat": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
}


def init(tok, cfg: dict, ckpt: str | None = None) -> None:
    global TOK, STOP_IDS, EOS_TEXTS
    TOK = tok
    _qwen.init(tok, cfg, ckpt)
    STOP_IDS = list(_qwen.STOP_IDS)
    EOS_TEXTS = list(_qwen.EOS_TEXTS)


def defaults(thinking_mode: str | None = None) -> dict:
    return dict(_DEFAULTS["chat" if thinking_mode == "chat" else "thinking"])


def nothink_mode() -> str:
    return 'enable_thinking=false, reasoning_effort="off" (empty thinking block)'


def effort_from_request(body: dict) -> tuple[str, Any]:
    """(thinking_mode, reasoning_effort): ("chat", "off") or ("thinking", "low" | "high" | "xhigh")."""
    kw = body.get("chat_template_kwargs")
    kw = kw if isinstance(kw, dict) else {}
    thinking = kw.get("thinking", kw.get("enable_thinking"))
    effort = kw.get("reasoning_effort", body.get("reasoning_effort"))
    if isinstance(body.get("reasoning"), dict):
        effort = body["reasoning"].get("effort", effort)
    if isinstance(effort, bool):
        effort = None
    if thinking is False or effort in ("none", "minimal", "off"):
        return "chat", "off"
    if isinstance(effort, (int, float)) or (isinstance(effort, str) and re.fullmatch(r"\d+(\.\d+)?", effort or "")):
        x = float(effort)
        effort = "low" if x < 34 else ("high" if x < 67 else "xhigh")
    effort = {"low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}.get(effort, "high")
    return "thinking", effort


def encode_messages(messages: list[dict], thinking_mode: str = "thinking", reasoning_effort=None, return_multi_modal_data: bool = False, **_):
    msgs = []
    tools = None
    media: list[dict] = []
    for m in messages:
        m = dict(m)
        if "tools" in m:
            tools = m.pop("tools")
        if m.get("role") == "system" and not _qwen._content_text(m.get("content")) and tools is not None and len(msgs) == 0:
            continue
        if isinstance(m.get("content"), list):
            if any(isinstance(p, dict) and p.get("type") in MEDIA_TYPES for p in m["content"]):
                parts = []
                for p in m["content"]:
                    if isinstance(p, dict) and p.get("type") in MEDIA_TYPES:
                        media.append(p)
                        parts.append({"type": "video" if p.get("type") in ("video", "video_url") else "image"})
                    elif isinstance(p, dict) and p.get("type") in ("text", "input_text"):
                        parts.append({"type": "text", "text": p.get("text", "")})
                    elif isinstance(p, str):
                        parts.append({"type": "text", "text": p})
                m["content"] = parts
            else:
                m["content"] = _qwen._content_text(m["content"])
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                f = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(f, dict) and "arguments" in f:
                    a = f.get("arguments")
                    if isinstance(a, str):
                        try:
                            a = json.loads(a)
                        except ValueError:
                            a = {}
                    tc = {**tc, "function": {**f, "arguments": a if isinstance(a, dict) else {}}}
                calls.append(tc)
            m["tool_calls"] = calls
        msgs.append(m)
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True, "preserve_thinking": True}
    if thinking_mode == "chat":
        kwargs["enable_thinking"] = False
        kwargs["reasoning_effort"] = "off"
    else:
        kwargs["enable_thinking"] = True
        kwargs["reasoning_effort"] = reasoning_effort if reasoning_effort in ("low", "high", "xhigh") else "high"
    if tools:
        kwargs["tools"] = tools
    prompt = TOK.apply_chat_template(msgs, **kwargs)
    if media and not return_multi_modal_data:
        raise ValueError("image/video parts need the multimodal path")
    return (prompt, {"images": media}) if return_multi_modal_data else prompt


parse_tool_calls = _qwen.parse_tool_calls
parse_message_from_completion_text = _qwen.parse_message_from_completion_text
image_max_pixels = _qwen.image_max_pixels
smart_size = _qwen.smart_size
patchify = _qwen.patchify
expand_prompt = _qwen.expand_prompt
span_metas = _qwen.span_metas
image_part_bytes = _qwen.image_part_bytes
image_part_patches = _qwen.image_part_patches
prepare_inputs = _qwen.prepare_inputs


def image_cache_key():
    return ("qwen4", image_max_pixels())
