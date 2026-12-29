# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Tencent Hy4 Flash family adapter (config.json model_type "hy_v4_flash") for hive_server.py — the same surface as
server/families/glm.py and server/families/qwen.py (encode_messages, parse_message_from_completion_text, prepare_inputs,
effort_from_request) plus the family facts the server needs.

Prompt: the checkpoint's own chat_template.jinja through the tokenizer (apply_chat_template), unchanged.
Structural tokens: checkpoints may carry a per-checkpoint suffix in the tokenizer vocabulary (e.g. ":opensource" in
  <think:opensource>, </think:opensource>, <tool_calls:opensource>, <tool_call:opensource>, <arg_key:opensource>,
  <arg_value:opensource>). init() detects the suffix from tok.get_vocab().
Thinking: native template support via reasoning_effort in {"no_think", "high"}:
  - "no_think": the template ends the generation prompt with <think{sfx}></think{sfx}> (direct answer)
  - "high": the template ends the generation prompt with <think{sfx}> (reasoning before answer)
Tool calls (the template's own instruction):
  <tool_calls{sfx}><tool_call{sfx}>NAME<arg_key{sfx}>K</arg_key{sfx}><arg_value{sfx}>V</arg_value{sfx}>...</tool_call{sfx}></tool_calls{sfx}>
  Also recovers bare <tool_call{sfx}>... blocks when the outer <tool_calls{sfx}> wrapper is omitted.
  Values use schema-aware coercion (string-only parameters keep raw text; non-finite JSON constants and overflows keep raw text).
Images: smart_resize (factor = patch * merge = 32, default min 4096 / max 4194304 px), bicubic resize, /255, (x - mean) / std,
  row-major patches (gh, gw, 3, 16, 16) -> [gh * gw, 768] BF16 bytes; each merged row adds 1 image_newline token, so an image
  occupies (gh // merge) * (gw // merge + 1) image pad tokens.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import base64
import io
import json
import math
import os
import re
import urllib.request
from typing import Any

TOK = None
FAMILY = "hy_v4_flash"

TOKEN_SUFFIX = ""
THINK_START = "<think>"
THINK_END = "</think>"
TOOL_CALLS_START = "<tool_calls>"
TOOL_CALLS_END = "</tool_calls>"
TOOL_START = "<tool_calls>"
TOOL_CALL_START = "<tool_call>"
TOOL_CALL_END = "</tool_call>"
ARG_KEY_START = "<arg_key>"
ARG_KEY_END = "</arg_key>"
ARG_VAL_START = "<arg_value>"
ARG_VAL_END = "</arg_value>"

MEDIA_TYPES = ("image", "image_url", "video", "video_url")
IMAGE_PAD = "<\uff5chy_image\u2581pad\uff5c>"
IMAGE_START = "<\uff5chy_image\u2581start\uff5c>"
IMAGE_END = "<\uff5chy_image\u2581end\uff5c>"
VIDEO_PAD = "<\uff5chy_video\u2581pad\uff5c>"
VIDEO_START = "<\uff5chy_video\u2581start\uff5c>"
VIDEO_END = "<\uff5chy_video\u2581end\uff5c>"

STOP_IDS: list[int] = []
EOS_TEXTS: list[str] = []

_GEN: dict[str, Any] = {}
_IMAGE_MEAN: tuple[float, float, float] = (0.5, 0.5, 0.5)
_IMAGE_STD: tuple[float, float, float] = (0.5, 0.5, 0.5)
_MIN_PIXELS: int = 4096
_MAX_PIXELS: int = 4194304
_PATCH: int = 16
_MERGE: int = 2
_RESCALE_FACTOR: float = 1.0 / 255.0

_STRUCTURAL_TOKEN_RE = re.compile(r"<(?:think|tool_calls|tool_call|arg_key|arg_value)(:[^\s>]+)?>")
_CACHED_TOOL_RE_KEY: tuple[str, ...] | None = None
_TOOL_CALL_RE: re.Pattern[str] | None = None
_ARG_PAIR_RE: re.Pattern[str] | None = None


def _get_tool_regexes() -> tuple[re.Pattern[str], re.Pattern[str]]:
    global _CACHED_TOOL_RE_KEY, _TOOL_CALL_RE, _ARG_PAIR_RE
    key = (TOOL_CALL_START, TOOL_CALL_END, ARG_KEY_START, ARG_KEY_END, ARG_VAL_START, ARG_VAL_END)
    if _CACHED_TOOL_RE_KEY != key or _TOOL_CALL_RE is None or _ARG_PAIR_RE is None:
        _TOOL_CALL_RE = re.compile(re.escape(TOOL_CALL_START) + r"(.*?)" + re.escape(TOOL_CALL_END), re.S)
        _ARG_PAIR_RE = re.compile(
            re.escape(ARG_KEY_START) + r"(.*?)" + re.escape(ARG_KEY_END) + r"\s*" +
            re.escape(ARG_VAL_START) + r"(.*?)" + re.escape(ARG_VAL_END),
            re.S,
        )
        _CACHED_TOOL_RE_KEY = key
    return _TOOL_CALL_RE, _ARG_PAIR_RE


def _detect_token_suffix(tok) -> str:
    """Detect the per-checkpoint structural token suffix from the tokenizer vocabulary (e.g. ':opensource' or '')."""
    get_vocab = getattr(tok, "get_vocab", None)
    if not callable(get_vocab):
        return ""
    try:
        vocab = get_vocab() or {}
    except Exception:  # noqa: BLE001
        return ""
    matched_unsuffixed = False
    for token in vocab:
        if not isinstance(token, str):
            continue
        m = _STRUCTURAL_TOKEN_RE.fullmatch(token)
        if m:
            if m.group(1):
                return m.group(1)
            matched_unsuffixed = True
    return "" if matched_unsuffixed else ""


def _set_structural_tokens(sfx: str) -> None:
    global TOKEN_SUFFIX, THINK_START, THINK_END
    global TOOL_CALLS_START, TOOL_CALLS_END, TOOL_START
    global TOOL_CALL_START, TOOL_CALL_END
    global ARG_KEY_START, ARG_KEY_END, ARG_VAL_START, ARG_VAL_END
    TOKEN_SUFFIX = sfx
    THINK_START = f"<think{sfx}>"
    THINK_END = f"</think{sfx}>"
    TOOL_CALLS_START = f"<tool_calls{sfx}>"
    TOOL_CALLS_END = f"</tool_calls{sfx}>"
    TOOL_START = f"<tool_calls{sfx}>"
    TOOL_CALL_START = f"<tool_call{sfx}>"
    TOOL_CALL_END = f"</tool_call{sfx}>"
    ARG_KEY_START = f"<arg_key{sfx}>"
    ARG_KEY_END = f"</arg_key{sfx}>"
    ARG_VAL_START = f"<arg_value{sfx}>"
    ARG_VAL_END = f"</arg_value{sfx}>"
    _get_tool_regexes()


def _token_from_cfg(tok, cfg: dict, key: str, default_id: int, fallback: str) -> str:
    tid = cfg.get(key, default_id)
    conv = getattr(tok, "convert_ids_to_tokens", None)
    unk = getattr(tok, "unk_token", None)
    if tid is not None and callable(conv):
        try:
            t = conv(int(tid))
            if isinstance(t, str) and t and t != unk:
                return t
        except Exception:  # noqa: BLE001
            pass
    return fallback


def init(tok, cfg: dict, ckpt: str | None = None) -> None:
    global TOK, STOP_IDS, EOS_TEXTS, _GEN
    global IMAGE_PAD, IMAGE_START, IMAGE_END, VIDEO_PAD, VIDEO_START, VIDEO_END
    global _IMAGE_MEAN, _IMAGE_STD, _MIN_PIXELS, _MAX_PIXELS, _PATCH, _MERGE, _RESCALE_FACTOR

    TOK = tok
    cfg = cfg or {}
    sfx = _detect_token_suffix(tok)
    _set_structural_tokens(sfx)

    IMAGE_PAD = _token_from_cfg(tok, cfg, "image_token_id", 120120, f"<\uff5chy_image\u2581pad{sfx}\uff5c>")
    IMAGE_START = _token_from_cfg(tok, cfg, "image_start_token_id", 120118, f"<\uff5chy_image\u2581start{sfx}\uff5c>")
    IMAGE_END = _token_from_cfg(tok, cfg, "image_end_token_id", 120119, f"<\uff5chy_image\u2581end{sfx}\uff5c>")
    VIDEO_PAD = _token_from_cfg(tok, cfg, "video_token_id", 120124, f"<\uff5chy_video\u2581pad{sfx}\uff5c>")
    VIDEO_START = _token_from_cfg(tok, cfg, "video_start_token_id", 120122, f"<\uff5chy_video\u2581start{sfx}\uff5c>")
    VIDEO_END = _token_from_cfg(tok, cfg, "video_end_token_id", 120123, f"<\uff5chy_video\u2581end{sfx}\uff5c>")

    _GEN = {}
    if ckpt:
        try:
            with open(os.path.join(ckpt, "generation_config.json"), encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    _GEN = data
        except (OSError, ValueError):
            _GEN = {}

    eos = _GEN.get("eos_token_id")
    if eos is None:
        t = cfg.get("text_config", cfg)
        if isinstance(t, dict):
            eos = cfg.get("eos_token_id", t.get("eos_token_id"))
        else:
            eos = cfg.get("eos_token_id")
    if eos is not None:
        STOP_IDS = [int(x) for x in (eos if isinstance(eos, list) else [eos])]
    else:
        tid = getattr(tok, "eos_token_id", None)
        STOP_IDS = [int(tid)] if tid is not None else []
    conv = getattr(tok, "convert_ids_to_tokens", None)
    EOS_TEXTS = [s for s in ((conv(i) for i in STOP_IDS) if callable(conv) else ()) if isinstance(s, str) and s]
    if not EOS_TEXTS and isinstance(getattr(tok, "eos_token", None), str) and tok.eos_token:
        EOS_TEXTS = [tok.eos_token]

    # Reset image preprocessing parameters to checkpoint defaults, then read vision_config and processor_config.json.
    _IMAGE_MEAN = (0.5, 0.5, 0.5)
    _IMAGE_STD = (0.5, 0.5, 0.5)
    _MIN_PIXELS = 4096
    _MAX_PIXELS = 4194304
    _PATCH = 16
    _MERGE = 2
    _RESCALE_FACTOR = 1.0 / 255.0

    vc = cfg.get("vision_config")
    if isinstance(vc, dict):
        if vc.get("patch_size") is not None:
            _PATCH = int(vc["patch_size"])
        if vc.get("spatial_merge_size") is not None:
            _MERGE = int(vc["spatial_merge_size"])
    elif cfg.get("spatial_merge_size") is not None:
        _MERGE = int(cfg["spatial_merge_size"])

    if ckpt:
        try:
            with open(os.path.join(ckpt, "processor_config.json"), encoding="utf-8") as f:
                proc = json.load(f)
            ip = proc.get("image_processor", proc) if isinstance(proc, dict) else {}
            if isinstance(ip, dict):
                mean = ip.get("image_mean")
                if isinstance(mean, (list, tuple)) and len(mean) == 3:
                    _IMAGE_MEAN = tuple(float(x) for x in mean)  # type: ignore[assignment]
                std = ip.get("image_std")
                if isinstance(std, (list, tuple)) and len(std) == 3:
                    _IMAGE_STD = tuple(float(x) for x in std)  # type: ignore[assignment]
                size = ip.get("size") if isinstance(ip.get("size"), dict) else {}
                min_px = size.get("shortest_edge", ip.get("min_pixels"))
                if min_px is not None:
                    _MIN_PIXELS = int(min_px)
                max_px = size.get("longest_edge", ip.get("max_pixels"))
                if max_px is not None:
                    _MAX_PIXELS = int(max_px)
                if ip.get("patch_size") is not None:
                    _PATCH = int(ip["patch_size"])
                if ip.get("merge_size") is not None:
                    _MERGE = int(ip["merge_size"])
                if ip.get("rescale_factor") is not None:
                    _RESCALE_FACTOR = float(ip["rescale_factor"])
        except (OSError, ValueError, TypeError):
            pass


# Sampling defaults for fields a request leaves out. The checkpoint's generation_config.json (temperature 0.9, top_p 1, top_k -1)
#   samples the whole vocabulary; measured 2026-12-03 on 120 Korean free-form prompts (tools/hanja_eval.py, no token mask):
#   0.9 / 0.95 / top_k 20 leaked foreign-script words in 13.3% of the answers, 0.6 / 0.95 / top_k 20 in 2.5% with Japanese and
#   bilingual prompts intact; at 0.6 without top_k (top_p 0.9, min_p 0.05) 6.7%. top_k matters most for clients that send
#   temperature 1.0 and top_p 1.0 but no top_k (the Qwen family's 2026-11-16 note in hive_server.py).
_DEFAULTS = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}


def defaults() -> dict:
    """Sampling defaults for fields a request leaves out (HIVE_HY4_SAMPLING=model restores generation_config.json's values)."""
    if os.environ.get("HIVE_HY4_SAMPLING", "").strip().lower() == "model":
        temp = _GEN.get("temperature", 0.9)
        top_p = _GEN.get("top_p", 1.0)
        return {
            "temperature": float(temp) if isinstance(temp, (int, float)) and not isinstance(temp, bool) else 0.9,
            "top_p": float(top_p) if isinstance(top_p, (int, float)) and not isinstance(top_p, bool) else 1.0,
        }
    return dict(_DEFAULTS)


def nothink_mode() -> str:
    return "no_think"


def effort_from_request(body: dict) -> tuple[str, Any]:
    """(thinking_mode, reasoning_effort): ("chat", "no_think") or ("thinking", "high")."""
    kw = body.get("chat_template_kwargs")
    kw = kw if isinstance(kw, dict) else {}
    thinking = kw.get("thinking", kw.get("enable_thinking"))
    if thinking is None:
        if "enable_thinking" in body:
            thinking = body.get("enable_thinking")
        elif isinstance(body.get("thinking"), bool):
            thinking = body.get("thinking")
        elif isinstance(body.get("thinking"), dict):
            t_type = body["thinking"].get("type")
            if isinstance(t_type, str):
                low = t_type.strip().lower()
                if low == "disabled":
                    thinking = False
                elif low == "enabled":
                    thinking = True
    effort = kw.get("reasoning_effort", body.get("reasoning_effort"))
    if isinstance(body.get("reasoning"), dict):
        effort = body["reasoning"].get("effort", effort)
    if isinstance(effort, bool):
        effort = None
    effort_norm = effort.strip().lower() if isinstance(effort, str) else effort
    if thinking is False or effort_norm in ("none", "minimal", "no_think", "off", "disabled"):
        return "chat", "no_think"
    if thinking is None and effort_norm is None:
        def_eff = os.environ.get("HIVE_HY4_DEFAULT_EFFORT", "").strip().lower()
        if def_eff in ("none", "minimal", "no_think", "off", "disabled", "chat"):
            return "chat", "no_think"
    return "thinking", "high"


def _content_text(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
    return "" if c is None else str(c)


def encode_messages(
    messages: list[dict],
    thinking_mode: str = "thinking",
    reasoning_effort=None,
    return_multi_modal_data: bool = False,
    **_,
):
    msgs = []
    tools = None
    media: list[dict] = []
    for m in messages:
        has_m_tools = "tools" in m
        c = m.get("content")
        c_is_list = isinstance(c, list)
        tcs = m.get("tool_calls")
        if not has_m_tools and not c_is_list and not tcs:
            if m.get("role") == "system" and not _content_text(c) and tools is not None and len(msgs) == 0:
                continue
            msgs.append(m)
            continue
        m = dict(m)
        if has_m_tools:
            tools = m.pop("tools")
        if m.get("role") == "system" and not _content_text(c) and tools is not None and len(msgs) == 0:
            continue  # the server's tool carrier (empty system message) — the template takes tools as an argument
        if c_is_list:
            if any(isinstance(p, dict) and p.get("type") in MEDIA_TYPES for p in c):
                parts = []
                for p in c:
                    if isinstance(p, dict) and p.get("type") in MEDIA_TYPES:
                        media.append(p)
                        parts.append({"type": "video" if p.get("type") in ("video", "video_url") else "image"})
                    elif isinstance(p, dict) and p.get("type") in ("text", "input_text"):
                        parts.append({"type": "text", "text": p.get("text", "")})
                    elif isinstance(p, str):
                        parts.append({"type": "text", "text": p})
                m["content"] = parts
            else:
                m["content"] = _content_text(c)
        if tcs:
            need_norm = False
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                f = tc.get("function")
                if isinstance(f, dict):
                    if not isinstance(f.get("arguments"), dict):
                        need_norm = True
                        break
                elif "arguments" in tc and not isinstance(tc.get("arguments"), dict):
                    need_norm = True
                    break
            if need_norm:
                calls = []
                for tc in tcs:
                    if isinstance(tc, dict):
                        f = tc.get("function")
                        if isinstance(f, dict):
                            a = f.get("arguments")
                            if not isinstance(a, dict):
                                if isinstance(a, str):
                                    try:
                                        a = json.loads(a)
                                    except ValueError:
                                        a = {}
                                tc = {**tc, "function": {**f, "arguments": a if isinstance(a, dict) else {}}}
                        elif "arguments" in tc:
                            a = tc.get("arguments")
                            if not isinstance(a, dict):
                                if isinstance(a, str):
                                    try:
                                        a = json.loads(a)
                                    except ValueError:
                                        a = {}
                                tc = {**tc, "arguments": a if isinstance(a, dict) else {}}
                    calls.append(tc)
                m["tool_calls"] = calls
        msgs.append(m)

    eff = "no_think" if thinking_mode == "chat" or reasoning_effort == "no_think" else "high"
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "reasoning_effort": eff,
    }
    if tools:
        kwargs["tools"] = tools
    prompt = TOK.apply_chat_template(msgs, **kwargs)
    if media and not return_multi_modal_data:
        raise ValueError("image/video parts need the multimodal path")
    return (prompt, {"images": media}) if return_multi_modal_data else prompt


# ---- Completion parsing ----------------------------------------------------------------------------------------------------------------
_TYPE_ALIASES: dict[str, str] = {
    "str": "string",
    "text": "string",
    "varchar": "string",
    "char": "string",
    "enum": "string",
    "bool": "boolean",
    "binary": "boolean",
    "int": "integer",
    "float": "number",
    "double": "number",
    "list": "array",
    "dict": "object",
    "map": "object",
}
_INTEGER_PREFIXES: tuple[str, ...] = ("int", "uint", "long", "short", "unsigned")
_NUMBER_PREFIXES: tuple[str, ...] = ("num", "float")


def _normalize_type(raw_type: str) -> str:
    lower = raw_type.strip().lower()
    exact = _TYPE_ALIASES.get(lower)
    if exact is not None:
        return exact
    if any(lower.startswith(p) for p in _INTEGER_PREFIXES):
        return "integer"
    if any(lower.startswith(p) for p in _NUMBER_PREFIXES):
        return "number"
    return lower


def _reject_constant(name: str):
    raise ValueError(f"non-finite JSON constant {name}")


def _finite(x) -> bool:
    if isinstance(x, float):
        return math.isfinite(x)
    if isinstance(x, list):
        return all(_finite(y) for y in x)
    if isinstance(x, dict):
        return all(_finite(y) for y in x.values())
    return True


def _schema_types(sch) -> set[str]:
    """Normalized JSON Schema types allowed by a parameter schema (type string/list, anyOf/oneOf, or string enum)."""
    if not isinstance(sch, dict):
        return set()
    t = sch.get("type")
    if isinstance(t, str):
        out = {_normalize_type(t)}
    elif isinstance(t, list):
        out = {_normalize_type(x) for x in t if isinstance(x, str)}
    else:
        out = set()
    for k in ("anyOf", "oneOf"):
        for b in sch.get(k) or []:
            out |= _schema_types(b)
    if not out and isinstance(sch.get("enum"), list) and sch["enum"] and all(isinstance(e, str) for e in sch["enum"]):
        out = {"string"}
    return out


def tool_param_schemas(tools) -> dict[str, dict[str, Any]]:
    """{tool name: {argument name: parameter schema}} from a request's tools."""
    out: dict[str, dict[str, Any]] = {}
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        if not isinstance(fn, dict):
            continue
        props = (fn.get("parameters") or fn.get("input_schema") or {}).get("properties")
        if isinstance(fn.get("name"), str) and isinstance(props, dict):
            out[fn["name"]] = props
    return out


def _arg_value(v: str, schema=None):
    """Coerce one <arg_value> using its schema. String-only parameters keep raw text; non-finite JSON stays raw text."""
    raw_types = _schema_types(schema)
    allows_null = "null" in raw_types
    types = raw_types - {"null"}
    s = v.strip()
    if s == "null" and allows_null:
        return None
    if types == {"string"}:
        return v
    if types:
        if "boolean" in types:
            low = s.lower()
            if low == "true":
                return True
            if low == "false":
                return False
        if "integer" in types:
            try:
                return int(s)
            except ValueError:
                pass
        if "number" in types:
            try:
                if "." in s or "e" in s or "E" in s:
                    x = float(s)
                    if math.isfinite(x):
                        return x
                else:
                    return int(s)
            except ValueError:
                pass
        if types - {"string", "boolean", "integer", "number"}:
            try:
                x = json.loads(s, parse_constant=_reject_constant)
                if _finite(x):
                    return x
            except ValueError:
                pass
        if "string" in types:
            return v
    try:
        x = json.loads(s, parse_constant=_reject_constant)
    except ValueError:
        return v
    return x if _finite(x) else v


def _tool_props_for(tools, name: str, cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    got = cache.get(name)
    if got is not None:
        return got
    found: dict[str, Any] = {}
    if isinstance(tools, (list, tuple)):
        for t in reversed(tools):
            if not isinstance(t, dict):
                continue
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            if isinstance(fn, dict) and fn.get("name") == name:
                props = (fn.get("parameters") or fn.get("input_schema") or {}).get("properties")
                if isinstance(props, dict):
                    found = props
                break
    elif tools:
        all_s = tool_param_schemas(tools)
        cache.update(all_s)
        return cache.get(name) or {}
    cache[name] = found
    return found


def parse_tool_calls(text: str, tools=None) -> list[dict]:
    if TOOL_CALL_START not in text:
        return []
    tool_re, arg_re = _get_tool_regexes()
    props_cache: dict[str, dict[str, Any]] = {}
    calls = []
    for tm in tool_re.finditer(text):
        body = tm.group(1)
        idx = body.find(ARG_KEY_START)
        name = (body if idx < 0 else body[:idx]).strip()
        if not name:
            continue
        props = _tool_props_for(tools, name, props_cache) if tools else {}
        args = {}
        if idx >= 0:
            for am in arg_re.finditer(body, idx):
                k = am.group(1).strip()
                args[k] = _arg_value(am.group(2), props.get(k))
        calls.append({
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False, allow_nan=False)},
        })
    return calls


def parse_message_from_completion_text(text: str, thinking_mode: str = "thinking", tools=None) -> dict:
    """Parse completion text into {content, [reasoning_content], [tool_calls]}."""
    for e in EOS_TEXTS:
        text = text.replace(e, "")
    reasoning = ""
    if thinking_mode == "thinking":
        lstripped = text.lstrip()
        if lstripped.startswith(THINK_START):
            text = lstripped[len(THINK_START):]
        j = text.find(THINK_END)
        if j < 0:
            return {"reasoning_content": text, "content": ""}
        reasoning, text = text[:j], text[j + len(THINK_END):]

    k_wrap = text.find(TOOL_CALLS_START)
    k_bare = text.find(TOOL_CALL_START)
    if k_wrap >= 0 and (k_bare < 0 or k_wrap <= k_bare):
        k = k_wrap
    elif k_bare >= 0:
        k = k_bare
    else:
        k = -1

    content, tool_part = (text, "") if k < 0 else (text[:k], text[k:])
    out: dict[str, Any] = {"content": content.strip()}
    if reasoning.strip():
        out["reasoning_content"] = reasoning.strip()
    calls = parse_tool_calls(tool_part, tools) if tool_part else []
    if calls:
        out["tool_calls"] = calls
    return out


# ---- Images ----------------------------------------------------------------------------------------------------------------------------
def smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = 4096,
    max_pixels: int = 4194304,
) -> tuple[int, int]:
    """Resize dimensions to multiples of factor within [min_pixels, max_pixels] (matches HYV4VLImageProcessor)."""
    if min(height, width, factor, min_pixels) <= 0 or max_pixels < min_pixels:
        raise ValueError("Image dimensions and pixel limits must be positive and ordered")
    if max(height, width) / min(height, width) > 200:
        raise ValueError("Image aspect ratio must not exceed 200")
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / scale / factor) * factor)
        w = max(factor, math.floor(width / scale / factor) * factor)
    elif h * w < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * scale / factor) * factor
        w = math.ceil(width * scale / factor) * factor
    h, w = max(h, factor), max(w, factor)
    if h * w > max_pixels:
        raise ValueError("Image aspect ratio and patch rounding exceed max_pixels")
    return h, w


def image_token_count(gh: int, gw: int) -> int:
    """Merged vision token count for a (gh, gw) patch grid: every merged row has 1 trailing image_newline token."""
    return (gh // _MERGE) * (gw // _MERGE + 1)


def patchify(arr, patch_size: int | None = None) -> tuple[Any, int, int]:
    """Row-major patchify: [C, H, W] or [T, C, H, W] -> ([T * gh * gw, C * P * P] float32, gh, gw)."""
    import numpy as np

    p = _PATCH if patch_size is None else int(patch_size)
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 3:
        x = x[None, ...]
    if x.ndim != 4:
        raise ValueError(f"expected 3D or 4D array for patchify, got shape {x.shape}")
    t, c, h, w = x.shape
    if h % p or w % p:
        raise ValueError("Image dimensions must be divisible by patch_size")
    gh, gw = h // p, w // p
    patches = x.reshape(t, c, gh, p, gw, p).transpose(0, 2, 4, 1, 3, 5).reshape(-1, c * p * p)
    return np.ascontiguousarray(patches), gh, gw


def _bf16_bytes(patches) -> bytes:
    """Convert float32 patch array to IEEE bfloat16 bytes (uses torch when available, else pure-numpy RNE)."""
    try:
        import torch

        return torch.from_numpy(patches).to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()
    except ImportError:
        import numpy as np

        a = np.ascontiguousarray(patches, dtype=np.float32)
        u = a.view(np.uint32)
        is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
        u_safe = np.where(is_nan, np.uint32(0), u)
        lsb = (u_safe >> np.uint32(16)) & np.uint32(1)
        rounded = (u_safe + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
        bf16 = np.where(is_nan, (u >> np.uint32(16)) | np.uint32(0x0040), rounded).astype(np.uint16)
        return bf16.tobytes()


def _part_url(p: dict) -> str:
    t = p.get("type")
    v = p.get("image_url") if t == "image_url" else p.get("video_url") if t == "video_url" else p.get(t)
    if isinstance(v, dict):
        v = v.get("url")
    if v is None and isinstance(p.get("source"), dict):  # Anthropic style {"type": "image", "source": {...}}
        src = p["source"]
        if src.get("data") is not None:
            return f"data:{src.get('media_type', 'application/octet-stream')};base64,{src['data']}"
        v = src.get("url")
    if not isinstance(v, str) or not v:
        raise ValueError(f"{t} part without a URL")
    return v


def _fetch(url: str) -> bytes:
    if url.startswith("data:"):
        head, _, data = url.partition(",")
        return base64.b64decode(data) if head.endswith(";base64") else data.encode()
    if url.startswith(("http://", "https://")) and os.environ.get("HIVE_IMAGE_FETCH", "1") not in ("", "0"):
        with urllib.request.urlopen(url, timeout=60) as r:
            return r.read()
    raise ValueError(
        "media URL must be a data: URL"
        + (" or an http(s) URL" if os.environ.get("HIVE_IMAGE_FETCH", "1") not in ("", "0") else "")
    )


def image_part_bytes(part: dict) -> bytes:
    """Encoded bytes of an image part (data: or http(s) URL)."""
    return _fetch(_part_url(part))


def image_cache_key() -> tuple:
    """Vision preprocessing settings that determine an image's patch output (server per-image cache key)."""
    return ("hy4", _PATCH, _MERGE, _MIN_PIXELS, _MAX_PIXELS, _RESCALE_FACTOR, _IMAGE_MEAN, _IMAGE_STD)


_BF16_LUT_CACHE: tuple | None = None


def _get_bf16_u8_lut():
    """Precomputed [3, 256] uint16 BF16 LUT matching float32 (u8 * rescale - mean) / std -> RNE BF16 bit-for-bit."""
    global _BF16_LUT_CACHE
    key = (_RESCALE_FACTOR, _IMAGE_MEAN, _IMAGE_STD)
    if _BF16_LUT_CACHE is not None and _BF16_LUT_CACHE[0] == key:
        return _BF16_LUT_CACHE[1]
    import numpy as np

    vals = np.arange(256, dtype=np.float32)[None, :] * np.float32(_RESCALE_FACTOR)
    mean = np.asarray(_IMAGE_MEAN, dtype=np.float32)[:, None]
    std = np.asarray(_IMAGE_STD, dtype=np.float32)[:, None]
    norm = np.ascontiguousarray((vals - mean) / std, dtype=np.float32)
    lut = np.frombuffer(_bf16_bytes(norm), dtype=np.uint16).reshape(3, 256).copy()
    _BF16_LUT_CACHE = (key, lut)
    return lut


def image_part_patches(data: bytes) -> tuple[bytes, int, int]:
    """Decode one image -> (bf16 patch bytes, gh, gw). Span length is image_token_count(gh, gw)."""
    import numpy as np
    from PIL import Image, UnidentifiedImageError

    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError(f"cannot identify image: {len(data)} bytes, starting {data[:16].hex() or '(empty)'}") from e
    w, h = img.size
    th, tw = smart_resize(h, w, factor=_PATCH * _MERGE, min_pixels=_MIN_PIXELS, max_pixels=_MAX_PIXELS)
    if (tw, th) != (w, h):
        img = img.resize((tw, th), Image.BICUBIC)
    gh, gw = th // _PATCH, tw // _PATCH
    rgb = np.asarray(img, dtype=np.uint8)
    lut = _get_bf16_u8_lut()
    out = np.empty((gh, gw, 3, _PATCH, _PATCH), dtype=np.uint16)
    if _IMAGE_MEAN[0] == _IMAGE_MEAN[1] == _IMAGE_MEAN[2] and _IMAGE_STD[0] == _IMAGE_STD[1] == _IMAGE_STD[2]:
        bf = lut[0][rgb]
        np.copyto(out, bf.reshape(gh, _PATCH, gw, _PATCH, 3).transpose(0, 2, 4, 1, 3))
    else:
        for c in range(3):
            out[:, :, c] = lut[c][rgb[:, :, c].reshape(gh, _PATCH, gw, _PATCH).transpose(0, 2, 1, 3)]
    return memoryview(out).tobytes(), gh, gw


def prepare_inputs(prompt: str, media: list[dict], tok):
    """Expand image placeholders -> (token ids, hived image metas, bf16 patch bytes)."""
    if not media:
        return tok.encode(prompt), [], b""
    for p in media:
        if isinstance(p, dict) and p.get("type") in ("video", "video_url"):
            raise ValueError("video input is not supported yet for hy_v4_flash")
    if len(media) > 1:
        with ThreadPoolExecutor(max_workers=min(len(media), 4)) as pool:
            pieces = list(pool.map(lambda p: image_part_patches(image_part_bytes(p)), media))
    else:
        pieces = [image_part_patches(image_part_bytes(p)) for p in media]
    parts = prompt.split(IMAGE_PAD)
    if len(parts) != len(pieces) + 1:
        raise ValueError("image parts and placeholders do not match")
    img_id = tok.convert_tokens_to_ids(IMAGE_PAD)
    if img_id is None or img_id == getattr(tok, "unk_token_id", None):
        raise ValueError("image pad token not found in tokenizer")
    # Encode only text segments and splice [img_id] * n directly (avoids scanning thousands of repeated special tokens).
    ids = list(tok.encode(parts[0]))
    metas, blobs = [], []
    for (raw, gh, gw), after in zip(pieces, parts[1:]):
        n = image_token_count(gh, gw)
        start = len(ids)
        ids.extend([img_id] * n)
        metas.append({"start": start, "n_vit_h": gh, "n_vit_w": gw, "types": [1] * n, "nbytes": len(raw)})
        blobs.append(raw)
        if after:
            ids.extend(tok.encode(after, add_special_tokens=False))
    return ids, metas, b"".join(blobs)
