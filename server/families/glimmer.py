# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Muse Glimmer 1.5 (30B dense multimodal + DFlash-2) family adapter for hive_server.py.

Implements:
- Standard HuggingFace BPE tokenizer (202,048 vocab) with native Muse Glimmer 1.5 chat template.
- Reasoning effort mapping (low / medium / high / xhigh; default xhigh).
- Multi-channel assistant output parsing (`to=self`, `to=commentary`, `to=user`, and `<atem:function_calls>`).
- ViT-G/14 image preprocessing (aspect-preserving patch*merge=28 resize, max 4096 tokens, 0.5/0.5 BF16 LUT,
  temporal_patch_size=2 duplication -> [gh*gw, 1176] bf16).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import base64
import io
import itertools
import json
import math
import os
import re
import urllib.request
from typing import Any

TOK = None
_TOK_ADDS_BOS: bool = False
FAMILY = "muse_glimmer"
REWINDS = True
PRESERVES_HISTORY_REASONING = True

THINK_START = " to=self<|message|>"
THINK_END = "<|eom|><|start|>assistant to=user<|message|>"
THINK_END_PREFIX = "<|eom|>"
THINK_END_RE = re.compile(r"<\|eom\|>\s*(?:<\|start\|>assistant\s+)?(?:to=[^\s<]+<\|message\|>)?")
THINK_END_FULL_RE = re.compile(r"<\|eom\|>\s*(?:<\|start\|>assistant\s+)?to=([^\s<]+)<\|message\|>")
OPEN_HEADER_RE = re.compile(r"^\s*(?:<\|start\|>assistant\s+)?to=([^\s<]+)<\|message\|>")
THINK_OPENED_BY_MODEL = True
TOOL_START = "<atem:function_calls>"
TOOL_CALL_START = "<atem:function_calls>"


def may_be_open_header(buf: str) -> bool:
    """Return True if `buf` may still grow into an opening `to=<recipient><|message|>` channel header."""
    s = buf.lstrip()
    if not s:
        return True
    if len(s) >= 128:
        return False
    if "<|start|>assistant".startswith(s):
        return True
    if s.startswith("<|start|>assistant"):
        rem = s[len("<|start|>assistant"):]
        if not rem:
            return True
        if not rem[0].isspace():
            return False
        s = rem.lstrip()
        if not s:
            return True
    if "to=".startswith(s):
        return True
    if s.startswith("to="):
        after = s[3:]
        if "<" not in after:
            return not any(c.isspace() for c in after)
        lt = after.index("<")
        if any(c.isspace() for c in after[:lt]):
            return False
        return "<|message|>".startswith(after[lt:])
    return False


def strip_stream_tail(buf: str) -> str:
    """Strip any incomplete or trailing Muse Glimmer channel markers before final SSE flush."""
    out = THINK_END_FULL_RE.sub("", buf) if "<|eom|>" in buf else buf
    if "to=" in out or "<|start|>" in out:
        out = OPEN_HEADER_RE.sub("", out)
    idx = out.rfind("<|eom|>")
    if idx >= 0 and not out[idx + len("<|eom|>"):].strip():
        out = out[:idx]
    elif idx >= 0:
        tail = out[idx + len("<|eom|>"):].lstrip()
        if may_be_open_header(tail):
            out = out[:idx]
    return out

MEDIA_TYPES = ("image", "image_url", "video", "video_url")
IMAGE_PAD = "<|patch|>"

STOP_IDS: list[int] = [200001, 200008]
EOS_TEXTS: list[str] = ["<|end_of_text|>", "<|eot|>"]

_PATCH: int = 14
_MERGE: int = 2
_TEMPORAL: int = 2
_MAX_IMAGE_TOKENS: int = 4096
_RESCALE_FACTOR: float = 1.0 / 255.0
_IMAGE_MEAN: tuple[float, float, float] = (0.5, 0.5, 0.5)
_IMAGE_STD: tuple[float, float, float] = (0.5, 0.5, 0.5)
_VALID_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh")
_DEFAULT_EFFORT: str = "xhigh"

_MSG_SEG_RE = re.compile(
    r"(?:<\|start\|>assistant)?\s*to=([^\s<]+)<\|message\|>(.*?)(?=<\|eom\|>|<\|eot\|>|<\|end_of_text\|>|$)",
    re.DOTALL,
)
_ATEM_INVOKE_RE = re.compile(
    r'<atem:invoke\s+name="([^"]+)">\s*(.*?)</atem:invoke>',
    re.DOTALL,
)
_ATEM_PARAM_RE = re.compile(
    r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>',
    re.DOTALL,
)


def _xml_unescape(s: str) -> str:
    if "&" not in s:
        return s
    return (
        s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
        .replace("&amp;", "&")
    )


def init(tok, cfg: dict, ckpt: str | None = None) -> None:
    global TOK, _TOK_ADDS_BOS, STOP_IDS, EOS_TEXTS, _PATCH, _MERGE, _TEMPORAL, _MAX_IMAGE_TOKENS
    global _RESCALE_FACTOR, _IMAGE_MEAN, _IMAGE_STD
    TOK = tok
    _TOK_ADDS_BOS = False
    if tok is not None:
        try:
            _TOK_ADDS_BOS = len(tok.encode("x")) > len(tok.encode("x", add_special_tokens=False))
        except Exception:
            _TOK_ADDS_BOS = False
    vc = cfg.get("vision_config") or {}
    if vc:
        _PATCH = int(vc.get("patch_size", _PATCH))
        _MERGE = int(vc.get("merge_size", _MERGE))
        _TEMPORAL = int(vc.get("patch_temporal", _TEMPORAL))

    stop_ids: list[int] = []
    tc = cfg.get("text_config") or cfg
    for key in ("eos_token_id",):
        v = tc.get(key)
        if isinstance(v, list):
            stop_ids.extend(int(x) for x in v)
        elif isinstance(v, int):
            stop_ids.append(int(v))

    if ckpt:
        gen_path = os.path.join(ckpt, "generation_config.json")
        if os.path.isfile(gen_path):
            try:
                with open(gen_path, encoding="utf-8") as f:
                    g = json.load(f)
                gv = g.get("eos_token_id")
                if isinstance(gv, list):
                    stop_ids = [int(x) for x in gv]
                elif isinstance(gv, int):
                    stop_ids = [int(gv)]
            except Exception:
                pass
        proc_path = os.path.join(ckpt, "processor_config.json")
        if os.path.isfile(proc_path):
            try:
                with open(proc_path, encoding="utf-8") as f:
                    pc = json.load(f)
                ip = pc.get("image_processor") or {}
                _PATCH = int(ip.get("patch_size", _PATCH))
                _MERGE = int(ip.get("merge_size", _MERGE))
                _TEMPORAL = int(ip.get("temporal_patch_size", _TEMPORAL))
                _MAX_IMAGE_TOKENS = int(ip.get("max_image_tokens", _MAX_IMAGE_TOKENS))
                _RESCALE_FACTOR = float(ip.get("rescale_factor", _RESCALE_FACTOR))
                if ip.get("image_mean"):
                    _IMAGE_MEAN = tuple(float(x) for x in ip["image_mean"][:3])
                if ip.get("image_std"):
                    _IMAGE_STD = tuple(float(x) for x in ip["image_std"][:3])
            except Exception:
                pass

    if tok is not None:
        for t in ("<|end_of_text|>", "<|eot|>"):
            tid = tok.convert_tokens_to_ids(t)
            if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
                stop_ids.append(tid)
    if stop_ids:
        STOP_IDS = list(dict.fromkeys(stop_ids))
    EOS_TEXTS = ["<|end_of_text|>", "<|eot|>"]


def defaults() -> dict:
    return {"temperature": 1.0, "top_p": 0.95, "top_k": 64}


def nothink_mode() -> str:
    return "low"


def effort_from_request(body: dict) -> tuple[str, str]:
    raw_strength = body.get("reasoning_strength")
    if isinstance(raw_strength, (int, float)) and not isinstance(raw_strength, bool):
        n = max(1, min(1024, int(raw_strength)))
        return "thinking", f"strength:{n}"
    raw = body.get("reasoning_effort")
    if raw is None:
        r = body.get("reasoning")
        if isinstance(r, dict):
            raw = r.get("effort")
    if raw is None:
        th = body.get("thinking")
        if isinstance(th, dict):
            if th.get("type") == "disabled":
                raw = "low"
            else:
                raw = th.get("effort") or _DEFAULT_EFFORT
        elif th is False:
            raw = "low"
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s.startswith("strength:") and s[9:].isdigit():
            n = max(1, min(1024, int(s[9:])))
            return "thinking", f"strength:{n}"
        if s.isdigit():
            n = max(1, min(1024, int(s)))
            return "thinking", f"strength:{n}"
        if s in ("none", "off", "disabled", "minimal", "low"):
            return "thinking", "low"
        if s in ("med", "medium"):
            return "thinking", "medium"
        if s in ("high",):
            return "thinking", "high"
        if s in ("xhigh", "max", "maximum"):
            return "thinking", "xhigh"
    return "thinking", _DEFAULT_EFFORT


def _normalize_tool_calls(tcs: list) -> list:
    if all(
        isinstance(tc, dict)
        and isinstance(tc.get("function"), dict)
        and isinstance(tc["function"].get("arguments"), dict)
        for tc in tcs
    ):
        return tcs
    fixed_tcs = []
    for tc in tcs:
        tcc = dict(tc)
        fn = dict(tcc.get("function") or {})
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                parsed = json.loads(args) if args.strip() else {}
                fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
            except Exception:
                fn["arguments"] = {"raw": args}
        elif not isinstance(args, dict):
            fn["arguments"] = {}
        tcc["function"] = fn
        fixed_tcs.append(tcc)
    return fixed_tcs


def _normalize_content_list(content: list, media: list[dict]) -> list:
    parts = []
    for p in content:
        if not isinstance(p, dict):
            parts.append({"type": "text", "text": str(p)})
            continue
        pt = p.get("type", "")
        if pt in ("image", "input_image", "image_url"):
            media.append(p)
            parts.append({"type": "image"})
        elif pt in ("video", "input_video", "video_url"):
            media.append(p)
            parts.append({"type": "video"})
        else:
            parts.append(p)
    return parts


def _normalize_messages(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    norm: list[dict] = []
    media: list[dict] = []
    for m in messages:
        content = m.get("content")
        tcs = m.get("tool_calls")
        c_is_list = isinstance(content, list)
        if not c_is_list and not tcs:
            norm.append(m)
            continue
        nm = dict(m)
        if c_is_list:
            nm["content"] = _normalize_content_list(content, media)
        if tcs:
            nm["tool_calls"] = _normalize_tool_calls(tcs)
        norm.append(nm)
    return norm, media


def _template_date_enabled() -> bool:
    """Whether Glimmer's chat_template injects `Current date: YYYY-MM-DD.` via strftime_now().

    Defaults to on (`1`) to match upstream checkpoint rendering. Set `HIVE_GLIMMER_TEMPLATE_DATE=0`
    when clients supply their own date/timestamps so long-lived KV prefix caches survive midnight
    without diverging at token 40 and HintProbeCache remains active.
    """
    return os.environ.get("HIVE_GLIMMER_TEMPLATE_DATE", "1").strip().lower() not in ("0", "false", "off", "no")


def template_reads_clock() -> bool:
    """Return True if encode_messages() lets the Jinja chat template read wall-clock date."""
    return _template_date_enabled()


def encode_messages(
    messages: list[dict],
    thinking_mode: str = "thinking",
    reasoning_effort: str | None = None,
    tools: list[dict] | None = None,
    return_multi_modal_data: bool = False,
    **kwargs,
):
    del thinking_mode
    custom_strength: int | None = None
    if isinstance(reasoning_effort, str) and reasoning_effort.startswith("strength:") and reasoning_effort[9:].isdigit():
        custom_strength = max(1, min(1024, int(reasoning_effort[9:])))
        effort = "low" if custom_strength <= 12 else ("medium" if custom_strength <= 64 else ("high" if custom_strength <= 256 else "xhigh"))
    else:
        effort = reasoning_effort if reasoning_effort in _VALID_EFFORTS else _DEFAULT_EFFORT
    eff_tools = list(tools) if tools else []
    norm_msgs: list[dict] = []
    media: list[dict] = []
    for m in messages:
        has_m_tools = "tools" in m
        content = m.get("content")
        c_is_list = isinstance(content, list)
        tcs = m.get("tool_calls")
        if not has_m_tools and not c_is_list and not tcs:
            norm_msgs.append(m)
            continue
        nm = dict(m)
        if has_m_tools:
            m_tools = nm.pop("tools", None)
            if m_tools:
                eff_tools.extend(m_tools)
                # Drop synthetic empty system message injected solely to carry tools by hive_server.py
                if nm.get("role") == "system" and not (content or ""):
                    continue
        if c_is_list:
            nm["content"] = _normalize_content_list(content, media)
        if tcs:
            nm["tool_calls"] = _normalize_tool_calls(tcs)
        norm_msgs.append(nm)
    if custom_strength is not None:
        line = f"Reasoning strength: {custom_strength}."
        if norm_msgs and norm_msgs[0].get("role") in ("system", "developer"):
            c0 = norm_msgs[0].get("content")
            if isinstance(c0, str):
                if "reasoning strength:" not in c0.lower():
                    norm_msgs[0] = dict(norm_msgs[0], content=(c0.rstrip() + "\n\n" + line).strip())
            elif isinstance(c0, list):
                joined_c0 = " ".join(str(p.get("text") or "") for p in c0 if isinstance(p, dict))
                if "reasoning strength:" not in joined_c0.lower():
                    new_parts = list(c0) + [{"type": "text", "text": "\n\n" + line}]
                    norm_msgs[0] = dict(norm_msgs[0], content=new_parts)
            else:
                norm_msgs.insert(0, {"role": "system", "content": line})
        else:
            norm_msgs.insert(0, {"role": "system", "content": line})
    tpl_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "reasoning_effort": effort,
    }
    if "current_date" in kwargs and kwargs["current_date"] is not None:
        tpl_kwargs["current_date"] = kwargs["current_date"]
    elif not _template_date_enabled():
        tpl_kwargs["current_date"] = ""
    if eff_tools:
        tpl_kwargs["tools"] = eff_tools
    if kwargs.get("response_format") is not None:
        tpl_kwargs["response_format"] = kwargs["response_format"]
    prompt = TOK.apply_chat_template(norm_msgs, **tpl_kwargs)
    if _TOK_ADDS_BOS and prompt.startswith("<|begin_of_text|>"):
        prompt = prompt[len("<|begin_of_text|>"):]
    if return_multi_modal_data:
        return prompt, {"images": media}
    return prompt


def _coerce_param(val: str, schema: dict | None) -> Any:
    if schema:
        t = schema.get("type")
        if t == "string":
            return val
        if t in ("integer", "number", "boolean", "array", "object", "null"):
            try:
                return json.loads(val)
            except Exception:
                pass
    s = val.strip()
    if s in ("true", "false", "null") or (s and s[0] in "[{"):
        try:
            return json.loads(s)
        except Exception:
            pass
    return val


def _tool_param_schemas(tools: list[dict] | None) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    if not tools:
        return out
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) and "function" in t else t
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        props = (fn.get("parameters") or {}).get("properties") or {}
        if name and isinstance(props, dict):
            out[str(name)] = props
    return out


def _glimmer_props_for(tools: list[dict] | None, name: str, cache: dict[str, dict[str, dict]]) -> dict[str, dict]:
    got = cache.get(name)
    if got is not None:
        return got
    found: dict[str, dict] = {}
    if isinstance(tools, (list, tuple)):
        for t in reversed(tools):
            fn = t.get("function") if isinstance(t, dict) and "function" in t else t
            if isinstance(fn, dict) and str(fn.get("name") or "") == name:
                props = (fn.get("parameters") or {}).get("properties") or {}
                if isinstance(props, dict):
                    found = props
                break
    elif tools:
        cache.update(_tool_param_schemas(tools))
        return cache.get(name, {})
    cache[name] = found
    return found


def parse_tool_calls(text: str, tools=None) -> list[dict]:
    if "<atem:invoke" not in text:
        return []
    props_cache: dict[str, dict[str, dict]] = {}
    calls: list[dict] = []
    for m in _ATEM_INVOKE_RE.finditer(text):
        name = _xml_unescape(m.group(1)).strip()
        body = m.group(2)
        props = _glimmer_props_for(tools, name, props_cache) if tools else {}
        args: dict[str, Any] = {}
        for pm in _ATEM_PARAM_RE.finditer(body):
            pname = _xml_unescape(pm.group(1))
            pval = pm.group(2)
            args[pname] = _coerce_param(pval, props.get(pname))
        calls.append({
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        })
    return calls


def parse_message_from_completion_text(text: str, thinking_mode: str = "thinking", tools=None) -> dict:
    del thinking_mode
    cleaned = text
    for e in EOS_TEXTS:
        cleaned = cleaned.replace(e, "")

    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[dict] = []

    matches = list(_MSG_SEG_RE.finditer(cleaned))
    if not matches:
        # Fallback if model omitted recipient header
        tc = parse_tool_calls(cleaned, tools) if TOOL_START in cleaned else []
        out: dict[str, Any] = {"content": cleaned.strip() if not tc else ""}
        if tc:
            out["tool_calls"] = tc
        return out

    for m in matches:
        recip = m.group(1).strip()
        body = m.group(2)
        if recip == "self":
            if body.strip():
                reasoning_parts.append(body.strip())
        elif TOOL_START in body:
            before, _, after = body.partition(TOOL_START)
            if recip in ("user", "commentary") and before.strip():
                content_parts.append(before.strip())
            tool_calls.extend(parse_tool_calls(TOOL_START + after, tools))
        elif recip in ("user", "commentary"):
            if body.strip():
                content_parts.append(body.strip())
        else:
            # Tool recipient without full atem wrapper fallback
            tc = parse_tool_calls(body, tools)
            if tc:
                tool_calls.extend(tc)
            elif body.strip():
                content_parts.append(body.strip())

    out = {"content": "\n".join(content_parts).strip()}
    if reasoning_parts:
        out["reasoning_content"] = "\n".join(reasoning_parts).strip()
    if tool_calls:
        out["tool_calls"] = tool_calls
    return out


def extract_turn_memo_pair(text: str) -> tuple[str, str] | None:
    """Extract exact unstripped (raw_self_reasoning, raw_user_content) for a clean 2-channel `[self -> user]` turn.

    Used by hive_server.ReasoningMemo so stateful clients that omit `reasoning_content` on historical final
    assistant messages still render byte-for-byte identical `<|start|>assistant to=self...<|eom|>...to=user...<|eot|>`
    tokens and reuse 100% of the live VRAM KV cache up to `<|eot|>` without rewinding.
    """
    if not text or TOOL_START in text:
        return None
    # Keep trailing EOS markers (<|eot|>/<|end_of_text|>) intact during regex scan so `$` never drops a trailing '\n'.
    has_eos = any(e in text for e in EOS_TEXTS)
    src = text if has_eos else (text + "<|eot|>")
    matches = list(_MSG_SEG_RE.finditer(src))
    if len(matches) != 2:
        return None
    r0, b0 = matches[0].group(1).strip(), matches[0].group(2)
    r1, b1 = matches[1].group(1).strip(), matches[1].group(2)
    if r0 != "self" or r1 != "user" or not b0 or not b1.strip():
        return None
    return b0, b1


# ---- ViT-G/14 Multimodal Image Preprocessing --------------------------------------------------------------------------
def get_aspect_ratio_preserving_size(height: int, width: int, patch_size: int = 28, max_tokens: int = 4096) -> tuple[int, int]:
    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive")
    ih = height / patch_size
    iw = width / patch_size
    ratio = iw / ih if ih > 0 else 1.0
    if ih * iw > max_tokens:
        ih = (max_tokens / ratio) ** 0.5
        iw = ih * ratio
    candidates = list(set(itertools.product([math.floor(ih), math.ceil(ih)], [math.floor(iw), math.ceil(iw)])))
    candidates = [(ph, pw) for ph, pw in candidates if ph >= 1 and pw >= 1 and ph * pw <= max_tokens]
    if not candidates:
        candidates = [(max(1, round(ih)), max(1, round(iw)))]
    ph, pw = min(candidates, key=lambda g: abs(g[0] / g[1] - height / width))
    return ph * patch_size, pw * patch_size


def image_token_count(gh: int, gw: int) -> int:
    return (gh // _MERGE) * (gw // _MERGE)


def image_span_ids(gh: int, gw: int, tok) -> list[int]:
    img_id = tok.convert_tokens_to_ids(IMAGE_PAD)
    return [int(img_id)] * image_token_count(gh, gw)


_GLIMMER_BF16_LUT_KEY: tuple | None = None
_GLIMMER_BF16_LUT = None


def _get_bf16_lut():
    global _GLIMMER_BF16_LUT_KEY, _GLIMMER_BF16_LUT
    key = (_RESCALE_FACTOR, _IMAGE_MEAN, _IMAGE_STD)
    if _GLIMMER_BF16_LUT is not None and _GLIMMER_BF16_LUT_KEY == key:
        return _GLIMMER_BF16_LUT
    import numpy as np

    vals = np.arange(256, dtype=np.float32) * np.float32(_RESCALE_FACTOR)
    lut = np.empty((3, 256), dtype=np.uint16)
    for c in range(3):
        f = (vals - np.float32(_IMAGE_MEAN[c])) / np.float32(_IMAGE_STD[c])
        u = f.view(np.uint32)
        lsb = (u >> np.uint32(16)) & np.uint32(1)
        lut[c] = ((u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    _GLIMMER_BF16_LUT = lut
    _GLIMMER_BF16_LUT_KEY = key
    return lut


def _part_url(p: dict) -> str:
    t = p.get("type")
    v = p.get("image_url") if t == "image_url" else p.get(t)
    if isinstance(v, dict):
        v = v.get("url")
    if v is None and isinstance(p.get("source"), dict):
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
    raise ValueError("media URL must be a data: or http(s) URL")


def image_part_bytes(part: dict) -> bytes:
    return _fetch(_part_url(part))


def image_cache_key() -> tuple:
    return ("glimmer", _PATCH, _MERGE, _TEMPORAL, _MAX_IMAGE_TOKENS, _RESCALE_FACTOR, _IMAGE_MEAN, _IMAGE_STD)


def image_part_patches(data: bytes) -> tuple[bytes, int, int]:
    """Decode one image -> (bf16 patch bytes [gh*gw, 2*3*14*14=1176], gh, gw)."""
    import numpy as np
    from PIL import Image, UnidentifiedImageError

    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError(f"cannot identify image ({len(data)} bytes)") from e
    w, h = img.size
    th, tw = get_aspect_ratio_preserving_size(h, w, patch_size=_PATCH * _MERGE, max_tokens=_MAX_IMAGE_TOKENS)
    if (tw, th) != (w, h):
        img = img.resize((tw, th), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.uint8)
    lut = _get_bf16_lut()
    gh, gw = th // _PATCH, tw // _PATCH
    out = np.empty((gh, gw, _TEMPORAL, 3, _PATCH, _PATCH), dtype=np.uint16)
    if _IMAGE_MEAN[0] == _IMAGE_MEAN[1] == _IMAGE_MEAN[2] and _IMAGE_STD[0] == _IMAGE_STD[1] == _IMAGE_STD[2]:
        bf = lut[0][arr]  # 1 contiguous SIMD lookup [th, tw, 3] instead of 3 strided gathers + stack
        np.copyto(out[:, :, 0], bf.reshape(gh, _PATCH, gw, _PATCH, 3).transpose(0, 2, 4, 1, 3))
    else:
        for ch in range(3):
            np.copyto(out[:, :, 0, ch], lut[ch][arr[:, :, ch]].reshape(gh, _PATCH, gw, _PATCH).transpose(0, 2, 1, 3))
    for t_idx in range(1, _TEMPORAL):
        out[:, :, t_idx] = out[:, :, 0]
    return memoryview(out).tobytes(), gh, gw


_LAST_BOS_PROBE: tuple[Any, bool] = (None, False)


def prepare_inputs(prompt: str, media: list[dict], tok):
    global _LAST_BOS_PROBE
    if tok is TOK:
        tok_adds_bos = _TOK_ADDS_BOS
    elif _LAST_BOS_PROBE[0] is tok:
        tok_adds_bos = _LAST_BOS_PROBE[1]
    else:
        try:
            tok_adds_bos = len(tok.encode("x")) > len(tok.encode("x", add_special_tokens=False))
        except Exception:
            tok_adds_bos = False
        _LAST_BOS_PROBE = (tok, tok_adds_bos)
    add_spec = tok_adds_bos and not prompt.startswith("<|begin_of_text|>")
    if not media:
        return tok.encode(prompt, add_special_tokens=add_spec), [], b""
    if len(media) > 1:
        with ThreadPoolExecutor(max_workers=min(len(media), 4)) as pool:
            pieces = list(pool.map(lambda p: image_part_patches(image_part_bytes(p)), media))
    else:
        pieces = [image_part_patches(image_part_bytes(p)) for p in media]
    parts = prompt.split(IMAGE_PAD)
    if len(parts) != len(pieces) + 1:
        raise ValueError("image parts and <|patch|> placeholders do not match")
    img_id = tok.convert_tokens_to_ids(IMAGE_PAD)
    if img_id is None or img_id == getattr(tok, "unk_token_id", None):
        raise ValueError("image pad token not found in tokenizer")
    img_id = int(img_id)

    # Encode only text segments and splice [img_id] * n directly (eliminates scanning thousands of repeated <|patch|> strings).
    ids = list(tok.encode(parts[0], add_special_tokens=add_spec))
    metas, blobs = [], []
    for (raw, gh, gw), after in zip(pieces, parts[1:]):
        n = image_token_count(gh, gw)
        start = len(ids)
        ids.extend([img_id] * n)
        if after:
            ids.extend(tok.encode(after, add_special_tokens=False))
        metas.append({"start": start, "n_vit_h": gh, "n_vit_w": gw, "types": [1] * n, "nbytes": len(raw)})
        blobs.append(raw)
    return ids, metas, b"".join(blobs)
