#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""hive API server — OpenAI (/v1/chat/completions) and Anthropic (/v1/messages) compatible. Token ids are handed to the daemon
(hived, hived_glm or hived_qwen) over a Unix socket.
  DeepSeek-V4.1-Flash: tokenization, the chat template, DSML tool-call parsing and image preprocessing reuse the reference
    encoding/ and inference/image_processor shipped with the checkpoint, unchanged.
  GLM-5.3-Flash: the checkpoint's chat_template.jinja through transformers, plus server/families/glm.py (tool-call parsing,
    image and video preprocessing).
  Qwen3.8-Flash-Next: the same, with server/families/qwen.py.

Run: python3 hive_server.py --ckpt /path/to/checkpoint --sock /tmp/hive.sock --port 8430
"""
from __future__ import annotations

import argparse
import asyncio
import atexit
from collections import deque
import concurrent.futures
from contextlib import aclosing, asynccontextmanager, suppress
import hashlib
import hmac
import json
import logging
import math
import os
import re
import socket
import struct
import sys
import tempfile
import time
import threading
import uuid
from array import array
from collections import OrderedDict
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.datastructures import Headers

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    logging.getLogger("uvicorn.access").addFilter(_NoHealthAccess())
    # HIVE_HINT_PARALLEL: spawn the hint render workers in the background so the first long request does not wait for them
    if RENDER_POOL.usable():
        threading.Thread(target=RENDER_POOL.warm, daemon=True).start()
    yield


app = FastAPI(lifespan=_lifespan)

# ---- public exposure ---------------------------------------------------------------------------
# The server has no accounts: whoever can reach the port can run inference and call the control endpoints (sleep/wake/flush).
#   The entrypoint binds 127.0.0.1 unless HIVE_BIND says otherwise; HIVE_API_KEY (optional) requires `Authorization: Bearer <key>` or
#   `x-api-key: <key>` on every endpoint except /health; HIVE_MAX_BODY_MB (default 64) rejects larger request bodies before parsing;
#   HIVE_IMAGE_FETCH=0 limits image inputs to data: URLs (the reference image loader would otherwise fetch http(s) URLs from the server).
API_KEY = os.environ.get("HIVE_API_KEY") or None
MAX_BODY_BYTES = int(float(os.environ.get("HIVE_MAX_BODY_MB") or 64) * 1024 * 1024)
IMAGE_FETCH = os.environ.get("HIVE_IMAGE_FETCH", "1") not in ("", "0")


def _err(message: str, kind: str = "invalid_request_error") -> dict:
    return {"error": {"message": message, "type": kind}}


class ApiKeyGuard:
    """HIVE_API_KEY check as a plain ASGI middleware: the endpoint gets the server's own `receive`, so request.is_disconnected() sees
    the client leave. Measured 2026-10-27 (production deployment and the same image with a probe app): behind Starlette's
    @app.middleware("http") (BaseHTTPMiddleware) a non-streaming request never saw its client disconnect — a batch client gave up
    after 15 minutes and the request generated 982K tokens for two hours; service requests the client had dropped after 300 s
    stayed queued for 18-100 minutes and were computed anyway. The probe app saw the disconnect after 2.0 s without that
    middleware and never with it. Streaming requests noticed it only because a send failed."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if API_KEY and scope.get("type") == "http" and scope.get("path") != "/health":
            h = Headers(scope=scope)
            auth = h.get("authorization", "")
            key = auth[7:] if auth.lower().startswith("bearer ") else h.get("x-api-key", "")
            if not hmac.compare_digest(key.encode(), API_KEY.encode()):
                await JSONResponse(_err("invalid API key", "authentication_error"), status_code=401)(scope, receive, send)
                return
        await self.app(scope, receive, send)


app.add_middleware(ApiKeyGuard)


async def read_body(request):
    """The request's JSON object, or (None, error response): 413 above HIVE_MAX_BODY_MB, 400 for invalid JSON or a non-object body."""
    try:
        cl = int((getattr(request, "headers", None) or {}).get("content-length") or 0)
    except (TypeError, ValueError):
        cl = 0
    if cl > MAX_BODY_BYTES:
        return None, JSONResponse(_err(f"request body larger than {MAX_BODY_BYTES // (1024 * 1024)} MiB"), status_code=413)
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001 — malformed JSON is a client error
        return None, JSONResponse(_err("invalid JSON body"), status_code=400)
    if not isinstance(body, dict):
        return None, JSONResponse(_err("request body must be a JSON object"), status_code=400)
    return body, None


def _check_image_url(u) -> None:
    """Image inputs are data: URLs (or http(s) URLs when HIVE_IMAGE_FETCH is on). Anything else — in particular a filesystem path, which the
    reference image loader would open as a local file — is a request error."""
    ok = isinstance(u, str) and (u.startswith("data:") or (IMAGE_FETCH and u.startswith(("http://", "https://"))))
    if not ok:
        raise ValueError("image_url must be a data: URL" + (" or an http(s) URL" if IMAGE_FETCH else ""))


def check_image_parts(messages) -> None:
    for m in messages or []:
        content = m.get("content") if isinstance(m, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            t = part.get("type")
            if t == "image_url":
                u = part.get("image_url")
                _check_image_url(u if isinstance(u, str) else (u or {}).get("url", "") if isinstance(u, dict) else "")
            elif t == "image":
                src = part.get("source")
                if isinstance(src, dict) and src.get("data") is None:
                    _check_image_url(src.get("url", ""))
CFG: dict = {}
TOK = None
ENC = None  # reference encoding module
IMG = None  # reference image_processor module
ARGS = None
ENCODE_LOCK = threading.Lock()
LOADED_CKPT: str | None = None  # the checkpoint load_modules loaded (RenderPool workers load the same one)
LOADED_BIND = None              # (ENC, TOK) as load_modules left them


class ClosingStreamingResponse(StreamingResponse):
    """Release reservations even when ASGI disconnects before the first iteration."""
    def __init__(self, *args, on_close=None, **kwargs):
        self.on_close = on_close
        super().__init__(*args, **kwargs)

    async def close(self):
        try:
            await self.body_iterator.aclose()
        finally:
            if self.on_close: self.on_close()

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.close()


# ----------------------------------------------------------------------------------------------
FAMILY = "deepseek_v4"   # model family of the checkpoint (config.json model_type); adapter families: ADAPTER_FAMILIES
STOP_IDS: list = []      # stop token ids (DeepSeek: the tokenizer's eos; GLM: config eos_token_id list; Qwen: generation_config eos list)
# model_type → adapter module in server/families (the checkpoint's chat template through transformers + the module's parsing / media)
ADAPTER_FAMILIES = {"glm5_next": "glm", "qwen4_exp": "qwen", "qwen4_moe": "qwen4", "qwen3_5": "q27", "gemma4_unified": "gemma", "hy_v4_flash": "hy4", "mistral_large5": "ml5", "muse_glimmer": "glimmer"}


def adapter_family() -> bool:
    """True for a family served through a server/families adapter (GLM, Qwen) rather than DeepSeek's reference encoding."""
    return FAMILY in ADAPTER_FAMILIES


def rewinding_family() -> bool:
    """A family whose daemon rewinds its live KV (families/<x>.REWINDS — Gemma): it continues a request that shares only a prefix of the
    live state from that state, so it needs no generation-suffix hints (their cuts would only leave snapshots)."""
    return adapter_family() and bool(getattr(ENC, "REWINDS", False))
EOS_TEXTS: list = []     # their text forms (stripped from completions)


def load_modules(ckpt: str):
    """Load the checkpoint's tokenizer and encoding (_load_modules) and record what was loaded: the hint render pool (RenderPool)
    starts its worker processes from the same checkpoint and is used only while these objects are still the ones in place."""
    global LOADED_CKPT, LOADED_BIND
    _load_modules(ckpt)
    LOADED_CKPT, LOADED_BIND = os.path.abspath(ckpt), (ENC, TOK)


def _load_modules(ckpt: str):
    global TOK, ENC, IMG, FAMILY, STOP_IDS, EOS_TEXTS, DSML_START
    try:
        with open(os.path.join(ckpt, "config.json")) as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        cfg = {}
    if not cfg.get("model_type"):
        try:
            with open(os.path.join(ckpt, "params.json")) as f:
                pcfg = json.load(f)
            if isinstance(pcfg, dict) and pcfg.get("hybrid_layer_pattern") and pcfg.get("gdp"):
                cfg = dict(pcfg)
                cfg["model_type"] = "mistral_large5"
        except (OSError, ValueError):
            pass
    if cfg.get("model_type") in ADAPTER_FAMILIES:
        import importlib

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        fam = importlib.import_module("families." + ADAPTER_FAMILIES[cfg["model_type"]])

        if hasattr(fam, "load_tokenizer"):
            TOK = fam.load_tokenizer(ckpt)
        elif cfg.get("model_type") == "qwen4_moe":
            from transformers import AutoTokenizer

            try:
                TOK = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
            except Exception as e:
                print(f"[server] Qwen4Tokenizer (tiktoken) load failed ({type(e).__name__}: {e}); falling back to tokenizer-compat")
                TOK = AutoTokenizer.from_pretrained(ckpt, subfolder="tokenizer-compat")
        else:
            from transformers import AutoTokenizer

            TOK = AutoTokenizer.from_pretrained(ckpt)
        if fam.FAMILY in ("qwen4_exp", "qwen4_moe", "qwen3_5", "gemma4_unified", "hy_v4_flash", "mistral_large5", "muse_glimmer"):
            fam.init(TOK, cfg, ckpt)  # stop ids from generation_config.json / tekken.json
        else:
            fam.init(TOK, cfg)
        ENC, FAMILY, STOP_IDS, EOS_TEXTS, DSML_START = fam, fam.FAMILY, list(fam.STOP_IDS), list(fam.EOS_TEXTS), fam.TOOL_START
        print(f"[server] family {FAMILY}: stop ids {STOP_IDS} · non-thinking requests -> {fam.nothink_mode()}")
        return
    sys.path.insert(0, os.path.join(ckpt, "encoding"))
    sys.path.insert(0, os.path.join(ckpt, "inference"))
    import encoding as enc  # noqa

    ENC = enc
    try:
        import image_processor as ip  # noqa

        IMG = ip
    except Exception as e:  # e.g. no PIL: text-only
        print("[server] image_processor unavailable:", e)
    from transformers import AutoTokenizer

    TOK = wrap_spellings(AutoTokenizer.from_pretrained(ckpt))
    STOP_IDS, EOS_TEXTS = [TOK.eos_token_id], [TOK.eos_token]


def family_default(key: str, fallback, thinking_mode: str | None = None):
    """A sampling default of the adapter family's model (families/*.py defaults()), else the server's fallback. A family whose
    recommended values differ by mode takes the request's thinking mode (defaults(thinking_mode)); the others take no argument.
    A request's own value always wins — this fills only the fields it leaves out."""
    if not (adapter_family() and hasattr(ENC, "defaults")):
        return fallback
    try:
        d = ENC.defaults(thinking_mode) if getattr(ENC, "DEFAULTS_BY_MODE", False) else ENC.defaults()
    except Exception:  # noqa: BLE001 — a family default never fails a request
        d = {}
    return d.get(key, fallback)


def think_end() -> str:
    """The text that closes the reasoning of a thinking response (adapter families: their THINK_END)."""
    return getattr(ENC, "THINK_END", "</think>") if adapter_family() else "</think>"


def _find_think_end(text: str) -> tuple[int, int]:
    """Return (start, end) of the closing reasoning marker in `text`, or (-1, -1)."""
    s, e, _ = _find_think_end_recip(text)
    return (s, e)


def _find_think_end_recip(text: str) -> tuple[int, int, str]:
    """Return (start, end, recipient) of the closing reasoning/channel marker in `text`, or (-1, -1, '')."""
    if adapter_family():
        rx = getattr(ENC, "THINK_END_FULL_RE", None)
        if rx is not None:
            pfx = getattr(ENC, "THINK_END_PREFIX", "")
            pos = text.find(pfx) if pfx else 0
            if pos < 0:
                return (-1, -1, "")
            m = rx.search(text, pos)
            if not m:
                return (-1, -1, "")
            recip = m.group(1) if m.lastindex else ""
            return (m.start(), m.end(), recip)
    te = think_end()
    j = text.find(te)
    return (j, j + len(te), "") if j >= 0 else (-1, -1, "")


def _think_end_hold(buf: str) -> int:
    """Trailing characters of `buf` that may be an incomplete closing reasoning marker."""
    if adapter_family():
        rx = getattr(ENC, "THINK_END_FULL_RE", None)
        if rx is not None:
            pfx = getattr(ENC, "THINK_END_PREFIX", "<|eom|>")
            i = buf.rfind(pfx)
            if i >= 0 and len(buf) - i < 160:
                return len(buf) - i
            return _tag_hold(buf, pfx)
    return _tag_hold(buf, think_end())


def tool_starts() -> tuple[str, ...]:
    """Markers that open a tool block in streaming and stop-string filtering (adapter families may also emit a bare call tag)."""
    if adapter_family():
        alt = getattr(ENC, "TOOL_CALL_START", None)
        if isinstance(alt, str) and alt and alt != DSML_START:
            return (DSML_START, alt)
    return (DSML_START,)


def _find_tool_start(text: str, start: int = 0) -> tuple[int, str]:
    best, tag = -1, ""
    for m in tool_starts():
        j = text.find(m, start)
        if j >= 0 and (best < 0 or j < best):
            best, tag = j, m
    return best, tag


def _tool_tag_hold(buf: str) -> int:
    return max((_tag_hold(buf, m) for m in tool_starts()), default=0)


def eos_texts() -> list:
    """Stop-token texts to strip; before load_modules ran (tests that install a tokenizer directly) the tokenizer's own eos."""
    return EOS_TEXTS or [TOK.eos_token]


def stop_ids() -> list:
    return list(STOP_IDS) or [TOK.eos_token_id]


def strip_eos(text: str) -> str:
    for e in eos_texts():
        text = text.replace(e, "")
    return text


class VisionArgs:
    """The args fields image_processor expects (the vision_* names of the reference ModelArgs)."""

    def __init__(self, cfg: dict):
        v = cfg.get("vision_config", {})
        self.vision_patch_size = v.get("patch_size", 14)
        self.vision_downsample_ratio = v.get("downsample_ratio", 3)
        self.vision_max_n_token = v.get("max_image_tokens", 1024)
        self.vision_min_pixels = v.get("min_pixels", 295936)
        self.vision_max_wh_ratio = v.get("max_wh_ratio")
        self.image_token_id = cfg.get("image_token_id", 129264)
        self.vision_enabled = True


# ----------------------------------------------------------------------------------------------
def effort_from_request(body: dict) -> tuple[str, Any]:
    """Extract thinking_mode and reasoning_effort from OpenAI/Anthropic fields. Default = thinking, 75 (DeepSeek's official default "high")."""
    if adapter_family():
        return ENC.effort_from_request(body)
    kw = body.get("chat_template_kwargs")
    kw = kw if isinstance(kw, dict) else {}
    thinking = kw.get("thinking", kw.get("enable_thinking"))
    effort = kw.get("reasoning_effort", body.get("reasoning_effort"))
    if isinstance(body.get("reasoning"), dict):
        effort = body["reasoning"].get("effort", effort)
    # Effort levels follow the official mapping: DeepSeek_V41_Tech_Report.pdf §5.3.2-5.3.3 and appendix B.3, and
    #   encoding.py (REASONING_EFFORT_MAPPINGS, DEFAULT "high"). Public API levels low/high/max = 50/75/100, default high (75).
    #   Per the report, "60-80 recovers most of max accuracy with less than half of max's tokens"; 25->100 raises the
    #   8-benchmark reasoning average 67.1->76.3% at ~2.5x output tokens, and 100 costs 1.6-1.8x trajectory length for
    #   marginal gain -> default 75. Client level names low/medium/xhigh map to 50/75/100.
    if effort == "none":
        thinking = False
        effort = None
    effort = {"minimal": 25, "low": 50, "medium": 75, "high": 75, "xhigh": 100, "max": 100}.get(effort, effort)
    # Normalize at the entrance: numeric strings, floats and out-of-range values become an integer in 1..100, unknown strings
    # fall back to the default (the reference encoding asserts on anything else).
    if isinstance(effort, bool):  # bool is a subclass of int — do not let True/False leak through as 1/0
        effort = None
    if effort is not None and not isinstance(effort, int):
        try:
            effort = int(float(effort))
        except (TypeError, ValueError):
            effort = None
    if isinstance(effort, int):
        effort = min(100, max(1, effort))
    if thinking is None:
        thinking = True
    return ("thinking" if thinking else "chat"), (effort if effort is not None else (75 if thinking else None))


# Thinking cap (safety valve, off by default): if the request carries max_thinking_tokens (the name used by SGLang patches)
#   or thinking_token_budget (the vLLM-family name) — top level or inside chat_template_kwargs — then in thinking mode hived
#   forces </think> as soon as the thinking tokens reach N (engine side: the same token flow as streaming, MTP drafts and
#   batched decode — hived.cpp Active::think_cap). Without the field the daemon request is unchanged.
#   Normalization (never rejects): only positive numbers (int, float, numeric string); 0, negatives, bool and non-numbers
#   count as absent. If several names are present, the first valid one in the order top-level max_thinking_tokens ->
#   top-level thinking_token_budget -> kwargs max_thinking_tokens -> kwargs thinking_token_budget wins.
#   WARNING: the model was not trained on truncated thinking — enable it only after checking quality.
THINK_CAP_KEYS = ("max_thinking_tokens", "thinking_token_budget")


def _num(v, default):
    """Normalize a numeric sampling field: a number (int/float, not bool) or numeric string yields its value; anything else (missing, null, non-numeric, NaN, inf) yields default."""
    if v is None or isinstance(v, bool):
        return default
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    if x != x or x in (float("inf"), float("-inf")):
        return default
    return v if isinstance(v, (int, float)) else x


def think_cap_from_request(body: dict):
    kw = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
    for src in (body, kw):
        for k in THINK_CAP_KEYS:
            v = src.get(k)
            if isinstance(v, bool) or v is None:
                continue
            try:
                x = float(v)
            except (TypeError, ValueError):
                continue
            if x == x and 1 <= x < 1e9:
                return int(x)
    return None


_THINK_IDS = None


def think_token_ids():
    """(<think> id, </think> id) — only when the tokenizer has each as a single token (DS V4.1: 128821, 128822). Otherwise None, which disables the cap (absorbed, not rejected)."""
    global _THINK_IDS
    tags = (getattr(ENC, "THINK_START", "<think>"), think_end()) if adapter_family() else ("<think>", "</think>")
    if _THINK_IDS is None or _THINK_IDS[0] is not TOK or _THINK_IDS[1] != tags:
        ids = []
        for tok in tags:
            i = None
            try:
                c = TOK.convert_tokens_to_ids(tok)
                if isinstance(c, int) and c >= 0 and TOK.decode([c]) == tok:
                    i = c
            except Exception:  # noqa: BLE001 — tokenizers differ: if the id cannot be obtained, disable
                i = None
            ids.append(i)
        _THINK_IDS = (TOK, tags, ids[0], ids[1])
    return _THINK_IDS[2], _THINK_IDS[3]


# Answer-span Han / kana / language-mixing filter for Qwen, Hy4 Flash and Mistral Large 5 (engine/include/hive/token_mask.h): with
#   "hanja_filter": true in the body (also inside chat_template_kwargs) or the header x-hanja-filter: 1 the daemon lowers the logits of its
#   token list (multi-ideograph and kana tokens, tools/build_cjk_mask.py -> HIVE_{QWEN,HY4,ML5}_TOKEN_MASK) in the answer span by "hanja_penalty"
#   (a positive number; explicit filter enable without a penalty retains the hard mask).
#   HIVE_HANJA_FILTER_DEFAULT enables a server default with a finite penalty;
#   explicit request flags take precedence. Invalid flags count as absent.


def _penalty(v, default):
    if isinstance(v, bool) or v is None:
        return default
    if isinstance(v, str) and v.strip().lower() in ("inf", "infinity"):
        return float("inf")
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return x if x > 0 and x == x else default


def _flag(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.strip().lower() in ("1", "0", "true", "false", "on", "off"):
        return v.strip().lower() in ("1", "true", "on")
    return None


HANJA_FILTER_DEFAULT = _flag(os.environ.get("HIVE_HANJA_FILTER_DEFAULT", "0")) is True
HANJA_PENALTY_DEFAULT = _penalty(os.environ.get("HIVE_HANJA_PENALTY_DEFAULT"), 5.0)


def hanja_filter_mode(body: dict, headers) -> tuple:
    """Return the request override, then the configured family filter default."""
    if FAMILY not in ("qwen4_exp", "qwen4_moe", "hy_v4_flash", "mistral_large5", "muse_glimmer"):
        return ("off", "family")
    kw = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
    for v in (body.get("hanja_filter"), kw.get("hanja_filter"), headers.get("x-hanja-filter") if headers is not None else None):
        f = _flag(v)
        if f is not None:
            return ("on", _penalty(body.get("hanja_penalty", kw.get("hanja_penalty")), float("inf"))) if f else ("off", "request")
    if HANJA_FILTER_DEFAULT:
        return ("on", _penalty(body.get("hanja_penalty", kw.get("hanja_penalty")), HANJA_PENALTY_DEFAULT))
    return ("off", "default")


_GLIMMER_MASK_SPAN_IDS = None


def glimmer_mask_span_fields() -> dict:
    """Multi-token answer-channel headers (' to=user<|message|>', ' to=commentary<|message|>'), tool-call re-entry
    ('<atem:function_calls>'), and closing '<|eom|>' token for Muse Glimmer 1.5."""
    global _GLIMMER_MASK_SPAN_IDS
    if TOK is None:
        return {}
    if _GLIMMER_MASK_SPAN_IDS is None or _GLIMMER_MASK_SPAN_IDS[0] is not TOK:
        end_seq, end_seq2, start_seq, eom_id = [], [], [], None
        try:
            def _enc_seq(txt: str) -> list[int]:
                seq = list(TOK.encode(txt, add_special_tokens=False))
                return seq if 1 <= len(seq) <= 8 and all(isinstance(x, int) and x >= 0 for x in seq) else []

            end_seq = _enc_seq(" to=user<|message|>")
            end_seq2 = _enc_seq(" to=commentary<|message|>")
            start_seq = _enc_seq("<atem:function_calls>")
            em = _enc_seq("<|eom|>")
            if len(em) == 1:
                eom_id = em[0]
        except Exception:  # noqa: BLE001
            end_seq, end_seq2, start_seq, eom_id = [], [], [], None
        _GLIMMER_MASK_SPAN_IDS = (TOK, end_seq, end_seq2, start_seq, eom_id)
    _, end_seq, end_seq2, start_seq, eom_id = _GLIMMER_MASK_SPAN_IDS
    if not end_seq:
        return {}
    out = {"mask_think_end_seq": list(end_seq), "mask_in_think": True}
    if end_seq2:
        out["mask_think_end_seq2"] = list(end_seq2)
    if start_seq:
        out["mask_think_start_seq"] = list(start_seq)
    if eom_id is not None:
        out["mask_think_start"] = eom_id
    return out


_HANJA_CJK = re.compile(
    "[\u0400-\u052f\u0530-\u058f\u0590-\u05ff\u0600-\u06ff\u0700-\u074f\u0900-\u0dff\u0e00-\u0eff\u10a0-\u10ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
)
_HANJA_HANGUL = re.compile("[\uac00-\ud7a3]")


def hanja_foreign_start(messages) -> bool:
    """The last user message holds ideographs, kana, or another non-Latin script and no Hangul syllable: the answer is expected in that
    language, so the filter's state starts inside a foreign passage (engine/include/hive/token_mask.h) — the first foreign token does not
    pay the shift. A message with Hangul, or with Latin text only, starts as before."""
    for m in reversed(messages if isinstance(messages, list) else []):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            text = c if isinstance(c, str) else " ".join(p.get("text", "") for p in c if isinstance(p, dict) and isinstance(p.get("text"), str)) if isinstance(c, list) else ""
            return bool(_HANJA_CJK.search(text)) and not _HANJA_HANGUL.search(text)
    return False


def hanja_korean_prompt(messages) -> bool:
    """The last user message holds a Hangul syllable: enables gentle line-start continuation inside Korean prose (hive/token_mask.h)."""
    for m in reversed(messages if isinstance(messages, list) else []):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            text = c if isinstance(c, str) else " ".join(p.get("text", "") for p in c if isinstance(p, dict) and isinstance(p.get("text"), str)) if isinstance(c, list) else ""
            return bool(_HANJA_HANGUL.search(text))
    return False


def hanja_filter_wanted(body: dict, headers) -> bool:
    return hanja_filter_mode(body, headers)[0] == "on"


# Allowed tool names (request field "allowed_tools": a list of names beside "tools"; hive/tool_mask.h, docs/configuration.md): the daemon samples a tool name
#   inside a DSML block only from tokens that spell one of these names. The field never reaches the template, the token ids, the session key or the
#   boundary hints — the prompt and its cached prefix are the same with and without it. Absent, null, [], a list without a known name, or "tool_choice":
#   "none" restrict nothing. Off (HIVE_TOOL_MASK=0), another family or a name the vocabulary cannot spell: served unconstrained, and a call outside the
#   list is returned as generated and flagged in the request record (allowed_violation).
_TOOL_MASK_TAGS = None
_TOOL_MASK_VOCAB = None
_TOOL_TRIES: "OrderedDict[tuple, dict | None]" = OrderedDict()
_TOOL_NAME_CLOSERS = ('">\n', '">', '"')   # the reference grammar closes a name with ">\n"; ">" and " leave the rest to the next tokens


def _tool_encoded_names(tools, messages) -> dict:
    """{name the client may list: name written in the prompt} for the tools of this request, including tools a later system message announces."""
    names = {}
    def add(t):
        if not isinstance(t, dict):
            return
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name") if isinstance(fn, dict) else None
        if not isinstance(name, str) or not name:
            return
        ns = t.get("namespace", fn.get("namespace"))
        ns = ns.get("name") if isinstance(ns, dict) else ns
        encoded = f"{ns}::{name}" if isinstance(ns, str) and ns and "::" not in name else name
        names[name] = encoded
        names[encoded] = encoded
    for t in tools if isinstance(tools, list) else ():
        add(t)
    for m in messages if isinstance(messages, list) else ():
        if isinstance(m, dict) and m.get("role") == "system" and isinstance(m.get("tools"), list):
            for t in m["tools"]:
                add(t)
    return names


def allowed_tool_names(body: dict, tools, messages) -> list:
    """The prompt names of the request's allowed tools ([] = no restriction): the field intersected with the request's tools. Listing every tool restricts nothing."""
    field = body.get("allowed_tools")
    if not isinstance(field, list) or not field or body.get("tool_choice") == "none":
        return []
    known = _tool_encoded_names(tools, messages)
    allowed = sorted({known[n] for n in field if isinstance(n, str) and n in known})
    return [] if len(allowed) >= len(set(known.values())) else allowed


def compile_tool_trie(names: list, vocab: dict) -> dict | None:
    """Automaton over the vocabulary's own tokens (hive/tool_mask.h Trie): from each prefix of a name, every token that extends it along a name, or finishes the
    name and closes it. Every spelling the tokenizer can produce stays reachable, not only the canonical one. None when a name cannot be spelled (not printable
    ASCII: the vocabulary's byte-level form differs) — the request is then served unconstrained."""
    if not all(isinstance(n, str) and n and all(0x21 <= ord(c) <= 0x7e and c != '"' for c in n) for n in names):
        return None
    prefixes = sorted({n[:i] for n in names for i in range(len(n))} | set(names))
    index = {p: i for i, p in enumerate(prefixes)}
    first, tok, nxt = [0], [], []
    for p in prefixes:
        edges = {}
        for n in names:
            if not n.startswith(p):
                continue
            rest = n[len(p):]
            for q in range(1, len(rest) + 1):
                t = vocab.get(rest[:q])
                if t is not None:
                    edges[t] = index[p + rest[:q]]
            for closer in _TOOL_NAME_CLOSERS:
                t = vocab.get(rest + closer.replace("\n", "\u010a"))   # byte-level vocabulary form of a newline
                if t is not None:
                    edges[t] = -1
        if not edges:
            return None
        for t, to in sorted(edges.items()):
            tok.append(t)
            nxt.append(to)
        first.append(len(tok))
    return {"first": first, "tok": tok, "next": nxt}


def tool_mask_for(names: list, ids: list) -> dict | None:
    """The daemon's "tool_mask" field for these allowed names, or None (off, another family, a tokenizer without these tag pieces): served unconstrained."""
    global _TOOL_MASK_TAGS, _TOOL_MASK_VOCAB
    if not names or adapter_family() or os.environ.get("HIVE_TOOL_MASK") == "0" or not hasattr(TOK, "get_vocab"):
        return None
    if _TOOL_MASK_VOCAB is None or _TOOL_MASK_VOCAB[0] is not TOK:
        _TOOL_MASK_VOCAB = (TOK, TOK.get_vocab())
        _TOOL_TRIES.clear()
        pieces = [getattr(ENC, "dsml_token", "｜DSML｜"), getattr(ENC, "tool_calls_block_name", " calls"), getattr(ENC, "tool_call_tag_name", " invoke"),
                  getattr(ENC, "tool_parameter_tag_name", " parameter"), " name", '="']
        try:
            coded = [TOK.encode(p, add_special_tokens=False) for p in pieces]
            _TOOL_MASK_TAGS = [int(c[0]) for c in coded] if all(len(c) == 1 for c in coded) else None
        except Exception:  # noqa: BLE001 — a tokenizer that cannot say: off
            _TOOL_MASK_TAGS = None
    if _TOOL_MASK_TAGS is None:
        return None
    key = tuple(names)
    if key not in _TOOL_TRIES:
        _TOOL_TRIES[key] = compile_tool_trie(names, _TOOL_MASK_VOCAB[1])
        while len(_TOOL_TRIES) > 64:
            _TOOL_TRIES.popitem(last=False)
    _TOOL_TRIES.move_to_end(key)
    trie = _TOOL_TRIES[key]
    if trie is None:
        return None
    t_start, t_end = think_token_ids()
    return {"tags": _TOOL_MASK_TAGS, **trie,
            **({"think_end": t_end, "in_think": think_open_at_end(ids, t_start)} if t_end is not None else {}),
            **({"think_start": t_start} if t_start is not None else {})}


def think_open_at_end(ids: list, t_start) -> bool:
    """The prompt ends inside an open thinking block: its last token is <think>, or <think> followed only by whitespace tokens
    (Qwen3.8-Flash-Next's template ends the prompt with "<think>\\n" — with only ids[-1] checked the cap never armed for it)."""
    if not ids or t_start is None:
        return False
    for k in range(len(ids) - 1, max(-1, len(ids) - 4), -1):
        if ids[k] == t_start:
            return True
        if TOK.decode([ids[k]]).strip():
            return False
    return False


# Native response_format (json_object / json_schema) constrained decoding (hive/json_mask.h):
#   Builds a compact binary vocabulary table once on demand (HVOC v1) and passes the parsed schema + thinking
#   boundary tokens to the daemon. Thinking spans stay 100% unconstrained; JSON grammar activates after </think>.
_JSON_VOCAB_LOCK = threading.Lock()
_JSON_VOCAB_CACHE = None  # (TOK, vocab_size, path)
_JSON_TYPE_MASKS = {
    "object": 1 << 0,
    "array": 1 << 1,
    "string": 1 << 2,
    "number": 1 << 3,
    "integer": 1 << 4,
    "boolean": 1 << 5,
    "null": 1 << 6,
}


def _gpt2_unicode_to_bytes() -> dict:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _ensure_json_vocab_file() -> str | None:
    global _JSON_VOCAB_CACHE
    if TOK is None or not hasattr(TOK, "get_vocab"):
        return None
    with _JSON_VOCAB_LOCK:
        if _JSON_VOCAB_CACHE is not None and _JSON_VOCAB_CACHE[0] is TOK and os.path.exists(_JSON_VOCAB_CACHE[2]):
            return _JSON_VOCAB_CACHE[2]
        vocab = TOK.get_vocab()
        if not vocab:
            return None
        max_id = max(vocab.values())
        vsize = max(max_id + 1, int(getattr(TOK, "vocab_size", 0) or 0))
        special_ids = set(getattr(TOK, "all_special_ids", None) or ())
        added = getattr(TOK, "added_tokens_decoder", None) or {}
        for tid, obj in added.items():
            if getattr(obj, "special", False):
                special_ids.add(int(tid))
        id_to_tok = [None] * vsize
        for tok_str, tid in vocab.items():
            if 0 <= tid < vsize:
                id_to_tok[tid] = tok_str
        is_byte_level = ("\u0120" in vocab) and ("\u010a" in vocab)
        u2b = _gpt2_unicode_to_bytes() if is_byte_level else None
        raw_pieces: list[bytes] = [b""] * vsize
        fallback_ids: list[int] = []
        for tid in range(vsize):
            if tid in special_ids:
                continue
            ts = id_to_tok[tid]
            if not ts:
                continue
            if u2b is not None:
                ok = True
                buf = bytearray()
                for ch in ts:
                    b = u2b.get(ch)
                    if b is None:
                        ok = False
                        break
                    buf.append(b)
                if ok:
                    raw_pieces[tid] = bytes(buf)
                    continue
            fallback_ids.append(tid)
        if fallback_ids:
            try:
                decoded = TOK.batch_decode([[tid] for tid in fallback_ids], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                for tid, s in zip(fallback_ids, decoded):
                    raw_pieces[tid] = s.encode("utf-8", errors="ignore")
            except Exception:  # noqa: BLE001
                for tid in fallback_ids:
                    try:
                        raw_pieces[tid] = TOK.decode([tid], skip_special_tokens=False).encode("utf-8", errors="ignore")
                    except Exception:  # noqa: BLE001
                        raw_pieces[tid] = b""
        path = os.path.join(tempfile.gettempdir(), f"hive_json_vocab_{os.getpid()}.bin")
        tmp_path = path + ".tmp"
        special_arr = bytearray(1 if i in special_ids else 0 for i in range(vsize))
        offs = bytearray()
        payload = bytearray()
        cur = 0
        offs.extend(struct.pack("<I", 0))
        for p in raw_pieces:
            payload.extend(p)
            cur += len(p)
            offs.extend(struct.pack("<I", cur))
        with open(tmp_path, "wb") as f:
            f.write(b"HVOC")
            f.write(struct.pack("<II", 1, vsize))
            f.write(special_arr)
            f.write(offs)
            f.write(payload)
        os.replace(tmp_path, path)
        atexit.register(lambda p=path: os.path.exists(p) and os.unlink(p))
        _JSON_VOCAB_CACHE = (TOK, vsize, path)
        return path


def _json_schema_type_mask(tval) -> int:
    if isinstance(tval, str):
        return _JSON_TYPE_MASKS.get(tval, 0x7F)
    if isinstance(tval, list):
        m = 0
        for item in tval:
            if isinstance(item, str):
                m |= _JSON_TYPE_MASKS.get(item, 0)
        return m or 0x7F
    return 0x7F


def json_mask_for(body: dict, ids: list, stop_ids: list) -> dict | None:
    """Build the daemon's 'json_mask' field from OpenAI response_format, or None when inactive."""
    if os.environ.get("HIVE_JSON_MASK") == "0":
        return None
    rf = body.get("response_format")
    if not isinstance(rf, dict):
        return None
    rtype = rf.get("type")
    if rtype not in ("json_object", "json_schema"):
        return None
    vpath = _ensure_json_vocab_file()
    if not vpath:
        return None
    root_mask = _JSON_TYPE_MASKS["object"]
    strict_props = False
    required: list[str] = []
    prop_types: dict[str, int] = {}
    if rtype == "json_schema":
        js = rf.get("json_schema") if isinstance(rf.get("json_schema"), dict) else {}
        sch = js.get("schema") if isinstance(js.get("schema"), dict) else {}
        if "type" in sch:
            root_mask = _json_schema_type_mask(sch["type"])
        props = sch.get("properties")
        if isinstance(props, dict) and props:
            for k, v in props.items():
                if isinstance(k, str):
                    pm = _json_schema_type_mask(v.get("type")) if isinstance(v, dict) and "type" in v else 0x7F
                    prop_types[k] = pm
        req = sch.get("required")
        if isinstance(req, list):
            required = [k for k in req if isinstance(k, str)]
        if sch.get("additionalProperties") is False and prop_types:
            strict_props = True
    t_start, t_end = think_token_ids()
    eos_ids = [int(x) for x in (stop_ids or ()) if isinstance(x, int) and x >= 0]
    if not eos_ids:
        return None
    return {
        "vocab_path": vpath,
        "root_mask": root_mask,
        "strict_props": strict_props,
        "required": required,
        "prop_types": prop_types,
        "eos_ids": eos_ids,
        **({"think_end": t_end, "in_think": think_open_at_end(ids, t_start)} if t_end is not None else {}),
        **({"think_start": t_start} if t_start is not None else {}),
    }


# Thinking-cap exit phrase: when the cap is reached, hived forces this phrase's tokens before </think> (hived.cpp Active::think_exit).
#   Rationale (measured on vLLM): forcing only </think> left 3.7% (6/162) of answers continuing to think inside the
#   answer, exposing the reasoning; adding a transition phrase ("I have enough reasoning. I will now write the final
#   answer...") brought it to 0/162. This phrase replaces "final answer" with "response" because in agent loops the next
#   output may be a tool call rather than an answer.
#   HIVE_THINK_EXIT_TEXT: unset = the default below; empty = no phrase (only </think>).
THINK_EXIT_DEFAULT = "\n\nI have enough reasoning. I will now stop thinking and write the response.\n"
_THINK_EXIT = None


def think_exit_ids() -> list[int]:
    global _THINK_EXIT
    text = os.environ.get("HIVE_THINK_EXIT_TEXT", THINK_EXIT_DEFAULT)
    if _THINK_EXIT is None or _THINK_EXIT[0] is not TOK or _THINK_EXIT[1] != text:
        ids: list[int] = []
        if text:
            try:
                ids = [int(i) for i in TOK.encode(text, add_special_tokens=False)]
            except Exception:  # noqa: BLE001 — tokenization failure: no phrase (only </think>)
                ids = []
        _THINK_EXIT = (TOK, text, ids)
    return _THINK_EXIT[2]


# Leaked preambles after a thinking cut (HIVE_CUT_LEAK_STRIP; unset / "0" = off).
#   Measured 2026-10-16 (DeepSeek-V4.1-Flash, one Korean agent conversation, the 15 responses its 1024-token cap cut, 3 samples each, the real
#   prompts replayed through hived): after a cut the model often writes its unfinished reasoning as English text in front of the tool
#   call ("I have enough understanding. Let me ..."), and once such text is in the history the next answers copy it — 79% of the answers
#   in the later cases started with an English preamble, 14% in the earlier ones. How the thinking is closed did not change that (exit
#   phrase or none, other phrases, closing at a newline or sentence end, a wrap-up phrase k tokens before the cap: 47-58% overall);
#   removing those preambles from the history the model sees did: 49% -> 2% overall, 79% -> 4% in the later cases. Removing only the old
#   exit phrase from the cut reasoning in the history did nothing (51%).
#   So when the cap cuts a response that calls a tool and its content is such a preamble (Latin letters > half of the letters, over 20
#   characters), its fingerprint is kept — on disk, so a restart keeps it — and later requests render that content as empty. Only what
#   the model sees changes: the client's history and what the user sees stay as they are. The same messages always render the same way,
#   so the prompt stays a stable prefix; the one cost is that the request right after a cut re-reads from that response on (the
#   engine's session holds the generated text).
CUT_LEAK_MAX = 50000  # fingerprints kept (oldest dropped first)


class CutLeaks:
    def __init__(self):
        self.keys: OrderedDict = OrderedDict()
        self.lock = threading.Lock()
        self.loaded_from = False  # the file the keys were read from (False = not read yet)

    @staticmethod
    def enabled() -> bool:
        return env_on("HIVE_CUT_LEAK_STRIP")

    @staticmethod
    def path():
        return os.environ.get("HIVE_CUT_LEAK_FILE") or ("/out/cut-leaks.json" if os.path.isdir("/out") else None)

    @staticmethod
    def key(text: str) -> str:
        # Whitespace-insensitive (clients trim or re-join content) and without think tags: after a forced close the model can go on
        #   thinking in the content and close it again with its own </think> before the tool call — clients drop that stray tag from
        #   the content they send back (2026-10-17 04:15 KST: the kept key was the returned content + "</think>", so nothing was
        #   stripped on the next request).
        text = text.replace("<think>", " ").replace("</think>", " ")
        return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()[:20]

    @staticmethod
    def is_leak(text) -> bool:
        t = text.strip() if isinstance(text, str) else ""
        if len(t) <= 20:
            return False
        latin = len(re.findall(r"[A-Za-z]", t))
        hangul = len(re.findall(r"[\uac00-\ud7a3]", t))
        return latin / max(1, latin + hangul) > 0.5

    def _load(self):
        p = self.path()
        if self.loaded_from == p:
            return
        self.loaded_from = p
        self.keys.clear()
        if p:
            try:
                with open(p) as f:
                    for k in json.load(f):
                        self.keys[str(k)] = None
            except (OSError, ValueError, TypeError):  # missing or damaged file: start empty (nothing is stripped)
                self.keys.clear()

    def note(self, content) -> bool:
        """Remember the content of a response the cap cut, when it is a tool call's leaked preamble. True when kept."""
        if not self.enabled() or not self.is_leak(content):
            return False
        k = self.key(content)
        with self.lock:
            self._load()
            self.keys[k] = None
            self.keys.move_to_end(k)
            while len(self.keys) > CUT_LEAK_MAX:
                self.keys.popitem(last=False)
            p = self.path()
            if p:
                try:
                    with open(p + ".tmp", "w") as f:
                        json.dump(list(self.keys), f)
                    os.replace(p + ".tmp", p)
                except OSError:  # not writable: kept in memory only (lost on restart)
                    pass
        return True

    def strip(self, messages):
        """(messages with the kept preambles rendered empty, how many). The list and the changed messages are copies."""
        if not self.enabled() or not isinstance(messages, list):
            return messages, 0
        with self.lock:
            self._load()
            if not self.keys:
                return messages, 0
            out, n = None, 0
            for i, m in enumerate(messages):
                if (isinstance(m, dict) and m.get("role") == "assistant" and m.get("tool_calls") and isinstance(m.get("content"), str)
                        and self.is_leak(m["content"]) and self.key(m["content"]) in self.keys):
                    if out is None:
                        out = list(messages)
                    out[i] = {**m, "content": ""}
                    n += 1
        return (out if out is not None else messages), n


CUT_LEAKS = CutLeaks()


def content_before_tools(text: str, thinking_mode: str) -> str:
    """The content part of a generated text: after </think> (thinking mode) and before the first DSML tool block."""
    if thinking_mode == "thinking":
        j, end = _find_think_end(text)
        if j < 0:
            return ""
        text = text[end:]
    k, _ = _find_tool_start(text)
    return text if k < 0 else text[:k]


_URL_KEYS = frozenset(("url", "image_url", "data", "source"))  # image references: never text


def _map_text(obj, fn):
    """obj with fn applied to every string in it (image references left as they are; tool-call arguments through _map_args); the same
    object when fn changed nothing (fn returns its argument itself then), so requests it does not touch keep their bytes and identity."""
    if isinstance(obj, str):
        return fn(obj)
    if isinstance(obj, list):
        out = [_map_text(x, fn) for x in obj]
        return obj if all(a is b for a, b in zip(out, obj)) else out
    if isinstance(obj, dict):
        out = {k: (v if k in _URL_KEYS else _map_args(v, fn) if k == "arguments" else _map_text(v, fn)) for k, v in obj.items()}
        return obj if all(out[k] is obj[k] for k in obj) else out
    return obj


def _map_args(v, fn):
    """Tool-call arguments are a JSON string the encoder parses and writes again (a spelling can hide there as \\uff5c escapes and come
    back as the real string): parsed and mapped; re-written only when the parsed value changed."""
    if isinstance(v, str):
        try:
            parsed = json.loads(v)
        except Exception:  # noqa: BLE001 — not JSON: plain text
            return fn(v)
        fixed = _map_text(parsed, fn)
        return v if fixed is parsed else json.dumps(fixed, ensure_ascii=False)
    return _map_text(v, fn)


def _inert_text(obj, needle: str, inert: str):
    """obj with every occurrence of needle in its text replaced by inert (see _map_text)."""
    return _map_text(obj, lambda s: s.replace(needle, inert) if needle in s else s)


def inert_image_placeholders(messages: list, tools):
    """The image placeholder written as text (a tool result quoting a chat template, a file, a web page) is read as text.
    Why: the reference encoding raises on it in a message's content ("Message content contains image special token
    '<｜deepseek_image｜>'"), and in a text part, a tool result or tool-call arguments it renders as one more image slot than there
    are images (prepare_vl_inputs: "Found N image tokens but got M images") — either way a 400 on every later request of that
    conversation, since the text stays in its history (2026-10-21, production deployment: a scheduled-job conversation whose tool result held the DS
    chat template source). A zero-width space after its first character makes it ordinary text for the tokenizer; image blocks still
    become the image token. Only text that holds the placeholder changes — any request accepted before keeps its bytes."""
    needle = getattr(ENC, "IMAGE_PLACEHOLDER", None)
    if not isinstance(needle, str) or len(needle) < 2:
        return messages, tools
    inert = needle[0] + "\u200b" + needle[1:]
    return _inert_text(messages, needle, inert), _inert_text(tools, needle, inert)


# Control-token spellings in request text (HIVE_PLAIN_SPELLINGS, default on; "0" = off) — DeepSeek.
#   The DeepSeek tokenizer splits every added-token spelling out of the text before anything else, so "<｜User｜>", "</think>" or
#   "｜DSML｜" written in a message, a tool result, tool-call arguments or a tool definition became the control token itself: a forged
#   turn boundary, a reasoning end or a tool-call marker the client never sent. Measured 2026-11-15 with the checkpoint's tokenizer:
#   "user said: <｜User｜> hi </think> and ｜DSML｜ end" -> ids 128803, 128822, 128825 among the text. A production deployment's
#   conversation store held such text in 10 tool results (web pages and files about chat templates, this server's source) and 2 messages
#   over four weeks.
#   DeepSeek's official encoder keeps those spellings as text, and the community vLLM recipe for this model fixed the same thing the same
#   way (spark-ds41f #449, 2026-10-22: identical ids to the official encoder on 20 chat requests).
#   How: before rendering, every spelling in request text becomes a sentinel of the same length (_SPELL_ESC, the spelling's code
#   character, _SPELL_ESC fill) — so the rendered prompt's spellings are exactly the ones the template wrote, and character offsets
#   in the prompt mean the same with sentinels or spellings. The wrapped tokenizer (SpellingTokenizer) turns a prompt that holds a
#   sentinel into: each template spelling -> its id; the text between -> the checkpoint vocabulary without the added tokens, with the
#   sentinels' spellings restored. Text without a sentinel goes to the tokenizer unchanged, so a request without any spelling keeps its
#   bytes, its ids and its prefix — only conversations that hold such text read again from that place (once).
_SPELL_ESC = "\U0010fffd"   # plane-16 private use; the same character already in request text becomes U+FFFD (it then means nothing)
_SPELL_CODE0 = 0x100000     # code characters: _SPELL_CODE0 + index of the spelling (longest first)


class ControlSpellings:
    """The added-token spellings of a tokenizer, their sentinels and the tokenization of a prompt that holds sentinels."""

    def __init__(self, tok):
        import re
        from tokenizers import Tokenizer
        ids: dict[str, int] = {}
        for i, t in (getattr(tok, "added_tokens_decoder", None) or {}).items():
            text = getattr(t, "content", None) or str(t)
            if any(getattr(t, a, False) for a in ("lstrip", "rstrip", "single_word")):
                raise ValueError(f"added token {text!r} matches with lstrip/rstrip/single_word")   # the split below assumes plain matches
            if len(text) >= 2:
                ids.setdefault(text, int(i))
        if not ids or len(ids) > 0xF000:
            raise ValueError(f"{len(ids)} added tokens")
        texts = sorted(ids, key=lambda x: (-len(x), x))  # longest first: the tokenizer's leftmost-longest match
        self.ids = ids
        self.code = {t: chr(_SPELL_CODE0 + k) for k, t in enumerate(texts)}
        self.text_of = {c: t for t, c in self.code.items()}
        self.find = re.compile("|".join(map(re.escape, texts)))
        # a substring every spelling holds (str.find speed) decides whether the pattern needs to run at all: 2 MB of text without one
        #   took 9.9 ms through the pattern alone (2026-11-15, the checkpoint's 1,283 added tokens)
        anchors = ("｜", "|", "think>", "dsml:", "<", ">")
        need = []
        for t in texts:
            a = next((a for a in anchors if a in t), None)
            if a is None:
                need = None
                break
            if a not in need:
                need.append(a)
        self.anchors = tuple(need) if need is not None else None
        self.mark = re.compile(re.escape(_SPELL_ESC) + "[" + chr(_SPELL_CODE0) + "-" + chr(_SPELL_CODE0 + len(texts) - 1) + "]")
        spec = json.loads(tok.backend_tokenizer.to_str())
        norm = spec.get("normalizer")
        if norm and not (norm.get("type") == "Sequence" and not norm.get("normalizers")):
            raise ValueError("the tokenizer normalizes text (added tokens would match on normalized text)")
        spec["added_tokens"] = []
        self.bare = Tokenizer.from_str(json.dumps(spec))  # the checkpoint vocabulary without the added tokens
        full, plain = list(tok("x")["input_ids"]), list(tok("x", add_special_tokens=False)["input_ids"])
        k = len(full) - len(plain)
        if k < 0 or full[k:] != plain:
            raise ValueError("the tokenizer appends tokens")
        self.lead = full[:k]
        # the split must equal the tokenizer's own on text without sentinels (checked once here, on a prompt of every kind of piece)
        probe = "a" + "b ".join(texts[:32] + texts[-32:]) + " c\n" + texts[-1] + "d"
        mine = self.encode(probe, True)[0]
        if mine != list(tok(probe)["input_ids"]):
            raise ValueError("split tokenization differs from the tokenizer's")

    def _sentinel(self, m) -> str:
        t = m.group()
        return _SPELL_ESC + self.code[t] + _SPELL_ESC * (len(t) - 2)

    def protect(self, s: str) -> str:
        """s with every spelling replaced by its sentinel (the same object when s holds none)."""
        if _SPELL_ESC in s:
            s = s.replace(_SPELL_ESC, "\ufffd")
        elif (self.anchors is not None and not any(a in s for a in self.anchors)) or not self.find.search(s):
            return s
        return self.find.sub(self._sentinel, s)

    def _plain(self, seg: str) -> str:
        """seg with each whole sentinel replaced by its spelling (same length; a sentinel cut by the end of seg stays as it is)."""
        out, prev = [], 0
        for m in self.mark.finditer(seg):
            i = m.start()
            if i < prev:
                continue
            t = self.text_of[m.group()[1]]
            if seg[i + 2:i + len(t)] != _SPELL_ESC * (len(t) - 2):
                continue
            out.append(seg[prev:i])
            out.append(t)
            prev = i + len(t)
        if not out:
            return seg
        out.append(seg[prev:])
        return "".join(out)

    def encode(self, text: str, add_special_tokens: bool = True):
        """(ids, offsets) of a prompt: template spellings -> their ids, the text between -> the vocabulary without added tokens."""
        ids: list[int] = list(self.lead) if add_special_tokens else []
        offs: list[tuple[int, int]] = [(0, 0)] * len(ids)

        def piece(a: int, b: int) -> None:
            if a < b:
                enc = self.bare.encode(self._plain(text[a:b]), add_special_tokens=False)
                ids.extend(enc.ids)
                offs.extend((a + x, a + y) for x, y in enc.offsets)

        pos = 0
        for m in self.find.finditer(text):
            piece(pos, m.start())
            ids.append(self.ids[m.group()])
            offs.append((m.start(), m.end()))
            pos = m.end()
        piece(pos, len(text))
        return ids, offs


class SpellingTokenizer:
    """The checkpoint tokenizer, except that a text holding a ControlSpellings sentinel is tokenized by ControlSpellings.encode.
    Everything else (attributes, decode, other arguments) is the tokenizer's own."""

    _KW_CALL = frozenset(("add_special_tokens", "return_offsets_mapping"))
    _KW_ENCODE = frozenset(("add_special_tokens",))

    def __init__(self, tok, spellings: ControlSpellings):
        self.__dict__["_tok"] = tok
        self.__dict__["_hive_spellings"] = spellings

    def __getattr__(self, name):
        return getattr(self.__dict__["_tok"], name)

    def __call__(self, text, *args, **kw):
        if args or not isinstance(text, str) or _SPELL_ESC not in text or not set(kw) <= self._KW_CALL:
            return self._tok(text, *args, **kw)
        from transformers import BatchEncoding
        ids, offs = self._hive_spellings.encode(text, kw.get("add_special_tokens", True))
        d = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if kw.get("return_offsets_mapping"):
            d["offset_mapping"] = offs
        return BatchEncoding(d)

    def encode(self, text, *args, **kw):
        if args or not isinstance(text, str) or _SPELL_ESC not in text or not set(kw) <= self._KW_ENCODE:
            return self._tok.encode(text, *args, **kw)
        return self._hive_spellings.encode(text, kw.get("add_special_tokens", True))[0]


def wrap_spellings(tok):
    """tok wrapped in SpellingTokenizer, or tok itself when its spellings cannot be handled (logged; request text then tokenizes as before)."""
    try:
        return SpellingTokenizer(tok, ControlSpellings(tok))
    except Exception as e:  # noqa: BLE001
        print(f"[server] \u26a0\ufe0fcontrol spellings in request text stay as before ({type(e).__name__}: {e})"[:300], flush=True)
        return tok


def plain_control_spellings(messages: list, tools):
    """messages and tools with every control-token spelling in their text turned into its sentinel (see ControlSpellings)."""
    sp = getattr(TOK, "__dict__", {}).get("_hive_spellings")
    if sp is None or os.environ.get("HIVE_PLAIN_SPELLINGS", "1") == "0":
        return messages, tools
    return _map_text(messages, sp.protect), _map_text(tools, sp.protect)


def _encode_prompt_full(messages: list[dict], tools, thinking_mode: str, effort) -> tuple[str, list[dict]]:
    """Reference encoding.encode_messages without incremental prefix caching."""
    check_image_parts(messages)
    messages, tools = inert_image_placeholders(messages, tools)
    messages, tools = plain_control_spellings(messages, tools)
    messages = [dict(m) for m in messages]
    if adapter_family():
        # Tools a client announces in a later system message ({"role": "system", "tools": [...]}, e.g. a tool added after the
        #   conversation's first turn, so the head of the prompt stays byte-stable): DeepSeek's reference encoding declares them in
        #   place (render_message: any system message renders its tools). The GLM / Qwen templates declare tools only in the head, so
        #   for them the announced tools join the request's list (the prompt a client listing every tool up front would give).
        announced = []
        for m in messages[1:]:
            if m.get("role") == "system" and isinstance(m.get("tools"), list):
                announced.extend(t for t in m.pop("tools") if isinstance(t, dict))
        if announced:
            have = {((t.get("function") or {}).get("name")) for t in tools or []}
            tools = list(tools or []) + [t for t in announced if (t.get("function") or {}).get("name") not in have]
    if tools and messages:
        # The reference encoding only calls render_tools for role=system — requests that start with a user message (e.g.
        #   BFCL function calling) got no tool list in the prompt at all (measured: weather question + get_weather, 0/4
        #   calls). Prepend an empty system message and attach the tools there.
        if messages[0].get("role") != "system":
            messages[:0] = [{"role": "system", "content": ""}]
        messages[0]["tools"] = tools
    kwargs = {"thinking_mode": thinking_mode, "return_multi_modal_data": True}
    if effort is not None and thinking_mode == "thinking":
        kwargs["reasoning_effort"] = effort
    prompt, media = ENC.encode_messages(messages, **kwargs)
    images = (media or {}).get("images") or []
    return prompt, images


_SYNTH_SYS_MSG = {"role": "system", "content": ""}


class TemplateCache:
    """HIVE_TEMPLATE_CACHE (default on; "0" = off): incremental prefix render cache for DeepSeek's reference encoding.py.
    On long tool-call conversations (300K-700K tokens, hundreds of messages), each turn re-rendered the entire history once for the
    prompt (template p50 89 ms / p90 198 ms) and five more times for boundary hints (hints p50 127 ms / p90 331 ms, measured
    2026-11-21). DeepSeek's encode_messages renders each message independently except for (a) tool-result merging / sorting across
    adjacent assistant+tool turns, (b) the transition token at the end of a user/mid-system message, and (c) drop_thinking before
    the last user message when no tools are declared. Keeping the exact rendered string up to a clean boundary P lets follow-up
    turns and all boundary-hint probes render only the trailing 1-4 messages through ENC.encode_messages(tail, context=[anchor])
    (~0.2 ms vs ~100 ms, byte-identical). Every store self-verifies prompt.endswith(tail); periodic background verification
    (HIVE_TEMPLATE_CACHE_VERIFY, default 32) compares against the full render and disables the cache on any mismatch."""

    def __init__(self):
        self.entries: OrderedDict = OrderedDict()
        self.size = 0
        self.lock = threading.Lock()
        self.bind = None
        self.disabled = False
        self.hits = 0
        self.misses = 0
        self._adapter_hdrs: dict = {}

    @staticmethod
    def enabled() -> bool:
        return os.environ.get("HIVE_TEMPLATE_CACHE", "1") != "0"

    @staticmethod
    def _is_qwen4() -> bool:
        return FAMILY == "qwen4_moe"

    @staticmethod
    def _is_glimmer() -> bool:
        return FAMILY == "muse_glimmer"

    @staticmethod
    def _is_hy4() -> bool:
        return FAMILY == "hy_v4_flash"

    @classmethod
    def _is_hf_adapter(cls) -> bool:
        return cls._is_qwen4() or cls._is_glimmer() or cls._is_hy4()

    @staticmethod
    def _glimmer_tail_tool_names_ok(tail: list[dict]) -> bool:
        """Glimmer resolves nameless tool messages by scanning prior tool_calls; ensure every tool_call_id is local to tail."""
        seen_ids: set = set()
        for m in tail:
            role = m.get("role")
            if role == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    if isinstance(tc, dict) and tc.get("id") is not None:
                        seen_ids.add(tc["id"])
            elif role == "tool" and not m.get("name"):
                tcid = m.get("tool_call_id")
                if tcid is None or tcid not in seen_ids:
                    return False
        return True

    def usable(self) -> bool:
        if self.disabled or not self.enabled() or ENC is None or TOK is None:
            return False
        if adapter_family() and not self._is_hf_adapter():
            return False
        if not hasattr(ENC, "encode_messages"):
            return False
        if self._is_hf_adapter() and not hasattr(TOK, "apply_chat_template"):
            return False
        enc_clock = getattr(ENC, "template_reads_clock", None)
        clock_flag = bool(enc_clock()) if callable(enc_clock) else None
        b = (FAMILY, ENC, TOK, os.environ.get("HIVE_PLAIN_SPELLINGS", "1"), clock_flag)
        with self.lock:
            if self.bind is None or any(x is not y for x, y in zip(b, self.bind)):
                self.entries.clear()
                self._adapter_hdrs.clear()
                self.size = 0
                self.bind = b
        return True

    @staticmethod
    def _plain_content_key(c):
        """Return a hashable type-exact key for plain text content (None, str, or list of text blocks), or False if non-plain/media."""
        if c is None:
            return (0, None)
        if isinstance(c, str):
            if "<image>" in c or "</image>" in c:
                return False
            return (1, c)
        if isinstance(c, list):
            parts = []
            for p in c:
                if not isinstance(p, dict) or p.get("type") != "text":
                    return False
                txt = p.get("text")
                if not isinstance(txt, str) or "<image>" in txt or "</image>" in txt:
                    return False
                if any(k not in ("type", "text", "cache_control") for k in p):
                    return False
                parts.append(txt)
            return (2, tuple(parts))
        return False

    @staticmethod
    def _is_plain_msg(m) -> bool:
        if not isinstance(m, dict):
            return False
        if m.get("role") not in ("system", "user", "assistant", "tool"):
            return False
        if m.get("task") is not None or m.get("response_format") is not None or m.get("content_blocks") is not None:
            return False
        return TemplateCache._plain_content_key(m.get("content")) is not False

    @staticmethod
    def _msg_sig(m: dict) -> int:
        ck = TemplateCache._plain_content_key(m.get("content"))
        rc = m.get("reasoning_content")
        tcs = m.get("tool_calls")
        return hash((m.get("role"), ck if ck is not False else None, len(tcs) if isinstance(tcs, list) else 0,
                     m.get("tool_call_id"), rc if isinstance(rc, str) else None, bool(m.get("tools"))))

    @staticmethod
    def _tools_sig(tools) -> int:
        if not tools:
            return 0
        if not isinstance(tools, list):
            return -1
        f0 = (tools[0].get("function") or {}).get("name") if isinstance(tools[0], dict) else None
        f1 = (tools[-1].get("function") or {}).get("name") if isinstance(tools[-1], dict) else None
        return hash((len(tools), f0, f1))

    @staticmethod
    def _last_user_idx(messages: list[dict]) -> int:
        for i in range(len(messages) - 1, -1, -1):
            r = messages[i].get("role")
            if r in ("user", "tool") or (r == "system" and i > 0):
                return i
        return -1

    def _hf_empty_hdr(self, thinking_mode: str, effort, has_tools: bool = False) -> str:
        if self._is_hy4():
            eff = "no_think" if thinking_mode == "chat" or effort == "no_think" else "high"
            sfx = getattr(ENC, "TOKEN_SUFFIX", "")
            ck = ("hy4", eff, sfx, bool(has_tools))
            sentinel = "__HIVE_HY4_HDR_PROBE__"
            marker = f"<\uff5chy_start{sfx}\uff5c>user<\uff5chy_middle{sfx}\uff5c>" + sentinel
        elif self._is_glimmer():
            eff = effort if effort in ("low", "medium", "high", "xhigh") else "xhigh"
            enc_clock = getattr(ENC, "template_reads_clock", None)
            date_key = time.strftime("%Y-%m-%d") if (not callable(enc_clock) or enc_clock()) else ""
            ck = ("glimmer", eff, date_key)
            sentinel = "__HIVE_GLIMMER_HDR_PROBE__"
            marker = "<|start|>user<|message|>" + sentinel
        else:
            eff = "off" if thinking_mode == "chat" else (effort if effort in ("low", "high", "xhigh") else "high")
            ck = ("qwen4", thinking_mode == "chat", eff)
            sentinel = "__HIVE_QWEN4_HDR_PROBE__"
            marker = "<|im_start|>user\n" + sentinel
        with self.lock:
            hdr = self._adapter_hdrs.get(ck)
        if hdr is None:
            # transformers refuses empty conversations ([]), so probe with one user message and take the prefix before it.
            p_msgs = [{"role": "user", "content": sentinel}]
            if self._is_hy4() and has_tools:
                p_msgs = [{"role": "system", "content": "", "tools": [{"type": "function", "function": {"name": "_"}}]}] + p_msgs
            probe, _ = ENC.encode_messages(
                p_msgs,
                thinking_mode=thinking_mode, reasoning_effort=effort, return_multi_modal_data=True,
            )
            pos = probe.find(marker) if isinstance(probe, str) else -1
            if pos <= 0:
                raise ValueError(f"{FAMILY} empty header unavailable")
            hdr = probe[:pos]
            with self.lock:
                self._adapter_hdrs[ck] = hdr
        return hdr

    def _render_tail(self, tail: list[dict], has_tools: bool, thinking_mode: str, effort) -> tuple[str, list[dict]]:
        if self._is_hf_adapter():
            if any(m.get("role") in ("system", "developer") or m.get("tools") for m in tail):
                raise ValueError(f"{FAMILY} tail contains system/tools")
            if self._is_glimmer() and not self._glimmer_tail_tool_names_ok(tail):
                raise ValueError("glimmer tail references earlier tool_call_id")
            t_msgs, _ = inert_image_placeholders(tail, None)
            t_msgs, _ = plain_control_spellings(t_msgs, None)
            t_msgs = [dict(m) for m in t_msgs]
            hdr = self._hf_empty_hdr(thinking_mode, effort, has_tools=has_tools)
            if self._is_hy4() and has_tools:
                t_msgs = [{"role": "system", "content": "", "tools": [{"type": "function", "function": {"name": "_"}}]}] + t_msgs
            txt, media = ENC.encode_messages(t_msgs, thinking_mode=thinking_mode, reasoning_effort=effort, return_multi_modal_data=True)
            if not txt.startswith(hdr):
                raise ValueError(f"{FAMILY} tail header mismatch")
            return txt[len(hdr):], (media or {}).get("images") or []
        t_msgs, _ = inert_image_placeholders(tail, None)
        t_msgs, _ = plain_control_spellings(t_msgs, None)
        t_msgs = [dict(m) for m in t_msgs]
        anchor = {"role": "system", "content": "", **({"tools": [{}]} if has_tools else {})}
        kwargs = {"thinking_mode": thinking_mode, "context": [anchor], "add_default_bos_token": False, "return_multi_modal_data": True}
        if effort is not None and thinking_mode == "thinking":
            kwargs["reasoning_effort"] = effort
        txt, media = ENC.encode_messages(t_msgs, **kwargs)
        return txt, (media or {}).get("images") or []

    @staticmethod
    def _effective_messages(messages: list[dict], tools) -> list[dict]:
        if tools and messages and isinstance(messages[0], dict) and messages[0].get("role") != "system":
            return [_SYNTH_SYS_MSG, *messages]
        return messages

    def _find_split(self, messages: list[dict], has_tools: bool, thinking_mode: str) -> tuple[int, bool] | None:
        """Deepest clean split point (P, next_must_be_asst) in messages with 1 <= P < len(messages), or None."""
        n = len(messages)
        if n < 2:
            return None
        hf = self._is_hf_adapter()
        glim = self._is_glimmer()
        eff_drop = thinking_mode == "thinking" and not has_tools and (not hf or self._is_hy4())
        last_u = self._last_user_idx(messages) if eff_drop else n
        cand_Ps = list(range(n - 1, max(0, n - 96), -1))
        if n > 97:
            cand_Ps.extend(p for p in (4, 3, 2, 1) if p <= n - 96)
        for P in cand_Ps:
            if eff_drop and P > last_u:
                continue
            prev, nxt = messages[P - 1], messages[P]
            pr, nr = prev.get("role"), nxt.get("role")
            if hf and nr in ("system", "developer"):
                continue
            if glim and pr == "assistant" and prev.get("tool_calls") and nr == "assistant":
                continue
            if glim and not self._glimmer_tail_tool_names_ok(messages[P:]):
                continue
            if pr == "assistant":
                if prev.get("tool_calls") and nr == "tool":
                    continue
                if nr != "tool":
                    return P, False
            elif pr == "system" and P - 1 == 0:
                if nr != "tool":
                    return P, False
            elif pr in ("user", "tool") and nr == "assistant":
                if eff_drop and P - 1 >= last_u:
                    continue
                return P, True
            elif hf and pr in ("user", "tool") and nr == "user":
                return P, False
        return None

    def _store_from_prompt(self, messages: list[dict], tools, thinking_mode: str, effort, has_tools: bool, prompt: str,
                           base_P: int = 0, base_msgs=None, base_tools=None) -> None:
        split = self._find_split(messages, has_tools, thinking_mode)
        if split is None:
            return
        P, next_asst = split
        tail = messages[P:]
        if not all(self._is_plain_msg(m) for m in tail):
            return
        try:
            tail_str, t_media = self._render_tail(tail, has_tools, thinking_mode, effort)
        except Exception:  # noqa: BLE001
            return
        if t_media or not tail_str or not prompt.endswith(tail_str):
            return
        prefix_str = prompt[:-len(tail_str)]
        key = (P, self._msg_sig(messages[P - 1]), self._msg_sig(messages[0]), self._tools_sig(tools), thinking_mode, effort, has_tools)
        import sys as _sys
        try:
            if base_msgs is not None and 0 < base_P <= P:
                ext = tuple(_prep_freeze_msg_pair(messages[i]) for i in range(base_P, P))
                msgs_snap = base_msgs + ext
                tools_snap = base_tools if base_tools is not None else _prep_freeze_tools_pair(tools)
            else:
                msgs_snap = tuple(_prep_freeze_msg_pair(messages[i]) for i in range(P))
                tools_snap = _prep_freeze_tools_pair(tools)
        except Exception:  # noqa: BLE001 — non-JSON-like message or tools: skip caching
            return
        sz = 2 * _sys.getsizeof(prefix_str) + 256 * P
        try:
            budget = float(os.environ.get("HIVE_TEMPLATE_CACHE_MB") or 256) * 1024 * 1024
        except ValueError:
            budget = 256 * 1024 * 1024
        with self.lock:
            old = self.entries.pop(key, None)
            if old is not None:
                self.size -= old[4]
            self.entries[key] = (msgs_snap, tools_snap, prefix_str, next_asst, sz)
            self.size += sz
            while len(self.entries) > 1 and (len(self.entries) > 256 or self.size > budget):
                self.size -= self.entries.popitem(last=False)[1][4]

    def _lookup(self, messages: list[dict], tools, thinking_mode: str, effort, has_tools: bool):
        n = len(messages)
        if n < 2:
            return None
        m0_sig = self._msg_sig(messages[0])
        t_sig = self._tools_sig(tools)
        hf = self._is_hf_adapter()
        glim = self._is_glimmer()
        eff_drop = thinking_mode == "thinking" and not has_tools and (not hf or self._is_hy4())
        tools_pair = None
        cand_Ps = list(range(n - 1, max(0, n - 96), -1))
        if n > 97:
            cand_Ps.extend(p for p in (4, 3, 2, 1) if p <= n - 96)
        for P in cand_Ps:
            key = (P, self._msg_sig(messages[P - 1]), m0_sig, t_sig, thinking_mode, effort, has_tools)
            with self.lock:
                entry = self.entries.get(key)
                if entry is not None:
                    self.entries.move_to_end(key)
            if entry is None:
                continue
            msgs_snap, tools_snap, prefix_str, next_asst, _ = entry
            tail = messages[P:]
            if next_asst:
                if tail[0].get("role") != "assistant":
                    continue
            else:
                if tail[0].get("role") == "tool":
                    continue
            if not all(self._is_plain_msg(m) for m in tail):
                continue
            if hf and any(m.get("role") in ("system", "developer") or m.get("tools") for m in tail):
                continue
            if glim:
                prev_m = messages[P - 1]
                if prev_m.get("role") == "assistant" and prev_m.get("tool_calls") and tail[0].get("role") == "assistant":
                    continue
                if not self._glimmer_tail_tool_names_ok(tail):
                    continue
            if eff_drop and not any(m.get("role") in ("user", "tool", "system") for m in tail):
                continue
            if tools_pair is None:
                try:
                    tools_pair = _prep_freeze_tools_pair(tools)
                except Exception:  # noqa: BLE001
                    return None
            if tools_pair[0] != tools_snap[0] or tools_pair[1] != tools_snap[1]:
                continue
            if tools_pair[1] is not tools_snap[1]:
                _prep_intern_tools(tools, tools_snap)
                tools_pair = tools_snap
            try:
                ok = True
                for idx in range(P - 1, -1, -1):
                    mp = _prep_freeze_msg_pair(messages[idx])
                    sp = msgs_snap[idx]
                    if mp[0] != sp[0] or mp[1] != sp[1]:
                        ok = False
                        break
                if not ok:
                    continue
            except Exception:  # noqa: BLE001
                return None
            _prep_intern_msgs(messages, P, msgs_snap)
            return P, prefix_str, msgs_snap, tools_snap
        return None

    def can_hit_jobs(self, messages: list[dict], jobs: list, tools, thinking_mode: str, effort) -> bool:
        """True when every probe render in `jobs` (cut, suffix) is expected to hit this cache inline (no RenderPool needed)."""
        if not self.usable() or not jobs:
            return False
        synth = bool(tools and (not messages or (isinstance(messages[0], dict) and messages[0].get("role") != "system")))
        eff_msgs = ([_SYNTH_SYS_MSG, *messages] if messages else [_SYNTH_SYS_MSG]) if synth else messages
        if len(eff_msgs) < 2 and not synth:
            return False
        has_tools = bool(tools) or any(isinstance(m, dict) and m.get("tools") for m in eff_msgs)
        t_sig = self._tools_sig(tools)
        hf = self._is_hf_adapter()
        glim = self._is_glimmer()
        eff_drop = thinking_mode == "thinking" and not has_tools and (not hf or self._is_hy4())
        with self.lock:
            for cut, suffix in jobs:
                use_synth = bool(tools) and (
                    (cut > 0 and isinstance(messages[0], dict) and messages[0].get("role") != "system")
                    or (cut == 0 and suffix and isinstance(suffix[0], dict) and suffix[0].get("role") != "system")
                )
                ecut = cut + 1 if use_synth else cut
                em = ([_SYNTH_SYS_MSG, *messages[:cut]] if use_synth else messages[:cut])
                n = ecut + len(suffix)
                if n < 2:
                    return False
                m0 = em[0] if ecut > 0 else suffix[0]
                m0_sig = self._msg_sig(m0)
                found = False
                cand_Ps = list(range(min(ecut, n - 1), max(0, n - 96), -1))
                if n > 97:
                    cand_Ps.extend(p for p in (4, 3, 2, 1) if p <= min(ecut, n - 96))
                for P in cand_Ps:
                    key = (P, self._msg_sig(em[P - 1]), m0_sig, t_sig, thinking_mode, effort, has_tools)
                    entry = self.entries.get(key)
                    if entry is None:
                        continue
                    next_asst = entry[3]
                    first_tail = em[P] if P < ecut else suffix[P - ecut]
                    if next_asst and first_tail.get("role") != "assistant":
                        continue
                    if not next_asst and first_tail.get("role") == "tool":
                        continue
                    if hf:
                        tail_msgs = em[P:ecut] + list(suffix)
                        if any(m.get("role") in ("system", "developer") or m.get("tools") for m in tail_msgs):
                            continue
                        if glim:
                            prev_m = em[P - 1]
                            if prev_m.get("role") == "assistant" and prev_m.get("tool_calls") and first_tail.get("role") == "assistant":
                                continue
                            if not self._glimmer_tail_tool_names_ok(tail_msgs):
                                continue
                    if eff_drop:
                        tail_roles = [em[i].get("role") for i in range(P, ecut)] + [m.get("role") for m in suffix]
                        if not any(r in ("user", "tool", "system") for r in tail_roles):
                            continue
                    found = True
                    break
                if not found:
                    return False
        return True

    def _verify_later(self, messages: list[dict], tools, thinking_mode: str, effort, prompt: str) -> None:
        import copy as _copy
        mc, tc = _copy.deepcopy(messages), _copy.deepcopy(tools) if tools is not None else None
        def check():
            try:
                full, _ = _encode_prompt_full(mc, tc, thinking_mode, effort)
                if full != prompt:
                    self.disabled = True
                    print(f"[server] ⚠️template cache mismatch ({len(prompt)} vs {len(full)} chars) — disabling HIVE_TEMPLATE_CACHE", flush=True)
                else:
                    print(f"[server] template cache verify ok · {len(prompt)} chars", flush=True)
            except Exception:  # noqa: BLE001
                pass
        threading.Thread(target=check, daemon=True).start()

    def render(self, messages: list[dict], tools, thinking_mode: str, effort, store: bool = True) -> tuple[str, list[dict]] | None:
        if not self.usable() or not messages:
            return None
        eff_messages = self._effective_messages(messages, tools)
        if len(eff_messages) < 2:
            return None
        has_tools = bool(tools) or any(isinstance(m, dict) and m.get("tools") for m in eff_messages)
        hit = self._lookup(eff_messages, tools, thinking_mode, effort, has_tools)
        if hit is not None:
            P, prefix_str, msgs_snap, tools_snap = hit
            try:
                tail_str, t_media = self._render_tail(eff_messages[P:], has_tools, thinking_mode, effort)
            except Exception:  # noqa: BLE001
                return None
            if t_media:
                return None
            prompt = prefix_str + tail_str
            self.hits += 1
            n = int(os.environ.get("HIVE_TEMPLATE_CACHE_VERIFY", "32") or 0)
            if n > 0 and self.hits % n == 0:
                self._verify_later(messages, tools, thinking_mode, effort, prompt)
            if store and len(eff_messages) - P >= 2:
                self._store_from_prompt(eff_messages, tools, thinking_mode, effort, has_tools, prompt,
                                        base_P=P, base_msgs=msgs_snap, base_tools=tools_snap)
            return prompt, []
        self.misses += 1
        return None

    def observe(self, messages: list[dict], tools, thinking_mode: str, effort, prompt: str, media: list) -> None:
        if media or not self.usable() or not messages:
            return
        eff_messages = self._effective_messages(messages, tools)
        if len(eff_messages) < 2:
            return
        if not all(self._is_plain_msg(m) for m in eff_messages):
            return
        has_tools = bool(tools) or any(m.get("tools") for m in eff_messages)
        self._store_from_prompt(eff_messages, tools, thinking_mode, effort, has_tools, prompt)


TEMPLATE_CACHE = TemplateCache()


def encode_prompt(messages: list[dict], tools, thinking_mode: str, effort) -> tuple[str, list[dict]]:
    """Reference encoding.encode_messages: the tool list is attached to the first message as `tools`. Images come back in media["images"]."""
    if encode_prompt is _ENCODE_PROMPT:
        got = TEMPLATE_CACHE.render(messages, tools, thinking_mode, effort, store=True)
        if got is not None:
            return got
    prompt, images = _encode_prompt_full(messages, tools, thinking_mode, effort)
    if encode_prompt is _ENCODE_PROMPT:
        TEMPLATE_CACHE.observe(messages, tools, thinking_mode, effort, prompt, images)
    return prompt, images


_ENCODE_PROMPT = encode_prompt  # RenderPool renders only while encode_prompt is this function (tests replace it with fakes)


def tokenize_with_images(prompt: str, media: list[dict]):
    """Token ids plus, when images are present, patches and token types. Returns (ids, images_meta, bin_bytes)."""
    if not media:
        return TOK.encode(prompt), [], b""
    if adapter_family():  # GLM / Qwen: the family adapter preprocesses images and video (server/families/glm.py, qwen.py)
        return ENC.prepare_inputs(prompt, media, TOK)
    if IMG is None:
        raise ValueError("image preprocessing module is not available")
    import numpy as np

    tokens, token_types, image_inputs = IMG.prepare_vl_inputs(prompt, media, TOK, ARGS)
    metas, blobs = [], []
    for im in image_inputs or []:
        patches = im.patches.to(__import__("torch").bfloat16).contiguous()
        raw = patches.view(__import__("torch").int16).numpy().tobytes()
        metas.append({"start": im.start, "n_vit_h": im.n_vit_h, "n_vit_w": im.n_vit_w, "types": im.types.tolist(), "nbytes": len(raw)})
        blobs.append(raw)
    return tokens, metas, b"".join(blobs)


def env_on(name: str) -> bool:
    """Project convention: unset / "" / "0" = off (same as hived env_on)."""
    v = os.environ.get(name)
    return bool(v) and v != "0"


def _common_prefix_len(a: str, b: str) -> int:
    # Fast C memcmp exact-prefix check when one string starts with the other (common for boundary probes & append-only turns).
    la, lb = len(a), len(b)
    if la <= lb:
        if b.startswith(a):
            return la
        n = la
    else:
        if a.startswith(b):
            return lb
        n = lb
    # Equal 64K-character blocks are skipped with one slice compare each (C speed); the first unequal block is narrowed by
    #   binary search over narrow [lo:mid] slices (~64 KB total copied instead of ~16 x 64 KB).
    step, i = 1 << 16, 0
    while i + step <= n and a[i:i + step] == b[i:i + step]:
        i += step
    lo, hi = i, min(i + step, n)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


_I32_NATIVE = (sys.byteorder == "little" and array("i").itemsize == 4)
_MONO_ENDS_RING: deque = deque(maxlen=16)  # recently verified monotonic int64 `ends` arrays from TokenCache
_MONO_ENDS_LOCK = threading.Lock()


def _mark_ends_monotonic(ends) -> None:
    with _MONO_ENDS_LOCK:
        _MONO_ENDS_RING.append(ends)


def _is_marked_monotonic(ends) -> bool:
    with _MONO_ENDS_LOCK:
        return any(x is ends for x in _MONO_ENDS_RING)


def _make_id_array(ids) -> array:
    if _I32_NATIVE:
        try:
            return array("i", ids)
        except OverflowError:
            pass
    return array("l", ids)


class TokenIds(list):
    """list[int] subclass carrying a contiguous int32/int64 buffer (_i32) and reuse provenance (_reused_from)
    for zero-copy PrefixHashes blake2b hashing and zero-copy Daemon.generate binary IPC framing.
    Any mutating list operation invalidates the attached metadata so callers that mutate ids stay 100% safe."""

    __slots__ = ("_i32", "_reused_from")

    def __init__(self, seq=(), i32=None, reused_from=None):
        super().__init__(seq)
        self._i32 = i32
        self._reused_from = reused_from

    def _dirty(self) -> None:
        self._i32 = None
        self._reused_from = None

    def append(self, x) -> None:
        self._dirty(); super().append(x)

    def extend(self, it) -> None:
        self._dirty(); super().extend(it)

    def insert(self, i, x) -> None:
        self._dirty(); super().insert(i, x)

    def pop(self, i=-1):
        self._dirty(); return super().pop(i)

    def remove(self, x) -> None:
        self._dirty(); super().remove(x)

    def clear(self) -> None:
        self._dirty(); super().clear()

    def reverse(self) -> None:
        self._dirty(); super().reverse()

    def sort(self, *a, **kw) -> None:
        self._dirty(); super().sort(*a, **kw)

    def __setitem__(self, k, v) -> None:
        self._dirty(); super().__setitem__(k, v)

    def __delitem__(self, k) -> None:
        self._dirty(); super().__delitem__(k)

    def __iadd__(self, it):
        self._dirty(); return super().__iadd__(it)

    def __imul__(self, n):
        self._dirty(); return super().__imul__(n)


class TokenCache:
    """HIVE_TOKEN_CACHE (default on; "0" = off): tokenize only the changed tail of a conversation's prompt.
    Each turn of a conversation re-sends the whole prompt, and the server tokenized it whole, with an offset mapping, twice
    (ids, then boundary hints): 232 + 305 ms for a 159K-token GLM conversation (prep_bench, 2026-10-06; service log p50
    676 ms per request at 131K+). Per conversation the last prompt, its ids and token end offsets are kept (LRU, bounded by the
    tokens kept — limits()). A new prompt is cut at the last special token (role marker) that lies wholly inside
    the common prefix with the kept prompt: the tokens before it are reused, the rest is tokenized without the template's
    added tokens. A fast tokenizer splits added special tokens out of the text before anything else, so the pieces on
    either side of one are tokenized independently and the result equals a whole-prompt tokenization. Only special tokens
    without lstrip/rstrip are used as cut points, and tokenizers whose template appends tokens at the end are not cached.
    HIVE_TOKEN_CACHE_VERIFY=N (default 32) re-tokenizes every N-th cached result whole on a background thread; a mismatch
    turns the cache off for the rest of the process and is logged ("[server] token cache MISMATCH")."""

    def __init__(self):
        import collections, threading
        self.entries = collections.OrderedDict()
        self.head_buckets: dict[str, set[str]] = {}  # prompt[:4096] -> set of entry keys (O(1) cross-session lookup)
        self.kept_tokens = 0  # token ids held by entries (limits())
        self.lock = threading.Lock()
        self.tok = None
        self.cut_ids = frozenset()
        self.cut_markers: list[tuple[str, int]] = []  # safe special-token (text, id) pairs for parallel boundary splitting
        self.lead: list[int] = []
        self.supported = False
        self.disabled = False
        self.hits = 0
        self.parallel_splits = 0
        # per conversation key: (tokens of its previous prompt, tokens this prompt shares with it) — the request record's prev_prompt_tokens
        #   and diverge_at (how far the conversation stayed a prefix of itself; tools/reread_report.py)
        self.last_diverge: dict = {}
        # per conversation key: the length of the ids its previous request sent to the daemon — a request with images sends more ids
        #   than its prompt has tokens (each image placeholder becomes the image's span), so prev_prompt_tokens comes from here
        self.sent_len: dict = {}
        # bounded LRU of private list[int] mirrors for active sessions (avoids 200K-int PyLong allocation on .tolist() per turn)
        self._priv_lists: OrderedDict = OrderedDict()  # key -> (ids_arr, private_list)
        self._priv_tokens: int = 0

    @staticmethod
    def enabled() -> bool:
        return os.environ.get("HIVE_TOKEN_CACHE", "1") != "0"

    @staticmethod
    def parallel_enabled() -> bool:
        return os.environ.get("HIVE_TOKEN_PARALLEL", "1") != "0"

    def _bucket_add(self, key: str, prompt: str) -> None:  # under self.lock
        if len(prompt) >= 4096:
            self.head_buckets.setdefault(prompt[:4096], set()).add(key)

    def _bucket_del(self, key: str, prompt: str) -> None:  # under self.lock
        if len(prompt) >= 4096:
            h = prompt[:4096]
            s = self.head_buckets.get(h)
            if s is not None:
                s.discard(key)
                if not s:
                    del self.head_buckets[h]

    def _priv_put(self, key: str, ids_arr: array, priv: list[int]) -> None:  # under self.lock
        old = self._priv_lists.pop(key, None)
        if old is not None:
            self._priv_tokens -= len(old[1])
        self._priv_lists[key] = (ids_arr, priv)
        self._priv_tokens += len(priv)
        while len(self._priv_lists) > 1 and (len(self._priv_lists) > 32 or self._priv_tokens > 8_000_000):
            _, gone = self._priv_lists.popitem(last=False)
            self._priv_tokens -= len(gone[1])

    def _priv_del(self, key: str) -> None:  # under self.lock
        old = self._priv_lists.pop(key, None)
        if old is not None:
            self._priv_tokens -= len(old[1])

    def _bind(self, tok) -> None:
        """Per tokenizer: cut-point ids, the leading added tokens, and whether the template appends anything at the end."""
        self.tok, self.entries, self.head_buckets, self.kept_tokens = tok, type(self.entries)(), {}, 0
        self._priv_lists, self._priv_tokens = OrderedDict(), 0
        self.cut_markers = []
        try:
            full = list(tok("x")["input_ids"])
            bare = list(tok("x", add_special_tokens=False)["input_ids"])
            k = len(full) - len(bare)
            self.lead = full[:k]
            self.supported = k >= 0 and full[k:] == bare
            dec = getattr(tok, "added_tokens_decoder", {}) or {}
            cut = {i: (getattr(t, "content", None) or str(t)) for i, t in dec.items()
                   if getattr(t, "special", False) and not getattr(t, "lstrip", False) and not getattr(t, "rstrip", False)}
            # 2026-11-11: a marker whose text sits inside another added token past that token's first character is not a cut point.
            #   The longer token can begin before the marker and end after it, so text appended after the marker can turn the pieces
            #   on both sides of it into that one token — the tokens kept before the marker would then differ from a whole
            #   tokenization (tools/test_server_cpu.py test_marker_inside_a_longer_added_token_is_not_a_cut_point).
            every = [(getattr(t, "content", None) or str(t)) for t in dec.values()]
            joined_tails = "\0".join(o[1:] for o in every if len(o) > 1)
            safe = {
                i: text for i, text in cut.items()
                if text and (
                    (text not in joined_tails) if ("\0" not in text) else (not any(text in other[1:] for other in every))
                )
            }
            self.cut_ids = frozenset(safe)
            # Prioritize common chat turn boundary markers for parallel cold-prompt splitting, followed by other safe markers >= 4 chars.
            preferred = ("<|im_start|>", "<|im_end|>", "<|start|>", "<|end|>", "<|turn>", "<turn|>",
                         "<|user|>", "<|assistant|>", "<|system|>", "<|begin_of_text|>")
            text_to_id = {text: i for i, text in safe.items()}
            ordered = [(m, text_to_id[m]) for m in preferred if m in text_to_id]
            seen_m = {m for m, _ in ordered}
            ordered.extend((text, i) for i, text in safe.items() if len(text) >= 4 and text not in seen_m)
            self.cut_markers = ordered
            self.supported = self.supported and bool(self.cut_ids)
        except Exception:  # noqa: BLE001 — a tokenizer without offsets or added-token metadata: whole tokenization only
            self.supported = False

    def usable(self) -> bool:
        """Whether tokenize() can reuse a previous tokenization (otherwise it tokenizes whole, with offsets)."""
        if self.tok is not TOK:
            self._bind(TOK)
        return self.enabled() and self.supported and not self.disabled

    def _whole_single(self, prompt: str):
        from array import array
        enc = TOK(prompt, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        return list(enc["input_ids"]), array("l", [e for _, e in offs]), array("l", [b for b, _ in offs])

    def _whole(self, prompt: str):
        """Tokenize a full prompt with offsets. For cold long prompts (>= 16K chars), splits across CPU cores using hybrid
        validated safe special-token markers + 128-char seam-verified newline/whitespace boundaries (5x+ faster, 100% bit-exact)."""
        if not self.disabled and self.supported and self.parallel_enabled() and len(prompt) >= 16_384:
            res = self._encode_headless_parallel(prompt, base_offset=0, lead_ids=self.lead)
            if res is not None:
                n_v = int(os.environ.get("HIVE_TOKEN_CACHE_VERIFY", "32") or 0)
                if n_v > 0 and self.parallel_splits % n_v == 0:
                    self._verify_later(prompt, list(res[0]))
                return res
        return self._whole_single(prompt)

    def _encode_headless_parallel(self, text: str, base_offset: int = 0, lead_ids=()):
        """Lossless parallel headless tokenization (add_special_tokens=False) of `text`, returning (ids, ends, starts)
        with `base_offset` added to every offset and `lead_ids` prepended. Combines zero-overhead safe special-token markers
        (cut_markers) with 128-char seam-verified newline/whitespace subdivision for oversized chunks (> 18 KB), and locally
        merges only mismatched seam pairs rather than falling back to single-threaded encoding."""
        from array import array
        n_chars = len(text)
        if n_chars < 16_384:
            return None
        target_step = 12_288
        max_span = 18_432
        n_chunks = min(32, max(2, n_chars // target_step))
        step = max(8_192, n_chars // n_chunks)

        # 1. Anchor coarse cuts at validated safe turn markers when present.
        marker = None
        mid = -1
        coarse = [0]
        for m_text, m_id in self.cut_markers:
            first = text.find(m_text, 1)
            if first < 0:
                continue
            cand = [0]
            for k in range(1, n_chunks):
                pos = text.find(m_text, max(cand[-1] + 2048, k * step))
                if pos > cand[-1] + 1024 and pos < n_chars - 1024:
                    cand.append(pos)
            if len(cand) < 2 and 1024 <= first < n_chars - 1024:
                cand.append(first)
            if len(cand) >= 2:
                marker, mid, coarse = m_text, m_id, cand
                break
        coarse.append(n_chars)
        mlen = len(marker) if marker else 0

        # 2. Subdivide any span > max_span (e.g. 75 KB system+tools block, huge tool output, or single-turn doc) at \n / space.
        cuts = [0]
        # boundary_info[bi] for internal cut bi (1 .. k_p-1): None for safe marker cut, or seam index >= 0 for 128-char seam cut.
        boundary_info = [None]
        seams = []
        for idx_c in range(len(coarse) - 1):
            seg_lo = coarse[idx_c]
            seg_hi = coarse[idx_c + 1]
            span = seg_hi - seg_lo
            if span > max_span and len(cuts) < 32:
                sub_n = min(33 - len(cuts), max(2, (span + target_step - 1) // target_step))
                sub_step = span // sub_n
                for sk in range(1, sub_n):
                    start_s = max(cuts[-1] + 2048, seg_lo + sk * sub_step)
                    if start_s >= seg_hi - 2048:
                        break
                    hi_s = min(seg_hi - 1024, start_s + sub_step)
                    pos = text.find("\n", start_s, hi_s)
                    if pos >= 0:
                        while pos + 1 < seg_hi - 1024 and text[pos] in "\r\n":
                            pos += 1
                    else:
                        pos = text.find(" ", start_s, min(seg_hi - 1024, start_s + 4096))
                    if pos > cuts[-1] + 1024 and pos < seg_hi - 1024:
                        cuts.append(pos)
                        boundary_info.append(len(seams))
                        seams.append(text[max(0, pos - 64):min(n_chars, pos + 64)])
            if seg_hi < n_chars:
                cuts.append(seg_hi)
                boundary_info.append(-1)  # safe marker boundary (marker, mid, mlen)
        cuts.append(n_chars)
        k_p = len(cuts) - 1
        if k_p < 2:
            return None

        pieces = [text[cuts[i]:cuts[i + 1]] for i in range(k_p)]
        try:
            enc_all = TOK(pieces + seams, add_special_tokens=False, return_offsets_mapping=True)
        except Exception:  # noqa: BLE001 — tokenizer does not support batched list input or offsets
            return None
        all_ids = enc_all["input_ids"]
        all_offs = enc_all["offset_mapping"]
        if len(all_ids) != k_p + len(seams) or len(all_offs) != k_p + len(seams) or not all_ids[0]:
            return None

        def _seam_ok(L_ids, L_offs, l_len: int, R_ids, R_offs, p_cut: int, seam_idx: int) -> bool:
            if len(L_ids) < 2 or len(R_ids) < 2:
                return False
            lp = p_cut - max(0, p_cut - 64)
            s_ids = all_ids[k_p + seam_idx]
            s_offs = all_offs[k_p + seam_idx]
            b_idx = None
            for ix in range(2, len(s_offs) - 1):
                if s_offs[ix - 1][1] <= lp and s_offs[ix][0] == lp:
                    b_idx = ix
                    break
            if b_idx is None or b_idx + 2 > len(s_ids):
                return False
            if L_ids[-2:] != s_ids[b_idx - 2:b_idx] or R_ids[:2] != s_ids[b_idx:b_idx + 2]:
                return False
            if (l_len - L_offs[-1][0]) != (lp - s_offs[b_idx - 1][0]):
                return False
            if R_offs[0][1] != (s_offs[b_idx][1] - lp):
                return False
            return True

        def _boundary_ok(bi: int, L_ids, L_offs, l_len: int, R_ids, R_offs) -> bool:
            binfo = boundary_info[bi]
            if binfo == -1:
                return bool(R_ids and R_ids[0] == mid and R_offs and R_offs[0][0] == 0 and R_offs[0][1] == mlen)
            return _seam_ok(L_ids, L_offs, l_len, R_ids, R_offs, cuts[bi], binfo)

        valid_b = [True] * k_p  # valid_b[bi] for internal boundary bi in 1..k_p-1
        n_valid = 0
        for bi in range(1, k_p):
            ok = _boundary_ok(bi, all_ids[bi - 1], all_offs[bi - 1], cuts[bi] - cuts[bi - 1], all_ids[bi], all_offs[bi])
            valid_b[bi] = ok
            if ok:
                n_valid += 1
        if n_valid == 0:
            return None

        # Group contiguous pieces separated only by failed boundaries and re-encode ONLY merged multi-piece groups.
        groups = []
        g0 = 0
        for bi in range(1, k_p):
            if valid_b[bi]:
                groups.append((g0, bi))
                g0 = bi
        groups.append((g0, k_p))
        if len(groups) < 2:
            return None

        merged_idxs = [gi for gi, (a, b) in enumerate(groups) if b - a > 1]
        grp_ids = [None] * len(groups)
        grp_offs = [None] * len(groups)
        for gi, (a, b) in enumerate(groups):
            if b - a == 1:
                grp_ids[gi] = all_ids[a]
                grp_offs[gi] = all_offs[a]
        if merged_idxs:
            merged_texts = [text[cuts[groups[gi][0]]:cuts[groups[gi][1]]] for gi in merged_idxs]
            try:
                enc_m = TOK(merged_texts, add_special_tokens=False, return_offsets_mapping=True)
            except Exception:  # noqa: BLE001
                return None
            m_ids = enc_m["input_ids"]
            m_offs = enc_m["offset_mapping"]
            if len(m_ids) != len(merged_idxs) or len(m_offs) != len(merged_idxs):
                return None
            for idx_m, gi in enumerate(merged_idxs):
                if not m_ids[idx_m]:
                    return None
                grp_ids[gi] = m_ids[idx_m]
                grp_offs[gi] = m_offs[idx_m]
            # Re-verify every surviving boundary adjacent to a merged group for 100% mathematical bit-exactness.
            for gi in range(1, len(groups)):
                bi = groups[gi][0]
                g_prev_lo, g_prev_hi = groups[gi - 1]
                if (g_prev_hi - g_prev_lo > 1) or (groups[gi][1] - bi > 1):
                    if not _boundary_ok(bi, grp_ids[gi - 1], grp_offs[gi - 1],
                                        cuts[g_prev_hi] - cuts[g_prev_lo], grp_ids[gi], grp_offs[gi]):
                        return None

        ids = list(lead_ids)
        lead_zeros = [0] * len(lead_ids)
        ends = array("l", lead_zeros)
        starts = array("l", lead_zeros)
        for gi, (a, _) in enumerate(groups):
            base = base_offset + cuts[a]
            ids.extend(grp_ids[gi])
            c_offs = grp_offs[gi]
            if base == 0:
                ends.extend(e for _, e in c_offs)
                starts.extend(b for b, _ in c_offs)
            else:
                ends.extend(e + base for _, e in c_offs)
                starts.extend(b + base for b, _ in c_offs)
        self.parallel_splits += 1
        return ids, ends, starts

    def _reuse_tail(self, e, c: int, prompt: str):
        """Locate cut point (p, t) and tokenize only prompt[p:]. Returns (t, ids_old, tail, ends, starts, cuts) or None."""
        from array import array
        import bisect
        p_old, ids_old, ends_old, starts_old, cuts = e
        cut = None
        # The cut point is the last special token that lies WHOLLY inside the common prefix (it ends at or before c), so the new
        #   prompt has the same marker at the same place and the text before it is a piece of its own there too.
        #   2026-11-11: this took the last marker that STARTS at or before c. When the kept prompt's marker starts exactly at
        #   c (a message's text grew in place: "...check the log<|assistant|>" -> "...check the logs please<|assistant|>") or the
        #   prompts part inside the marker, the new prompt has ordinary text there, which BPE merges with the text before it —
        #   yet the tokens before the marker were reused as they were. Measured: 92 of 123 in-place extensions gave ids that
        #   differ from a whole tokenization with the repository's test tokenizer, and the Qwen3.8-Flash-Next tokenizer gave 30
        #   tokens instead of 29 for the example above (tools/test_server_cpu.py test_message_text_grown_in_place).
        j = bisect.bisect_right(cuts, c) - 1  # last cut point starting at or before the divergence
        while j >= 0 and cuts[j] > 0:
            p = cuts[j]
            t = bisect.bisect_left(starts_old, p)  # index of the special token that starts at p
            if not (t < len(ids_old) and starts_old[t] == p and ids_old[t] in self.cut_ids):
                break
            if ends_old[t] <= c:
                cut = (p, t)
                break
            j -= 1  # this marker reaches past the common prefix: the one before it ends at or before this one's start
        if cut is None:
            return None
        p, t = cut
        tail_str = prompt[p:]
        cut_ids = self.cut_ids
        if not self.disabled and self.supported and self.parallel_enabled() and len(tail_str) >= 16_384:
            par = self._encode_headless_parallel(tail_str, base_offset=p)
            if par is not None:
                tail, tail_ends, tail_starts = par
                if not tail or tail[0] != ids_old[t] or tail_ends[0] != ends_old[t]:
                    return None
                ends = ends_old[:t] + tail_ends
                starts = starts_old[:t] + tail_starts
                cuts_new = cuts[:bisect.bisect_left(cuts, p)] + array(
                    "l", [s_pos for s_pos, v in zip(tail_starts, tail) if v in cut_ids]
                )
                if _is_marked_monotonic(ends_old) and (t == 0 or ends_old[t - 1] <= tail_ends[0]):
                    if all(tail_ends[k] <= tail_ends[k + 1] for k in range(len(tail_ends) - 1)):
                        _mark_ends_monotonic(ends)
                return t, ids_old, tail, ends, starts, cuts_new
        enc = TOK(tail_str, add_special_tokens=False, return_offsets_mapping=True)
        tail = list(enc["input_ids"])
        offs = enc["offset_mapping"]
        # 2026-11-11: the tail must begin with the very marker the cut was made at (same id, same end). A marker that matches
        #   only as a whole word, or a longer added token beginning at the same place, makes the new prompt read differently
        #   there even though the marker's own characters are shared — then nothing is reused.
        if not tail or tail[0] != ids_old[t] or offs[0][1] + p != ends_old[t]:
            return None
        tail_ends = array("l", [x + p for _, x in offs])
        ends = ends_old[:t] + tail_ends
        starts = starts_old[:t] + array("l", [x + p for x, _ in offs])
        cuts_new = cuts[:bisect.bisect_left(cuts, p)] + array("l", [x + p for (x, _), v in zip(offs, tail) if v in cut_ids])
        if _is_marked_monotonic(ends_old) and (t == 0 or ends_old[t - 1] <= tail_ends[0]):
            if all(tail_ends[k] <= tail_ends[k + 1] for k in range(len(tail_ends) - 1)):
                _mark_ends_monotonic(ends)
        return t, ids_old, tail, ends, starts, cuts_new

    def _reuse(self, e, c: int, prompt: str):
        """(ids, ends, starts, cuts) of prompt from the kept entry e, whose prompt shares the first c characters with it — the tokens
        before a cut point reused, the rest tokenized — or None when there is no cut point to reuse from. Changes nothing."""
        rt = self._reuse_tail(e, c, prompt)
        if rt is None:
            return None
        t, ids_old, tail, ends, starts, cuts_new = rt
        return ids_old[:t].tolist() + tail, ends, starts, cuts_new

    def peek(self, key: str, prompt: str):
        """(ids, token end offsets) of prompt — the same values as a whole tokenization with offsets — computed from the entry kept
        under key when there is one to reuse, and keeping nothing: no entry is added, replaced or moved, no divergence is recorded,
        the hit count and its verification cadence stay as they are. For a prompt that is not a request's (the read-ahead plan)."""
        if self.tok is not TOK:
            self._bind(TOK)
        got = None
        if key is not None and not self.disabled and self.supported and self.enabled():
            with self.lock:
                e = self.entries.get(key)
            if e is not None:
                if e[0] == prompt:
                    return e[1].tolist(), e[2]
                got = self._reuse(e, _common_prefix_len(e[0], prompt), prompt)
        if got is None:
            got = self._whole(prompt)
        return got[0], got[1]

    def tokenize(self, key: str, prompt: str):
        """(ids, token end offsets) for prompt; ends is None when offsets are unavailable."""
        from array import array
        import bisect
        if self.tok is not TOK:
            self._bind(TOK)
        if self.disabled or not self.supported or not self.enabled():
            ids, ends, _ = self._whole_single(prompt)
            return ids, ends
        with self.lock:
            e = self.entries.get(key)
            if e is not None:
                self.entries.move_to_end(key)
            # Fast exact-match path: avoid re-tokenizing the tail and copying 200K-element arrays when the prompt is unchanged.
            if e is not None and e[0] == prompt:
                self.last_diverge[key] = (len(e[1]), len(e[1]))
                while len(self.last_diverge) > 4096:
                    self.last_diverge.pop(next(iter(self.last_diverge)))
                self.hits += 1
                pm = self._priv_lists.get(key)
                if pm is not None and pm[0] is e[1]:
                    self._priv_lists.move_to_end(key)
                    return TokenIds(pm[1], i32=e[1], reused_from=(e[1], len(e[1]))), e[2]
                lst = e[1].tolist()
                self._priv_put(key, e[1], lst)
                return TokenIds(lst, i32=e[1], reused_from=(e[1], len(e[1]))), e[2]
            # O(1) cross-session lookup by the first 4,096 characters (also consulted below if the same key diverged early).
            head = prompt[:4096] if len(prompt) >= 4096 else None
            cand_keys = self.head_buckets.get(head) if head is not None else None
            others = [(k, self.entries[k]) for k in cand_keys if k != key and k in self.entries] if cand_keys else []
        c = None
        src_key = key if e is not None else None
        if e is not None:
            c = _common_prefix_len(e[0], prompt)
            with self.lock:
                self.last_diverge[key] = (len(e[1]), bisect.bisect_right(e[2], c))
                while len(self.last_diverge) > 4096:
                    self.last_diverge.pop(next(iter(self.last_diverge)))
        if (e is None or (c is not None and c < 4096)) and others:
            # Content first, like the engine's prefix reuse: a conversation whose key is new (a client began sending a conversation
            #   key, a recent-message window moved its first message, a new conversation with the same system prompt) or whose own
            #   history diverged early still reuses the kept prompt with the longest common prefix (>= 4,096 chars).
            best_c, best_k, best_e = max(((_common_prefix_len(x[0], prompt), ok, x) for ok, x in others), key=lambda t: t[0])
            if best_c >= 4096 and (c is None or best_c > c):
                c, src_key, e = best_c, best_k, best_e
        rt = None
        exact_other = False
        if e is not None:
            if e[0] == prompt:
                exact_other = True
            else:
                rt = self._reuse_tail(e, c, prompt)
        reused_from = None
        if exact_other:
            ids_arr = e[1]
            ends, starts, cuts = e[2], e[3], e[4]
            with self.lock:
                pm = self._priv_lists.get(src_key) if src_key is not None else None
                priv = list(pm[1]) if (pm is not None and pm[0] is ids_arr) else ids_arr.tolist()
            ids = TokenIds(priv, i32=ids_arr, reused_from=(ids_arr, len(ids_arr)))
            self.hits += 1
        elif rt is not None:
            t, ids_old, tail, ends, starts, cuts = rt
            tail_arr = _make_id_array(tail)
            if tail_arr.typecode == ids_old.typecode:
                ids_arr = ids_old[:t] + tail_arr
            else:
                ids_arr = array("l", ids_old[:t].tolist() + tail)
            reused_from = (ids_old, t)
            with self.lock:
                if src_key == key:
                    pm = self._priv_lists.pop(key, None)
                    if pm is not None and pm[0] is ids_old:
                        self._priv_tokens -= len(pm[1])
                        priv = pm[1]
                        del priv[t:]
                        priv.extend(tail)
                    else:
                        if pm is not None:
                            self._priv_tokens -= len(pm[1])
                        priv = ids_old[:t].tolist() + tail
                else:
                    pm = self._priv_lists.get(src_key) if src_key is not None else None
                    priv = (pm[1][:t] + tail) if (pm is not None and pm[0] is ids_old) else (ids_old[:t].tolist() + tail)
            ids = TokenIds(priv, i32=ids_arr, reused_from=reused_from)
            self.hits += 1
            n = int(os.environ.get("HIVE_TOKEN_CACHE_VERIFY", "32") or 0)
            if n > 0 and self.hits % n == 0:
                self._verify_later(prompt, list(ids))
        else:
            raw_ids, ends, starts = self._whole(prompt)
            cuts = array("l", [starts[i] for i, v in enumerate(raw_ids) if v in self.cut_ids])
            ids_arr = _make_id_array(raw_ids)
            priv = list(raw_ids)
            if _ends_monotonic(ends) is True:
                _mark_ends_monotonic(ends)
            ids = TokenIds(priv, i32=ids_arr, reused_from=None)
        with self.lock:
            old = self.entries.get(key)
            if old is not None:
                self._bucket_del(key, old[0])
                self.kept_tokens -= len(old[1])
            self.entries[key] = (prompt, ids_arr, ends, starts, cuts)
            self._priv_put(key, ids_arr, priv)
            self._bucket_add(key, prompt)
            self.entries.move_to_end(key)
            self.kept_tokens += len(ids_arr)
            cap, budget = self.limits()
            while len(self.entries) > 1 and (len(self.entries) > cap or self.kept_tokens > budget):
                k, gone = self.entries.popitem(last=False)
                self._bucket_del(k, gone[0])
                self._priv_del(k)
                self.kept_tokens -= len(gone[1])
                self.sent_len.pop(k, None)
        return ids, ends

    @staticmethod
    def limits() -> tuple[int, int]:
        """(conversations, tokens) kept. By tokens (HIVE_TOKEN_CACHE_TOKENS, default 32M — ~1.2 GB at ~38 bytes a token: three int64
        arrays and the prompt text); HIVE_TOKEN_CACHE_SESSIONS caps the count only when set (it also caps MediaTokens and MessageTrail,
        default 64 there). Why: a count of 64 let short requests push the long conversations out — measured 2026-10-28 12:52-16:54
        (production deployment, DeepSeek): 211 conversations, 140 of them under 8K tokens and 50 at 64K+ (12.3M tokens together); 181 of
        the 234 read-ahead requests at 64K+ tokenized whole (p50 705 ms) although 136 of them had been tokenized earlier in the same process."""
        n = os.environ.get("HIVE_TOKEN_CACHE_SESSIONS", "")
        cap = max(1, int(n)) if n.strip() else 4096
        budget = int(os.environ.get("HIVE_TOKEN_CACHE_TOKENS", "") or 32_000_000)
        return cap, max(1, budget)

    def _verify_later(self, prompt: str, ids: list[int]) -> None:
        import threading

        def run():
            try:
                ok = list(TOK(prompt)["input_ids"]) == ids
            except Exception:  # noqa: BLE001
                return
            if ok:
                print(f"[server] token cache verify ok · {len(ids)} tokens", flush=True)
            else:
                self.disabled = True
                print(f"[server] token cache MISMATCH · {len(ids)} tokens — cache off for this process", flush=True)
        threading.Thread(target=run, daemon=True).start()


TOKCACHE = TokenCache()


class MediaTokens:
    """A request with images, prepared like a text request: its prompt is tokenized through TokenCache (only the tail past the
    conversation's previous prompt), and each image placeholder token is expanded into the image's span by the rule of the reference's
    prepare_vl_inputs (DeepSeek: the placeholder id is the image token id; load_image gives the patch and token grids, image_token_types the
    span). The ids, the image metadata and the patch bytes equal what tokenize_with_images returns (the tests compare them byte for byte
    with the real reference code), and the token end offsets come along: an image's span tokens all end where its placeholder ends, so a
    boundary never falls inside an image (boundary_hints_finish moves one that an adjustment put there to the span's start). So such a
    request gets boundary hints, the conversation-tail tracking, read-ahead matching and divergence fields like a text request.
    Why: a long agent conversation with screenshots took the separate image path every turn — the whole prompt tokenized again (measured
    2026-10-21, production deployment: tokenize 1,302-1,611 ms at 580-659K prompt tokens, against 6-44 ms for text-only conversations), no boundary hints, no
    prev_prompt_tokens / diverge_at.
    Images: preprocessed once per distinct image (keyed by the SHA-256 of its bytes and the vision arguments) and kept while a recent
    conversation's last request uses it — HIVE_TOKEN_CACHE_SESSIONS conversations (default 64: they hold the patch bytes).
    Family adapters (GLM / Qwen) take this path when the adapter preprocesses one image at a time (image_part_bytes · image_part_patches ·
    image_cache_key, server/families/qwen.py) and the placeholder expands to a run of one pad token: the prompt's pad token becomes the
    image's run of pads, the patches come from the per-image cache. Measured 2026-10-30 (Qwen3.8-Flash-Next, production, the first day it served
    the assistant deployment): a 21-image assistant turn spent 2,893 ms tokenizing (the whole prompt and every image again), and image requests got no boundary
    hints — a sign-in look whose screenshot changes every step (diverging at ~3.3K tokens) cached 0 each time. Video parts (the expansion writes
    "<t seconds>" text that tokenizes with its neighbours) and the image bytes held by DaemonImages (this family copies every image at
    admission — hived kHostPatches) stay as before: no content keys go out, so every image's bytes are sent.
    Absorbed: anything that raises here, or a family adapter without those functions, takes tokenize_with_images as before. Every
    HIVE_TOKEN_CACHE_VERIFY-th request (the token cache's own cadence) is prepared again by tokenize_with_images on a background thread; a
    difference turns this path off for the process (logged)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.images: dict = {}                    # image key -> [patch bytes, n_vit_h, n_vit_w, types, number of conversations using it]
        self.sessions: OrderedDict = OrderedDict()  # conversation key -> image keys of its last request
        self.disabled = False
        self.served = 0

    def usable(self) -> bool:
        if self.disabled or ENC is None:
            return False
        if adapter_family():
            return all(callable(getattr(ENC, n, None)) for n in ("image_part_bytes", "image_part_patches", "image_cache_key")) \
                and isinstance(getattr(ENC, "IMAGE_PAD", None), str) and TOKCACHE.usable()
        return (IMG is not None and ARGS is not None
                and all(hasattr(IMG, n) for n in ("load_image", "load_image_bytes", "image_token_types")) and TOKCACHE.usable())

    def _image(self, record, args_key):
        import torch
        data = IMG.load_image_bytes(record)
        key = (hashlib.sha256(data).digest(), args_key)
        with self.lock:
            e = self.images.get(key)
        if e is None:
            patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = IMG.load_image({"data": data}, ARGS)   # the same bytes, loaded once
            types = IMG.image_token_types(n_llm_h, n_llm_w)
            raw = patches.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()   # as tokenize_with_images
            e = [raw, n_vit_h, n_vit_w, types.tolist(), 0]
        return key, e

    def prepare(self, key: str, prompt: str, media: list, keys_out: list | None = None):
        """(ids, ends, images_meta, blob, spans, placeholder positions in the prompt tokens) — spans = (start, length) per image.
        keys_out (a list) receives each image's content key in order (DaemonImages — the source bytes and the vision arguments)."""
        from array import array
        if adapter_family():
            return self._prepare_adapter(key, prompt, media, keys_out)
        image_id = ARGS.image_token_id
        ph = TOK.convert_tokens_to_ids(ENC.IMAGE_PLACEHOLDER)
        if ph is not None and ph != TOK.unk_token_id and ph != image_id:
            raise ValueError("image placeholder id differs from the image token id")   # the reference asserts — its path decides
        text_ids, text_ends = TOKCACHE.tokenize(key, prompt)
        pos, i = [], -1
        while True:  # placeholder positions (list.index scans at C speed)
            try:
                i = text_ids.index(image_id, i + 1)
            except ValueError:
                break
            pos.append(i)
        if len(pos) != len(media) or (pos and not ARGS.vision_enabled):
            raise ValueError("image placeholders / images")   # the reference raises — its path decides
        args_key = tuple(sorted(vars(ARGS).items()))
        ids, ends, metas, blobs, spans, used = [], array("l"), [], [], [], []
        prev = 0
        for i, record in zip(pos, media):
            k, e = self._image(record, args_key)
            ids += text_ids[prev:i]
            ends.extend(text_ends[prev:i])
            n = len(e[3])
            metas.append({"start": len(ids), "n_vit_h": e[1], "n_vit_w": e[2], "types": list(e[3]), "nbytes": len(e[0])})
            blobs.append(e[0])
            spans.append((len(ids), n))
            ids += [image_id] * n
            ends.extend([text_ends[i]] * n)
            used.append((k, e))
            if keys_out is not None:
                keys_out.append(hashlib.sha256(k[0] + repr(k[1]).encode()).hexdigest()[:32])
            prev = i + 1
        ids += text_ids[prev:]
        ends.extend(text_ends[prev:])
        return self._finish(key, prompt, media, used, ids, ends, metas, blobs, spans, pos)

    def _prepare_adapter(self, key: str, prompt: str, media: list, keys_out: list | None = None):
        """prepare() for a family adapter (class docstring): populates content keys for image-only requests (DaemonImages)."""
        from array import array
        if any(isinstance(p, dict) and p.get("type") in ("video", "video_url") for p in media):
            raise ValueError("video parts take the family path")
        pad = TOK.convert_tokens_to_ids(ENC.IMAGE_PAD)
        if pad is None or pad == TOK.unk_token_id:
            raise ValueError("no image pad token")
        text_ids, text_ends = TOKCACHE.tokenize(key, prompt)
        pos, i = [], -1
        while True:
            try:
                i = text_ids.index(pad, i + 1)
            except ValueError:
                break
            pos.append(i)
        if len(pos) != len(media):
            raise ValueError("image placeholders / images")
        args_key = ENC.image_cache_key()
        ids, ends, metas, blobs, spans, used = [], array("l"), [], [], [], []
        prev = 0

        def _load_one(part):
            data = ENC.image_part_bytes(part)
            k = (hashlib.sha256(data).digest(), args_key)
            with self.lock:
                e = self.images.get(k)
            if e is None:
                raw, gh, gw = ENC.image_part_patches(data)
                n = ENC.image_token_count(gh, gw) if hasattr(ENC, "image_token_count") else (gh * gw // 4)
                e = [raw, gh, gw, [1] * n, 0]
            return k, e

        if len(media) >= 2:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(media))) as pool:
                loaded = list(pool.map(_load_one, media))
        else:
            loaded = [_load_one(p) for p in media]
        for i, (k, e) in zip(pos, loaded):
            ids += text_ids[prev:i]
            ends.extend(text_ends[prev:i])
            n = len(e[3])
            metas.append({"start": len(ids), "n_vit_h": e[1], "n_vit_w": e[2], "types": list(e[3]), "nbytes": len(e[0])})
            blobs.append(e[0])
            spans.append((len(ids), n))
            ids += ENC.image_span_ids(e[1], e[2], TOK) if hasattr(ENC, "image_span_ids") else [pad] * n
            ends.extend([text_ends[i]] * n)
            used.append((k, e))
            if keys_out is not None:
                keys_out.append(hashlib.sha256(k[0] + repr(k[1]).encode()).hexdigest()[:32])
            prev = i + 1
        ids += text_ids[prev:]
        ends.extend(text_ends[prev:])
        return self._finish(key, prompt, media, used, ids, ends, metas, blobs, spans, pos)

    def _finish(self, key, prompt, media, used, ids, ends, metas, blobs, spans, pos):
        """Keep the images this conversation's request uses (per-conversation reference counts), verify every N-th request."""
        with self.lock:
            for k, e in used:
                self.images.setdefault(k, e)
            new = {k for k, _ in used}
            old = self.sessions.pop(key, set())
            for k in new - old:
                self.images[k][4] += 1
            for k in old - new:
                self._unref(k)
            self.sessions[key] = new
            cap = int(os.environ.get("HIVE_TOKEN_CACHE_SESSIONS", "64") or 64)
            while len(self.sessions) > max(1, cap):
                for k in self.sessions.popitem(last=False)[1]:
                    self._unref(k)
            self.served += 1
            n = int(os.environ.get("HIVE_TOKEN_CACHE_VERIFY", "32") or 0)
            check = n > 0 and self.served % n == 0
        blob = b"".join(blobs)
        if check:
            self._verify_later(prompt, media, ids, metas, blob)
        return ids, ends, metas, blob, spans, pos

    def _unref(self, k) -> None:  # under self.lock
        e = self.images.get(k)
        if e is not None:
            e[4] -= 1
            if e[4] <= 0:
                del self.images[k]

    def _verify_later(self, prompt, media, ids, metas, blob) -> None:
        def run():
            try:
                want = tokenize_with_images(prompt, media)
            except Exception:  # noqa: BLE001
                return
            if (list(want[0]), want[1], want[2]) == (ids, metas, blob):
                print(f"[server] image request verify ok · {len(ids)} tokens · {len(metas)} images", flush=True)
            else:
                self.disabled = True
                print(f"[server] image request MISMATCH · {len(ids)} tokens — the image path prepares whole from now on", flush=True)
        threading.Thread(target=run, daemon=True).start()

    @staticmethod
    def sent_pos(text_pos: int, pos: list, spans: list) -> int:
        """A position in the prompt tokens as a position in the ids sent (each placeholder before it is its image's span)."""
        import bisect
        j = bisect.bisect_left(pos, text_pos)  # placeholders strictly before text_pos
        return text_pos + sum(n - 1 for _, n in spans[:j])


MEDIATOK = MediaTokens()


class DaemonImages:
    """HIVE_IMAGE_HOLD (default on; "0" = off): leave out the patch bytes of images hived already has.
    Each image of a request MediaTokens prepared goes with its content key (MediaTokens.prepare keys_out); hived records the hash of the
    patch bytes of every image it receives with a key, and an image sent as {"key", "held": true} without bytes gets the same signature from
    that record. Held = an image this process sent in a request hived accepted, lying inside the part of the prompt shared with the
    conversation's previous request (diverge_at) — the part the daemon resumes from, so it does not encode the image again. When hived lacks a
    held image (a restart) or would have to encode it (its reuse ends before the image), it answers "images missing" before anything else and
    the request is sent again with every image's bytes.
    Why: an agent conversation with screenshots re-sent all of them every turn (measured 2026-10-26..28, production: 50-300 MB of patches per
    turn, send → admitted p50 298 ms at 50-100 MB and 797 ms at 200-300 MB, 312 s over two days of interactive turns)."""

    def __init__(self, cap: int = 65536):
        self.known: OrderedDict = OrderedDict()  # keys hived accepted, least recently used first
        self.cap = cap
        self.resent = 0

    @staticmethod
    def enabled() -> bool:
        return os.environ.get("HIVE_IMAGE_HOLD", "1") != "0"

    def plan(self, images: list, blob: bytes, keys: list, diverge_at) -> tuple:
        """(image entries to send, payload, number held). keys = one per image; diverge_at = None holds nothing."""
        metas, parts, held, off = [], [], 0, 0
        view = memoryview(blob)
        for m, k in zip(images, keys):
            nb = int(m["nbytes"])
            if diverge_at is not None and m["start"] + len(m["types"]) <= diverge_at and k in self.known:
                metas.append({**m, "key": k, "held": True})
                self.known.move_to_end(k)
                held += 1
            else:
                metas.append({**m, "key": k})
                parts.append(view[off:off + nb])
            off += nb
        return metas, (b"".join(parts) if held else blob), held

    def learn(self, keys: list) -> None:
        for k in keys:
            self.known[k] = True
            self.known.move_to_end(k)
        while len(self.known) > self.cap:
            self.known.popitem(last=False)

    def forget(self) -> None:
        self.known.clear()


DAEMON_IMAGES = DaemonImages()


def _message_text(m) -> str:
    """The text a message starts with, for the divergence record's prefix hash: its content (text parts joined), else the message as JSON."""
    c = m.get("content") if isinstance(m, dict) else None
    if isinstance(c, str) and c:
        return c
    if isinstance(c, list):
        t = "".join(p.get("text", "") for p in c if isinstance(p, dict) and isinstance(p.get("text"), str))
        if t:
            return t
    return json.dumps(m, ensure_ascii=False, sort_keys=True, default=str)


def _short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def _common_ids_len(a, b) -> int:
    """Common prefix length of two int64 id arrays (array("l"))."""
    n = min(len(a), len(b))
    try:
        import numpy as np
        x, y = np.frombuffer(a, dtype=np.int64, count=n), np.frombuffer(b, dtype=np.int64, count=n)
        d = np.flatnonzero(x != y)
        return int(d[0]) if d.size else n
    except Exception:  # noqa: BLE001 — no numpy (or another item size)
        k = 0
        while k < n and a[k] == b[k]:
            k += 1
        return k


def _diverge_hint(hints, at):
    """The deepest boundary hint at or before the token divergence (from the hints already computed — no extra render), or None."""
    if not hints or not isinstance(at, int):
        return None
    below = [h for h in hints if h <= at]
    return max(below) if below else None


class MessageTrail:
    """Request record: where a conversation's messages stopped being the previous request's (no content is recorded).
    Why: the token-level fields (prev_prompt_tokens, diverge_at) come from TokenCache and say how much of the previous prompt a request
    kept, not which message changed — and they were missing whenever the token cache had no previous prompt for the key: every request
    with images (measured 2026-10-21, production deployment, a long agent conversation at 580-659K prompt tokens: all null) and every request whose session
    key changed (the head or the conversation key moved), exactly the requests that re-read from the start. Per conversation key the
    last request's messages are kept as (hash, role, prefix hash) — a hash of each whole message (this process only), its role, and a
    SHA-1 of its first 80 characters (comparable across processes) — together with its conversation identity (`conv` = the client's
    conversation key, hashed). A request whose messages are not an extension of the kept ones records msg_diverge: the first changed
    message (`at`), the previous and new message counts, the roles there and the prefix hashes there; a request under a new session key
    whose conversation identity was seen under another key is compared with that one (`from_session`). Kept for as many conversations as
    HIVE_TOKEN_CACHE_SESSIONS (default 64) — the most recent of the conversations TokenCache keeps."""

    PREFIX_CHARS = 80  # the prefix hashed per message (as asked for the record: enough to tell two messages apart, no content kept)

    def __init__(self):
        self.entries: OrderedDict = OrderedDict()   # session -> (conv, [(hash, role, prefix hash)], ids of an image request or None)
        self.by_conv: dict = {}                      # conv -> the session it was last seen under
        self.lock = threading.Lock()

    @staticmethod
    def _items(messages):
        out = []
        ctx = getattr(_PREP_TLS, "ctx", None)
        use_ctx = ctx is not None and ctx.freeze_fn is _freeze
        for m in messages:
            if use_ctx:
                hit = ctx.trail_by_id.get(id(m))
                if hit is not None and hit[0] is m:
                    out.append(hit[1])
                    continue
            try:
                if use_ctx:
                    h = _prep_freeze_msg_pair(m)[0]
                else:
                    h = hash(_freeze(m))
            except Exception:  # noqa: BLE001 — not JSON-like: its JSON text decides
                h = hash(json.dumps(m, ensure_ascii=False, sort_keys=True, default=str))
            role = m.get("role") if isinstance(m, dict) else None
            item = (h, role if isinstance(role, str) else None, _short_hash(_message_text(m)[: MessageTrail.PREFIX_CHARS]))
            if use_ctx:
                ctx.trail_by_id[id(m)] = (m, item)
            out.append(item)
        return out

    def observe(self, session: str, conv: str | None, messages, media_ids=None) -> dict:
        """Record fields for this request ({} when it extends the kept messages or nothing is kept), and keep its messages.
        media_ids = the ids of a request with images: TokenCache counts such a request in the preprocessing's tokens (an image is one
        placeholder there), so its prev_prompt_tokens / diverge_at come from here — the ids the daemon received, compared with the
        previous image request's of the same conversation key."""
        from array import array
        cur = self._items(messages)
        mids = array("l", media_ids) if media_ids is not None else None
        with self.lock:
            prev = self.entries.get(session)
            from_session = None
            if prev is None and conv and self.by_conv.get(conv) in self.entries:
                from_session = self.by_conv[conv]
                prev = self.entries[from_session]
            self.entries[session] = (conv, cur, mids)
            self.entries.move_to_end(session)
            if conv:
                self.by_conv[conv] = session
            cap = int(os.environ.get("HIVE_TOKEN_CACHE_SESSIONS", "64") or 64)
            while len(self.entries) > max(1, cap):
                old, (old_conv, _, _) = self.entries.popitem(last=False)
                if old_conv and self.by_conv.get(old_conv) == old:
                    del self.by_conv[old_conv]
        out = {}
        if prev is None:
            return out
        if mids is not None and prev[2] is not None and from_session is None:
            out.update(prev_prompt_tokens=len(prev[2]), diverge_at=_common_ids_len(prev[2], mids))
        old = prev[1]
        k = 0
        n = min(len(old), len(cur))
        while k < n and old[k][0] == cur[k][0]:
            k += 1
        if k == len(old) and from_session is None:
            return out  # an extension of the previous request (the usual next turn)
        d = {"at": k, "prev": len(old), "new": len(cur),
             "role": cur[k][1] if k < len(cur) else None, "prev_role": old[k][1] if k < len(old) else None,
             "head": cur[k][2] if k < len(cur) else None, "prev_head": old[k][2] if k < len(old) else None}
        if from_session is not None:
            d["from_session"] = from_session
        out["msg_diverge"] = d
        return out


MSGTRAIL = MessageTrail()


_PREFIX_HASH_MEMO: OrderedDict = OrderedDict()  # id(i32_arr) -> (i32_arr, at_list, state_list, digests_dict)
_PREFIX_HASH_LOCK = threading.Lock()


class PrefixHashes:
    """blake2b-128 of a request's ids (as int32 bytes) up to any token count, for the three trackers below (TailChangeTracker,
    SeenPrefixes, FirstTurnTails), which a request runs one after another over the same ids and mostly the same boundaries.
    2026-11-11: each tracker built its own int32 copy of the ids and hashed every prefix from the first token, before the request
    goes to the daemon — measured on a CPU-only host at 838K tokens with 8 boundaries, the three trackers over two requests of a
    conversation: 125 ms -> 34 ms. Here the copy is made once (on first use, so off the event loop like the trackers) and a prefix continues from the
    longest one already hashed (blake2b fed in pieces gives the digest of the whole — tools/test_server_cpu.py
    test_prefix_hashes_equal_one_shot_hashing). The digests, and so everything the trackers keep and answer, are the same."""

    def __init__(self, ids):
        self.ids = ids
        self.view = None
        self._i32_ref = None
        self.at: list[int] = []      # token counts hashed so far, ascending
        self.state: list = []        # the hash object after that many tokens
        self.digests: dict = {}

    def _init_view(self) -> None:
        import bisect
        i32 = getattr(self.ids, "_i32", None)
        if isinstance(i32, array) and i32.typecode == "i" and i32.itemsize == 4 and len(i32) == len(self.ids):
            self._i32_ref = i32
            self.view = memoryview(i32).cast("B")
            self.w = 4
            reused = getattr(self.ids, "_reused_from", None)
            if reused is not None:
                prev_arr, reused_t = reused
                if reused_t > 0:
                    with _PREFIX_HASH_LOCK:
                        memo = _PREFIX_HASH_MEMO.get(id(prev_arr))
                        if memo is not None and memo[0] is prev_arr:
                            _PREFIX_HASH_MEMO.move_to_end(id(prev_arr))
                            m_at, m_st, m_dg = memo[1], memo[2], memo[3]
                            k = bisect.bisect_right(m_at, reused_t)
                            if k > 0:
                                self.at = list(m_at[:k])
                                self.state = [s.copy() for s in m_st[:k]]
                                self.digests = {p: m_dg[p] for p in self.at}
        else:
            self.view = memoryview(array("i", self.ids)).cast("B")
            self.w = array("i").itemsize

    def _save_memo(self) -> None:
        i32 = self._i32_ref
        if i32 is None or not self.at:
            return
        with _PREFIX_HASH_LOCK:
            _PREFIX_HASH_MEMO[id(i32)] = (i32, list(self.at), [s.copy() for s in self.state], dict(self.digests))
            _PREFIX_HASH_MEMO.move_to_end(id(i32))
            while len(_PREFIX_HASH_MEMO) > 64:
                _PREFIX_HASH_MEMO.popitem(last=False)

    def get(self, n: int) -> bytes:
        """The digest of the first n tokens."""
        import bisect
        if self.view is None:
            self._init_view()
        if n < 0 or n * self.w > len(self.view):  # not a plain prefix: hashed as the slice is, like the trackers did
            return hashlib.blake2b(self.view[: n * self.w], digest_size=16).digest()
        d = self.digests.get(n)
        if d is None:
            i = bisect.bisect_right(self.at, n)
            h = self.state[i - 1].copy() if i else hashlib.blake2b(digest_size=16)
            h.update(self.view[(self.at[i - 1] if i else 0) * self.w: n * self.w])
            self.at.insert(i, n)
            self.state.insert(i, h)
            d = self.digests[n] = h.digest()
            self._save_memo()
        return d


class TailChangeTracker:
    """HIVE_PREFIX_ADAPTIVE: spend an extra prefill chunk on a boundary snapshot only for conversations whose tail changes.

    A conversation is append-only when each request starts with the whole previous request — the daemon then resumes from the
    session's own state and boundary snapshots are wasted work (that is why HIVE_PREFIX_EXTRA_CHUNKS=0 sped up follow-up turns).
    Some clients instead replace a block near the end on every turn (for example fresh context placed just before the newest user
    message). Then the previous request is not a prefix of the new one, the daemon finds no saved state at the last stable boundary
    and prefills the whole prompt again. This tracker remembers, per conversation, the previous request's length, a hash of all its
    tokens and a hash of its prefix at each boundary hint. A request is flagged when the previous one was not a prefix of it but did
    share one of its boundaries — exactly the case where a snapshot at that boundary would have been resumed. The flag asks the daemon
    for one extra chunk ("prefix_extra": 1) so this request's deepest boundary is saved for the next turn. Append-only conversations
    are never flagged, so they keep the global budget.
    Only hashes are kept (no token copies); entries are evicted least-recently-used beyond `cap` conversations."""

    def __init__(self, cap: int = 4096):
        self.cap = cap
        self.entries: OrderedDict = OrderedDict()
        self.lock = threading.Lock()

    @staticmethod
    def _hash(view: memoryview, n: int) -> bytes:
        return hashlib.blake2b(view[:n], digest_size=16).digest()

    def observe(self, key: str, ids: list[int], hints: list[int], history: bool = False, hashes: "PrefixHashes | None" = None) -> bool:
        """Record this request (call off the event loop: hashing touches every token). True = ask for an extra chunk.
        `history` = the request already has an assistant turn. Such a conversation seen for the first time (a server restart, or
        evicted from this tracker) is flagged too: without a snapshot now, its next turn re-reads everything when the tail changes
        (measured 2026-10-08, DeepSeek, one conversation right after a restart: turn 1 not flagged → turn 2 cached 0, 6.9 s prefill →
        turn 3 resumed 23,287 tokens, 2.2 s). The cost is one extra chunk once per conversation (~0.9 s there: 24,737 tokens in one
        chunk 6.0 s vs 25,310 in two 6.9 s)."""
        ph = hashes if hashes is not None else PrefixHashes(ids)  # hashes: this request's shared PrefixHashes (the same digests)
        with self.lock:
            prev = self.entries.get(key)
        flag = prev is None and history
        if prev is not None:
            plen, phash, phints = prev
            append = len(ids) >= plen and ph.get(plen) == phash
            if not append:
                # history: a conversation re-read from the top (its head changed — 2026-10-14: a client re-sent its tool list in a different
                #   JSON key order) shares none of its old boundaries, so it went unflagged and saved no snapshot; its next turn changes
                #   the tail (GLM clear_thinking drops the last turn's reasoning) and re-read everything again (GLM 379K: 130 s, then 139 s —
                #   the second request was flagged and saved 375500, the third resumed). Flag it the same way as a first sight with history.
                flag = history or any(h <= len(ids) and ph.get(h) == hh for h, hh in phints)
        # A generation-suffix hint (≤ GEN_TAIL_MAX before the end) marks where the next turn continues — the next request extends the
        #   prompt up to there, not the reasoning-start token after it. Compared over the whole prompt, every turn with reasoning on
        #   looked "not append-only" and paid an extra boundary chunk it no longer needs (2026-10-08: 3 chunks instead of 2).
        plen = max((h for h in hints if 0 < len(ids) - h <= GEN_TAIL_MAX), default=len(ids))
        entry = (plen, ph.get(plen), tuple((h, ph.get(h)) for h in hints if 0 < h <= len(ids)))
        with self.lock:
            self.entries[key] = entry
            self.entries.move_to_end(key)
            while len(self.entries) > self.cap:
                self.entries.popitem(last=False)
        return flag


TAILS = TailChangeTracker()


class SeenPrefixes:
    """HIVE_PREFIX_FIRST_TURN=seen: cut a first turn at its boundary hints only when another conversation already sent that prefix.

    A boundary cut on a first turn costs a prefill chunk — on GLM every extra chunk streams all non-resident experts again, a 22K-token
    first turn 7.3-8.1 s without the cut vs 8.8-9.2 s with it (2026-10-07, live GLM, three runs each). The snapshot pays only if a later
    conversation starts with the same tokens. Service traffic on 2026-10-07 (GLM, 279 requests): 61 such cuts (their shorter pieces:
    128 s of prefill), while shared snapshots of 2,000+ tokens were resumed 8 times — most first-turn system blocks never repeat (a
    per-document date at the end of the system prompt, per-conversation memory). This keeps, per boundary, a hash of the prefix and the conversation that
    first sent it (LRU, `cap` prefixes): the first conversation with a block pays nothing, the second pays the cut and saves the
    snapshot, the third and later resume from it.
    The cut goes to the deepest boundary another conversation sent — not to the request's deepest boundary. Measured 2026-10-18 (live
    DeepSeek, a chat client's rooms): a first turn has two boundaries, the end of the system/tools block (~4.5K tokens, the same in every room)
    and the end of the client's leading per-room context block (~19-24K, different in every room). The daemon spends its one extra cut on
    the deepest boundary, so every room saved a snapshot nobody could use and the shared block was never saved — "shared-prefix not used
    — snapshot at 33212 shares 4524 tokens", every new room cached 0."""

    def __init__(self, cap: int = 4096):
        self.cap = cap
        self.entries: OrderedDict = OrderedDict()
        self.lock = threading.Lock()

    def observe(self, key: str, ids: list[int], hints: list[int], hashes: "PrefixHashes | None" = None) -> int:
        """Record this request's boundary prefixes (call off the event loop). Returns the deepest boundary another conversation already
        sent (0 = none). hashes: this request's shared PrefixHashes (the same digests)."""
        ph = hashes if hashes is not None else PrefixHashes(ids)
        hashes = [(h, ph.get(h)) for h in hints if 0 < h <= len(ids)]
        seen = 0
        with self.lock:
            for h, d in hashes:
                owner = self.entries.get(d)
                if owner is None:
                    self.entries[d] = key
                elif owner != key:
                    seen = max(seen, h)
                self.entries.move_to_end(d)
            while len(self.entries) > self.cap:
                self.entries.popitem(last=False)
        return seen


SEEN = SeenPrefixes()


class FirstTurnTails:
    """HIVE_FIRST_TAIL: learn which kind of request sends the same long prompt twice with a different last block, and cut its first turn there.

    Some clients make one-shot calls in pairs: a first request, then a second in the same conversation that keeps all of it but the last
    message. Without a snapshot at that boundary the second reads everything again, from token 0. Production 2026-11-04..06: "schedule-card"
    after "schedule-summary" read 379,221 tokens (345 s) again in 19 pairs, each sharing 15-31K tokens with the request a few seconds before.
    The first request cannot know (SeenPrefixes: nobody else sent that block; TailChangeTracker: no previous request). So the first such pair of
    a kind pays, and later first turns of that kind ask for the extra cut at their deepest boundary. The kind is the client's tag (a request
    without one learns nothing); only hashes are kept; memory only, so a restart learns again."""

    MIN_SHARED = 4096
    TTL = 7 * 86400.0

    def __init__(self, cap: int = 2048):
        self.cap = cap
        self.first: OrderedDict = OrderedDict()  # session -> (kind, prompt length, its hash, deepest boundary, its hash) | None once answered
        self.kinds: dict = {}  # kind -> when a pair last showed it
        self.lock = threading.Lock()

    @staticmethod
    def _hash(view: memoryview, n: int) -> bytes:
        return hashlib.blake2b(view[:n], digest_size=16).digest()

    def observe(self, key: str, kind: str | None, ids: list[int], hints: list[int], now: float | None = None,
                hashes: "PrefixHashes | None" = None) -> bool:
        """Record this request (off the event loop: hashing). True = a first turn of a kind known to change its last block.
        hashes: this request's shared PrefixHashes (the same digests)."""
        now = time.time() if now is None else now
        ph = hashes if hashes is not None else PrefixHashes(ids)
        with self.lock:
            seen = key in self.first
            rec = self.first.get(key)
            if seen:
                self.first[key] = None
                self.first.move_to_end(key)
        if seen:
            if rec is not None:
                k, plen, phash, deep, dhash = rec
                if (deep <= len(ids) and ph.get(deep) == dhash
                        and not (len(ids) >= plen and ph.get(plen) == phash)):
                    with self.lock:
                        self.kinds[k] = now
            return False
        deep = max((h for h in hints if h <= len(ids) and len(ids) - h > GEN_TAIL_MAX), default=0)
        rec = (kind, len(ids), ph.get(len(ids)), deep, ph.get(deep)) if kind and deep >= self.MIN_SHARED else None
        with self.lock:
            self.first[key] = rec
            self.first.move_to_end(key)
            while len(self.first) > self.cap:
                self.first.popitem(last=False)
            when = self.kinds.get(kind)
            if when is not None and now - when > self.TTL:
                del self.kinds[kind]
                when = None
        return rec is not None and when is not None


FIRST_TAILS = FirstTurnTails()


def client_kind(tags: dict) -> str | None:
    """The kind of a request for FirstTurnTails: its client tags without the user agent, the user and the metadata (None = no tag)."""
    kept = sorted((k, v) for k, v in tags.items() if k not in ("user-agent", "user", "metadata") and isinstance(v, str))
    return "\n".join(f"{k}={v}" for k, v in kept) or None


HINT_LEAD_BLOCKS = 4  # leading fixed user blocks (each followed by another user message) that end a boundary
HINT_TURNS = 4  # only the last few completed assistant-turn ends (the daemon only uses boundaries inside the newly prefilled span — earlier ones were recorded on earlier turns)


GEN_TAIL_MAX = 16  # a generation-suffix hint is sent only when at most this many tokens follow it (the daemon cuts such a tail for free)


def _freeze_fast(x):
    t = type(x)
    if t is str:
        return x
    if t is dict:
        return (dict, tuple([(_freeze_fast(k), _freeze_fast(v)) for k, v in x.items()]))
    if t is list or t is tuple:
        return (t, tuple([_freeze_fast(v) for v in x]))
    if t is float:
        return (float, repr(x))
    if t is int or t is bool or x is None:
        return (t, x)
    raise TypeError(f"not cacheable: {t.__name__}")


def _freeze(x):
    """An immutable, type-exact snapshot of a JSON-like value: two snapshots compare equal only when the values are the same
    structure with the same types, the same dict key order and the same strings — 1, 1.0 and True stay distinct (plain `==`
    would merge them, yet a template renders them differently), floats compare by repr (-0.0 ≠ 0.0). Strings are kept by
    reference (immutable). Anything else (bytes, custom classes, str subclasses) raises TypeError: the caller then does not cache."""
    if _freeze is _ORIG_FREEZE:
        return _freeze_fast(x)
    t = type(x)
    if t is str:
        return x
    if t is dict:
        return (dict, tuple([(_freeze(k), _freeze(v)) for k, v in x.items()]))
    if t is list or t is tuple:
        return (t, tuple([_freeze(v) for v in x]))
    if t is float:
        return (float, repr(x))
    if t is int or t is bool or x is None:
        return (t, x)
    raise TypeError(f"not cacheable: {t.__name__}")


_ORIG_FREEZE = _freeze
_PREP_TLS = threading.local()


class _PrepFreezeCtx:
    """Per-request memoization & canonical interning of frozen messages/tools within a single `prepare()` scope."""

    __slots__ = ("freeze_fn", "msgs_by_id", "tools_by_id", "trail_by_id")

    def __init__(self, freeze_fn):
        self.freeze_fn = freeze_fn
        self.msgs_by_id: dict[int, tuple] = {}   # id(m) -> (m, (hash(fm), fm))
        self.tools_by_id: dict[int, tuple] = {}  # id(tools) -> (tools, (hash(ft), ft))
        self.trail_by_id: dict[int, tuple] = {}  # id(m) -> (m, (h, role, prefix_sha1))


class _PrepFreezeScope:
    __slots__ = ("prev",)

    def __enter__(self):
        self.prev = getattr(_PREP_TLS, "ctx", None)
        _PREP_TLS.ctx = _PrepFreezeCtx(_freeze)
        return _PREP_TLS.ctx

    def __exit__(self, exc_type, exc, tb):
        _PREP_TLS.ctx = self.prev
        return False


def _prep_freeze_msg_pair(m) -> tuple[int, Any]:
    ctx = getattr(_PREP_TLS, "ctx", None)
    if ctx is not None and ctx.freeze_fn is _freeze:
        mid = id(m)
        hit = ctx.msgs_by_id.get(mid)
        if hit is not None and hit[0] is m:
            return hit[1]
        fm = _freeze(m)
        pair = (hash(fm), fm)
        ctx.msgs_by_id[mid] = (m, pair)
        return pair
    fm = _freeze(m)
    return (hash(fm), fm)


def _prep_freeze_tools_pair(tools) -> tuple[int, Any]:
    ctx = getattr(_PREP_TLS, "ctx", None)
    if ctx is not None and ctx.freeze_fn is _freeze:
        tid = id(tools)
        hit = ctx.tools_by_id.get(tid)
        if hit is not None and hit[0] is tools:
            return hit[1]
        ft = _freeze(tools)
        pair = (hash(ft), ft)
        ctx.tools_by_id[tid] = (tools, pair)
        return pair
    ft = _freeze(tools)
    return (hash(ft), ft)


def _prep_intern_tools(tools, tools_snap: tuple[int, Any]) -> None:
    ctx = getattr(_PREP_TLS, "ctx", None)
    if ctx is not None and ctx.freeze_fn is _freeze:
        ctx.tools_by_id[id(tools)] = (tools, tools_snap)


def _prep_intern_msgs(messages: list, P: int, msgs_snap: tuple) -> None:
    ctx = getattr(_PREP_TLS, "ctx", None)
    if ctx is not None and ctx.freeze_fn is _freeze:
        by_id = ctx.msgs_by_id
        for i in range(P):
            m = messages[i]
            by_id[id(m)] = (m, msgs_snap[i])


class HintProbeCache:
    """HIVE_HINT_CACHE (default on; "0" = off): reuse boundary_hints' probe renders across turns of a conversation.
    Each probe renders "the messages before a boundary + an empty user message" (and the same with a "\\x00" user message) over the
    whole conversation, twice per boundary: up to 2 × (1 + HINT_TURNS) template renders per request plus the generation-suffix pair
    — hints p50 118-212 ms at 64K+ prompt tokens in the service log (2026-10-08 20-23h), against a template of 7-11 ms for the
    prompt itself. The messages before a boundary rarely change between turns, so the system block and all but the newest turn
    end were rendered on an earlier request already. A probe's result depends only on its own render, kept as `text[:c]` with c the
    point where the empty and "\\x00" renders part (the boundary is then the common prefix of that piece and the prompt — the same
    number the full renders give). Entries are matched by a type-exact snapshot of the probe's messages, tools, thinking mode and
    effort (`_freeze`), never by a key alone; a different encoder or tokenizer object clears the cache, and a chat template that
    reads the clock (`strftime_now`) is never cached. LRU within HIVE_HINT_CACHE_MB (default 256; estimated as twice the kept text)."""

    def __init__(self):
        self.entries: OrderedDict = OrderedDict()
        self.size = 0
        self.lock = threading.Lock()
        self.bind = None
        self.pure = True
        self.hits = 0
        self.misses = 0

    @staticmethod
    def enabled() -> bool:
        return os.environ.get("HIVE_HINT_CACHE", "1") != "0"

    def usable(self) -> bool:
        enc_clock = getattr(ENC, "template_reads_clock", None)
        clock_flag = bool(enc_clock()) if callable(enc_clock) else None
        b = (encode_prompt, ENC, TOK, clock_flag)
        with self.lock:
            if self.bind is None or any(x is not y for x, y in zip(b, self.bind)):
                self.entries.clear()
                self.size = 0
                self.bind = b
                if clock_flag is not None:
                    self.pure = not clock_flag
                else:
                    self.pure = "strftime_now" not in str(getattr(TOK, "chat_template", None) or "")
            return self.pure

    def get(self, key, fpre, ftools):
        """(True, kept text or None for a probe with media) when an entry with exactly these inputs exists, else (False, None)."""
        with self.lock:
            e = self.entries.get(key)
            if e is None or e[0] != fpre or e[1] != ftools:
                self.misses += 1
                return False, None
            self.entries.move_to_end(key)
            self.hits += 1
            return True, e[2]

    def put(self, key, fpre, ftools, text) -> None:
        import sys as _sys
        try:
            budget = float(os.environ.get("HIVE_HINT_CACHE_MB") or 256) * 1024 * 1024
        except ValueError:
            budget = 256 * 1024 * 1024
        sz = 2 * _sys.getsizeof(text) if text is not None else 256
        with self.lock:
            old = self.entries.pop(key, None)
            if old is not None:
                self.size -= old[3]
            self.entries[key] = (fpre, ftools, text, sz)
            self.size += sz
            while self.entries and self.size > budget:
                self.size -= self.entries.popitem(last=False)[1][3]


HINT_CACHE = HintProbeCache()


def _ends_monotonic(ends):
    """Whether token end offsets never decrease, with numpy over an int64 array (TokenCache's `ends`); None = not applicable
    (a list, another item type, no numpy) and the caller checks element by element."""
    if not isinstance(ends, array) or ends.typecode not in ("l", "q") or ends.itemsize != 8:
        return None
    if _is_marked_monotonic(ends):
        return True
    try:
        import numpy as np
        a = np.frombuffer(ends, dtype=np.int64)
        return bool((a[1:] >= a[:-1]).all())
    except Exception:  # noqa: BLE001
        return None


def _render_worker_init(ckpt: str) -> None:
    """RenderPool worker process: load the same checkpoint modules as the server (spawned workers start empty)."""
    if ENC is None:
        load_modules(ckpt)


# Run first in each RenderPool worker (builtins.exec with its own globals): make this module importable there under the name its
#   functions pickle with — "__main__" when the server runs as a script (spawn already imported it as the main module), another name
#   when it was loaded from its path (the CPU tests) — then load the checkpoint modules.
_RENDER_WORKER_BOOT = """
import importlib.util, sys
if NAME not in sys.modules:
    spec = importlib.util.spec_from_file_location(NAME, PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[NAME] = mod
    spec.loader.exec_module(mod)
sys.modules[NAME]._render_worker_init(CKPT)
"""


def _probe_result(text: str, media, prompt: str):
    """A probe render reduced to what boundary_hints reads: (has media, c, text[c:]) with c = common prefix with the prompt — the
    text is prompt[:c] + text[c:], so every comparison and slice of it is computed exactly from the prompt (see _probe_cpl, _probe_slice)."""
    c = _common_prefix_len(text, prompt)
    return bool(media), c, text[c:]


def _probe_cpl(prompt: str, a: tuple, b: tuple) -> int:
    """Common prefix length of two probe texts given as _probe_result tuples. When their common prefixes with the prompt differ, the
    shorter one ends there (its next character, if any, differs from the prompt's, which the other text has) — so it is the smaller
    one; when they are equal, the tails decide."""
    if a[1] != b[1]:
        return min(a[1], b[1])
    return a[1] + _common_prefix_len(a[2], b[2])


def _probe_slice(prompt: str, r: tuple, i: int, j: int) -> str:
    """text[i:j] of a probe text given as a _probe_result tuple."""
    c, tail = r[1], r[2]
    if j <= c:
        return prompt[i:j]
    if i >= c:
        return tail[i - c:j - c]
    return prompt[i:c] + tail[:j - c]


_RENDER_WORKER_REQ = (None, None)  # RenderPool worker: (request seq, its unpickled (messages, prompt, tools, mode, effort))


def _render_worker_task(path: str, seq: int, cut: int, suffix: list):
    """One probe render in a RenderPool worker: messages[:cut] + suffix of the request whose inputs the server wrote to `path` (a memfd,
    read once per request and worker). Returns a _probe_result tuple, or None when the render raised (the request thread's would too)."""
    global _RENDER_WORKER_REQ
    import pickle
    if _RENDER_WORKER_REQ[0] != seq:
        with open(path, "rb") as f:
            _RENDER_WORKER_REQ = (seq, pickle.loads(f.read()))
    messages, prompt, tools, thinking_mode, effort = _RENDER_WORKER_REQ[1]
    try:
        text, media = encode_prompt(list(messages[:cut]) + suffix, tools, thinking_mode, effort)
    except Exception:  # noqa: BLE001 — same outcome as a failed render on the request thread
        return None
    return _probe_result(text, media, prompt)


# Renders boundary_hints may need for one request: the generation-suffix pair and the further-message render (3), plus a probe pair for each
#   boundary it can probe — the system/tool block, the leading user block and its notice, and the last HINT_TURNS turn ends. (More leading
#   blocks — HINT_LEAD_BLOCKS — only queue behind these; the pool size stays.) A follow-up turn
#   whose older boundaries are in the probe cache needs the 3 plus the newest turn end's pair.
HINT_MAX_RENDERS = 3 + 2 * (3 + HINT_TURNS)
HINT_FOLLOWUP_RENDERS = 3 + 2


class RenderPool:
    """HIVE_HINT_PARALLEL (default off; unset, "" or "0" = off = every render on the request's thread as before): boundary_hints' template
    renders of one request run at once in worker processes instead of one after the other on the request's thread.
    Why: each follow-up turn renders the whole conversation five times for its hints — the generation-suffix pair and the further-message
    render (which depend on this request's last message, so no earlier request could have rendered them) and the newest turn end's probe
    pair (HintProbeCache holds only the older turn ends). Measured 2026-10-21 in a production deployment's request log (2,783 requests): hints/template
    = 5.0-5.3 at every context size, hints p50 203 ms at 256K+ prompt tokens (template 38 ms), 105 ms at 128-256K, 61 ms at 64-128K, all
    inside ENCODE_LOCK, so the next request's preparation waited behind it. The renders are independent, so they run in parallel, and the
    request path starts them before tokenizing (boundary_hints_start), so they also overlap the tokenization.
    Lossless by construction: each worker runs this module's own encode_prompt with the checkpoint modules load_modules loaded, on a pickled
    copy of the same JSON-like messages, and returns its text as (common prefix length with the prompt, rest) — the text is exactly
    prompt[:c] + rest, and boundary_hints computes every hint from these tuples, whichever thread rendered them, by the same code. The
    request's messages and prompt go to the workers once, through a memfd (a 500K-token conversation is ~2 MB; sent per job through the
    pool's pipe, the five copies there and five texts back serialized ~15 ms of a ~20 ms batch).
    Every request with more than one render uses the pool (two renders are the least that can overlap; a ~5K-token request costs ~0.5 ms
    more than on its thread, measured on the reference machine). Workers are spawned (not forked — the server process runs tokenizer and
    event-loop threads) as renders need them, up to the most one request can ask for (HINT_MAX_RENDERS) or the CPU count; the renders
    of a follow-up turn are started at startup in the background. Each loads the tokenizer and encoding once (~250 MB each, measured).
    Used only while encode_prompt, ENC and TOK are the objects load_modules left (a test or family swap renders as before). Absorbed
    failures: a worker that dies or a pickling error turns the pool off for the process (one log line) and that request's remaining
    renders run on its thread. There is no timeout: a render that never returned would hang the request thread the same way."""

    def __init__(self):
        self.ex = None
        self.lock = threading.Lock()
        self.failed = False
        self.batches = 0
        self.seq = 0

    @staticmethod
    def enabled() -> bool:
        return env_on("HIVE_HINT_PARALLEL")

    def usable(self) -> bool:
        return (not self.failed and self.enabled() and LOADED_CKPT is not None and encode_prompt is _ENCODE_PROMPT
                and LOADED_BIND is not None and LOADED_BIND[0] is ENC and LOADED_BIND[1] is TOK and hasattr(os, "memfd_create"))

    def next_seq(self) -> int:
        with self.lock:  # several threads prepare requests (the read-ahead computes hints outside ENCODE_LOCK)
            self.seq += 1
            return self.seq

    def executor(self):
        with self.lock:
            if self.ex is None and not self.failed:
                import builtins
                import multiprocessing
                from concurrent.futures import ProcessPoolExecutor
                boot = {"NAME": _render_worker_task.__module__, "PATH": os.path.abspath(__file__), "CKPT": LOADED_CKPT}
                # spawned workers are started on demand, so the pool grows only to what requests actually render at once
                self.ex = ProcessPoolExecutor(max_workers=max(1, min(HINT_MAX_RENDERS, os.cpu_count() or 1)),
                                              mp_context=multiprocessing.get_context("spawn"),
                                              initializer=builtins.exec, initargs=(_RENDER_WORKER_BOOT, boot))
            return self.ex

    def fail(self, why: str) -> None:
        with self.lock:
            if self.failed:
                return
            self.failed = True
            ex, self.ex = self.ex, None
        print(f"[server] ⚠️hint render pool off ({why}) — hint renders on the request thread from now on", flush=True)
        if ex is not None:
            ex.shutdown(wait=False, cancel_futures=True)

    def warm(self) -> None:
        """Start the workers of a follow-up turn's renders and wait until each has loaded the modules (startup, background thread)."""
        if not self.usable():
            return
        try:
            ex = self.executor()
            if ex is None:
                return
            t0 = time.perf_counter()
            for f in [ex.submit(_render_worker_init, LOADED_CKPT) for _ in range(HINT_FOLLOWUP_RENDERS)]:
                f.result()
            print(f"[server] hint render pool: {len(ex._processes)} workers ready in {time.perf_counter() - t0:.1f} s", flush=True)
        except Exception as e:  # noqa: BLE001
            self.fail(f"start: {type(e).__name__}: {e}"[:200])


RENDER_POOL = RenderPool()


def render_probes_start(messages: list, prompt: str, jobs: list, tools, thinking_mode: str, effort):
    """Hand uncached probe renders of a request to RENDER_POOL — jobs = (cut, suffix) for encode_prompt(messages[:cut] + suffix).
    Jobs that TemplateCache can answer inline (~0.2 ms each) are rendered immediately without pickling the whole conversation to memfd;
    only the remaining misses go to RENDER_POOL when more than one remains."""
    pre_out: list = [None] * len(jobs)
    pre_done: list = [False] * len(jobs)
    miss_idx: list = []
    if jobs and encode_prompt is _ENCODE_PROMPT and TEMPLATE_CACHE.usable():
        for i, (cut, suffix) in enumerate(jobs):
            try:
                probe_msgs = list(messages[:cut]) + suffix
                keep_probe = len(suffix) == 1 and cut < len(messages)
                got = TEMPLATE_CACHE.render(probe_msgs, tools, thinking_mode, effort, store=keep_probe)
                if got is not None:
                    pre_out[i] = _probe_result(got[0], got[1], prompt)
                    pre_done[i] = True
                    continue
            except Exception:  # noqa: BLE001
                pass
            miss_idx.append(i)
    else:
        miss_idx = list(range(len(jobs)))
    futs, fd = [], -1
    max_cut = max((jobs[i][0] for i in miss_idx), default=0)
    # Skip subprocess pool IPC (~65 ms) for tiny leading-block probe batches (<=2 short jobs, cut <= 4):
    # rendering them inline takes <1 ms and populates TEMPLATE_CACHE for instant hits on subsequent turns.
    use_pool = (len(miss_idx) > 2 or (len(miss_idx) > 1 and max_cut > 4)) and RENDER_POOL.usable()
    if use_pool:
        ex = RENDER_POOL.executor()
        try:
            if ex is not None:
                import pickle
                blob = pickle.dumps((messages[:max_cut], prompt, tools, thinking_mode, effort), protocol=pickle.HIGHEST_PROTOCOL)
                fd = os.memfd_create("hive-hints", 0)
                view = memoryview(blob)
                while view:
                    view = view[os.write(fd, view):]
                path, seq = f"/proc/{os.getpid()}/fd/{fd}", RENDER_POOL.next_seq()
                futs = [(idx, ex.submit(_render_worker_task, path, seq, jobs[idx][0], jobs[idx][1])) for idx in miss_idx]
        except Exception as e:  # noqa: BLE001 — e.g. a pool broken since the last request, unpicklable input
            RENDER_POOL.fail(f"submit: {type(e).__name__}")
            futs = []
    return messages, prompt, jobs, tools, thinking_mode, effort, futs, fd, pre_out, pre_done


def render_probes_drop(pending) -> None:
    """A render_probes_start batch whose results are not needed: the workers still read the memfd, so wait for them before closing it."""
    futs, fd = pending[6], pending[7]
    for _, f in futs:
        try:
            f.result()
        except Exception as e:  # noqa: BLE001
            RENDER_POOL.fail(f"{type(e).__name__}")
    if fd >= 0:
        os.close(fd)


def render_probes_finish(pending) -> list:
    """The renders of a render_probes_start batch: per job a _probe_result tuple, or None where the render raised. Jobs already answered
    inline by TemplateCache keep their results; remaining misses from the pool (or rendered inline on fallback) fill the rest."""
    messages, prompt, jobs, tools, thinking_mode, effort, futs, fd, out, done = pending
    try:
        for idx, f in futs:
            try:
                out[idx] = f.result()
                done[idx] = True
            except Exception as e:  # noqa: BLE001 — the pool failed, not the render (a raising render comes back as None)
                RENDER_POOL.fail(f"{type(e).__name__}")
        if futs:
            RENDER_POOL.batches += 1
    finally:
        if fd >= 0:
            os.close(fd)
    for i, (cut, suffix) in enumerate(jobs):
        if not done[i]:
            try:
                probe_msgs = list(messages[:cut]) + suffix
                keep_probe = len(suffix) == 1 and cut < len(messages)
                got = TEMPLATE_CACHE.render(probe_msgs, tools, thinking_mode, effort, store=keep_probe) if encode_prompt is _ENCODE_PROMPT else None
                if got is not None:
                    text, media = got
                else:
                    text, media = encode_prompt(probe_msgs, tools, thinking_mode, effort)
                    if encode_prompt is _ENCODE_PROMPT and keep_probe:
                        TEMPLATE_CACHE.observe(probe_msgs, tools, thinking_mode, effort, text, media)
            except Exception:  # noqa: BLE001
                out[i] = None
                continue
            out[i] = _probe_result(text, media, prompt)
    return out


def boundary_hints(messages: list[dict], tools, thinking_mode: str, effort, prompt: str, ids: list[int], ends=None,
                   gen_cut: bool = False) -> list[int]:
    """H5 (HIVE_PREFIX_SHARE): **exact token offsets** in the encoded prompt — end of the system/tool block, end of a leading
    user message followed by another user message, and ends of completed assistant turns.
    Makes no assumption about the reference template's internals: for each boundary, render "the messages before it + an
    empty user message" with the same encode_prompt, measure the common-prefix length c against the full prompt string
    (past that point the next message's content / generation prompt diverges), tokenize the full prompt once more with an
    offset mapping, and emit the number of tokens that end at or before c. If the offset tokenization's ids differ from
    the ids actually sent, emit nothing.
    Results are always prefix positions of ids (a wrong boundary only loses a reuse opportunity — the daemon compares the
    token prefix itself). Image requests emit nothing, since text offsets do not match the placeholder expansion.
    Cost: two template renders per boundary (<= 1 + 2 * HINT_LEAD_BLOCKS + HINT_TURNS) + string compares, plus one extra full-prompt tokenization
    unless the caller passes the token end offsets of ids (`ends`, from TokenCache) — only when enabled. With HIVE_HINT_CACHE
    (HintProbeCache) a boundary whose messages were probed on an earlier request costs a compare instead of its renders.
    All renders of a request are listed first and rendered together (render_probes_* — in parallel with HIVE_HINT_PARALLEL), each
    kept as (common prefix with the prompt, rest of its text); the hints are then computed from those exact texts by the same rules
    as when each was rendered in turn. In two halves for the request path: boundary_hints_start needs only the prompt (it lists the
    renders and hands them to the pool, so they run while the prompt is tokenized), boundary_hints_finish needs the ids and offsets."""
    return boundary_hints_finish(boundary_hints_start(messages, tools, thinking_mode, effort, prompt, gen_cut), ids, ends)


def boundary_hints_start(messages: list[dict], tools, thinking_mode: str, effort, prompt: str, gen_cut: bool = False,
                         lead_only: bool = False):
    """First half of boundary_hints: the boundaries to probe, their probe-cache lookups and every render still needed (started in
    RENDER_POOL when it is used). Needs no tokenization. lead_only=True probes only the fixed leading block (skipping turn ends)."""

    probes = []
    n = 0
    while n < len(messages) and messages[n].get("role") in ("system", "developer"):
        n += 1
    if n or tools:
        probes.append(messages[:n])
    # A client's fixed context sent as the first user message, ahead of the conversation (measured 2026-10-14: a chat client put
    #   ~2,000 tokens of per-account instructions there, so its new conversations shared 8,879 leading tokens, but the only
    #   boundary sat at the end of the system/tools block (6,922) and every new conversation prefilled the rest again). Only when the
    #   next message is another user message — that is the shape of a fixed block; an ordinary first question is followed by its answer.
    #   A client may put a per-room notice (system/developer messages) between that block and the conversation (measured 2026-10-19, a
    #   chat client: [system + tools] [user: per-person block] [system: this room's client-tool notice] [user: ...] — the boundary at the end
    #   of the person's block was missing, so rooms of the same person shared only the system/tools block, 15.8K tokens). Then both the
    #   block's end (every room of that person) and the notice's end (that person's rooms with the same notice) are boundaries.
    #   The leading run may hold several such blocks, each followed by another user message (measured 2026-10-27, an analysis client:
    #   [system] [user: a fixed one-line note] [user: the owner's index, ~24K] [user: the item] — the note keeps one conversation key per
    #   owner, but only its end (4,576) was a boundary, so every item re-read the owner's index: prefill median 3.9 → 6.8 s, 58 requests
    #   in 16 hours). Every block of the run ends a boundary, up to HINT_LEAD_BLOCKS; the run's last user message is the question.
    u = n
    for _ in range(HINT_LEAD_BLOCKS):
        if not (u < len(messages) - 1 and messages[u].get("role") == "user"):
            break
        m = u + 1
        while m < len(messages) and messages[m].get("role") in ("system", "developer"):
            m += 1
        if not (m < len(messages) and messages[m].get("role") == "user"):
            break
        probes.append(messages[: u + 1])
        if m > u + 1:
            probes.append(messages[:m])
        u = m
    n_lead = len(probes)  # the probes so far end the conversation's fixed leading block (HintList.lead)
    if not lead_only:
        turn_ends = [k for k in range(len(messages) - 1) if messages[k].get("role") == "assistant"]
        for k in turn_ends[-HINT_TURNS:]:
            probes.append(messages[: k + 1])
    jobs: list = []  # every template render this request needs, as (cut, suffix) = messages[:cut] + suffix, rendered together below
    j_done = -1
    if gen_cut and messages:
        # the next turn = this answer followed by a user message (the DeepSeek template keeps the reasoning markers of a final
        #   assistant message and drops them only once a user message follows — a probe ending in the answer misses the cut)
        j_done = len(jobs)
        jobs.append((len(messages), [{"role": "assistant", "content": "\x00"}, {"role": "user", "content": "\x02"}]))
        jobs.append((len(messages), [{"role": "assistant", "content": "\x01"}, {"role": "user", "content": "\x02"}]))
        jobs.append((len(messages), [{"role": "user", "content": "\x02"}]))
    # HIVE_HINT_CACHE: probe renders seen on an earlier request are reused (HintProbeCache). Off (or inputs that cannot be
    #   snapshotted) = every probe rendered, unchanged.
    cache = HINT_CACHE if probes and HintProbeCache.enabled() and HINT_CACHE.usable() else None
    ftools = None
    if cache is not None:
        try:
            fmsgs = [_prep_freeze_msg_pair(m)[1] for m in messages[: max(len(p) for p in probes)]]
            ftools, fmode, feff = _prep_freeze_tools_pair(tools)[1], _freeze(thinking_mode), _freeze(effort)
        except Exception:  # noqa: BLE001 — not JSON-like (or too deep): this request renders every probe
            cache = None
    plan = []  # per probe: ("hit", kept text) or (cache key, frozen messages, index of its first render in jobs)
    for pre in probes:
        key = fpre = None
        if cache is not None:
            fpre = tuple(fmsgs[: len(pre)])
            key = (len(pre), fmode, feff, hash(fpre[-1]) if fpre else None)
            hit, kept = cache.get(key, fpre, ftools)
            if hit:
                plan.append(("hit", kept))
                continue
        plan.append((key, fpre, len(jobs)))
        jobs.append((len(pre), [{"role": "user", "content": ""}]))
        # Where the next message's own content starts: the same probe with a different content diverges exactly there.
        #   Without this cap the boundary ran into the content whenever it began with a character the template's next text
        #   also begins with — a per-turn info block "<info-msg>" placed before the user's message against the empty
        #   probe's "<｜Assistant｜>" shares "<", so the boundary took that "<" token. The next turn has the user's words
        #   there, never matched the snapshot, and re-read the whole conversation (measured 2026-10-08: "reuse 0 via reset ·
        #   common with live 24731" with the snapshot at 24732, every follow-up turn cached 0).
        jobs.append((len(pre), [{"role": "user", "content": "\x00"}]))
    pending = render_probes_start(messages, prompt, jobs, tools, thinking_mode, effort)
    return prompt, gen_cut and bool(messages), j_done, plan, cache, ftools, n_lead, pending  # pending stays last (callers drop st[-1])


class HintList(list):
    """The boundary hints (a sorted list of token offsets) plus `lead`: the deepest of them that ends the conversation's fixed leading block
    (system/tools and the fixed user blocks before the first question — the first n_lead probes) · 0 = none. hived cuts a snapshot there
    on a read that passes it (the request's "lead", HIVE_PREFIX_LEAD): a conversation compacted later resumes from it."""
    lead = 0


def boundary_hints_finish(st, ids: list[int], ends=None, spans=None) -> list[int]:
    """Second half of boundary_hints: check the token offsets, collect the renders and compute the hints.
    spans = the image spans (start, length) of a request with images prepared by MediaTokens (ends then map every span token to its
    placeholder's end): renders with images count like any other — their placeholders are the prompt's own text — and a boundary that
    lands inside a span (an adjustment below can step one token back) moves to the span's start. None (text requests) = the rules as
    they were."""
    prompt, gen, j_done, plan, cache, ftools, n_lead, pending = st
    media_ok = spans is not None
    if ends is None or len(ends) != len(ids):
        try:
            enc = TOK(prompt, return_offsets_mapping=True)
            if list(enc["input_ids"]) != list(ids):
                render_probes_drop(pending)
                return []
            ends = [int(e) for _, e in enc["offset_mapping"]]
        except Exception:
            render_probes_drop(pending)
            return []
    import itertools, operator
    mono = _ends_monotonic(ends) if HintProbeCache.enabled() else None  # HIVE_HINT_CACHE: the same check vectorized (~3 ms at 150K tokens)
    if mono is None:
        mono = all(map(operator.le, ends, itertools.islice(ends, 1, None)))
    if not mono:
        render_probes_drop(pending)
        return []  # non-monotonic mapping (unknown tokenizer) — no boundaries
    import bisect
    out = set()
    gen_hints = set()  # the generation-suffix hints among out (before they are moved out of image spans)
    rendered = render_probes_finish(pending)
    if gen:
        # Where the next turn's prompt leaves this one: the generation prompt ends in a reasoning-start token (DeepSeek
        #   "<｜Assistant｜><think>", GLM "<|assistant|><think>"), while the next turn renders this answer without its reasoning
        #   ("...</think>answer"). A checkpoint at the prompt end therefore never matches the next turn — measured 2026-10-08: the
        #   previous prompt ended "<｜Assistant｜><think>" and the next one had "<｜Assistant｜></think>a1" there, so every follow-up turn
        #   with reasoning on re-read the whole conversation. Rendering this conversation plus a finished assistant turn finds the
        #   point without knowing the template (llama.cpp checkpoints a few tokens before the prompt end for the same reason).
        r_done, r_other = rendered[j_done], rendered[j_done + 1]  # the finished-answer render and its "\x01" twin
        if r_done is not None and r_other is not None and (media_ok or not r_done[0]):
            c = min(r_done[1], _probe_cpl(prompt, r_done, r_other))
            t = bisect.bisect_right(ends, c)
            # The whole prompt is a text prefix of the next turn (Qwen: the prompt ends "<think>\n", the next turn has "<think>\n\n</think>"
            #   there) — but not a token prefix: the last "\n" merges with the next one into a "\n\n" token. Measured 2026-10-14, 27B: the
            #   next turn diverged one token before the prompt end, so neither the prompt checkpoint nor any snapshot matched and every
            #   follow-up turn after a long one re-read it all (62K tokens, 15.4 s). Cut one token earlier — only when the next turn
            #   really tokenizes that place differently (a few dozen characters re-tokenized from the start of the last token).
            if t == len(ids) and c >= len(prompt) and len(ids) >= 2 and not _in_span(t - 1, spans):
                try:
                    s0 = ends[-2]
                    enc = TOK(_probe_slice(prompt, r_done, s0, s0 + 64), return_offsets_mapping=True)
                    first = next((i for i, (a, b) in zip(enc["input_ids"], enc["offset_mapping"]) if b > a), None)  # skip a zero-width BOS
                    if first != ids[-1]:
                        t -= 1
                except Exception:
                    pass
            if 0 < t < len(ids) and len(ids) - t <= GEN_TAIL_MAX:
                out.add(t); gen_hints.add(t)
        # Where a request that adds a message without this answer leaves this one: the end of the last message, before the generation
        #   prompt. Measured 2026-10-18/19 (DeepSeek, chat mode): a background job sent each item twice — the second prompt was the first
        #   one up to "<｜Assistant｜></think>" plus ~52 tokens of a further user message. The prompt-end checkpoint sat 2 tokens past the
        #   divergence and a rewind of the live state is impossible (window ring, compressor state), so 54 second requests re-read
        #   23-44K tokens each (1.63M tokens over three days, 6-10 s apiece). The daemon cuts every generation-suffix hint (each piece
        #   after one is about one decode step).
        r_more = rendered[j_done + 2]
        if r_more is not None and (media_ok or not r_more[0]):
            c = r_more[1]
            t = bisect.bisect_right(ends, c)
            # The last token before that point can merge with what the further message brings (measured 2026-10-19, DeepSeek: a second
            #   user message is joined to the first with "\n\n", the first one's closing "." merged with it, and the request parted one
            #   token before the hint) — cut one token earlier when the further rendering tokenizes that place differently.
            #   Not after an image: its tokens never merge with text, but re-tokenizing the placeholder's text never gives the image token
            #   either, so the step back always fired and landed inside the span — moved to the image's start, that hint became the deepest
            #   boundary and took the extra cut (measured 2026-10-27, DeepSeek, a sign-in screen look [system rules] [user: fixed line]
            #   [user: question + screenshot]: the cut went to the screenshot's start (4,264-5,858, a new question each time) and the
            #   3,264 shared leading tokens were never saved — every look cached 0, ~5 s to the first token).
            if 2 <= t < len(ids) and not _in_span(t - 1, spans):
                try:
                    s0 = ends[t - 2]
                    enc = TOK(_probe_slice(prompt, r_more, s0, s0 + 64), return_offsets_mapping=True)
                    first = next((i for i, (a, b) in zip(enc["input_ids"], enc["offset_mapping"]) if b > a), None)  # skip a zero-width BOS
                    if first != ids[t - 1]:
                        t -= 1
                except Exception:
                    pass
            if 0 < t < len(ids) and len(ids) - t <= GEN_TAIL_MAX:
                out.add(t); gen_hints.add(t)
    lead = 0
    for pi, p in enumerate(plan):
        if p[0] == "hit":
            kept = p[1]
            if kept is None:  # that probe rendered media: no boundary
                continue
            # kept = text[:c_other], so its common prefix with the prompt is min(cpl(text, prompt), cpl(text, other)) — the
            #   same cap at the next message's content as below (the "<info-msg>" fix, 0ab95c3)
            t = bisect.bisect_right(ends, _common_prefix_len(kept, prompt))
            if 0 < t < len(ids):
                out.add(t)
                if pi < n_lead:
                    lead = max(lead, t)
            continue
        key, fpre, j = p
        r_text, r_other = rendered[j], rendered[j + 1]
        if r_text is None or r_other is None:
            continue
        if r_text[0] and not media_ok:  # that probe rendered media: no boundary
            if cache is not None:
                cache.put(key, fpre, ftools, None)
            continue
        c_other = _probe_cpl(prompt, r_text, r_other)
        if cache is not None:
            cache.put(key, fpre, ftools, _probe_slice(prompt, r_text, 0, c_other))
        c = min(r_text[1], c_other)
        t = bisect.bisect_right(ends, c)  # number of leading tokens ending at or before c (a prefix, since offsets are monotonic)
        if 0 < t < len(ids):
            out.add(t)
            if pi < n_lead:
                lead = max(lead, t)
    if spans:
        # a generation-suffix hint moved out of an image is no longer a free tail cut — it would only take the extra cut from a shared boundary
        out = {u for t in out if 0 < (u := _out_of_spans(t, spans)) < len(ids) and (t not in gen_hints or len(ids) - u <= GEN_TAIL_MAX)}
        lead = _out_of_spans(lead, spans) if lead else 0
    res = HintList(sorted(out))
    res.lead = lead if lead in out else 0
    return res


def _in_span(t: int, spans) -> bool:
    """Token t is an image token (inside one of the spans (start, length)); False without spans."""
    if not spans:
        return False
    import bisect
    j = bisect.bisect_right(spans, (t, float("inf"))) - 1
    return j >= 0 and spans[j][0] <= t < spans[j][0] + spans[j][1]


def _out_of_spans(t: int, spans: list) -> int:
    """t, or the start of the image span t falls strictly inside (the daemon continues a sequence only at image boundaries)."""
    import bisect
    j = bisect.bisect_right(spans, (t, float("inf"))) - 1
    if j >= 0 and spans[j][0] < t < spans[j][0] + spans[j][1]:
        return spans[j][0]
    return t


# ----------------------------------------------------------------------------------------------
class Daemon:
    def __init__(self, sock_path: str):
        self.sock_path = sock_path

    # A request at least this large is written by a worker thread on a blocking socket (one sendall) before the stream is handed to asyncio.
    #   Measured 2026-10-26 (strace of this server, DeepSeek in production): the event loop wrote the payload one socket buffer (~256 KiB) per
    #   iteration — 1 ms each when idle, so a 10 MB image request reached hived in ~40 ms, but an agent conversation's turn carries 12 images
    #   (118 MB, ~460 iterations) and reached it 12–20 s after it was handed over (send→admit p50 16 s over 150 such turns, while the same bytes
    #   sent by one blocking write took 0.37 s end to end and text requests 0.05 s).
    BLOCKING_SEND_BYTES = 1 << 20

    async def generate(self, session: str, ids: list[int], images: list[dict], blob: bytes, rid: str = "", boundaries=None, **sampling):
        """Send a request to hived and yield token ids asynchronously; the last item is a done dict."""
        ids_blob: bytes | memoryview = b""
        if ids and os.environ.get("HIVE_IPC_BIN_IDS", "1") != "0" and sys.byteorder == "little" and array("i").itemsize == 4:
            i32 = getattr(ids, "_i32", None)
            if isinstance(i32, array) and i32.typecode == "i" and i32.itemsize == 4 and len(i32) == len(ids):
                ids_blob = memoryview(i32).cast("B")
            else:
                try:
                    ids_blob = array("i", ids).tobytes()
                except (TypeError, OverflowError):
                    ids_blob = b""
        has_ids_blob = len(ids_blob) > 0
        req = {"op": "generate", "session": session, "images": images, "bin": len(ids_blob) + len(blob), **sampling}
        if has_ids_blob:
            req["ids_n"] = len(ids)
        else:
            req["ids"] = ids
        if rid: req["rid"] = rid  # D5: so a cancel reaches only this request (hived rid_flags)
        if boundaries: req["boundaries"] = boundaries  # H5: only when enabled (a hived with it off ignores the unknown field)
        head = (json.dumps(req) + "\n").encode()
        if len(head) + len(ids_blob) + len(blob) >= self.BLOCKING_SEND_BYTES:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            def send():
                s.connect(self.sock_path)
                s.sendall(head)
                if has_ids_blob:
                    s.sendall(ids_blob)
                if blob:
                    s.sendall(blob)
            fut = asyncio.get_running_loop().run_in_executor(None, send)
            try:
                await asyncio.shield(fut)
            except asyncio.CancelledError:
                fut.add_done_callback(lambda _f: s.close())  # the thread may still be writing: close once it is done
                raise
            except BaseException:
                s.close()
                raise
            reader, writer = await asyncio.open_unix_connection(sock=s)
            head = ids_blob = blob = b""  # already sent
            has_ids_blob = False
        else:
            reader, writer = await asyncio.open_unix_connection(self.sock_path)
        try:
            if head:
                writer.write(head)
            if has_ids_blob:
                writer.write(ids_blob)
            if blob:
                writer.write(blob)
            await writer.drain()
            while True:
                line = await reader.readline()
                if not line:
                    # An audit reproduced truncated content reported as a successful
                    # length completion. EOF is not a terminal message.
                    yield {"error": "daemon connection ended before completion"}
                    break
                if line.startswith(b'{"id":') and line.endswith(b"}\n"):
                    mid_b = line[7:-2] if line[6:7] == b" " else line[6:-2]
                    if mid_b.isdigit() or (mid_b.startswith(b"-") and mid_b[1:].isdigit()):
                        yield {"id": int(mid_b)}
                        continue
                msg = json.loads(line)
                yield msg
                if msg.get("done") or msg.get("error"):
                    break
        finally:
            writer.close()
            await writer.wait_closed()

    async def stats(self):
        reader, writer = await asyncio.open_unix_connection(self.sock_path)
        try:
            writer.write(b'{"op":"stats"}\n')
            await writer.drain()
            return json.loads(await reader.readline())
        finally:
            writer.close()
            await writer.wait_closed()

    async def control(self, op: str, **kw):
        """Z1 sleep/wake — hived answers with one line once done (for sleep: after in-flight requests finish and VRAM is released). No deadline here (the caller sets one)."""
        reader, writer = await asyncio.open_unix_connection(self.sock_path)
        try:
            writer.write((json.dumps({"op": op, **kw}) + "\n").encode())
            await writer.drain()
            line = await reader.readline()
            if not line:
                return {"error": "daemon connection ended before the reply"}
            return json.loads(line)
        finally:
            writer.close()
            await writer.wait_closed()

    def cancel(self, session: str, rid: str = ""):
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(2.0)  # control connection only, never a generation deadline
                s.connect(self.sock_path)
                s.sendall((json.dumps({"op": "cancel", "session": session, **({"rid": rid} if rid else {})}) + "\n").encode())
                # D5: wait for the ack ({"ok":true}) — hived replies after setting the flag (hived.cpp op=="cancel"). Returning
                #   right after sendall would let the caller release its reservation and send a new generate for the same
                #   session, which the acceptor might process first, so the late cancel could hit the new request.
                buf = b""
                while b"\n" not in buf:
                    chunk = s.recv(256)
                    if not chunk: break
                    buf += chunk
        except Exception:
            pass


DAEMON: Daemon | None = None
# Request log (read by tools/hive_monitor.py): one JSONL line per request — HIVE_REQUEST_LOG (path; "" = off; unset =
#   /out/logs/requests-server.jsonl if /out/logs exists). Times are epoch ms: t_recv (HTTP received), t_send (handed to the daemon),
#   t_admit (the daemon admitted it — requests with stages), t_first (first daemon token), t_done (finished). Image requests also carry
#   images (count) and image_bytes (patch payload sent). Write failures are absorbed (no effect on the request).
_REQ_LOG_LOCK = threading.Lock()


def _req_log_path():
    p = os.environ.get("HIVE_REQUEST_LOG")
    if p is not None:
        return p or None
    return "/out/logs/requests-server.jsonl" if os.path.isdir("/out/logs") else None


def log_request(rec: dict):
    path = _req_log_path()
    if not path:
        return
    try:
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        with _REQ_LOG_LOCK:
            with open(path, mode="a", encoding="utf-8") as f:
                f.write(line)
    except Exception:
        pass


# Context-window overflow = HTTP 400 in OpenAI format (context_length_exceeded). A 5xx makes gateways retry and put the
#   backend on cooldown, while agent clients typically recover (compact and retry) only on a 400 with the overflow wording.
#   The wording follows vLLM so that common client matchers ("maximum context length", "prompt contains at least (\d+)
#   input tokens") both fire. hived clamps max_tokens to the remaining context, so an overflow is only prompt + 1 first token.
_MAX_CTX: int | None = None


def openai_usage(prompt_tokens: int, done: dict) -> dict:
    """OpenAI usage with the reused prompt prefix reported as cached tokens (prompt_tokens_details.cached_tokens — the field OpenAI and
    LiteLLM read for prompt-cache hits). cached = the daemon's cached_prefix (tokens taken from the session state or a shared boundary
    snapshot instead of being prefilled), never more than the prompt."""
    cached = max(0, min(int(done.get("cached_prefix") or 0), prompt_tokens))
    n = done.get("n", 0)
    return {"prompt_tokens": prompt_tokens, "completion_tokens": n, "total_tokens": prompt_tokens + n, "prompt_tokens_details": {"cached_tokens": cached}}


def anthropic_usage(u: dict) -> dict:
    """Anthropic usage from an OpenAI usage: input_tokens counts only the prompt tokens that were processed, cache_read_input_tokens the
    reused prefix (Anthropic's split — input_tokens + cache_read_input_tokens + cache_creation_input_tokens = whole prompt). The engine
    keeps prefixes without a separate write step, so cache_creation_input_tokens is 0."""
    cached = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    return {"input_tokens": int(u.get("prompt_tokens", 0)) - cached, "output_tokens": int(u.get("completion_tokens", 0)),
            "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0}


def overflow_body(max_ctx: int, prompt_tokens: int) -> dict:
    total = prompt_tokens + 1
    return {"error": {"message": f"This model's maximum context length is {max_ctx} tokens. However, you requested {total} tokens "
                                 f"({prompt_tokens} in the messages, 1 for the completion): your prompt contains at least {prompt_tokens} input tokens, "
                                 f"for a total of at least {total} tokens. Please reduce the length of the messages.",
                      "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded"}}


async def daemon_max_ctx() -> int | None:
    """Daemon max_ctx (from stats) — cached after the first read (a restarted daemon normally has the same setting, and if it is wrong the daemon's own overflow reason is mapped as a fallback). None if unreadable (no pre-check)."""
    global _MAX_CTX
    if _MAX_CTX is None:
        try:
            v = (await asyncio.wait_for(DAEMON.stats(), timeout=2.0)).get("max_ctx")
            if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                _MAX_CTX = v
        except Exception:
            pass
    return _MAX_CTX


CLIENT_TAG_PREFIXES_DEFAULT = ("x-hive", "x-client")
CLIENT_TAG_DENY = ("authorization", "proxy-authorization", "cookie", "set-cookie", "x-api-key", "api-key")  # never logged, whatever the prefixes


def client_tag_prefixes() -> tuple[str, ...]:
    """Header-name prefixes recorded as client tags: HIVE_CLIENT_TAG_PREFIXES (comma-separated, case-insensitive;
    unset or empty = CLIENT_TAG_PREFIXES_DEFAULT). Add a gateway's own header prefix here to record its tags."""
    v = os.environ.get("HIVE_CLIENT_TAG_PREFIXES", "")
    p = tuple(x.strip().lower() for x in v.split(",") if x.strip())
    return p or CLIENT_TAG_PREFIXES_DEFAULT


def client_tags(request, body: dict) -> dict:
    """Client tags: headers whose name starts with a client_tag_prefixes() prefix, user-agent, the body's user field and metadata (e.g. a gateway's model alias)."""
    tags = {}
    h = getattr(request, "headers", None)
    try:
        prefixes = client_tag_prefixes()
        for k, v in (h.items() if h is not None else []):
            kl = k.lower()
            if kl in CLIENT_TAG_DENY or any(w in kl for w in ("key", "token", "secret", "auth", "cookie")):
                continue  # credential-shaped names are never written to the request log
            if kl.startswith(prefixes) or kl == "user-agent":
                tags[kl] = str(v)[:200]
    except Exception:
        pass
    if body.get("user"):
        tags["user"] = str(body["user"])[:200]
    md = body.get("metadata")
    if isinstance(md, dict):
        tags["metadata"] = {str(k)[:64]: str(v)[:200] for k, v in list(md.items())[:16]}
    return tags
INFLIGHT: dict[str, int] = {}  # session id -> in-flight request count (the daemon rejects concurrent requests on one session with "session busy", so the server splits them)


def request_priority(body: dict, request=None) -> int:
    """Scheduling priority by the fields other servers use: vLLM `priority` (an integer, lower runs first, default 0),
    `X-Hive-Priority` HTTP header, and OpenAI `service_tier` ("flex" = may be slower → 1, "priority" → -1, others → 0).
    The daemon steps only the best priority among the running requests and holds the rest until it finishes — a background
    request no longer halves a conversation's decode speed. Unparsable values are absorbed as 0; clamped to ±1000."""
    v = body.get("priority")
    if isinstance(v, bool):
        v = None
    if isinstance(v, (int, float)) and math.isfinite(v):
        return max(-1000, min(1000, int(v)))
    headers = getattr(request, "headers", None)
    if headers is not None:
        hv = headers.get("x-hive-priority") or headers.get("X-Hive-Priority")
        if isinstance(hv, str) and hv.strip():
            try:
                fv = float(hv.strip())
                if math.isfinite(fv):
                    return max(-1000, min(1000, int(fv)))
            except ValueError:
                pass
    tier = body.get("service_tier")
    return {"flex": 1, "priority": -1}.get(tier, 0) if isinstance(tier, str) else 0


def conversation_key(body: dict, request=None) -> str:
    """The client's conversation key, by the fields the hosted APIs and other engines use (2026-10-08 survey): OpenAI/Kimi
    `prompt_cache_key`, OpenRouter/vLLM/SGLang `session_id` (body) or `X-Session-ID` (header), and the older OpenAI `user`. Engines
    key reuse on token content and use such a key only to keep a conversation together; here it separates conversations whose
    head (system + first user message) is identical — a client that sends its fixed instructions as the first user message made
    all of its conversations one session. "" = none."""
    for field in ("prompt_cache_key", "session_id"):
        v = body.get(field)
        if isinstance(v, (str, int)) and str(v).strip():
            return str(v).strip()[:256]
    headers = getattr(request, "headers", None)
    if headers is not None:
        v = headers.get("x-session-id")
        if isinstance(v, str) and v.strip():
            return v.strip()[:256]
    v = body.get("user")
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, dict):
                    u_sid = parsed.get("session_id")
                    if isinstance(u_sid, str) and u_sid.strip():
                        return u_sid.strip()[:256]
            except Exception:  # noqa: BLE001
                pass
        return s[:256] if s else ""
    return str(v).strip()[:256] if isinstance(v, int) and str(v).strip() else ""


def is_ephemeral_request(body: dict, request=None) -> bool:
    """True when the caller opts out of session retention (`store: false` or `X-Hive-Ephemeral: 1`),
    or when `HIVE_ANON_EPHEMERAL=1` and the request carries no conversation key (and no explicit `store: true`)."""
    if body.get("store") is False:
        return True
    headers = getattr(request, "headers", None)
    if headers is not None:
        v = headers.get("x-hive-ephemeral")
        if isinstance(v, str) and v.strip().lower() in ("1", "true", "yes", "on"):
            return True
    if env_on("HIVE_ANON_EPHEMERAL") and body.get("store") is not True and not conversation_key(body, request):
        return True
    return False


def session_head(messages: list[dict]) -> str:
    """The JSON of the messages a session key is derived from: up to and including the first user message (session_id_for)."""
    n = 0
    while n < len(messages) and messages[n].get("role") != "user":
        n += 1
    return json.dumps(messages[: min(n + 1, len(messages))], ensure_ascii=False, sort_keys=True)


def session_id_for(messages: list[dict], explicit: str | None) -> str:
    # Conversation cache: the session is keyed on messages up to and including the first user message (with any leading
    #   system/developer messages), so later turns of the same conversation reuse the prefix. (Hashing a fixed messages[:2]
    #   would key turn 2 of a system-less conversation on [u1, a1], a different session from turn 1, forcing a full re-prefill.)
    #   The `user` field may be an account id (several conversations of one user would overwrite one session), so it is
    #   never the sole key — it is mixed with the head hash.
    return hashlib.sha1(((explicit or "") + "\x00" + session_head(messages)).encode()).hexdigest()[:16]


def parse_completion(text: str, thinking_mode: str, tools):
    """The family parser. GLM and Qwen also take the request's tools — their tool-call formats have no type marker, so argument types
    come from the schemas (server/families/glm.py / qwen.py _arg_value); DeepSeek's DSML marks string arguments itself (string="true")."""
    if adapter_family():
        return ENC.parse_message_from_completion_text(text, thinking_mode=thinking_mode, tools=tools)
    return ENC.parse_message_from_completion_text(text, thinking_mode=thinking_mode)


def _reject_constant(name: str):
    raise ValueError(name)


def _finite_json(x) -> bool:
    if isinstance(x, float):
        return math.isfinite(x)
    if isinstance(x, list):
        return all(_finite_json(y) for y in x)
    if isinstance(x, dict):
        return all(_finite_json(y) for y in x.values())
    return True


def invalid_tool_args(calls) -> list:
    """Names of the tool calls whose arguments the client cannot read as a JSON object (not JSON, NaN / Infinity, non-finite).
    Recorded only (request log field tool_args_invalid), the calls are sent unchanged. DeepSeek copies a value marked
    string="false" into the arguments as written, so a string the model marks false would land here; none was found in 23,029
    production tool calls (2026-09-28..10-05) — this field shows whether it ever happens before a schema correction is added."""
    bad = []
    for name, args in calls:
        try:
            x = json.loads(args, parse_constant=_reject_constant) if isinstance(args, str) else None
        except ValueError:
            x = None
        if not isinstance(x, dict) or not _finite_json(x):
            bad.append(name)
    return bad


def openai_tool_calls(calls) -> list[dict]:
    """tool_calls from the reference parse_message_from_completion_text are already in OpenAI format ({type, function:{name,
    arguments}}) — converting them again raises KeyError 'name'. Here we only add an id and ensure arguments is a string."""
    out = []
    for i, c in enumerate(calls or []):
        fn = c.get("function") or {"name": c.get("name"), "arguments": c.get("arguments")}
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = json.dumps(args or {}, ensure_ascii=False)
        call_id = c.get("id") or f"call_{uuid.uuid4().hex[:12]}"
        out.append({"id": call_id, "type": "function", "function": dict(name=fn.get("name"), arguments=args)})
    return out


class DsmlToolStream:
    """Stream DSML tool calls as OpenAI tool_call deltas while they are generated (HIVE_TOOL_STREAM, default on; "0" = off).

    Without it the server collected the whole tool block and sent the parsed calls at the end, so the client received no bytes while
    a long call (for example a file body as an argument) was generated — at ~10 tok/s per stream under concurrency, minutes of silence,
    long enough to trip a client's stream-gap timeout (measured: three requests closed after 300-409 s of a 300 s gap timeout).

    The arguments string is built exactly as the reference parser builds it (encoding.decode_dsml_to_arguments): "{" + ", ".join(
    json(key) + ": " + (json(value) if string="true" else value)) + "}". json() of a string escapes each character independently, so
    escaping the value piece by piece and concatenating gives the same bytes. The block grammar follows encoding.parse_tool_calls
    (">\n" between tags, the value ends at the first "</｜DSML｜ parameter"). Any deviation stops streaming (`broken`); the caller then
    falls back to the reference parse at the end — calls already streamed are kept, and the final comparison is recorded."""

    _HEADER_RE = re.compile(r'^\s*name="(.*?)">\n$', flags=re.DOTALL)
    _PARAM_RE = re.compile(r' name="(.*?)" string="(true|false)">', flags=re.DOTALL)
    _JSON_UTF8 = json.JSONEncoder(ensure_ascii=False).encode

    def __init__(self, enc):
        dsml = getattr(enc, "dsml_token", "｜DSML｜")
        blk = getattr(enc, "tool_calls_block_name", " calls")
        inv = getattr(enc, "tool_call_tag_name", " invoke")
        par = getattr(enc, "tool_parameter_tag_name", " parameter")
        self.split = getattr(enc, "_split_tool_name", None)
        self.CALLS = f"<{dsml}{blk}"
        self.CALLS_END = f"</{dsml}{blk}>"
        self.INV = f"<{dsml}{inv}"
        self.INV_END = f"</{dsml}{inv}"
        self.PAR = f"<{dsml}{par}"
        self.PAR_END = f"</{dsml}{par}"
        self.text = ""
        self.pos = 0
        self.state = "start"
        self.calls: list[dict] = []  # {"id", "name", "args": [pieces], "done"}
        self.first_param = True
        self.is_str = False
        self.broken = False

    @classmethod
    def _escape(cls, piece: str) -> str:
        try:
            return cls._JSON_UTF8(piece)[1:-1]
        except Exception:
            return json.dumps(piece, ensure_ascii=True)[1:-1]

    def _next(self, tokens):
        best = None
        for t in tokens:
            i = self.text.find(t, self.pos)
            if i >= 0 and (best is None or i < best[0]):
                best = (i, t)
        return best

    def _hold(self, token: str) -> int:
        n = len(self.text)
        if not token or self.pos >= n:
            return 0
        pos = self.text.find(token[0], max(self.pos, n - len(token)))
        while pos >= 0:
            if token.startswith(self.text[pos:]):
                return n - pos
            pos = self.text.find(token[0], pos + 1)
        return 0

    def feed(self, piece: str) -> list[dict]:
        """Add generated text of the tool block; returns OpenAI tool_call delta objects to send now (possibly empty)."""
        self.text += piece
        out: dict[int, dict] = {}

        def add_args(i, frag):
            if not frag:
                return
            self.calls[i]["args"].append(frag)
            d = out.setdefault(i, {"index": i, "function": {"arguments": ""}})
            d["function"]["arguments"] += frag

        while not self.broken:
            if self.state == "start":
                if len(self.text) < len(self.CALLS):
                    break
                if not self.text.startswith(self.CALLS):
                    self.broken = True
                    break
                self.pos = len(self.CALLS)
                self.state = "between"
            elif self.state in ("between", "after_param"):
                nxt = self._next([self.INV, self.CALLS_END] if self.state == "between" else [self.PAR, self.INV_END])
                if nxt is None:
                    break
                i, tok = nxt
                if self.text[self.pos:i] != ">\n":
                    self.broken = True
                    break
                self.pos = i + len(tok)
                if tok == self.CALLS_END:
                    self.state = "end"
                elif tok == self.INV:
                    self.state = "header"
                elif tok == self.PAR:
                    self.state = "param"
                else:  # INV_END
                    add_args(len(self.calls) - 1, "}")
                    self.calls[-1]["done"] = True
                    self.state = "between"
            elif self.state == "header":
                nxt = self._next([self.PAR, self.INV_END])
                if nxt is None:
                    break
                i, tok = nxt
                found = self._HEADER_RE.findall(self.text[self.pos:i])  # the reference pattern and test, verbatim
                if len(found) != 1:
                    self.broken = True
                    break
                name = found[0]
                if self.split is not None:
                    try:
                        name = self.split(name)[1]
                    except Exception:
                        self.broken = True
                        break
                k = len(self.calls)
                self.calls.append({"id": f"call_{uuid.uuid4().hex[:12]}", "name": name, "args": [], "done": False})
                out[k] = {"index": k, "id": self.calls[k]["id"], "type": "function", "function": {"name": name, "arguments": ""}}
                self.pos = i + len(tok)
                self.first_param = True
                if tok == self.PAR:
                    self.state = "param"
                else:
                    add_args(k, "{}")
                    self.calls[k]["done"] = True
                    self.state = "between"
            elif self.state == "param":
                m = self._PARAM_RE.match(self.text, self.pos)
                if not m:
                    if self.text.find(self.PAR_END, self.pos) >= 0 or self.text.find(self.INV_END, self.pos) >= 0:
                        self.broken = True  # the header never became valid
                    break
                key, self.is_str = m.group(1), m.group(2) == "true"
                add_args(len(self.calls) - 1, ("{" if self.first_param else ", ") + self._JSON_UTF8(key) + ": " + ('"' if self.is_str else ""))
                self.first_param = False
                self.pos = m.end()
                self.state = "value"
            elif self.state == "value":
                i = self.text.find(self.PAR_END, self.pos)
                end = i if i >= 0 else len(self.text) - self._hold(self.PAR_END)
                val = self.text[self.pos:end]
                add_args(len(self.calls) - 1, self._escape(val) if self.is_str else val)
                self.pos = end
                if i < 0:
                    break
                if self.is_str:
                    add_args(len(self.calls) - 1, '"')
                self.pos = i + len(self.PAR_END)
                self.state = "after_param"
            else:  # end: nothing more is expected inside the block
                break
        if self.pos >= 16384 and self.state != "start":
            self.text = self.text[self.pos:]
            self.pos = 0
        return [out[k] for k in sorted(out)]

    def result(self) -> list[tuple]:
        return [(c["name"], "".join(c["args"])) for c in self.calls]

    def complete(self) -> bool:
        return bool(self.calls) and all(c["done"] for c in self.calls)


class Detok:
    """Receive tokens one at a time and emit only the safe text prefix (protects partial multi-byte sequences).
    vLLM-style incremental decoding: only the last few tokens (the prefix window) are decoded and cached across a small
    sliding span (WINDOW..MAX_WINDOW) so each normal step runs 1 decode instead of 2 — 100% bit-identical output text."""

    WINDOW = 6      # minimum prefix window (tokens) protecting multi-byte sequences and merges
    MAX_WINDOW = 24

    def __init__(self):
        self.ids: list[int] = []
        self.prefix_offset = 0
        self.read_offset = 0
        self._tok_ref = None
        self._prefix_text: str | None = None
        self._prefix_span: tuple[int, int] = (-1, -1)

    def push(self, tid: int) -> str:
        self.ids.append(tid)
        tok = TOK
        if self._tok_ref is not tok:
            self._tok_ref = tok
            self._prefix_text = None
        span = (self.prefix_offset, self.read_offset)
        if self._prefix_text is None or self._prefix_span != span:
            prefix_text = tok.decode(self.ids[self.prefix_offset:self.read_offset], skip_special_tokens=False)
            self._prefix_text = prefix_text
            self._prefix_span = span
        else:
            prefix_text = self._prefix_text
        new_text = tok.decode(self.ids[self.prefix_offset:], skip_special_tokens=False)
        if new_text.endswith("�"):
            return ""
        out = new_text[len(prefix_text):]
        self.read_offset = len(self.ids)
        if self.read_offset - self.prefix_offset >= self.MAX_WINDOW:
            self.prefix_offset = max(0, self.read_offset - self.WINDOW)
            self._prefix_text = None
        else:
            self._prefix_text = new_text
            self._prefix_span = (self.prefix_offset, self.read_offset)
        return out


class StopBuffer:
    """Hold only a suffix that could begin a stop string; safe across token boundaries."""
    def __init__(self, stops):
        if isinstance(stops, str): stops = [stops]
        self.stops = [s for s in (stops or []) if isinstance(s, str) and s]
        self.buf = ''
        self.stopped = False
        self.matched = None  # D11: the stop string that matched (Anthropic stop_sequence) — earliest position, ties by list order

    def push(self, piece):
        self.buf += piece
        matches = [(self.buf.find(s), i, s) for i, s in enumerate(self.stops) if s in self.buf]
        if matches:
            at, _, self.matched = min(matches)
            out = self.buf[:at]
            self.buf = ''; self.stopped = True
            return out
        hold = max((n for s in self.stops for n in range(1, min(len(s), len(self.buf)) + 1)
                    if self.buf.endswith(s[:n])), default=0)
        out = self.buf[:-hold] if hold else self.buf
        self.buf = self.buf[-hold:] if hold else ''
        return out

    def finish(self):
        out, self.buf = self.buf, ''
        return out


THINK_END = "</think>"
DSML_START = "<｜DSML｜"


# Broken tool block retry (HIVE_TOOL_RETRY = attempts, default 2; "0" = off — the old behaviour: the raw block went out as content).
#   Seen 2026-11-05 15:18 KST (a production agent conversation, DeepSeek-V4.1-Flash, 89K prompt, after 7 tool calls in the turn): the thinking cap (1024) closed
#   the reasoning and the model wrote a 26-token DSML block the reference parser could not read —
#   `<｜DSML｜ calls>\n<｜DSML｜ invoke name="give me</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>` — and the server sent it to the
#   user as the answer (finish "stop"). Only the server knows the block is DSML that failed, so it is absorbed here: the generation is
#   continued again from the end of the content before the block (the tokens already generated, so only the block is sampled anew), and
#   when every attempt fails the block is dropped instead of shown. Request record: tool_retry (per attempt) · tool_retry_ok.
#   What counts as a tool block: tool_block_head below.
def tool_retry_attempts() -> int:
    try:
        return max(0, min(5, int(os.environ.get("HIVE_TOOL_RETRY", "2"))))
    except ValueError:
        return 2


#   2026-11-11 (decided by the operator): what counts as a tool block was narrowed. Any "<｜DSML｜" after the reasoning used to count, so
#   an ordinary answer that writes the notation (explaining how tools are called, quoting this code or a template) was taken for a
#   broken block — generated again twice and, the same words coming back, cut off at the first "<｜DSML｜"; a stream held everything from
#   there to the end. A tool block is now only DSML that (1) starts the way the format writes it — after a blank line ("\n\n", the
#   reference parser's own start marker) or as the first thing of the content (only whitespace after the reasoning: the 2026-11-05 block
#   came right after a thinking cap closed the reasoning) — and (2) is the last thing of the response: no block end
#   ("</｜DSML｜ calls>") followed by more text. Any other "<｜DSML｜" is content and goes out as written. A real broken block (the
#   2026-11-05 one, an unterminated one, one with a garbled head such as "<｜DSML｜ invoke" without the calls line) is still generated
#   again and dropped when every attempt fails. Not covered (they go out as text, as before 2026-11-05): a broken block after a single
#   newline in the middle of the content, and one followed by more text after its block end.
def dsml_calls_end() -> str:
    return f"</{getattr(ENC, 'dsml_token', '｜DSML｜')}{getattr(ENC, 'tool_calls_block_name', ' calls')}>"


def tool_block_head_at(text: str, base: int, q: int) -> bool:
    """Whether the DSML at text[q:] starts the way a tool block does: after a blank line, or first in the content (text[base:])."""
    return (q - 2 >= base and text[q - 2:q] == "\n\n") or not text[base:q].strip()


def tool_block_head(text: str, base: int = 0) -> int | None:
    """Where the response's tool block starts (the "<" of its DSML), else None: the first DSML at a block head (tool_block_head_at)
    that runs to the end of the text — no block end after it, or nothing but whitespace after its block end."""
    end = dsml_calls_end()
    q = text.find(DSML_START, base)
    while q >= 0:
        if tool_block_head_at(text, base, q):
            k = text.find(end, q)
            if k < 0 or not strip_eos(text[k + len(end):]).strip():
                return q
            q = text.find(DSML_START, k + len(end))  # a closed block followed by text (an example in an answer): content
        else:
            q = text.find(DSML_START, q + 1)
    return None


def tool_block_calls(text: str, p: int, tools):
    """The calls of the tool block at text[p:] read on its own (the reference parser's start marker is "\n\n" + the block), else None.
    The whole text does not parse when the content before the block writes DSML itself; the block alone still does."""
    try:
        block = strip_eos(text[p:])
        return parse_completion(("\n\n" if not block.startswith("\n") else "") + block + TOK.eos_token, "chat", tools).get("tool_calls") or None
    except Exception:  # noqa: BLE001 — the reference parser rejects the block
        return None


def broken_tool_block(text: str, thinking_mode: str, tools) -> int | None:
    """Where the content ends before a DSML tool block the reference parser reads no call from (trailing newlines excluded), else None.
    DeepSeek only (adapter families have their own formats) and only for requests that offered tools. A tool block = tool_block_head."""
    if not tools or adapter_family() or not text:
        return None
    base = 0
    if thinking_mode == "thinking":
        j = text.find(THINK_END)
        if j < 0:
            return None
        base = j + len(THINK_END)
    p = tool_block_head(text, base)
    if p is None:
        return None
    try:
        calls = parse_completion(text + TOK.eos_token, thinking_mode, tools).get("tool_calls")
    except Exception:  # noqa: BLE001 — the reference parser rejects the text: the block alone decides
        calls = None
    if calls or tool_block_calls(text, p, tools):
        return None
    return max(base, len(text[:p].rstrip("\n")))


def tool_retry_cut(cum: list, cut: int, raw: str = "") -> int:
    """How many generated ids to keep so their text ends at `cut` or only newlines past it (cum = text length of `raw` after each id).
    Ids that added no text at that point (partial UTF-8 bytes of the next character) are dropped. The id that ends the content with the
    newlines before the block (one token ".\\n\\n" — measured with the DeepSeek tokenizer 2026-11-05) is kept, so the content is not
    sampled again."""
    k = 0
    while k < len(cum) and cum[k] <= cut:
        k += 1
    while k > 0 and (cum[k - 2] if k > 1 else 0) == cum[k - 1]:
        k -= 1
    if k < len(cum) and cum[k] > cut and (cum[k - 1] if k else 0) <= cut and raw[cut:cum[k]] and raw[cut:cum[k]].strip("\n") == "":
        k += 1
    return k


def _tag_hold(buf: str, tag: str) -> int:
    """If buf ends with a prefix of tag, return its length (undecidable until the next piece arrives)."""
    n = len(buf)
    tlen = len(tag)
    if n == 0 or tlen <= 1:
        return 0
    pos = buf.find(tag[0], max(0, n - tlen + 1))
    while pos >= 0:
        if tag.startswith(buf[pos:]):
            return n - pos
        pos = buf.find(tag[0], pos + 1)
    return 0


class VisibleStop:
    """D12: stop strings apply only to the visible body (content). Applied to the whole raw text (including thinking and
    DSML tool blocks), a stop inside the thinking would cut the answer, and a stop inside a tool block would drop the call
    and leak DSML fragments into the content (reproduced with a fake daemon).
    The raw text passes through unchanged (thinking -> </think> -> content -> <｜DSML｜ tool block — the same boundaries as
    sse() and the reference parser); only the content span goes through StopBuffer."""

    def __init__(self, stops, thinking: bool, tok_think: bool = False):
        self.sb = StopBuffer(stops)
        self.tok_think = tok_think
        self.mode = "content" if tok_think else ("think" if thinking else "content")
        self.pend = ""

    def enter_think(self) -> str:
        """Token-ID thinking start (tok_think): flush buffered content through StopBuffer and enter think mode."""
        out = ""
        if self.sb.stops and self.mode == "content":
            if self.pend:
                out += self.sb.push(self.pend)
                self.pend = ""
            if not self.sb.stopped:
                out += self.sb.finish()
        self.mode = "think"
        return out

    def exit_think(self) -> str:
        """Token-ID thinking end (tok_think): leave think mode back to content."""
        out = self.pend
        self.pend = ""
        if self.mode == "think":
            self.mode = "content"
        return out

    @property
    def stopped(self): return self.sb.stopped

    @property
    def matched(self): return self.sb.matched

    def push(self, piece: str) -> str:
        if not self.sb.stops:
            return piece  # no stop strings: plain pass-through
        if self.tok_think and self.mode == "think":
            return piece  # token-ID boundaries own think/content transitions
        self.pend += piece
        out = ""
        while self.pend:
            if self.mode == "think":
                j, end = _find_think_end(self.pend)
                if j < 0:
                    h = _think_end_hold(self.pend)
                    out += self.pend[: len(self.pend) - h]; self.pend = self.pend[len(self.pend) - h:]
                    break
                out += self.pend[:end]; self.pend = self.pend[end:]
                self.mode = "content"
                continue
            if self.mode == "tool":
                out += self.pend; self.pend = ""
                break
            j, _ = _find_tool_start(self.pend)
            h = 0 if j >= 0 else _tool_tag_hold(self.pend)
            seg = self.pend[:j] if j >= 0 else self.pend[: len(self.pend) - h]
            self.pend = self.pend[j:] if j >= 0 else self.pend[len(self.pend) - h:]
            out += self.sb.push(seg)
            if self.sb.stopped:
                self.pend = ""
                return out
            if j < 0:
                break
            out += self.sb.finish()  # before a tool block: a held stop-string prefix in the content is content
            self.mode = "tool"
        return out

    def finish(self) -> str:
        if self.mode != "content":
            out, self.pend = self.sb.finish() + self.pend, ""
            return out
        out = self.sb.push(self.pend); self.pend = ""
        return out if self.sb.stopped else out + self.sb.finish()


# ----------------------------------------------------------------------------------------------
@app.get("/health")
async def health():
    # Z1: state is one of loading (daemon socket not there yet — loading), ready, draining (sleep requested: finishing
    #   in-flight requests), sleeping, waking. Returns 200 while asleep too (the daemon is alive and queues requests,
    #   processing them after wake). vram = GPU memory use measured by the daemon (MiB).
    try:
        state = await asyncio.wait_for(DAEMON.stats(), timeout=2.0)
        return {"ok": True, "state": state.get("state", "ready"), "vram": state.get("vram"), "daemon": state}
    except Exception as e:
        return JSONResponse({"ok": False, "state": "loading", "error": str(e)}, status_code=503)


# Z1 sleep/wake — same paths and calls as SGLang --enable-memory-saver (POST, body {}), so existing orchestration
#   scripts can call either engine the same way.
#   /release_memory_occupation (= /admin/sleep): waits until in-flight requests finish (new requests queue in hived),
#     releases VRAM, then 200.
#     Optional body {"level": 2} also moves the session KV (session pool) to a RAM image; {"level": 3} additionally keeps
#     dense weights, Work and cuBLAS as pinned host copies (same VA reservation — only when hived was started with
#     HIVE_SLEEP_VMM=1, otherwise absorbed as 2) — for keeping hived resident while asleep and another process uses the GPU.
#     Optional body {"timeout_s": N}: if in-flight requests do not finish within N s, 400 {"error":"not idle"} — the same
#     shape as SGLang's rejection (retryable).
#   /resume_memory_occupation (= /admin/wake): re-acquires the slots, reloads the experts that were resident before sleep,
#     then 200. 503 if VRAM is insufficient (stays asleep, retryable).
#   Both are idempotent (200 immediately if already in that state). 503 {"state":"loading"} while the daemon is still loading.
_CTL_STATUS = (("not idle", 400), ("sleep cancelled", 409), ("wake failed", 503), ("shutting down", 503),
               ("below fixed", 400), ("not supported", 400), ("FP8 expert", 400))


async def _control(op: str, request: Request | None):
    kw = {}
    if op in ("sleep", "vram") and request is not None:
        try:
            body = await request.json()
        except Exception:
            body = None  # empty body / not JSON = no options (normalized)
        if isinstance(body, dict):
            t = body.get("timeout_s")
            if isinstance(t, (int, float)) and not isinstance(t, bool) and t > 0:
                kw["timeout_s"] = float(t)
            if op == "sleep":
                lv = body.get("level")  # 2 = session KV to RAM too; 3 = + dense weights and Work (VMM, resident sleep); otherwise 1
                if isinstance(lv, (int, float)) and not isinstance(lv, bool) and lv >= 2:
                    kw["level"] = 3 if lv >= 3 else 2
            elif op == "vram":
                lm = body.get("limit_mb")
                if isinstance(lm, (int, float)) and not isinstance(lm, bool) and lm >= 0:
                    kw["limit_mb"] = float(lm)
                rm = body.get("reserve_mb")
                if isinstance(rm, (int, float)) and not isinstance(rm, bool) and rm > 0:
                    kw["reserve_mb"] = float(rm)
    try:
        res = await DAEMON.control(op, **kw)
    except (FileNotFoundError, ConnectionRefusedError) as e:
        return JSONResponse({"ok": False, "state": "loading", "error": f"daemon not ready: {e}"}, status_code=503)
    err = res.get("error")
    if not err:
        return res
    code = next((c for k, c in _CTL_STATUS if k in err), 500)
    return JSONResponse({"ok": False, **res}, status_code=code)


@app.post("/release_memory_occupation")
@app.post("/admin/sleep")
async def release_memory_occupation(request: Request):
    return await _control("sleep", request)


@app.post("/resume_memory_occupation")
@app.post("/admin/wake")
async def resume_memory_occupation(request: Request):
    return await _control("wake", request)


@app.get("/admin/vram")
async def get_vram_budget():
    try:
        state = await asyncio.wait_for(DAEMON.stats(), timeout=2.0)
        return {"ok": True, "state": state.get("state", "ready"), "vram": state.get("vram"),
                "vram_budget": state.get("vram_budget"), "resident": state.get("resident"), "slots": state.get("slots")}
    except Exception as e:
        return JSONResponse({"ok": False, "state": "loading", "error": str(e)}, status_code=503)


@app.post("/admin/vram")
async def set_vram_budget(request: Request):
    return await _control("vram", request)


# /flush_cache (POST, as SGLang): drop every reusable prompt state in hived — session checkpoints and history, archived sessions, shared
#   boundary snapshots — so the next request of any conversation is prefilled from scratch. The expert VRAM cache (weights) is kept.
#   400 {"error":"not idle"} while a request is decoding (SGLang refuses the same way; retry when idle). Benchmarks call it between runs.
@app.post("/flush_cache")
async def flush_cache(request: Request):
    # Optional query `timeout` (seconds, as SGLang's /flush_cache?timeout=N): keep retrying while the daemon answers "not idle" until
    #   it succeeds or the timeout passes. The benchmark client sends the flush right after its warm-up streams end; a flush with no
    #   timeout that lands a moment before the daemon has retired the last request would otherwise fail the whole axis.
    try:
        t = float(request.query_params.get("timeout") or 0)
    except (TypeError, ValueError):
        t = 0.0
    deadline = time.monotonic() + max(0.0, min(t, 3600.0))
    while True:
        res = await _control("flush", None)
        if not isinstance(res, JSONResponse) or res.status_code != 400 or time.monotonic() >= deadline:
            return res
        await asyncio.sleep(0.2)


class _NoHealthAccess(logging.Filter):  # drop /health and /live access-log lines (they were half of the server log)
    def filter(self, record):
        msg = record.getMessage()
        return '"GET /health' not in msg and '"GET /live' not in msg


@app.get('/live')
async def live():
    return {'ok': True}


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": "hive", "object": "model", "owned_by": "eke-hive"}]}


# HIVE_STAGE_STATUS (default off): the engine-side stage of each request, for clients that want to show what a response is waiting on.
#   GET /v1/hive/requests/{id} (id = the response id, "chatcmpl-…", sent in the first stream chunk) →
#   {"id", "stage": queued | prefill | thinking | tool_call | answer | done | error, "prompt_tokens", "cached_tokens", "prefill_total",
#    "prefill_done", "prefill_rate", "prefill_eta_s", "seen_before", "tool_name", "updated"}. queued = every seat of the engine was taken when
#   it arrived (HIVE_MAX_BATCH requests in flight), so it waits until one frees; prefill = reading the prompt (cached_tokens reused, prefill_total to read,
#   prefill_done after each chunk — before the engine admits a request with nothing ahead, prefill with prefill_total 0: the prompt is being
#   handed over), then the generated text's stage. A request with nothing ahead used to start as queued as well, so a client showed "waiting
#   for an earlier request" for the whole hand-over — measured 2026-10-25, 15–31 s on a 430–460K-token browser conversation that ran alone.
#   Until 2026-11-09 "queued" meant "any other request in flight" — with up to HIVE_MAX_BATCH (8) requests served together and a long prompt
#   started beside another at the next layer yield (HIVE_LAYER_YIELD_SLICE), that showed "waiting" for requests the engine was already taking
#   (2026-11-09 production log, 1,415 requests: arrival → admitted median 0.13 s, p90 0.36 s, yet every request with another in flight showed
#   queued). Now queued only when the seats are full. Off = the route
#   answers 404 and nothing else changes (responses are byte-identical; the daemon line "admitted" is only sent when asked for).
#   Entries live while the request runs and STAGE_KEEP_S after it ends.
#   While reading: "prefill_rate" (tokens/s at the position reached) and "prefill_eta_s" (seconds left at "updated"), so a client can
#   show the time left and count it down between chunks (one chunk can take ~25 s on a long prompt). Both come from a cost per token
#   that grows with the position (prefill_fit), fitted to this request's chunks — before its first chunk ends, the fit of the last
#   long read. The rate comes from this engine, not a
#   table: it differs per model (measured 2026-10-14/15, full prefill: FN ~6,600 tok/s · GLM ~2,800-3,400 · 27B ~2,400) and falls as the
#   prompt grows (GLM 380K: 24 s for the first 81,920-token chunk, 30 s for the fourth). "seen_before" = this server already served
#   this conversation (since it started), so a full read is a re-read rather than its first read — keyed on the client's conversation
#   key when it sends one (a room keeps its key when its system text changes; the session also hashes that text), else the session.
#   The last fit is kept next to the daemon socket (prefill-rate.json) so a restarted server has it before the first
#   chunk of the first request ends (measured 2026-10-15 GLM: no time left for the first 25 s after a restart without it).
#   A fit is used and kept only when it is sane (prefill_cost_ok): positive from position 0 on and close to the chunk times it came from;
#   the file holds those chunks so a restarted server checks it the same way. A time left that implies a speed far outside the measured
#   whole-chunk speeds is not shown (null) — see stage_prefill.
STAGE_STATUS = env_on("HIVE_STAGE_STATUS")
STAGE_KEEP_S = 120.0
# the daemon's seats (hive-start.sh passes the same value as --max-batch); a non-numeric value is absorbed as the daemon default 8
STAGE_SEATS = int(os.environ["HIVE_MAX_BATCH"]) if os.environ.get("HIVE_MAX_BATCH", "").isdigit() and int(os.environ["HIVE_MAX_BATCH"]) > 0 else 8
STAGES: dict = {}
STAGE_SEEN: OrderedDict = OrderedDict()  # conversations this server has served (LRU)
STAGE_SEEN_CAP = 4096
STAGE_FIT_MIN = 16384  # tokens a request must have read before its fitted cost becomes the prior for later requests
# A read whose reused prefix is more than this fraction of its end position does not replace the prior: its cost at position 0 is
#   an extrapolation from deep positions (measured 2026-10-19 DeepSeek: 199,510-token reads resuming at 98,304 fitted a = -0.00072 s).
STAGE_PRIOR_BASE = 0.25
# Chunks shorter than this are mostly fixed per-chunk cost, not a cost per position: measured 2026-10-19 DeepSeek, the 1–8-row tail
#   chunks of a read took 25–182 ms (4–32 ms per token) against 0.2–0.3 ms per token for the 17K–98K-row chunks before them, and a fit
#   through them gave a negative a (a 19,809-token read: a = -0.033 s, b = 3.3e-6). They stay out of the fit and of the speed bounds.
FIT_CHUNK_MIN = 1024
FIT_TOL = 0.5  # an accepted fit predicts the total time of the chunks it was fitted on within ±50 %
# The time left is hidden (null) when it implies an average speed this many times below the slowest (or above the fastest) whole
#   chunk measured — this request's chunks, before its first one the prior's. Measured 2026-10-19 DeepSeek: a 92,706-token read
#   (24.7 s, chunks at 4,150 and 1,148 tok/s) was shown "222 minutes left" at 8,037 tokens (6.6 tok/s implied) from a prior with a < 0.
ETA_SANE = 8.0
PREFILL_COST: dict = {"a": None, "b": None, "chunks": None}  # seconds per prompt token = a + b * position (prior from the last long read)
PREFILL_RATE_FILE: str | None = None


def fit_chunks(chunks: list) -> list:
    """The chunks a fit and the speed bounds use: those of at least FIT_CHUNK_MIN tokens (all of them when none is that long)."""
    big = [c for c in chunks if c[0] >= FIT_CHUNK_MIN]
    return big or list(chunks)


def prefill_cost_ok(a, b, chunks) -> bool:
    """A cost a + b * position (seconds per token) is used and kept only if it is positive from position 0 on (a > 0, b >= 0) and
    predicts the total time of the chunks it was fitted on ((tokens, mid position, seconds) each) within ±FIT_TOL.
    Measured 2026-10-19 DeepSeek: a fit with a = -0.00037, b = 1.37e-8 passed the old check (positive at the chunks' mid positions)
    and, kept as the prior, gave a new 92,706-token read 222 minutes left at 8,037 tokens (it took 24.7 s in all)."""
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(a) and math.isfinite(b) and a > 0 and b >= 0) or not chunks:
        return False
    t_all = sum(t for n, m, t in chunks)
    pred = sum(n * (a + b * m) for n, m, t in chunks)
    return t_all > 0 and abs(pred - t_all) <= FIT_TOL * t_all


def prior_cost() -> tuple | None:
    a, b = PREFILL_COST["a"], PREFILL_COST["b"]
    return (a, b) if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a > 0 and b >= 0 else None


def prefill_rate_load(path: str) -> None:
    """The fit kept by the last server (prefill-rate.json: a, b and the chunks it was fitted on); ignored unless prefill_cost_ok
    accepts it on those chunks (a file without chunks, written before the check existed, is ignored too)."""
    global PREFILL_RATE_FILE
    PREFILL_RATE_FILE = path
    try:
        with open(path) as _f:
            d = json.load(_f)
        chunks = [tuple(float(x) for x in c) for c in d.get("chunks") or []]
        if all(len(c) == 3 and c[0] > 0 and c[2] > 0 for c in chunks) and prefill_cost_ok(d.get("a"), d.get("b"), chunks):
            PREFILL_COST.update(a=float(d["a"]), b=float(d["b"]), chunks=chunks)
    except Exception:  # noqa: BLE001 — no file yet / unreadable: learnt again from the first long read
        pass


def prefill_rate_save() -> None:
    if not PREFILL_RATE_FILE:
        return
    try:
        tmp = PREFILL_RATE_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"a": PREFILL_COST["a"], "b": PREFILL_COST["b"], "chunks": [list(c) for c in PREFILL_COST["chunks"] or []],
                       "at": round(time.time())}, f)
        os.replace(tmp, PREFILL_RATE_FILE)
    except Exception:  # noqa: BLE001 — display aid only
        pass


def stage_open(rid: str, prompt_tokens: int, session: str | None = None, ahead: bool = True) -> None:
    """ahead = every engine seat is taken (the daemon admits this one when one frees) — queued; else prefill with nothing read yet."""
    now = time.time()
    for k in [k for k, v in STAGES.items() if v.get("_ended") and now - v["_ended"] > STAGE_KEEP_S]:
        STAGES.pop(k, None)
    seen = False
    if session:
        seen = session in STAGE_SEEN
        STAGE_SEEN[session] = True
        STAGE_SEEN.move_to_end(session)
        while len(STAGE_SEEN) > STAGE_SEEN_CAP:
            STAGE_SEEN.popitem(last=False)
    STAGES[rid] = ({"stage": "queued", "prompt_tokens": prompt_tokens, "seen_before": seen, "updated": round(now, 3)} if ahead else
                   {"stage": "prefill", "prompt_tokens": prompt_tokens, "seen_before": seen, "updated": round(now, 3), "cached_tokens": 0,
                    "prefill_total": 0, "prefill_done": 0, "_t_last": now, "_done_last": 0, "_chunks": []})


def prefill_fit(chunks: list, prior_b: float | None, min_span: float = 0.0) -> tuple:
    """Seconds per prompt token = a + b * position, fitted to the chunks read so far ((tokens, mid position, seconds) each, the position
    absolute — reused prefix included, as the time left is summed from base + done to base + total) by least squares on the chunk
    times. The cost grows with the position (attention over everything before it): measured 2026-10-15, 27B 227K tokens read at
    4,376 tok/s near the start and 1,088 near the end, so the last chunk's rate alone predicted half the real time. Chunks shorter than
    FIT_CHUNK_MIN are left out (fit_chunks). One chunk, chunks spanning less than min_span positions, or a fit prefill_cost_ok rejects
    keep the prior slope and fit the level only (the request's own average speed) — a slope from a narrow stretch swings wildly
    (measured 2026-10-15, 27B with 2,048-row chunks: the time left jumped to 756 s and 425 s within the first 10 % of a 114 s read),
    and a slope through chunks of different kinds is not a cost per position (measured 2026-10-19 DeepSeek, a 92,706-token read: an
    89,305-row chunk at 4,150 tok/s, then a 3,399-row chunk with the tail layers at 1,148 tok/s fitted a = -0.00037)."""
    use = fit_chunks(chunks)
    if len(use) >= 2 and use[-1][1] - use[0][1] >= min_span:
        s11 = sum(n * n for n, m, t in use); s12 = sum(n * n * m for n, m, t in use); s22 = sum((n * m) ** 2 for n, m, t in use)
        t1 = sum(n * t for n, m, t in use); t2 = sum(n * m * t for n, m, t in use)
        det = s11 * s22 - s12 * s12
        if det > 1e-9 * s11 * s22:
            a, b = (t1 * s22 - t2 * s12) / det, (s11 * t2 - s12 * t1) / det
            if prefill_cost_ok(a, b, use):
                return a, b
    n_all = sum(n for n, m, t in use); t_all = sum(t for n, m, t in use); nm = sum(n * m for n, m, t in use)
    b = prior_b if isinstance(prior_b, (int, float)) and prior_b >= 0 else 0.0
    a = (t_all - b * nm) / n_all
    if a <= 0:
        a, b = t_all / n_all, 0.0
    return a, b


def prefill_eta_sane(p0: int, p1: int, eta: float, chunks: list | None) -> bool:
    """False when a time left of eta seconds for positions p0..p1 implies an average speed more than ETA_SANE times below the slowest
    (or above the fastest) of the whole chunks given (tok/s each, chunks of at least FIT_CHUNK_MIN tokens). No such chunk, or less than
    FIT_CHUNK_MIN tokens left (mostly the fixed cost of the last chunks): nothing to compare, True."""
    speeds = [n / t for n, m, t in chunks or () if n >= FIT_CHUNK_MIN and t > 0]
    left = p1 - p0
    if not speeds or left < FIT_CHUNK_MIN:
        return True
    if eta <= 0:
        return False
    return min(speeds) / ETA_SANE <= left / eta <= max(speeds) * ETA_SANE


def stage_prefill(rid: str, done: int, total: int | None = None, cached: int | None = None, partial: bool = False) -> None:
    """Prefill progress: admitted (total/cached given, done 0), a chunk read (done = tokens read so far, excluding the reused ones) or,
    with partial, a point inside the running chunk (the daemon's HIVE_STAGE_PROGRESS_MS: chunk start + rows × the fraction of layers done).
    prefill_rate = the current speed (tok/s at the position reached), prefill_eta_s = the fitted cost summed over what is left.
    Only whole chunks feed the fit: a layer fraction is not a position (all rows of a chunk advance together), and fitting those points
    swung the slope — measured 2026-10-15 GLM 250K, time left 997 s for a moment inside the first chunk instead of ~85 s. A partial point
    moves the shown progress (and, before any fit exists, gives the level: the chunk's own speed so far).
    A time left that prefill_eta_sane rejects (against this request's whole chunks, before its first one the prior's) is reported as
    null with the rate: clients hide it then."""
    st = STAGES.get(rid)
    if st is None:
        return
    now = time.time()
    if total is not None:
        st.update(stage="prefill", cached_tokens=cached or 0, prefill_total=total, prefill_done=0, _t_last=now, _done_last=0, _chunks=[])
        cost = prior_cost()
    else:
        if st.get("stage") != "prefill":
            return
        last, dt = st.get("_done_last", 0), now - st.get("_t_last", now)
        base = int(st.get("cached_tokens") or 0)
        if partial:
            if done <= int(st.get("prefill_done") or 0):
                return
            st["prefill_done"] = done
            cost = st.get("_cost")
            if not cost and done > last and dt > 0:
                cost = (dt / (done - last), 0.0)
        else:
            if done > last and dt > 0:
                st["_chunks"].append((done - last, base + (last + done) / 2.0, dt))
            st.update(prefill_done=done, _t_last=now, _done_last=done)
            # the prior fit (the last long read) until this request has read STAGE_FIT_MIN tokens; then its own chunks, with a new slope
            #   only once they span a quarter of the whole read (prefill_fit min_span)
            prior = prior_cost()
            if prior and done < STAGE_FIT_MIN:
                cost = prior
            else:
                span = 0.25 * int(st.get("prefill_total") or 0)
                cost = prefill_fit(st["_chunks"], prior[1] if prior else None, span) if st["_chunks"] else st.get("_cost")
            # it becomes the prior once STAGE_FIT_MIN tokens are read, if it is sane on the chunks it came from and the read started
            #   near position 0 (STAGE_PRIOR_BASE)
            use = fit_chunks(st["_chunks"])
            if (cost and cost is not prior and done >= STAGE_FIT_MIN and base <= STAGE_PRIOR_BASE * (base + done)
                    and prefill_cost_ok(cost[0], cost[1], use)):
                PREFILL_COST.update(a=cost[0], b=cost[1], chunks=use)
                prefill_rate_save()
            st["_cost"] = cost
    if total is not None:
        st["_cost"] = cost
    p0 = int(st.get("cached_tokens") or 0) + int(st.get("prefill_done") or 0)
    p1 = int(st.get("cached_tokens") or 0) + int(st.get("prefill_total") or 0)
    st["prefill_rate"] = st["prefill_eta_s"] = None
    if cost:
        a, b = cost
        eta = max(0.0, a * (p1 - p0) + b * (p1 * p1 - p0 * p0) / 2.0)
        if prefill_eta_sane(p0, p1, eta, st.get("_chunks") or PREFILL_COST["chunks"]):
            st["prefill_rate"] = round(1.0 / (a + b * p0)) if a + b * p0 > 0 else None
            st["prefill_eta_s"] = round(eta, 1)
    st["updated"] = round(now, 3)


def stage_update(rid: str, ended: bool = False, **kw) -> None:
    st = STAGES.get(rid)
    if st is None:
        return
    st.update(kw)
    st["updated"] = round(time.time(), 3)
    if ended:
        st["_ended"] = time.time()


class StageText:
    """Stage of the generated text (HIVE_STAGE_STATUS): thinking until </think> in thinking mode, then answer; tool_call from the family's
    tool-call start on, with the tool name once the format has written it (GLM `<tool_call>name<arg_key>`, Qwen `<tool_call>\n<function=name>`,
    DeepSeek DSML `invoke name="…"`).
    feed() returns True when the stage or the tool name changed."""

    _DS_NAME = re.compile(r'invoke name="([^"]+)"')
    _GLM_NAME = re.compile(r"^\s*([^<\s]+)\s*<")
    _HY4_NAME = re.compile(r"^\s*<tool_call(?::[^\s>]+)?>(?:\s*)([^<\s]+)\s*<")
    _QWEN_NAME = re.compile(r"^\s*<function=([^>\n]+)>")

    def __init__(self, thinking: bool):
        self.stage = "thinking" if thinking else "answer"
        self.tool = None
        self.buf = ""

    def feed(self, text: str) -> bool:
        if not text or (self.stage == "tool_call" and self.tool):
            return False
        before = (self.stage, self.tool)
        self.buf = (self.buf + text)[-8192:]
        if self.stage == "thinking":
            j, end = _find_think_end(self.buf)
            if j < 0:
                return False
            self.stage, self.buf = "answer", self.buf[end:]
        if self.stage == "answer":
            j, tag = _find_tool_start(self.buf)
            if j >= 0:
                self.stage, self.buf = "tool_call", self.buf[j + len(tag):]
        if self.stage == "tool_call" and not self.tool:
            m = self._DS_NAME.search(self.buf) or self._QWEN_NAME.match(self.buf) or self._HY4_NAME.match(self.buf) or self._GLM_NAME.match(self.buf)
            if m:
                self.tool = m.group(1)[:80]
        return (self.stage, self.tool) != before


@app.get("/v1/hive/requests")
async def list_stage_requests():
    if not STAGE_STATUS:
        return {"requests": []}
    return {"requests": [{"id": rid, **{k: v for k, v in st.items() if not k.startswith("_")}} for rid, st in list(STAGES.items())]}


@app.get("/v1/hive/requests/{rid}")
async def stage_status(rid: str):
    st = STAGES.get(rid) if STAGE_STATUS else None
    if st is None:
        return JSONResponse({"error": {"message": "not found", "type": "not_found"}}, status_code=404)
    return {"id": rid, **{k: v for k, v in st.items() if not k.startswith("_")}}


# ---- session cache location (2026-10-22): where a conversation's reusable state is, and loading it from disk ahead of its next turn -----
#   A client knows its conversations by its own key (conversation_key: prompt_cache_key, session_id, X-Session-ID, user); the daemon knows
#   sessions (session_id_for: that key + the conversation's head). ConvSessions keeps key -> the session its latest request ran under, on
#   disk next to the daemon socket (conv-sessions.json), so the answer survives a server restart as the daemon's stored checkpoints do.
#   GET  /v1/hive/cache?key=K[&key=K2...] → {"sessions":[{"key","session","where","tokens","bytes","tiers"[,"loading"]}]} (hived op "where")
#   POST /v1/hive/cache/load {"key":K}    → the same fields for that key + "loaded" (hived op "load": a stored checkpoint read into RAM)
#   where: vram | ram | ssd | none (fastest tier holding state; tokens/bytes/tiers as defined in docs/architecture.md). A key this server has
#   not seen answers session null, where none — the client then has nothing to reload and reads the conversation in by sending it.
class ConvSessions:
    """conv key -> (session, last seen). Keys are kept hashed (no client strings on disk). Bounded LRU (cap); written atomically, at most
    every SAVE_DELAY_S after a change, on a timer thread (never on the event loop)."""

    SAVE_DELAY_S = 2.0

    def __init__(self, cap: int = 4096):
        self.cap = cap
        self.entries: OrderedDict = OrderedDict()  # hashed key -> (session, epoch s)
        self.superseded: dict[str, list[str]] = {}  # hashed key -> superseded old sids awaiting drop
        self.lock = threading.Lock()
        self.path: str | None = None
        self.timer: threading.Timer | None = None

    @staticmethod
    def _h(key: str) -> str:
        return hashlib.sha256(("conv:" + key).encode("utf-8", "surrogatepass")).hexdigest()[:32]

    def load(self, path: str) -> None:
        self.path = path
        try:
            with open(path) as f:
                d = json.load(f)
            rows = [r for r in d.get("entries") or [] if isinstance(r, list) and len(r) == 3 and all(isinstance(x, str) for x in r[:2])]
        except Exception:  # noqa: BLE001 — no file yet / unreadable: learnt again from the next requests
            return
        with self.lock:
            for hk, sid, ts in sorted(rows, key=lambda r: r[2] if isinstance(r[2], (int, float)) else 0)[-self.cap:]:
                self.entries[hk] = (sid, ts)

    def note(self, key: str, session: str) -> str | None:
        if not key or not session:
            return None
        hk = self._h(key)
        evicted_old: str | None = None
        with self.lock:
            old_sid = self.entries.get(hk, (None,))[0]
            changed = old_sid != session
            self.entries[hk] = (session, round(time.time()))
            self.entries.move_to_end(hk)
            if changed and old_sid is not None:
                # Only treat old_sid as superseded when no other active conversation key still points to it.
                still_used = any(s == old_sid for k2, (s, _t) in self.entries.items() if k2 != hk)
                if not still_used:
                    evicted_old = old_sid
                    prev = self.superseded.setdefault(hk, [])
                    if old_sid not in prev:
                        prev.append(old_sid)
                        if len(prev) > 64:
                            del prev[:-64]
            while len(self.entries) > self.cap:
                old_hk, _ = self.entries.popitem(last=False)
                self.superseded.pop(old_hk, None)
            if changed and self.path and self.timer is None:
                self.timer = threading.Timer(self.SAVE_DELAY_S, self.save)
                self.timer.daemon = True
                self.timer.start()
        return evicted_old

    def get(self, key: str) -> str | None:
        with self.lock:
            e = self.entries.get(self._h(key))
        return e[0] if e else None

    def pop_key(self, key: str) -> str | None:
        if not key:
            return None
        hk = self._h(key)
        with self.lock:
            e = self.entries.pop(hk, None)
            self.superseded.pop(hk, None)
            if e is not None and self.path and self.timer is None:
                self.timer = threading.Timer(self.SAVE_DELAY_S, self.save)
                self.timer.daemon = True
                self.timer.start()
        return e[0] if e else None

    def pop_key_all(self, key: str) -> list[str]:
        if not key:
            return []
        hk = self._h(key)
        with self.lock:
            e = self.entries.pop(hk, None)
            sup = self.superseded.pop(hk, [])
            if e is not None and self.path and self.timer is None:
                self.timer = threading.Timer(self.SAVE_DELAY_S, self.save)
                self.timer.daemon = True
                self.timer.start()
        out = ([e[0]] if e else []) + [s for s in sup if not e or s != e[0]]
        return out

    def pop_superseded(self, key: str) -> list[str]:
        if not key:
            return []
        hk = self._h(key)
        with self.lock:
            cur = self.entries.get(hk, (None,))[0]
            sup = self.superseded.pop(hk, [])
        return [s for s in sup if s and s != cur]

    def pop_sid(self, sid: str) -> int:
        if not sid:
            return 0
        with self.lock:
            dead = [hk for hk, (s, _ts) in self.entries.items() if s == sid]
            for hk in dead:
                self.entries.pop(hk, None)
            for hk in list(self.superseded):
                lst = [x for x in self.superseded[hk] if x != sid]
                if lst:
                    self.superseded[hk] = lst
                else:
                    self.superseded.pop(hk, None)
            if dead and self.path and self.timer is None:
                self.timer = threading.Timer(self.SAVE_DELAY_S, self.save)
                self.timer.daemon = True
                self.timer.start()
        return len(dead)

    def save(self) -> None:
        with self.lock:
            self.timer = None
            rows = [[hk, sid, ts] for hk, (sid, ts) in self.entries.items()]
            path = self.path
        if not path:
            return
        try:
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"v": 1, "entries": rows}, f)
            os.replace(tmp, path)
        except Exception:  # noqa: BLE001 — a lost write only costs the location of conversations not seen since the restart
            pass


CONV_SESSIONS = ConvSessions()
CACHE_LOAD_TIMEOUT_S = float(os.environ.get("HIVE_CACHE_LOAD_TIMEOUT_S") or 120)
_CACHE_NONE = {"where": "none", "tokens": 0, "bytes": 0, "tiers": {}}


async def _cache_where(sessions: list[str]) -> dict:
    if not sessions:
        return {}
    res = await asyncio.wait_for(DAEMON.control("where", sessions=sessions), timeout=10.0)
    return res.get("sessions") or {} if isinstance(res, dict) else {}


@app.get("/v1/hive/cache")
async def cache_where(request: Request):
    keys = [k for k in request.query_params.getlist("key") if k][:1024]
    sids = {k: CONV_SESSIONS.get(k) for k in keys}
    try:
        found = await _cache_where(sorted({v for v in sids.values() if v}))
    except (FileNotFoundError, ConnectionRefusedError, asyncio.TimeoutError, OSError) as e:
        return JSONResponse({"ok": False, "state": "loading", "error": f"daemon not ready: {e}"}, status_code=503)
    return {"sessions": [{"key": k, "session": sids[k], **(found.get(sids[k]) or _CACHE_NONE if sids[k] else _CACHE_NONE)} for k in keys]}


@app.post("/v1/hive/cache/load")
async def cache_load(request: Request):
    body, bad = await read_body(request)
    if bad is not None:
        return bad
    key = body.get("key")
    if not isinstance(key, str) or not key:
        return JSONResponse(_err("key (a conversation key) is required"), status_code=400)
    sid = CONV_SESSIONS.get(key)
    if not sid:
        return {"key": key, "session": None, "loaded": False, "reason": "unknown key", **_CACHE_NONE}
    try:
        res = await asyncio.wait_for(DAEMON.control("load", session=sid), timeout=CACHE_LOAD_TIMEOUT_S)
    except asyncio.TimeoutError:
        # the daemon keeps reading (a long conversation, or attached only after a long prefill ends): 202 with the place it has now
        try:
            now = (await _cache_where([sid])).get(sid) or _CACHE_NONE
        except Exception:  # noqa: BLE001
            now = _CACHE_NONE
        return JSONResponse({"key": key, "session": sid, "loaded": False, "reason": "still loading", **now, "loading": True}, status_code=202)
    except (FileNotFoundError, ConnectionRefusedError, OSError) as e:
        return JSONResponse({"ok": False, "state": "loading", "error": f"daemon not ready: {e}"}, status_code=503)
    if not isinstance(res, dict) or res.get("error"):
        err = res.get("error") if isinstance(res, dict) else "bad daemon reply"
        return JSONResponse({"ok": False, "key": key, "session": sid, "error": err}, status_code=503 if "shutting down" in str(err) else 500)
    res.pop("ok", None)
    return {"key": key, **res}


_HEX_SID_RE = re.compile(r"^[0-9a-fA-F]{16,32}$")


def _cleanup_server_session_state(sids: list[str]) -> None:
    if not sids:
        return
    with TOKCACHE.lock:
        for sid in sids:
            old = TOKCACHE.entries.pop(sid, None)
            if old is not None:
                TOKCACHE.kept_tokens = max(0, TOKCACHE.kept_tokens - len(old[1]))
            TOKCACHE.sent_len.pop(sid, None)
            TOKCACHE.last_diverge.pop(sid, None)
    with MSGTRAIL.lock:
        sid_set = set(sids)
        for sid in sids:
            MSGTRAIL.entries.pop(sid, None)
        dead_convs = [c for c, s in MSGTRAIL.by_conv.items() if s in sid_set]
        for c in dead_convs:
            MSGTRAIL.by_conv.pop(c, None)


_DEFERRED_SUPERSEDED_SIDS: set[str] = set()


async def _drop_sessions(keys: list[str], sessions: list[str], *, disk: bool = True, keep_current: bool = False) -> JSONResponse | dict:
    sids: set[str] = set()
    for k in keys:
        if not isinstance(k, str) or not k.strip():
            continue
        k = k.strip()
        if keep_current:
            sids.update(CONV_SESSIONS.pop_superseded(k))
            continue
        RAG_MEMO.drop_key(k)
        REASONING_MEMO.drop_key(k)
        mapped_all = CONV_SESSIONS.pop_key_all(k)
        if mapped_all:
            sids.update(mapped_all)
        elif _HEX_SID_RE.fullmatch(k):
            sids.add(k)
            CONV_SESSIONS.pop_sid(k)
    for s in sessions:
        if isinstance(s, str) and s.strip():
            sid = s.strip()
            sids.add(sid)
            CONV_SESSIONS.pop_sid(sid)
    for sid in sids:
        _DEFERRED_SUPERSEDED_SIDS.discard(sid)
    sid_list = sorted(sids)
    _cleanup_server_session_state(sid_list)
    if not sid_list:
        return {"ok": True, "dropped": 0, "vram": 0, "ram": 0, "disk": 0, "deferred": 0, "sessions": []}
    try:
        res = await asyncio.wait_for(DAEMON.control("drop", sessions=sid_list, disk=disk), timeout=30.0)
    except (FileNotFoundError, ConnectionRefusedError, asyncio.TimeoutError, OSError) as e:
        return JSONResponse({"ok": False, "state": "loading", "error": f"daemon not ready: {e}"}, status_code=503)
    if not isinstance(res, dict) or res.get("error"):
        err = res.get("error") if isinstance(res, dict) else "bad daemon reply"
        return JSONResponse({"ok": False, "error": err}, status_code=503 if "shutting down" in str(err) else 500)
    return {**res, "sessions": sid_list}


async def _drop_superseded_head_sid(old_sid: str) -> None:
    """Reclaim a conversation's superseded head session when its system/leading message changes."""
    if not old_sid or os.environ.get("HIVE_DROP_SUPERSEDED_HEAD", "1") == "0":
        return
    if INFLIGHT.get(old_sid, 0) > 0 or any(v > 0 and k.startswith(old_sid + "~") for k, v in INFLIGHT.items()):
        _DEFERRED_SUPERSEDED_SIDS.add(old_sid)
        return
    _DEFERRED_SUPERSEDED_SIDS.discard(old_sid)
    _cleanup_server_session_state([old_sid])
    try:
        res = await asyncio.wait_for(DAEMON.control("drop", sessions=[old_sid], disk=True), timeout=5.0)
        if isinstance(res, dict) and res.get("ok"):
            CONV_SESSIONS.pop_sid(old_sid)
    except Exception:  # noqa: BLE001 — best-effort cleanup (e.g. unit-test stubs that do not implement 'drop')
        pass


@app.post("/v1/hive/cache/drop")
async def cache_drop(request: Request):
    body, bad = await read_body(request)
    if bad is not None:
        return bad
    keys: list[str] = []
    if isinstance(body.get("key"), str):
        keys.append(body["key"])
    if isinstance(body.get("keys"), list):
        keys.extend(k for k in body["keys"][:4096] if isinstance(k, str))
    sessions: list[str] = []
    if isinstance(body.get("session"), str):
        sessions.append(body["session"])
    if isinstance(body.get("sessions"), list):
        sessions.extend(s for s in body["sessions"][:4096] if isinstance(s, str))
    disk = body.get("disk") is not False
    keep_current = body.get("keep_current") is True
    return await _drop_sessions(keys, sessions, disk=disk, keep_current=keep_current)


@app.delete("/v1/sessions/{session_id}")
async def delete_session(session_id: str, request: Request):
    disk_q = (request.query_params.get("disk") or "").strip().lower()
    disk = disk_q not in ("0", "false", "no")
    return await _drop_sessions([session_id], [], disk=disk)


# HIVE_TURN_PRERENDER (default off): when a turn ends with a final answer, read the conversation ahead in the form its next request
#   will have, so the next user message resumes right before itself.
#   Why: the next request drops this turn's reasoning — the DeepSeek and Qwen templates remove reasoning before the last user message,
#   and many agent clients send reasoning back only within a turn — so everything after the last user message changes and the engine
#   re-reads the whole last turn (measured 2026-10-15 GLM, an agent room: 399,622 of 457,095 tokens resumed from the boundary snapshot,
#   the turn's 57,473 tokens re-read in 35.8 s after the user pressed send). Done ahead, that read overlaps the time the user takes to write.
#   What: the history with the reasoning of this turn's assistant messages removed + this answer's content, rendered with the same
#   template up to where the next user message's content starts (found like boundary_hints: two renders with different user text), sent as a
#   one-token request of a separate session (the conversation's own session stays free for its next request) with that position as a
#   boundary — the daemon keeps a boundary snapshot there, shared by every session. Lowest priority: real requests are admitted first.
#   Only when the turn had reasoning (otherwise the next request continues the live state as it is) and the prefix is >= PRERENDER_MIN.
#   A client that renders the answer differently (e.g. trims it) only loses this snapshot; nothing else changes.
TURN_PRERENDER = env_on("HIVE_TURN_PRERENDER")
PRERENDER_MIN = max(128, int(os.environ.get("HIVE_TURN_PRERENDER_MIN", "4096") or "4096"))
PRERENDER_MAX_NEW = max(0, int(os.environ.get("HIVE_TURN_PRERENDER_MAX_NEW", "0") or "0"))
PRERENDERING: set = set()
# Strong references to the read-ahead tasks: the event loop keeps only weak ones, so an unreferenced task waiting on the daemon was
#   garbage-collected mid-request (measured 2026-10-15/16 GLM server.log: 13 of 59 read-aheads "Task was destroyed but it is pending",
#   each logged as error "aclose(): asynchronous generator is already running" and its snapshot never made).
PRERENDER_TASKS: set = set()
# conversation -> the text the read-ahead rendered (up to where the next user message's content starts); the next request of that
#   conversation compares its prompt with it and records how much matched (prerender_chars / prerender_kept_chars), and when it did
#   not match, where and what differed (prerender_miss) — the read-ahead's snapshot is only used when the client sends exactly this.
PRERENDER_TEXT: "OrderedDict[str, str]" = OrderedDict()
PRERENDER_TEXT_MAX = 32
PRERENDER_TEXT_LOCK = threading.Lock()  # written on the event loop, read in the request's prepare thread
PRERENDER_SEEN: "OrderedDict[str, float]" = OrderedDict()  # conversation -> when its last request was prepared (a read-ahead that
#   finishes after the next request arrived is not kept — it would be compared with the turn after, a false miss)
# client (user-agent) -> whether it sends earlier turns' reasoning back, as seen in its requests that had earlier turns. A conversation of
#   one user message (a background job's tool loop) shows no earlier turn; it takes its client's observed habit, and with none observed
#   it is not read ahead. Before this the plan guessed "drops" there (measured 2026-10-22..26: 33 read-aheads of such rooms, 6.6M tokens
#   read in the background, none used — the client kept the reasoning, the next prompt differed at its first tool step, and one of them
#   held the GPU 727 s in front of two jobs that then timed out).
PRERENDER_CLIENT_KEEPS: "OrderedDict[str, bool]" = OrderedDict()
PRERENDER_OFF: "OrderedDict[str, bool]" = OrderedDict()  # conversations whose read-ahead did not match the next prompt: not read ahead again
PRERENDER_BASIS: "OrderedDict[str, tuple]" = OrderedDict()  # conversation -> (client, basis) of its kept read-ahead, for a miss to correct


def _bounded_set(d: OrderedDict, k, v, cap: int = 4096) -> None:
    d[k] = v
    d.move_to_end(k)
    while len(d) > cap:
        d.popitem(last=False)


def _first_end_past(ends, c: int) -> int:
    """The first index whose token end offset is greater than c (len(ends) when none is) — the scan `while ends[b] <= c: b += 1`,
    vectorized for an int64 array (TokenCache's `ends`)."""
    if isinstance(ends, array) and ends.typecode in ("l", "q") and ends.itemsize == 8 and len(ends):
        try:
            import numpy as np
            over = np.frombuffer(ends, dtype=np.int64) > c
            return int(over.argmax()) if over.any() else len(ends)
        except Exception:  # noqa: BLE001 — no numpy: the scan below
            pass
    b = 0
    while b < len(ends) and ends[b] <= c:
        b += 1
    return b


def prerender_plan(messages: list[dict], tools, thinking_mode: str, effort, raw_text: str, client: str = "", info: dict | None = None,
                   cache_key: str | None = None):
    """(ids, boundaries) of the next request's history, or None. ids end one token past the boundary (the daemon cuts inside a prompt).
    None also when the read-ahead would save fewer than PRERENDER_MIN tokens: the session already holds this request and its answer,
    so a next prompt that only appends to them is continued there without it. info (optional dict) gets "basis": where the
    keep/drop decision came from ("turns" = this request's earlier turns, "client" = the client's observed habit).
    cache_key = the key this conversation's request was tokenized under (TokenCache): the planned prompt shares all but its last turn
    with that request's, so only that tail is tokenized (TokenCache.peek — the same ids and offsets, nothing kept).
    2026-11-11, why: the plan runs after every thinking turn that ends in an answer and most end in "not needed" (121 of 141, see below),
    yet each tokenized the whole planned prompt and walked it in Python (a character loop for the common prefix, a list of every
    offset, a token-by-token scan — all holding the GIL, so other requests' preparation and stream delivery waited). Measured on a
    CPU-only host with the Qwen3.8-Flash-Next tokenizer and template, a 2.57M-character / 831K-token conversation: 1,382 ms -> 82 ms
    when the answer is "not needed", 1,755 ms -> 345 ms when a plan comes back, the plans identical (and
    tools/test_server_cpu.py test_turn_prerender_plan_same_with_kept_tokens compares them with the former steps)."""
    try:
        parsed = parse_completion(raw_text + TOK.eos_token, thinking_mode, tools)
    except Exception:
        return None
    if parsed.get("tool_calls") or not parsed.get("content"):
        return None
    users = [i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"]
    if not users:
        return None
    last_user = users[-1]
    had_reasoning = bool(parsed.get("reasoning_content")) or any(
        isinstance(m, dict) and m.get("role") == "assistant" and (m.get("reasoning_content") or m.get("reasoning")) for m in messages[last_user + 1:])
    if not had_reasoning:
        return None
    # A client that sends earlier turns' reasoning back keeps this turn's too: the next request is this conversation as it is plus the
    #   answer with its reasoning (the template then decides what it renders — DeepSeek's reference encoding keeps it whenever the request
    #   has tools). Dropping it here read ahead a prompt that client never sends (2026-10-22, a client replaying reasoning_content on
    #   every turn): the snapshot went unused and the whole turn was read again in the background for nothing.
    earlier = [m for m in messages[:last_user] if isinstance(m, dict) and m.get("role") == "assistant"]
    if earlier:
        keeps = any(m.get("reasoning_content") for m in earlier)
        _bounded_set(PRERENDER_CLIENT_KEEPS, client, keeps, 64)
        basis = "turns"
    else:
        keeps = PRERENDER_CLIENT_KEEPS.get(client)
        if keeps is None:
            return None
        basis = "client"
    if info is not None:
        info["basis"] = basis
    hist = []
    for i, m in enumerate(messages):
        m = dict(m)
        if i > last_user and m.get("role") == "assistant" and not keeps:
            m.pop("reasoning_content", None)
            m.pop("reasoning", None)
        hist.append(m)
    answer = {"role": "assistant", "content": parsed["content"]}
    if keeps and parsed.get("reasoning_content"):
        answer["reasoning_content"] = parsed["reasoning_content"]
    hist.append(answer)
    pa, media_a = encode_prompt(hist + [{"role": "user", "content": "x"}], tools, thinking_mode, effort)
    pb, _ = encode_prompt(hist + [{"role": "user", "content": "y"}], tools, thinking_mode, effort)
    if media_a:
        return None
    c = _common_prefix_len(pa, pb)
    try:
        ids, ends = TOKCACHE.peek(cache_key, pa)
    except Exception:
        return None
    b = _first_end_past(ends, c)
    if b < PRERENDER_MIN or b >= len(ids):
        return None
    # what the session holds after this turn: this prompt and the generated text. Tokens of the next prompt up to where it leaves that
    #   are continued in the session; only the rest is what a read-ahead saves. A client that sends its reasoning back makes the next
    #   prompt a pure append (measured 2026-10-22..26: 121 of the 141 read-aheads followed by a request were such appends).
    try:
        now, media_now = encode_prompt(messages, tools, thinking_mode, effort)
    except Exception:
        return None
    if media_now:
        return None
    kept_chars = _common_prefix_len(now + raw_text, pa[:c])
    import bisect
    held = min(b, bisect.bisect_right(ends, kept_chars))
    if b - held < PRERENDER_MIN:
        return None
    if PRERENDER_MAX_NEW > 0 and (b - held) > PRERENDER_MAX_NEW:
        return None
    hints = boundary_hints(hist + [{"role": "user", "content": "x"}], tools, thinking_mode, effort, pa, ids, ends) if env_on("HIVE_PREFIX_SHARE") else []
    return ids[: b + 1], sorted({h for h in hints if 0 < h < b} | {b}), pa[:c]


async def turn_prerender(session: str, plan, basis: tuple = ("", "")) -> None:
    ids, boundaries, text = plan
    key = session + "~next"
    if key in PRERENDERING:
        return
    PRERENDERING.add(key)
    rec = {"t_recv": time.time() * 1000.0, "endpoint": "turn-prerender", "session": key, "prompt_tokens": len(ids), "outcome": "error"}
    try:
        async with aclosing(DAEMON.generate(key, ids, [], b"", rid="pre-" + uuid.uuid4().hex[:16], boundaries=boundaries,
                                            max_tokens=1, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, seed=0, stop_ids=[], priority=1000)) as src:
            async for msg in src:
                if msg.get("done"):
                    rec["done"] = msg
                    rec["outcome"] = "done"
                elif msg.get("error"):
                    rec["error"] = str(msg["error"])[:200]
        if rec["outcome"] == "done":
            with PRERENDER_TEXT_LOCK:
                if PRERENDER_SEEN.get(session, 0.0) * 1000.0 > rec["t_recv"]:
                    return
                PRERENDER_TEXT[session] = text
                PRERENDER_TEXT.move_to_end(session)
                while len(PRERENDER_TEXT) > PRERENDER_TEXT_MAX:
                    PRERENDER_TEXT.popitem(last=False)
                _bounded_set(PRERENDER_BASIS, session, basis, PRERENDER_TEXT_MAX)
    except Exception as e:  # noqa: BLE001 — background work: a failure only loses the snapshot
        rec["error"] = str(e)[:200]
    finally:
        PRERENDERING.discard(key)
        rec["t_done"] = time.time() * 1000.0
        log_request(rec)


def schedule_prerender(messages, tools, thinking_mode, effort, session: str, raw_text: str, client: str = "") -> None:
    # Rewinding families do not persist per-turn S->ckpt/history, so an auxiliary "<sid>~next" session cannot
    # resume from parent-ckpt and would re-prefill the whole conversation from a shared prefix.
    if not TURN_PRERENDER or rewinding_family() or session in PRERENDER_OFF:
        return
    async def go():
        info: dict = {}
        plan = await asyncio.to_thread(prerender_plan, messages, tools, thinking_mode, effort, raw_text, client, info, session)
        if plan:
            await turn_prerender(session, plan, (client, info.get("basis", "")))
    task = asyncio.get_running_loop().create_task(go())
    PRERENDER_TASKS.add(task)
    task.add_done_callback(PRERENDER_TASKS.discard)


def prerender_client(request) -> str:
    """The read-ahead's client identity: the user-agent ("" when there is none — such requests share one habit)."""
    h = getattr(request, "headers", None)
    try:
        return str(h.get("user-agent") or "")[:200] if h is not None else ""
    except Exception:  # noqa: BLE001
        return ""


def prerender_match(session: str, prompt: str, ends) -> dict:
    """Request record fields: how much of this conversation's read-ahead text the prompt kept, and where it first differs (one use)."""
    with PRERENDER_TEXT_LOCK:
        pre = PRERENDER_TEXT.pop(session, None)
        basis = PRERENDER_BASIS.pop(session, ("", ""))
        if TURN_PRERENDER:
            PRERENDER_SEEN[session] = time.time()
            PRERENDER_SEEN.move_to_end(session)
            while len(PRERENDER_SEEN) > 4096:
                PRERENDER_SEEN.popitem(last=False)
    if not pre:
        return {}
    c = _common_prefix_len(pre, prompt)
    out = {"prerender_chars": len(pre), "prerender_kept_chars": c}
    if c < len(pre):
        # a read-ahead the next prompt left: this conversation is not read ahead again, and a client habit it relied on is forgotten
        #   (its single-message conversations are then not read ahead until a request with earlier turns shows the habit again)
        with PRERENDER_TEXT_LOCK:
            _bounded_set(PRERENDER_OFF, session, True)
            if basis[1] == "client":
                PRERENDER_CLIENT_KEEPS.pop(basis[0], None)
        import bisect
        out["prerender_miss"] = {"at_token": bisect.bisect_right(ends, c) if ends is not None else None,
                                 "pre": pre[max(0, c - 40): c + 80], "got": prompt[max(0, c - 40): c + 80]}
    return out


def _extract_vote_answer(text: str) -> str:
    """Extract normalized final answer key for DeepConf weighted majority voting."""
    s = (text or "").strip()
    m = re.search(r"FINAL_ANSWER\s*:\s*([^\n]+)", s, flags=re.I)
    if m:
        return m.group(1).strip().rstrip(".").lower()
    m = re.search(r"\\boxed\{([^{}]+)\}", s)
    if m:
        return m.group(1).strip().lower()
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    return (lines[-1][:120].lower() if lines else "")


class _SubRequest:
    """Internal ASGI-like request wrapper for parallel DeepConf / RAG-assist sub-calls."""
    def __init__(self, payload: dict, parent_request: Request, endpoint: str = "/v1/chat/completions"):
        self._payload = payload
        self.headers = getattr(parent_request, "headers", None)
        self.hive_endpoint = endpoint
        self._parent = parent_request

    async def json(self):
        return self._payload

    async def is_disconnected(self):
        if hasattr(self._parent, "is_disconnected"):
            return await self._parent.is_disconnected()
        return False


_RAG_DOWN_UNTIL: float = 0.0
_RAG_HTTP_TLS = threading.local()
_RAG_JSON_UTF8 = json.JSONEncoder(ensure_ascii=False).encode


class _RagKeepAliveConn:
    """Persistent HTTP/1.1 connection with TCP_NODELAY for sub-millisecond local RAG RPCs."""

    __slots__ = ("scheme", "host", "port", "timeout", "conn")

    def __init__(self, scheme: str, host: str, port: int, timeout: float):
        import http.client
        self.scheme = scheme
        self.host = host
        self.port = port
        self.timeout = timeout
        if scheme == "https":
            self.conn = http.client.HTTPSConnection(host, port, timeout=timeout)
        else:
            self.conn = http.client.HTTPConnection(host, port, timeout=timeout)

    def post_json(self, path: str, body: bytes, timeout: float) -> bytes:
        if self.conn.sock is not None and self.timeout != timeout:
            self.conn.sock.settimeout(timeout)
            self.timeout = timeout
        else:
            self.conn.timeout = timeout
            self.timeout = timeout
        self.conn.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json", "Connection": "keep-alive"},
        )
        if self.conn.sock is not None:
            try:
                self.conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        resp = self.conn.getresponse()
        raw = resp.read()
        if resp.status >= 400:
            raise OSError(f"RAG HTTP {resp.status}")
        return raw

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass


def _msg_has_static_rag(m) -> bool:
    if not isinstance(m, dict):
        return False
    c = m.get("content")
    if isinstance(c, str):
        return "[Static Local Reference Context" in c
    if isinstance(c, list):
        return any(isinstance(p, dict) and "[Static Local Reference Context" in str(p.get("text") or "") for p in c)
    return False


def _local_rag_search_sync(
    rag_url: str,
    query: str,
    top_k: int = 4,
    min_score: float = 0.0,
    timeout: float = 2.5,
) -> tuple[list[dict], float]:
    global _RAG_DOWN_UNTIL
    import urllib.parse
    import urllib.request
    now_m = time.monotonic()
    if now_m < _RAG_DOWN_UNTIL:
        return [], 0.0
    t0 = time.perf_counter()
    url = rag_url.rstrip("/") + "/search"
    payload: dict = {"query": query, "top_k": top_k}
    if min_score > 0.0:
        payload["min_score"] = min_score
    data = _RAG_JSON_UTF8(payload).encode("utf-8")
    # Respect monkeypatched urllib.request.urlopen in tests; otherwise reuse persistent HTTP/1.1 keep-alive sockets.
    if getattr(urllib.request.urlopen, "__module__", "") != "urllib.request":
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            return list(out.get("hits") or []), (time.perf_counter() - t0) * 1000.0
        except OSError as exc:
            if getattr(exc, "errno", None) in (61, 111) or "Connection refused" in str(exc):
                _RAG_DOWN_UNTIL = time.monotonic() + 30.0
                return [], (time.perf_counter() - t0) * 1000.0
            raise

    parsed = urllib.parse.urlsplit(url)
    scheme = (parsed.scheme or "http").lower()
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    path = (parsed.path or "/search") + (f"?{parsed.query}" if parsed.query else "")
    pool: dict = getattr(_RAG_HTTP_TLS, "pool", None)
    if pool is None:
        pool = {}
        _RAG_HTTP_TLS.pool = pool
    ck = (scheme, host, port)
    for attempt in range(2):
        kc = pool.get(ck)
        if kc is None:
            kc = _RagKeepAliveConn(scheme, host, port, timeout)
            pool[ck] = kc
        try:
            raw = kc.post_json(path, data, timeout)
            out = json.loads(raw)
            return list(out.get("hits") or []), (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            kc.close()
            pool.pop(ck, None)
            if getattr(exc, "errno", None) in (61, 111) or "Connection refused" in str(exc):
                _RAG_DOWN_UNTIL = time.monotonic() + 30.0
                return [], (time.perf_counter() - t0) * 1000.0
            if attempt == 0 and not isinstance(exc, TimeoutError | socket.timeout):
                continue
            if isinstance(exc, OSError):
                raise
            raise OSError(str(exc)) from exc
    return [], (time.perf_counter() - t0) * 1000.0


_RAG_LEAD_TAG_RE = re.compile(r"^(?:\[[^\]\n]{2,140}\]\s*)+")
_RAG_TRAILING_META_RE = re.compile(
    r"\n(?:\[(?:Turn|Session|Context|Current|Account|Static Local Reference|Style|System)\b[^\]\n]{0,120}\]|<system-reminder>)",
    re.I,
)
_RAG_META_LINE_RE = re.compile(
    r"^(?:\ucd9c\ub825\s*\ud615\uc2dd|\uc751\ub2f5\s*\ud615\uc2dd|\uc791\uc131\s*\uaddc\uce59|\uc8fc\uc758\s*\uc0ac\ud56d|\ucc38\uace0\s*\uc0ac\ud56d|\uc544\ub798\s*(?:\ud615\uc2dd|\uaddc\uce59|\uc9c0\uce68)|\ub9c8\ud06c\ub2e4\uc6b4\s*\ud45c|\ubd88\ub9bf\s*\uc911\uc2ec|output\s*format|instructions?\s*:)",
    re.I,
)
_RAG_COT_META_STOP = frozenset({
    "user", "assistant", "system", "question", "answer", "think", "thinking", "check", "need", "should",
    "first", "second", "about", "what", "which", "where", "when", "therefore", "however", "because",
    "\uc0ac\uc6a9\uc790", "\uc9c8\ubb38", "\ub2f5\ubcc0", "\uc0dd\uac01", "\ud655\uc778", "\uc815\ub9ac", "\uba3c\uc800", "\ub2e4\uc74c", "\uacbd\uc6b0", "\ub300\ud55c", "\uad00\ub828", "\uae30\uc900", "\ub0b4\uc6a9", "\uc124\uba85", "\uc694\uccad",
})
_RAG_COT_ENTITY_RE = re.compile(r"(?:\bRFC[\s\-]?\d{3,5}\b|\b[A-Z][A-Za-z0-9\-]{2,}\b|[\uac00-\ud7a3]{2,10})")
_RAG_SKIP_PERSONAL_RE = re.compile(
    r"(?:오늘\s*날씨|내일\s*날씨|주간\s*날씨|현재\s*기온|내\s*일정|오늘\s*일정|내일\s*일정|이번\s*주\s*일정|"
    r"캘린더|내\s*메일|이메일\s*확인|안\s*읽은\s*메일|알람\s*맞춰|타이머|리마인더|할\s*일\s*목록|"
    r"브라우저로|탭\s*열어|클릭해|스크린샷|커밋해|푸시해|재기동해|서버\s*상태|"
    r"업데이트|소식|출시|릴리스|패치|신규|변경점|바뀐|유명한|맛집|숙소|호텔|식당|추천)",
    re.I,
)
_RAG_TECH_CUE_RE = re.compile(
    r"(?:(?i:\bRFC[\s\-]?\d{3,5}\b|\bISO[\s\-]?\d+|\bIEEE\b|\bCVE-\d+)|\b[A-Z][A-Z0-9/.\-]{2,}\b|"
    r"원리|방정식|법칙|정리|알고리즘|복잡도|아키텍처|프로토콜|스펙|정의|역사|유래|차이점|메커니즘|"
    r"법률|시행령|시행규칙|조항|제\d+조|훈령|예규|고시|판례|대법원|과태료|위반|"
    r"세율|공제|연말정산|양도세|소득세|상속세|증여세|퇴직금|연차|주휴수당|임대차|"
    r"복약|부작용|효능|금기|성분|용법|혈압|혈당|콜레스테롤)"
)


def _should_skip_static_rag(query: str) -> bool:
    """Fast (<0.02ms) intent gate: skip offline encyclopedia RAG on short greetings or personal/live/GUI commands."""
    q = (query or "").strip()
    if len(q) < 10 and not re.search(r"[A-Z]{2,}|\d{3,}", q):
        return True
    if _RAG_SKIP_PERSONAL_RE.search(q) and not _RAG_TECH_CUE_RE.search(q):
        return True
    return False


def _rag_msg_raw_hash(msg: dict) -> str:
    """Stable hash of an un-augmented user message so RAG_MEMO replays exact hits across tool loops & follow-up turns."""
    c = msg.get("content") if isinstance(msg, dict) else ""
    if isinstance(c, str):
        s = c
        if s.startswith("[Static Local Reference Context"):
            sep = s.find("\n\n")
            # Strip previously injected header if already augmented
            marker = "[Static Local Reference Context"
            # Header + hits are joined with \n\n before original content; fall back to full string if not matched
        return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()[:16]
    if isinstance(c, list):
        parts = [
            p for p in c
            if not (isinstance(p, dict) and str(p.get("text") or "").startswith("[Static Local Reference Context"))
        ]
        return hashlib.sha1(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode("utf-8", errors="ignore")).hexdigest()[:16]
    return ""


class RagMemo:
    """Persists RAG passages injected onto stateful conversation user turns so tool-call loops, subsequent turns,
    and background cache-warmer reloads preserve 100% byte-identical KV prefixes without re-querying or rewinding."""

    def __init__(self, max_convs: int = 256, max_turns_per_conv: int = 32):
        self.lock = threading.Lock()
        self.path: str | None = None
        self.max_convs = max_convs
        self.max_turns = max_turns_per_conv
        self.by_conv: OrderedDict[str, dict[str, list[dict]]] = OrderedDict()

    def load(self, path: str) -> None:
        with self.lock:
            self.path = path
            try:
                if os.path.isfile(path):
                    with open(path, encoding="utf-8") as _f:
                        raw = json.load(_f)
                    entries = raw.get("convs") if isinstance(raw, dict) else None
                    if isinstance(entries, dict):
                        for ck, turns in list(entries.items())[-self.max_convs:]:
                            if isinstance(ck, str) and isinstance(turns, dict):
                                self.by_conv[ck] = turns
            except Exception:  # noqa: BLE001
                pass

    def _save_locked(self) -> None:
        if not self.path:
            return
        try:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"v": 1, "convs": dict(self.by_conv)}, f, ensure_ascii=False)
            os.replace(tmp, self.path)
        except Exception:  # noqa: BLE001
            pass

    def record(self, conv_key: str, msg_idx: int, raw_msg: dict, hits: list[dict]) -> None:
        if not conv_key or msg_idx < 0 or not hits or not isinstance(raw_msg, dict):
            return
        mh = _rag_msg_raw_hash(raw_msg)
        if not mh:
            return
        compact_hits = [
            {"source": str(h.get("source", "ref"))[:40], "title": str(h.get("title", ""))[:120], "text": str(h.get("text") or "")[:1400]}
            for h in hits[:6]
        ]
        slot = f"{msg_idx}:{mh}"
        with self.lock:
            turns = self.by_conv.get(conv_key)
            if turns is None:
                turns = {}
                self.by_conv[conv_key] = turns
            self.by_conv.move_to_end(conv_key)
            turns[slot] = compact_hits
            if len(turns) > self.max_turns:
                for old_k in list(turns.keys())[:-self.max_turns]:
                    turns.pop(old_k, None)
            while len(self.by_conv) > self.max_convs:
                self.by_conv.popitem(last=False)
            self._save_locked()

    def replay(self, conv_key: str, messages: list) -> tuple[list, int]:
        if not conv_key or not isinstance(messages, list) or not messages:
            return messages, 0
        with self.lock:
            turns = self.by_conv.get(conv_key)
            if not turns:
                return messages, 0
            self.by_conv.move_to_end(conv_key)
            snap = dict(turns)
        out = messages
        replayed = 0
        for slot, hits in snap.items():
            sep = slot.find(":")
            if sep <= 0:
                continue
            try:
                idx = int(slot[:sep])
            except ValueError:
                continue
            mh = slot[sep + 1:]
            if idx < 0 or idx >= len(out):
                continue
            m = out[idx]
            if not isinstance(m, dict) or m.get("role") != "user":
                continue
            c = m.get("content")
            already = (
                (isinstance(c, str) and "[Static Local Reference Context" in c)
                or (isinstance(c, list) and any(isinstance(p, dict) and "[Static Local Reference Context" in str(p.get("text") or "") for p in c))
            )
            if already:
                continue
            if _rag_msg_raw_hash(m) == mh:
                out = _inject_static_rag_context(out, idx, hits)
                replayed += 1
        return out, replayed

    def drop_key(self, conv_key: str) -> None:
        if not conv_key:
            return
        with self.lock:
            if self.by_conv.pop(conv_key, None) is not None:
                self._save_locked()


RAG_MEMO = RagMemo()


def _assistant_content_memo_hash(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()[:16]


class ReasoningMemo:
    """Preserves exact raw `(reasoning_content, content)` of final non-tool assistant turns for stateful conversations
    on families whose chat template renders history `reasoning_content` (Muse Glimmer 1.5).

    Chat clients that omit `reasoning_content` when persisting final assistant replies would otherwise lose
    history-reasoning prefix continuity; replaying it identically across both live follow-up turns and background
    cache-warmer reloads keeps 100% of the generated assistant KV cache warm in VRAM up to `<|eot|>` instead of
    rewinding and re-prefilling 400-1,000 tokens on the next user turn.
    """

    def __init__(self, max_convs: int = 256, max_turns_per_conv: int = 64):
        self.lock = threading.Lock()
        self.path: str | None = None
        self.max_convs = max_convs
        self.max_turns = max_turns_per_conv
        self.by_conv: OrderedDict[str, dict[str, list[str]]] = OrderedDict()

    def load(self, path: str) -> None:
        with self.lock:
            self.path = path
            try:
                if os.path.isfile(path):
                    with open(path, encoding="utf-8") as _f:
                        raw = json.load(_f)
                    entries = raw.get("convs") if isinstance(raw, dict) else None
                    if isinstance(entries, dict):
                        for ck, turns in list(entries.items())[-self.max_convs:]:
                            if isinstance(ck, str) and isinstance(turns, dict):
                                self.by_conv[ck] = turns
            except Exception:  # noqa: BLE001
                pass

    def _save_locked(self) -> None:
        if not self.path:
            return
        try:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"v": 1, "convs": dict(self.by_conv)}, f, ensure_ascii=False)
            os.replace(tmp, self.path)
        except Exception:  # noqa: BLE001
            pass

    def record_raw_completion(self, conv_key: str, raw_gen_text: str) -> None:
        if not conv_key or not raw_gen_text or os.environ.get("HIVE_REASONING_MEMO", "1") == "0":
            return
        if not (adapter_family() and getattr(ENC, "PRESERVES_HISTORY_REASONING", False)):
            return
        extractor = getattr(ENC, "extract_turn_memo_pair", None)
        if extractor is None:
            return
        pair = extractor(raw_gen_text)
        if not pair:
            return
        raw_rc, raw_content = pair
        ch = _assistant_content_memo_hash(raw_content)
        if not ch:
            return
        with self.lock:
            turns = self.by_conv.get(conv_key)
            if turns is None:
                turns = {}
                self.by_conv[conv_key] = turns
            self.by_conv.move_to_end(conv_key)
            turns[ch] = [raw_rc, raw_content]
            if len(turns) > self.max_turns:
                for old_k in list(turns.keys())[:-self.max_turns]:
                    turns.pop(old_k, None)
            while len(self.by_conv) > self.max_convs:
                self.by_conv.popitem(last=False)
            self._save_locked()

    def replay(self, conv_key: str, messages: list) -> tuple[list, int]:
        if not conv_key or not isinstance(messages, list) or not messages or os.environ.get("HIVE_REASONING_MEMO", "1") == "0":
            return messages, 0
        if not (adapter_family() and getattr(ENC, "PRESERVES_HISTORY_REASONING", False)):
            return messages, 0
        with self.lock:
            turns = self.by_conv.get(conv_key)
            if not turns:
                return messages, 0
            self.by_conv.move_to_end(conv_key)
            snap = dict(turns)
        out: list | None = None
        replayed = 0
        for idx, m in enumerate(messages):
            if not isinstance(m, dict) or m.get("role") != "assistant":
                continue
            if m.get("reasoning_content") or m.get("reasoning") or m.get("tool_calls"):
                continue
            c = m.get("content")
            if not isinstance(c, str) or not c.strip():
                continue
            hit = snap.get(_assistant_content_memo_hash(c))
            if not hit or not isinstance(hit, list) or len(hit) != 2:
                continue
            raw_rc, raw_content = hit
            if raw_content.strip() != c.strip():
                continue
            if out is None:
                out = list(messages)
            nm = dict(m, reasoning_content=raw_rc, content=raw_content)
            out[idx] = nm
            replayed += 1
        return (out if out is not None else messages), replayed

    def drop_key(self, conv_key: str) -> None:
        if not conv_key:
            return
        with self.lock:
            if self.by_conv.pop(conv_key, None) is not None:
                self._save_locked()


REASONING_MEMO = ReasoningMemo()


def _extract_rag_query(messages: list) -> tuple[int, str]:
    """Return (last_user_idx, clean_query) only when the final conversational turn is a user turn (skipping trailing system reminders; never during tool/assistant continuations)."""
    if not messages:
        return -1, ""
    target_idx = -1
    last = None
    for idx in range(len(messages) - 1, -1, -1):
        cand = messages[idx]
        if not isinstance(cand, dict):
            continue
        role = cand.get("role")
        if role in ("system", "developer"):
            continue
        if role == "user":
            target_idx = idx
            last = cand
        break
    if target_idx < 0 or last is None:
        return -1, ""
    c = last.get("content")
    if isinstance(c, str):
        text = c.strip()
    elif isinstance(c, list):
        text = " ".join(
            str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") == "text"
        ).strip()
    else:
        text = ""
    if not text:
        return -1, ""
    # Trim appended system/context metadata blocks so retrieval queries reflect the user's question.
    text = text.replace("\r\n", "\n")
    m_trail = _RAG_TRAILING_META_RE.search(text)
    if m_trail:
        text = text[:m_trail.start()].strip()
    stripped_lead = _RAG_LEAD_TAG_RE.sub("", text).strip()
    if len(stripped_lead) >= 8:
        text = stripped_lead
    # Strip formatting/meta-instruction lines on multi-line prompts, and distill >180-char prompts to core question/entity lines.
    if "\n" in text:
        raw_lines = [re.sub(r"^(?:[-*•]+|\d+[.)])\s*", "", ln.strip()) for ln in text.splitlines()]
        cands = [ln for ln in raw_lines if len(ln) >= 4 and not _RAG_META_LINE_RE.search(ln) and not ln.startswith("```")]
        if cands:
            joined_clean = "\n".join(cands)
            if len(joined_clean) <= 180:
                if len(joined_clean) >= 8:
                    text = " ".join(cands)
            else:
                scored = []
                for idx, ln in enumerate(cands):
                    sc = (3.0 if ("?" in ln or "\ubb34\uc5c7" in ln or "\uc5bc\ub9c8" in ln or "\uc6d0\ub9ac" in ln or "\ucc28\uc774" in ln) else 0.0)
                    sc += (1.5 if idx == 0 else (0.8 if idx == len(cands) - 1 else 0.0))
                    sc += min(2.0, 0.35 * len(re.findall(r"[A-Z]{2,}|\d{2,}|['\"][^'\"]+['\"]", ln)))
                    scored.append((sc, idx, ln))
                scored.sort(key=lambda x: (-x[0], x[1]))
                picked = []
                tot = 0
                for _sc, _idx, ln in sorted(scored[:3], key=lambda x: x[1]):
                    if tot + len(ln) > 220 and picked:
                        break
                    picked.append(ln)
                    tot += len(ln) + 1
                if picked and len(" ".join(picked)) >= 8:
                    text = " ".join(picked)
    if len(text) < 8:
        return -1, ""
    return target_idx, text[:320]


def _enrich_rag_query_from_cot(base_query: str, cot_text: str) -> str:
    """Append up to 3 novel high-signal entity terms from the active CoT uncertainty window (DRAGIN/SeaKR)."""
    if not base_query or not cot_text or len(base_query) > 140:
        return base_query
    win = re.sub(r"<\|[^|>]+?\|>", " ", cot_text[-520:])
    q_low = base_query.lower()
    extras: list[str] = []
    for qm in re.findall(r"['\"]([^'\"\n]{2,40})['\"]", win):
        qt = qm.strip()
        if len(qt) >= 2 and qt.lower() not in q_low and qt.lower() not in _RAG_COT_META_STOP and qt not in extras:
            extras.append(qt)
            if len(extras) >= 3:
                break
    if len(extras) < 3:
        for em in _RAG_COT_ENTITY_RE.findall(win):
            et = em.strip()
            el = et.lower()
            if len(et) < 2 or el in q_low or el in _RAG_COT_META_STOP or et in extras:
                continue
            extras.append(et)
            if len(extras) >= 3:
                break
    if not extras:
        return base_query
    return (base_query + " " + " ".join(extras))[:320]


def _resolve_rag_assist(body: dict, request: Request) -> dict | None:
    """Resolve effective hybrid RAG config from body, X-Hive-Rag header, or HIVE_LOCAL_RAG_DEFAULT env."""
    if body.get("rag_assist") is False:
        return None
    ra = body.get("rag_assist") if isinstance(body.get("rag_assist"), dict) else None
    req_hdrs = getattr(request, "headers", None)
    hdr_mode = ""
    if req_hdrs is not None:
        hdr_mode = (req_hdrs.get("x-hive-rag") or req_hdrs.get("X-Hive-Rag") or "").strip().lower()
    env_mode = os.environ.get("HIVE_LOCAL_RAG_DEFAULT", "off").strip().lower()
    rag_url = str(
        (ra.get("url") if ra else None) or os.environ.get("HIVE_LOCAL_RAG_URL") or "http://127.0.0.1:8095"
    ).strip()
    env_thr = float(_num(os.environ.get("HIVE_LOCAL_RAG_CONF_THRESHOLD"), 7.6))
    env_min = float(_num(os.environ.get("HIVE_LOCAL_RAG_MIN_SCORE"), 0.85))
    env_topk = max(1, min(10, int(_num(os.environ.get("HIVE_LOCAL_RAG_TOP_K"), 2))))
    env_timeout = max(0.1, min(10.0, float(_num(os.environ.get("HIVE_LOCAL_RAG_TIMEOUT_S"), 2.5))))

    if ra is not None:
        mode = str(ra.get("mode") or "").strip().lower()
        conf_thr = float(_num(ra.get("conf_threshold"), 0.0 if mode == "pre" else env_thr))
        if not mode:
            mode = "conf" if conf_thr > 0.0 else "pre"
        if mode in ("off", "none", "false", "0"):
            return None
        # Explicit body dict preserves caller's min_score (default 0.0 for explicit API callers unless set)
        min_score = float(_num(ra.get("min_score"), 0.0))
        top_k = max(1, min(10, int(_num(ra.get("top_k"), env_topk))))
        timeout = max(0.1, min(10.0, float(_num(ra.get("timeout"), env_timeout))))
        return {"mode": mode, "url": rag_url, "conf_threshold": conf_thr, "min_score": min_score, "top_k": top_k, "timeout": timeout, "explicit": True}

    mode = hdr_mode or env_mode
    if mode not in ("pre", "conf"):
        return None
    if not rag_url:
        return None
    # Guard warmups / tiny probes (e.g., max_tokens=1) from invoking retrieval
    mt = int(_num(body.get("max_tokens") or body.get("max_completion_tokens"), 0))
    if 0 < mt <= 4:
        return None
    # Use the same calibrated similarity gate (default 0.65) in both pre and conf modes so casual chat stays unpolluted
    min_score = env_min
    return {
        "mode": mode,
        "url": rag_url,
        "conf_threshold": env_thr if mode == "conf" else 0.0,
        "min_score": min_score,
        "top_k": env_topk,
        "timeout": env_timeout,
        "explicit": False,
    }


def _inject_static_rag_context(orig_msgs: list, last_user_idx: int, hits: list[dict]) -> list:
    """Place static local reference passages right before the last user turn (SWA-2048 recency window; preserves earlier KV prefix)."""
    ctx = "\n\n".join(
        f"[{h.get('source', 'ref')} | {h.get('title', '')}]\n{str(h.get('text') or '')[:900]}"
        for h in hits
    )
    header = (
        "[Static Local Reference Context — optional background reference; ignore if not directly relevant]\n"
        f"{ctx}"
    )
    aug_msgs = [dict(m) if isinstance(m, dict) else m for m in orig_msgs]
    cur = aug_msgs[last_user_idx].get("content")
    if isinstance(cur, list):
        aug_msgs[last_user_idx]["content"] = [{"type": "text", "text": header}] + list(cur)
    else:
        aug_msgs[last_user_idx]["content"] = f"{header}\n\n{str(cur or '')}"
    return aug_msgs


def _json_completion_to_sse(resp_obj: dict):
    """Wrap a non-streaming chat completion dict as a standard OpenAI SSE StreamingResponse."""
    ch = (resp_obj.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = msg.get("reasoning_content")
    finish = ch.get("finish_reason") or "stop"
    rid = resp_obj.get("id") or f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = resp_obj.get("created") or int(time.time())
    model = resp_obj.get("model") or ""

    async def _gen():
        head = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
        yield f"data: {json.dumps(head, ensure_ascii=False)}\n\n"
        if reasoning:
            rc = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                  "choices": [{"index": 0, "delta": {"reasoning_content": str(reasoning)}, "finish_reason": None}]}
            yield f"data: {json.dumps(rc, ensure_ascii=False)}\n\n"
        if content:
            cc = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                  "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]}
            yield f"data: {json.dumps(cc, ensure_ascii=False)}\n\n"
        tail = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
        if resp_obj.get("usage"):
            tail["usage"] = resp_obj["usage"]
        for extra_k in ("deepconf", "parallel_prose"):
            if resp_obj.get(extra_k):
                tail[extra_k] = resp_obj[extra_k]
        yield f"data: {json.dumps(tail, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(_gen(), media_type="text/event-stream")


def _parse_skeleton_sections(text: str, max_sections: int = 6) -> list[str]:
    """Extract clean numbered section headings from a Skeleton-of-Thought outline response."""
    raw = (text or "").strip()
    if not raw or raw.upper().startswith("SINGLE"):
        return []
    out: list[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        m = re.match(r"^(?:[-*]\s*)?(?:#{1,4}\s*)?(?:\d+[\.\)\:]\s*)(.+)$", s)
        if not m:
            continue
        title = m.group(1).strip().strip("*# ").strip()
        if len(title) >= 2 and title not in out:
            out.append(title)
            if len(out) >= max_sections:
                break
    return out


async def _run_parallel_prose_completion(body: dict, request: Request, pp_cfg: dict):
    """Opt-in Skeleton-of-Thought parallel prose generation (non-lossless structural parallelism).

    Stage 1 generates a short numbered outline (low effort); Stage 2 expands all sections concurrently
    in a single c=K GPU batch sharing the prompt prefix, converting idle c=1 TensorCore capacity into
    2x-3x faster wall-clock completion on long structured briefings, reports, and analyses.
    """
    t0 = time.perf_counter()
    want_stream = bool(body.get("stream"))
    max_sec = max(2, min(8, int(_num(pp_cfg.get("max_sections"), 5))))
    min_sec = max(2, min(max_sec, int(_num(pp_cfg.get("min_sections"), 3))))
    sec_effort = str(pp_cfg.get("section_effort") or body.get("reasoning_effort") or "low").strip().lower()
    sec_max_tok = max(128, min(2048, int(_num(pp_cfg.get("section_max_tokens"), 512))))
    base = {k: v for k, v in body.items() if k not in ("parallel_prose", "deepconf", "rag_assist", "stream")}
    msgs = list(base.get("messages") or [])
    if not msgs:
        return await chat(_SubRequest(base, request, getattr(request, "hive_endpoint", "/v1/chat/completions")))

    # Stage 1: Compact numbered skeleton outline
    skel_sys = (
        f"Produce ONLY a numbered outline of {min_sec} to {max_sec} independent, non-overlapping sections "
        "to answer the user's request thoroughly. Match the user's language exactly. "
        "Format each line strictly as `1. Section title` with no extra prose, intro, or outro. "
        "If the request is too short or simple to split into sections, reply with exactly `SINGLE`."
    )
    skel_msgs = [{"role": "system", "content": skel_sys}] + [m for m in msgs if m.get("role") != "system"]
    skel_body = dict(base, messages=skel_msgs, store=False, max_tokens=384, temperature=0.3, reasoning_effort="low")
    skel_res = await chat(_SubRequest(skel_body, request, getattr(request, "hive_endpoint", "/v1/chat/completions")))
    t1 = time.perf_counter()
    skel_text = ""
    if isinstance(skel_res, dict) and skel_res.get("choices"):
        skel_text = str(((skel_res["choices"][0] or {}).get("message") or {}).get("content") or "")
    sections = _parse_skeleton_sections(skel_text, max_sections=max_sec)

    if len(sections) < 2:
        # Graceful fallback to standard single-pass completion when not decomposable.
        fb = dict(base, stream=want_stream)
        return await chat(_SubRequest(fb, request, getattr(request, "hive_endpoint", "/v1/chat/completions")))

    outline_block = "\n".join(f"{i + 1}. {title}" for i, title in enumerate(sections))
    # Shared prefix across all K concurrent section workers so KV cache is computed once and reused via shared-prefix.
    shared_sys = (
        "You are writing one assigned section of a structured response concurrently with other sections. "
        "Match the user's language, tone, and formatting style. Write concise, concrete, high-signal prose "
        "for ONLY your assigned section without repeating the section heading or content belonging to other sections.\n\n"
        f"[Full Outline]\n{outline_block}"
    )
    orig_sys = [m for m in msgs if m.get("role") == "system"]
    non_sys = [m for m in msgs if m.get("role") != "system"]
    if orig_sys and isinstance(orig_sys[0].get("content"), str):
        merged_sys = orig_sys[0]["content"].rstrip() + "\n\n" + shared_sys
    else:
        merged_sys = shared_sys
    shared_prefix_msgs = [{"role": "system", "content": merged_sys}] + non_sys

    # Warm the shared prefix once when long so K parallel workers don't duplicate cold prefill.
    prefix_chars = sum(len(str(m.get("content") or "")) for m in shared_prefix_msgs)
    if prefix_chars >= 1200:
        warm_body = dict(base, messages=shared_prefix_msgs, store=False, max_tokens=1, temperature=0.0, reasoning_effort="low")
        await chat(_SubRequest(warm_body, request, getattr(request, "hive_endpoint", "/v1/chat/completions")))

    t_exp0 = time.perf_counter()

    async def _expand_one(idx: int, title: str) -> tuple[str, dict | None]:
        sec_msgs = list(shared_prefix_msgs) + [
            {"role": "user", "content": f"Write ONLY section {idx + 1}: {title}"}
        ]
        sb = dict(base, messages=sec_msgs, store=False, max_tokens=sec_max_tok, reasoning_effort=sec_effort)
        res = await chat(_SubRequest(sb, request, getattr(request, "hive_endpoint", "/v1/chat/completions")))
        if isinstance(res, dict) and res.get("choices"):
            txt = str(((res["choices"][0] or {}).get("message") or {}).get("content") or "").strip()
            # Strip duplicated heading if model repeated `## Title`
            first_nl = txt.find("\n")
            if first_nl > 0 and txt[:first_nl].strip().lstrip("# ").strip().lower() == title.lower():
                txt = txt[first_nl + 1:].strip()
            return txt, res
        return "", None

    expanded = await asyncio.gather(*(_expand_one(i, title) for i, title in enumerate(sections)))
    t2 = time.perf_counter()

    parts: list[str] = []
    tot_comp = int(((skel_res or {}).get("usage") or {}).get("completion_tokens") or 0) if isinstance(skel_res, dict) else 0
    tot_prompt = int(((skel_res or {}).get("usage") or {}).get("prompt_tokens") or 0) if isinstance(skel_res, dict) else 0
    sec_toks: list[int] = []
    for (title, (txt, res)) in zip(sections, expanded):
        if txt:
            parts.append(f"## {title}\n{txt}")
        ct = int(((res or {}).get("usage") or {}).get("completion_tokens") or 0) if isinstance(res, dict) else 0
        pt = int(((res or {}).get("usage") or {}).get("prompt_tokens") or 0) if isinstance(res, dict) else 0
        sec_toks.append(ct)
        tot_comp += ct
        tot_prompt += pt

    combined = "\n\n".join(parts).strip()
    total_ms = (t2 - t0) * 1000.0
    expand_ms = (t2 - t_exp0) * 1000.0
    eff_tps = (sum(sec_toks) / (expand_ms / 1000.0)) if expand_ms > 0.0 else 0.0
    e2e_tps = (sum(sec_toks) / (total_ms / 1000.0)) if total_ms > 0.0 else 0.0
    out = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": str(base.get("model") or ""),
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": combined},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": tot_prompt,
            "completion_tokens": tot_comp,
            "total_tokens": tot_prompt + tot_comp,
        },
        "parallel_prose": {
            "sections": len(sections),
            "titles": sections,
            "section_tokens": sec_toks,
            "skeleton_ms": round((t1 - t0) * 1000.0, 1),
            "expand_ms": round(expand_ms, 1),
            "total_ms": round(total_ms, 1),
            "expand_tok_s": round(eff_tps, 1),
            "e2e_tok_s": round(e2e_tps, 1),
        },
    }
    return _json_completion_to_sse(out) if want_stream else out


async def _run_deepconf_completion(body: dict, request: Request):
    """DeepConf parallel test-time scaling (vote / verify / synthesize) over batched ephemeral rollouts."""
    want_stream = bool(body.get("stream"))
    dc = body.get("deepconf") if isinstance(body.get("deepconf"), dict) else {}
    n = max(2, min(8, int(_num(dc.get("n"), 4))))
    mode = str(dc.get("mode") or "vote").strip().lower()
    if mode not in ("vote", "verify", "synthesize"):
        mode = "vote"
    conf_k = max(1, min(64, int(_num(dc.get("conf_k"), 20))))
    conf_win = max(16, min(4096, int(_num(dc.get("conf_window"), 256))))
    keep_top_pct = max(0.25, min(1.0, float(_num(dc.get("keep_top_pct"), 0.5))))
    early_stop_pct = max(0.0, min(0.5, float(_num(dc.get("early_stop_pct"), 0.15))))
    explicit_stop = float(_num(dc.get("conf_stop_threshold"), 0.0))
    min_tok = max(16, min(4096, int(_num(dc.get("conf_min_tokens"), 128))))
    warm_prefix = dc.get("warm_prefix", True) is not False
    base_seed = int(_num(body.get("seed"), 0)) or int(time.time() * 1000) % 1000000

    base = {k: v for k, v in body.items() if k not in ("deepconf", "rag_assist", "stream", "parallel_prose")}
    base["store"] = False  # ephemeral rollouts share the prefix cache without retaining N session slots
    base["conf_k"] = conf_k
    base["conf_window"] = conf_win
    base["conf_min_tokens"] = min_tok
    if float(_num(base.get("temperature"), 1.0)) <= 0.0:
        base["temperature"] = 0.8  # diversity across parallel rollouts

    # Warm shared prefix once on medium/long prompts so N concurrent ephemeral rollouts hit VRAM prefix cache
    # instead of duplicating cold prefill N times.
    prompt_chars = sum(len(str(m.get("content") or "")) for m in (base.get("messages") or []) if isinstance(m, dict))
    if warm_prefix and prompt_chars >= 1200:
        wp = dict(base, max_tokens=1, temperature=0.0)
        wp.pop("conf_stop_threshold", None)
        await chat(_SubRequest(wp, request, getattr(request, "hive_endpoint", "/v1/chat/completions")))

    async def _one(idx: int, stop_thr: float) -> dict | None:
        p = dict(base)
        p["seed"] = base_seed + idx * 9973
        if stop_thr > 0.0:
            p["conf_stop_threshold"] = stop_thr
        res = await chat(_SubRequest(p, request, getattr(request, "hive_endpoint", "/v1/chat/completions")))
        return res if isinstance(res, dict) and res.get("choices") else None

    # For n <= 4, fire all traces in one parallel batch (optimal wall-clock latency on c4).
    # For n >= 5 without explicit stop threshold, calibrate stop threshold on 2 warmup traces first.
    raw_results: list[dict | None] = []
    calibrated_thr = explicit_stop
    if n >= 5 and explicit_stop <= 0.0 and early_stop_pct > 0.0:
        warm = await asyncio.gather(*(_one(i, 0.0) for i in range(2)))
        raw_results.extend(warm)
        warm_scores = sorted(
            float(((r.get("hive") or {}).get("conf") or {}).get("min_group") or 0.0)
            for r in warm if r
        )
        if warm_scores:
            calibrated_thr = max(0.0, warm_scores[0] * (1.0 - early_stop_pct))
        rest = await asyncio.gather(*(_one(i, calibrated_thr) for i in range(2, n)))
        raw_results.extend(rest)
    else:
        raw_results = list(await asyncio.gather(*(_one(i, explicit_stop) for i in range(n))))

    traces: list[dict] = []
    for idx, r in enumerate(raw_results):
        if not r:
            continue
        ch = (r.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        cinfo = (r.get("hive") or {}).get("conf") or {}
        score = float(cinfo.get("min_group") or cinfo.get("mean") or 0.0)
        traces.append({
            "idx": idx,
            "resp": r,
            "content": str(msg.get("content") or "").strip(),
            "finish": str(ch.get("finish_reason") or ""),
            "stopped_early": bool(cinfo.get("stopped")) or ch.get("finish_reason") == "conf_stop",
            "min_group": score,
            "mean": float(cinfo.get("mean") or 0.0),
            "bottom10": float(cinfo.get("bottom10") or 0.0),
            "answer_key": _extract_vote_answer(str(msg.get("content") or "")),
            "completion_tokens": int((r.get("usage") or {}).get("completion_tokens") or 0),
        })

    if not traces:
        return JSONResponse({"error": {"message": "deepconf: all parallel rollouts failed", "type": "server_error"}}, status_code=502)

    completed = [t for t in traces if not t["stopped_early"] and t["content"]]
    pool = completed if completed else traces
    pool.sort(key=lambda t: (t["min_group"], t["bottom10"], t["mean"]), reverse=True)
    keep_n = max(1, int(math.ceil(len(pool) * keep_top_pct)))
    kept = pool[:keep_n]

    chosen = kept[0]["resp"]
    selected_idx = kept[0]["idx"]
    synth_used = False

    if mode == "vote":
        votes: dict[str, float] = {}
        best_for_key: dict[str, dict] = {}
        for t in kept:
            k = t["answer_key"]
            if not k:
                continue
            w = max(0.01, t["min_group"])
            votes[k] = votes.get(k, 0.0) + w
            if k not in best_for_key or t["min_group"] > best_for_key[k]["min_group"]:
                best_for_key[k] = t
        if votes:
            win_key = max(votes.items(), key=lambda kv: kv[1])[0]
            chosen = best_for_key[win_key]["resp"]
            selected_idx = best_for_key[win_key]["idx"]
    elif len(kept) >= 2:
        # Generative Self-Verifier / Synthesizer using the model's own judge strength
        top_cands = kept[:3]
        orig_q = ""
        for m in reversed(body.get("messages") or []):
            if isinstance(m, dict) and m.get("role") == "user":
                c = m.get("content")
                orig_q = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)[:2000]
                break
        cand_blocks = "\n\n".join(
            f"### Candidate {i + 1} (confidence={t['min_group']:.2f}):\n{t['content'][:4500]}"
            for i, t in enumerate(top_cands)
        )
        synth_prompt = (
            "You are a rigorous verifier and synthesizer. Compare the candidate solutions below for the original task, "
            "identify any subtle bugs, edge-case flaws, or factual errors, and produce the single most accurate, complete final answer "
            "following the exact output format required by the original task.\n\n"
            f"Original Task:\n{orig_q}\n\n{cand_blocks}"
        )
        sp = {k: v for k, v in base.items() if k not in ("messages", "conf_k", "conf_window", "conf_min_tokens", "conf_stop_threshold")}
        sp["messages"] = [{"role": "user", "content": synth_prompt}]
        sp["seed"] = base_seed + 77777
        sres = await chat(_SubRequest(sp, request, getattr(request, "hive_endpoint", "/v1/chat/completions")))
        if isinstance(sres, dict) and sres.get("choices"):
            chosen = sres
            synth_used = True

    out = dict(chosen)
    out["deepconf"] = {
        "n": n,
        "mode": mode,
        "kept": len(kept),
        "stopped_early": sum(1 for t in traces if t["stopped_early"]),
        "calibrated_threshold": round(calibrated_thr, 3),
        "selected_idx": selected_idx,
        "synthesized": synth_used,
        "total_rollout_tokens": sum(t["completion_tokens"] for t in traces),
        "traces": [
            {
                "idx": t["idx"],
                "min_group": round(t["min_group"], 3),
                "mean": round(t["mean"], 3),
                "stopped_early": t["stopped_early"],
                "tokens": t["completion_tokens"],
                "answer_key": t["answer_key"][:48],
            }
            for t in traces
        ],
    }
    return _json_completion_to_sse(out) if want_stream else out


async def _run_rag_assist_completion(body: dict, request: Request, rag_cfg: dict | None = None):
    """Non-streaming hybrid local RAG (C-5 pre-retrieval or C-6 confidence-triggered) with SWA-2048 recency placement."""
    cfg = rag_cfg or _resolve_rag_assist(body, request)
    base = {k: v for k, v in body.items() if k not in ("rag_assist", "stream")}
    base["rag_assist"] = False
    if not cfg:
        return await chat(_SubRequest(base, request, getattr(request, "hive_endpoint", "/v1/chat/completions")))

    rag_url = cfg["url"]
    conf_thr = cfg["conf_threshold"]
    min_score = cfg["min_score"]
    top_k = cfg["top_k"]
    timeout = cfg["timeout"]

    orig_msgs = list(body.get("messages") or [])
    last_user_idx, query = _extract_rag_query(orig_msgs)
    if last_user_idx < 0 or not query or (not cfg.get("explicit") and _should_skip_static_rag(query)):
        return await chat(_SubRequest(base, request, getattr(request, "hive_endpoint", "/v1/chat/completions")))

    first_res = None
    first_min_conf = None
    need_rag = cfg["mode"] == "pre" or conf_thr <= 0.0

    if not need_rag:
        p1 = dict(base, conf_k=20, conf_window=64, store=False)
        first_res = await chat(_SubRequest(p1, request, getattr(request, "hive_endpoint", "/v1/chat/completions")))
        if isinstance(first_res, dict) and first_res.get("choices"):
            msg1 = (first_res.get("choices") or [{}])[0].get("message") or {}
            # Do not interrupt or redo turns that already decided to call tools
            if msg1.get("tool_calls"):
                need_rag = False
            else:
                cinfo = (first_res.get("hive") or {}).get("conf") or {}
                first_min_conf = float(cinfo.get("min_group") or cinfo.get("mean") or 0.0)
                content1 = str(msg1.get("content") or "").strip()
                need_rag = (not content1) or (first_min_conf < conf_thr)
        else:
            need_rag = True

    if not need_rag:
        if isinstance(first_res, dict):
            out = dict(first_res)
            if cfg.get("explicit"):
                out["rag_assist"] = {"triggered": False, "first_min_conf": round(first_min_conf, 3) if first_min_conf is not None else None, "rag_ms": 0.0, "hits": 0}
            return out
        return await chat(_SubRequest(base, request, getattr(request, "hive_endpoint", "/v1/chat/completions")))

    loop = asyncio.get_running_loop()
    try:
        hits, rag_ms = await loop.run_in_executor(None, _local_rag_search_sync, rag_url, query, top_k, min_score, timeout)
    except Exception:
        hits, rag_ms = [], 0.0

    if not hits:
        if isinstance(first_res, dict):
            out = dict(first_res)
            if cfg.get("explicit"):
                out["rag_assist"] = {"triggered": False, "first_min_conf": round(first_min_conf, 3) if first_min_conf is not None else None, "rag_ms": round(rag_ms, 2), "hits": 0}
            return out
        return await chat(_SubRequest(base, request, getattr(request, "hive_endpoint", "/v1/chat/completions")))

    _ck_nonstream = "" if is_ephemeral_request(body, request) else conversation_key(body, request)
    if _ck_nonstream and 0 <= last_user_idx < len(orig_msgs):
        RAG_MEMO.record(_ck_nonstream, last_user_idx, orig_msgs[last_user_idx], hits)
    aug_msgs = _inject_static_rag_context(orig_msgs, last_user_idx, hits)
    p2 = dict(base, messages=aug_msgs)
    second_res = await chat(_SubRequest(p2, request, getattr(request, "hive_endpoint", "/v1/chat/completions")))
    if isinstance(second_res, dict):
        out = dict(second_res)
        out["rag_assist"] = {
            "mode": cfg["mode"],
            "triggered": True,
            "first_min_conf": round(first_min_conf, 3) if first_min_conf is not None else None,
            "rag_ms": round(rag_ms, 2),
            "hits": len(hits),
            "sources": [str(h.get("title") or "")[:80] for h in hits],
        }
        return out
    return second_res


@app.post("/v1/chat/completions")
async def chat(request: Request):
    t_recv = time.time() * 1000.0
    body, bad = await read_body(request)
    if bad is not None:
        return bad
    # Optional X-Hive-Effort header override (e.g., for CLI/Anthropic callers requesting xhigh)
    req_hdrs = getattr(request, "headers", None)
    if req_hdrs is not None:
        hdr_eff = (req_hdrs.get("x-hive-effort") or req_hdrs.get("X-Hive-Effort") or "").strip().lower()
        if hdr_eff and not body.get("reasoning_effort"):
            body = dict(body, reasoning_effort=hdr_eff)
    # Optional DeepConf parallel test-time scaling (B-3/B-4), Skeleton parallel prose, and hybrid local RAG
    if isinstance(body.get("deepconf"), dict):
        return await _run_deepconf_completion(body, request)
    pp_raw = body.get("parallel_prose")
    if pp_raw is None and req_hdrs is not None:
        hdr_pp = (req_hdrs.get("x-hive-parallel-prose") or req_hdrs.get("X-Hive-Parallel-Prose") or "").strip().lower()
        if hdr_pp in ("1", "true", "on", "yes"):
            pp_raw = {}
    if pp_raw is True or isinstance(pp_raw, dict):
        return await _run_parallel_prose_completion(body, request, pp_raw if isinstance(pp_raw, dict) else {})
    # Replay any previously injected static RAG passages on earlier user turns of this stateful conversation
    # (preserves 100% byte-identical KV prefixes across multi-round tool calls, follow-up user turns, and cache warmers).
    _early_ephemeral = is_ephemeral_request(body, request)
    _early_conv_key = "" if _early_ephemeral else conversation_key(body, request)
    if _early_conv_key and isinstance(body.get("messages"), list) and body.get("messages"):
        _cur_m = list(body["messages"])
        _cur_m, _replayed_rc = REASONING_MEMO.replay(_early_conv_key, _cur_m)
        _cur_m, _replayed_n = RAG_MEMO.replay(_early_conv_key, _cur_m)
        if _replayed_rc > 0 or _replayed_n > 0:
            body = dict(body, messages=_cur_m)

    rag_cfg = _resolve_rag_assist(body, request)
    rag_stream_conf: dict | None = None
    rag_pre_meta: dict | None = None
    rag_pre_fut = None
    rag_pre_u_idx = -1
    rag_pre_orig_msgs: list | None = None
    if rag_cfg is not None:
        if not body.get("stream"):
            return await _run_rag_assist_completion(body, request, rag_cfg)
        _cur_msgs = list(body.get("messages") or [])
        last_u_idx, rag_q = _extract_rag_query(_cur_msgs)
        _already_aug = 0 <= last_u_idx < len(_cur_msgs) and _msg_has_static_rag(_cur_msgs[last_u_idx])
        if _already_aug:
            rag_pre_meta = {"mode": rag_cfg["mode"], "triggered": False, "skipped": "memo_replayed"}
        elif last_u_idx >= 0 and rag_q and (rag_cfg.get("explicit") or not _should_skip_static_rag(rag_q)):
            if rag_cfg["mode"] == "pre":
                # Launch retrieval concurrently with CPU prompt rendering/tokenization so 0-hit turns pay 0.0 ms serial wait.
                rag_pre_u_idx = last_u_idx
                rag_pre_orig_msgs = _cur_msgs
                rag_pre_fut = asyncio.get_running_loop().run_in_executor(
                    None, _local_rag_search_sync, rag_cfg["url"], rag_q, rag_cfg["top_k"], rag_cfg["min_score"], rag_cfg["timeout"]
                )
            elif rag_cfg["mode"] == "conf" and rag_cfg["conf_threshold"] > 0.0:
                rag_stream_conf = dict(rag_cfg, last_user_idx=last_u_idx, query=rag_q)
        elif last_u_idx >= 0 and rag_q:
            rag_pre_meta = {
                "mode": "conf_stream" if rag_cfg["mode"] == "conf" else rag_cfg["mode"],
                "triggered": False,
                "skipped": "intent_gate",
            }
        else:
            rag_pre_meta = {
                "mode": "conf_stream" if rag_cfg["mode"] == "conf" else rag_cfg["mode"],
                "triggered": False,
                "skipped": "not_user_turn",
            }
    endpoint = getattr(request, "hive_endpoint", "/v1/chat/completions")
    messages = body.get("messages", [])
    # HIVE_CUT_LEAK_STRIP (off = unchanged): once here, so the prompt, boundary hints, the hint cache and read-ahead all see the same
    #   messages. The session key only reads messages up to the first user message, so it does not move.
    messages, cut_leaks = CUT_LEAKS.strip(messages)
    tools = body.get("tools")
    thinking_mode, effort = effort_from_request(body)
    try:
        prep_ms = {}  # request record "prep_ms": where the server's time before the engine goes (lock wait, chat template, tokenizer, boundary hints)
        ephemeral = is_ephemeral_request(body, request)
        conv_key = "" if ephemeral else conversation_key(body, request)
        _s_head = session_head(messages)
        session = ("eph-" + uuid.uuid4().hex[:12] if ephemeral
                   else hashlib.sha256(str(body['hive_session_id']).encode()).hexdigest()[:32]
                   if body.get('hive_session_id')
                   else hashlib.sha1(((conv_key or "") + "\x00" + _s_head).encode()).hexdigest()[:16])
        has_turns = any(m.get("role") == "assistant" for m in messages)
        # conversation identity for the record (MessageTrail): the client's conversation key hashed, so requests of one conversation can be
        #   followed when its session key changes (a new head or key); "head" = the hashed head the session key is derived from
        conv = (_short_hash("hive:" + str(body["hive_session_id"])) if body.get("hive_session_id")
                else _short_hash("key:" + conv_key) if conv_key else None)
        head = _short_hash(_s_head)
        diverge: dict = {"head": head, **({"conv": conv} if conv else {})}  # request record: divergence fields (TokenCache, MessageTrail)
        image_keys: list = []  # content keys of the images when MediaTokens prepared them (DaemonImages), else empty
        def prepare():
            t0 = time.perf_counter()
            with ENCODE_LOCK, _PrepFreezeScope():
                t1 = time.perf_counter()
                prompt, media = encode_prompt(messages, tools, thinking_mode, effort)
                t2 = time.perf_counter()
                # H5: boundary hints are computed only with HIVE_PREFIX_SHARE (same container env as hived — off = zero cost, no field)
                # A family whose daemon rewinds its live KV (families/<x>.REWINDS) ignores a conversation's later boundaries, so they are not
                #   computed: the probes re-render the history and grew with it (measured 2026-10-18, Gemma: 4.7 ms at 500 prompt tokens,
                #   61.5 ms at 3,000 — most of a 60-turn conversation's growing first-token time). First turns keep their system-block hint.
                rewinds = rewinding_family() and has_turns
                # On rewinding families with history, hived discards turn-end hints and only uses the fixed leading
                # boundary (HIVE_PREFIX_LEAD) for compaction/cold-warmup recovery, so probe only lead when needed.
                lead_only = rewinds and env_on("HIVE_PREFIX_LEAD") and not ephemeral
                # generation-suffix hints for every text request of a family that cannot rewind: a first turn without a conversation key is
                #   followed by a request of the same session too (the 2026-10-18 background job above — its second prompt continued at the
                #   end of the last message). A rewinding family continues such a request from its live state, so a first turn keeps only its
                #   system-block hint (measured 2026-10-19, Gemma 19b: the suffix hints left two snapshots per short first turn — 76 in 20
                #   minutes, the copies that stalled the engine 2.4 s on 10-18)
                # The hints' renders start before the tokenization (boundary_hints_start needs only the prompt): with HIVE_HINT_PARALLEL they
                #   run in the render pool while this thread tokenizes, and boundary_hints_finish collects them.
                # a request with images gets hints too when MediaTokens prepares it (token offsets that keep images whole)
                try:  # anything wrong in deciding takes the image path as before (a raise here would fail the request)
                    media_tok = bool(media) and MEDIATOK.usable()
                except Exception:  # noqa: BLE001
                    media_tok = False
                hint_job = (boundary_hints_start(messages, tools, thinking_mode, effort, prompt,
                                                 gen_cut=not rewinding_family(), lead_only=lead_only)
                            if env_on("HIVE_PREFIX_SHARE") and (not media or media_tok) and (not rewinds or lead_only) else None)
                t2h = time.perf_counter()
                spans = None
                try:
                    ends = None
                    if not media:  # text: ids and token end offsets from one tokenization, only the changed tail (TokenCache)
                        try:
                            ids, ends = TOKCACHE.tokenize(session, prompt)
                            images, blob = [], b""
                            with TOKCACHE.lock:
                                prev = TOKCACHE.last_diverge.pop(session, None)
                                prev_len = TOKCACHE.sent_len.get(session)
                            if prev:  # the previous request's ids as sent (more than its prompt tokens if it had images)
                                diverge.update(prev_prompt_tokens=prev_len if prev_len is not None else prev[0], diverge_at=prev[1])
                            diverge.update(prerender_match(session, prompt, ends))
                        except Exception:  # noqa: BLE001 — a tokenizer without offsets: the plain path below
                            ends = None
                            ids, images, blob = tokenize_with_images(prompt, media)
                    else:
                        r = None
                        if media_tok:  # images: the prompt through TokenCache, each placeholder expanded (MediaTokens)
                            try:
                                image_keys.clear()
                                r = MEDIATOK.prepare(session, prompt, media, image_keys)
                            except Exception:  # noqa: BLE001 — the image path below decides (and raises what it raises)
                                r = None
                                image_keys.clear()
                        with TOKCACHE.lock:
                            prev = TOKCACHE.last_diverge.pop(session, None)
                            prev_len = TOKCACHE.sent_len.get(session)
                        if r is not None:
                            ids, ends, images, blob, spans, pos = r
                            if prev:
                                diverge.update(prev_prompt_tokens=prev_len if prev_len is not None else prev[0],
                                               diverge_at=MediaTokens.sent_pos(prev[1], pos, spans))
                            diverge.update(prerender_match(session, prompt, ends))
                        else:
                            image_keys.clear()
                            ids, images, blob = tokenize_with_images(prompt, media)
                            if hint_job is not None:
                                render_probes_drop(hint_job[-1])
                                hint_job = None
                except BaseException:  # the renders handed out before must still be collected before the memfd closes
                    if hint_job is not None:
                        render_probes_drop(hint_job[-1])
                    raise
                t3 = time.perf_counter()
                hints = boundary_hints_finish(hint_job, ids, ends, spans) if hint_job is not None else []
                t4 = time.perf_counter()
                with TOKCACHE.lock:
                    if session in TOKCACHE.entries:  # kept as long as the conversation's token cache entry
                        TOKCACHE.sent_len[session] = len(ids)
                # divergence record (MessageTrail): which message changed; for image requests MediaTokens did not prepare, also the token fields as the daemon counts them
                diverge.update(MSGTRAIL.observe(session, conv, messages, ids if media and spans is None else None))
                h = _diverge_hint(hints, diverge.get("diverge_at"))
                if h is not None:
                    diverge["diverge_hint"] = h
            # hints = both halves (listing and handing out the renders before the tokenization, collecting them after it); tokenize alone
            prep_ms.update(lock=round((t1 - t0) * 1000, 1), template=round((t2 - t1) * 1000, 1), tokenize=round((t3 - t2h) * 1000, 1),
                           hints=round((t2h - t2 + t4 - t3) * 1000, 1))
            return ids, images, blob, hints
        t_prep = time.perf_counter()
        prep_ms["before"] = round(time.time() * 1000.0 - t_recv, 1)  # body read and parse, conversation key and head (before prepare)
        ids, images, blob, hints = await asyncio.to_thread(prepare)
        if rag_pre_fut is not None:
            _rag_err = None
            try:
                _hits, _rms = await rag_pre_fut
            except Exception as _e:
                _hits, _rms, _rag_err = [], 0.0, str(_e)[:120]
            if _hits and rag_pre_orig_msgs is not None:
                if _early_conv_key and 0 <= rag_pre_u_idx < len(rag_pre_orig_msgs):
                    RAG_MEMO.record(_early_conv_key, rag_pre_u_idx, rag_pre_orig_msgs[rag_pre_u_idx], _hits)
                aug_pre = _inject_static_rag_context(rag_pre_orig_msgs, rag_pre_u_idx, _hits)
                body = dict(body, messages=aug_pre)
                messages, cut_leaks = CUT_LEAKS.strip(aug_pre)
                ids, images, blob, hints = await asyncio.to_thread(prepare)
                rag_pre_meta = {
                    "mode": "pre",
                    "triggered": True,
                    "rag_ms": round(_rms, 2),
                    "hits": len(_hits),
                    "top_score": round(float(_hits[0].get("score") or 0.0), 4),
                }
            else:
                rag_pre_meta = {
                    "mode": "pre",
                    "triggered": False,
                    "rag_ms": round(_rms, 2),
                    "hits": 0,
                    **({"error": _rag_err} if _rag_err else {}),
                }
        lead_at = getattr(hints, "lead", 0)  # HintList.lead — read before any filtering below turns the hints into a plain list
        prep_ms["total"] = round((time.perf_counter() - t_prep) * 1000, 1)
    except Exception as e:
        if rag_pre_fut is not None and not rag_pre_fut.done():
            rag_pre_fut.cancel()
        log_request({"t_recv": t_recv, "t_done": time.time() * 1000.0, "endpoint": endpoint, "status": 400, "outcome": "bad_request", "error": str(e)[:300],
                     "stream": bool(body.get("stream")), "client": client_tags(request, body)})
        return JSONResponse(_err(str(e)[:300]), status_code=400)
    mc = await daemon_max_ctx()
    if mc and len(ids) + 1 > mc:  # 400 before the stream starts (same response for streaming requests)
        log_request({"t_recv": t_recv, "t_done": time.time() * 1000.0, "endpoint": endpoint, "status": 400, "outcome": "context_length_exceeded",
                     "prompt_tokens": len(ids), "max_ctx": mc, "stream": bool(body.get("stream")), "client": client_tags(request, body)})
        return JSONResponse(overflow_body(mc, len(ids)), status_code=400)
    # (session: computed before prepare — the token cache is keyed on it)
    # HIVE_PREFIX_ADAPTIVE (needs HIVE_PREFIX_SHARE hints): one extra boundary chunk only for conversations whose tail changes (TailChangeTracker)
    prefix_hashes = PrefixHashes(ids)  # shared by the three trackers below (each call runs in a thread, one after another)
    prefix_extra = ((await asyncio.to_thread(TAILS.observe, session, ids, hints, has_turns, prefix_hashes))
                    if hints and env_on("HIVE_PREFIX_ADAPTIVE") else False)
    # HIVE_PREFIX_FIRST_TURN (needs HIVE_PREFIX_SHARE hints): the first turn of a conversation (no assistant message yet) asks for one extra
    #   chunk too, so the daemon saves a shared snapshot at the end of the system/tools block — the next new conversation with the same
    #   system block resumes there instead of prefilling it again. With HIVE_PREFIX_EXTRA_CHUNKS=0 no such snapshot was ever taken
    #   (a cut at that boundary adds a chunk, so it is never "free"). The daemon skips the cut once that snapshot exists, so the extra
    #   chunk is paid only by the first conversation with a given system block; follow-up turns keep the global budget.
    #   HIVE_PREFIX_FIRST_TURN=seen: the same, but only when another conversation already sent this exact block (SeenPrefixes) — a block
    #   that never repeats (per-document dates, per-conversation memory) pays no cut.
    first_turn = os.environ.get("HIVE_PREFIX_FIRST_TURN", "")
    # HIVE_FIRST_TAIL (FirstTurnTails): this kind of request sends its prompt again with another last block — keep the deepest boundary below
    first_tail = ((await asyncio.to_thread(FIRST_TAILS.observe, session, client_kind(client_tags(request, body)), ids, hints, None, prefix_hashes))
                  if hints and env_on("HIVE_FIRST_TAIL") else False)
    seen_at = None
    if hints and not prefix_extra and env_on("HIVE_PREFIX_FIRST_TURN") and not any(m.get("role") == "assistant" for m in messages if isinstance(m, dict)):
        if first_turn != "seen":
            prefix_extra = True
        elif seen_at := await asyncio.to_thread(SEEN.observe, session, ids, hints, prefix_hashes):
            # the daemon spends the extra cut on the deepest boundary it gets — leave out the deeper ones nobody else sent (SeenPrefixes);
            #   a generation-suffix hint stays (a free cut)
            prefix_extra = True
            if not first_tail:
                hints = [h for h in hints if h <= seen_at or len(ids) - h <= GEN_TAIL_MAX]
    prefix_extra = prefix_extra or first_tail
    if conv_key and not ephemeral:  # session cache location: the conversation's session (the base one — the "~k" split below is per request, not the conversation's)
        _old_head_sid = CONV_SESSIONS.note(conv_key, session)
        if _old_head_sid:
            await _drop_superseded_head_sid(_old_head_sid)
    if INFLIGHT.get(session, 0) > 0:  # concurrent request in the same conversation (regenerate, two tabs, parallel bench) — separate session
        # B8: a per-request "~<uuid>" session would fill the daemon session pool and archived budget with single-use
        #   sessions and push real conversations out of the LRU. Use fixed per-conversation auxiliary slots (~1, ~2, ...,
        #   lowest free number) instead — the session count is bounded by peak concurrency, and repeated parallel patterns
        #   (bench repeats) reuse that slot's prefix. Avoiding pool occupancy entirely would need a daemon-side one-shot
        #   request field (not in the protocol).
        k = 1
        while INFLIGHT.get(f"{session}~{k}", 0) > 0:
            k += 1
        session = f"{session}~{k}"
    sampling = {
        # Unset = the full context: 0 lets the daemon use max_ctx - prompt
        "max_tokens": max(0, int(_num(body.get("max_tokens") or body.get("max_completion_tokens"), 0))) if abs(_num(body.get("max_tokens") or body.get("max_completion_tokens"), 0)) < 2 ** 62 else 0,
        # Normalize: null, bool, non-numeric and non-finite values become the default (a raw null would make hived's json value() throw -> request error)
        # unset fields: the family's model defaults when its adapter has them (Gemma: generation_config.json), else 1.0 / 0.95 / off
        #   (Qwen3.8-Flash-Next: the model card's values per mode — 2026-11-16 a client that sent temperature 1.0 · top_p 1.0 and no top_k
        #   got top_k 0, sampling the whole vocabulary: a 5,614-token report at 103K context fell apart into Arabic/Thai/Chinese fragments)
        "temperature": _num(body.get("temperature"), family_default("temperature", 1.0, thinking_mode)),
        "top_p": _num(body.get("top_p"), family_default("top_p", 0.95, thinking_mode)),
        "top_k": int(_num(body.get("top_k"), family_default("top_k", 0, thinking_mode))),
        "min_p": _num(body.get("min_p"), family_default("min_p", 0.0, thinking_mode)),
        # presence_penalty & frequency_penalty (OpenAI: −2..2, applied at every sampled row including verify rows)
        **({"presence_penalty": max(-2.0, min(2.0, float(pp)))} if FAMILY in ("qwen4_exp", "qwen4_moe", "muse_glimmer") and (pp := _num(body.get("presence_penalty"), family_default("presence_penalty", 0.0, thinking_mode))) else {}),
        **({"frequency_penalty": max(-2.0, min(2.0, float(fp)))} if FAMILY in ("qwen4_exp", "qwen4_moe", "muse_glimmer") and (fp := _num(body.get("frequency_penalty"), 0.0)) else {}),
        "seed": int(_num(body.get("seed"), 0)) if abs(_num(body.get("seed"), 0)) < 2 ** 62 else 0,
        # ignore_eos (benchmark harnesses measure throughput at a fixed output length): no stop token, run to max_tokens
        "stop_ids": [] if body.get("ignore_eos") else stop_ids(),
        **({"prefix_extra": 1} if prefix_extra else {}),
        # the conversation already has a turn: the daemon keeps a boundary snapshot on a long re-read (hived "history")
        **({"history": True} if hints and has_turns else {}),
        # HIVE_PREFIX_LEAD: the end of the fixed leading block (HintList.lead) — hived saves a kept snapshot there when this read passes it
        #   (for ephemeral workers, pass lead only when SEEN confirmed a repeated leading block; hived stores it in RAM LRU without disk pin)
        **({"lead": lead_at} if hints and lead_at and env_on("HIVE_PREFIX_LEAD") and (not ephemeral or (seen_at is not None and seen_at >= lead_at)) else {}),
        **({"ephemeral": True} if ephemeral else {}),
        **({"priority": prio} if (prio := request_priority(body, request)) else {}),
    }
    # Optional token logprobs and Meta DeepConf confidence tracking
    want_lp = bool(body.get("logprobs"))
    top_lp = int(_num(body.get("top_logprobs"), 0)) if body.get("top_logprobs") is not None else 0
    top_lp = max(0, min(20, top_lp))
    conf_k = int(_num(body.get("conf_k"), 0)) if body.get("conf_k") is not None else 0
    conf_win = int(_num(body.get("conf_window"), 0)) if body.get("conf_window") is not None else 0
    conf_stop = float(_num(body.get("conf_stop_threshold"), 0.0)) if body.get("conf_stop_threshold") is not None else 0.0
    conf_min_tok = int(_num(body.get("conf_min_tokens"), 0)) if body.get("conf_min_tokens") is not None else 0
    if want_lp or top_lp > 0 or conf_k > 0 or conf_stop > 0.0 or rag_stream_conf is not None:
        if want_lp or rag_stream_conf is not None:
            sampling["logprobs"] = True
        if top_lp > 0:
            sampling["top_logprobs"] = top_lp
        sampling["conf_k"] = max(1, min(64, conf_k if conf_k > 0 else 20))
        if conf_win > 0:
            sampling["conf_window"] = max(1, min(4096, conf_win))
        elif rag_stream_conf is not None:
            sampling["conf_window"] = 64
        if conf_stop > 0.0:
            sampling["conf_stop_threshold"] = conf_stop
        if conf_min_tok > 0:
            sampling["conf_min_tokens"] = max(1, min(8192, conf_min_tok))
    think_cap = think_cap_from_request(body) if thinking_mode == "thinking" else None
    if think_cap is None and thinking_mode == "thinking" and ephemeral:
        _eph_cap = os.environ.get("HIVE_EPH_THINK_CAP", "").strip()
        if _eph_cap.isdigit() and int(_eph_cap) > 0:
            think_cap = int(_eph_cap)
    if think_cap is not None:
        t_start, t_end = think_token_ids()
        if t_end is None:
            think_cap = None  # the tokenizer has no single </think> token — feature off (absorbed)
        else:
            sampling.update({"think_cap": think_cap, "think_end_id": t_end, "think_open": think_open_at_end(ids, t_start),
                             **({"think_start_id": t_start} if t_start is not None else {}),
                             **({"think_exit_ids": ex} if (ex := think_exit_ids()) else {})})
    if think_cap is None and thinking_mode == "thinking":
        # No cap: still name the thinking span, so the daemon counts its tokens (done.think_tokens — nothing is forced). The request log
        #   can then tell a long answer from thinking that never closed.
        t_start, t_end = think_token_ids()
        if t_end is not None:
            sampling.update({"think_count": True, "think_end_id": t_end, "think_open": think_open_at_end(ids, t_start),
                             **({"think_start_id": t_start} if t_start is not None else {})})
    hanja_mode = hanja_filter_mode(body, getattr(request, "headers", None))
    if hanja_mode[0] == "on":
        t_start, t_end = think_token_ids()
        g_span = glimmer_mask_span_fields() if (t_end is None and FAMILY == "muse_glimmer") else {}
        kw_h = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
        ctx_off = _flag(body.get("hanja_context", kw_h.get("hanja_context"))) is False   # "hanja_context": false = the unconditional list only
        sampling.update({"token_mask": True, **({"mask_penalty": hanja_mode[1]} if math.isfinite(hanja_mode[1]) else {}),
                         **({"mask_context": False} if ctx_off else {}), **({"mask_foreign_start": True} if hanja_foreign_start(messages) else {}),
                         **({"mask_kor_prompt": True} if hanja_korean_prompt(messages) else {}),
                         **({"mask_think_end": t_end, "mask_in_think": think_open_at_end(ids, t_start)} if t_end is not None else {}),
                         **({"mask_think_start": t_start} if t_start is not None else {}),
                         **g_span})
    allowed_names = allowed_tool_names(body, tools, messages)
    tool_mask = tool_mask_for(allowed_names, ids)
    if tool_mask is not None:
        sampling["tool_mask"] = tool_mask
    json_mask = json_mask_for(body, ids, sampling.get("stop_ids") or [])
    if json_mask is not None:
        sampling["json_mask"] = json_mask
    rid = "chatcmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())
    if STAGE_STATUS:  # GET /v1/hive/requests/{rid} (stage_status) — the daemon adds its "admitted" line only to requests that ask
        stage_open(rid, len(ids), conv_key or session, ahead=sum(INFLIGHT.values()) >= STAGE_SEATS)
        sampling["stages"] = True
    stream = bool(body.get("stream"))
    # Reserve before yielding the response; two streams may be created before either
    # body iterator starts. The daemon still validates the exact token/image prefix.
    INFLIGHT[session] = INFLIGHT.get(session, 0) + 1
    released = False
    def _release():
        nonlocal released
        if not released:
            released = True
            # 2026-11-11: a stream response closed before its body was ever read (the client left between the handler's return
            #   and the first chunk) never runs the generator's cleanup, so its STAGES entry had no end time and stage_open never
            #   removed it — one entry per such request for the life of the process. The entry's visible fields are left as they
            #   are; it only becomes removable STAGE_KEEP_S from now (tools/test_server_cpu.py test_unread_stream_entry_is_removed).
            st = STAGES.get(rid) if STAGE_STATUS else None
            if st is not None:
                st.setdefault("_ended", time.time())
            remaining = INFLIGHT.get(session, 1) - 1
            if remaining: INFLIGHT[session] = remaining
            else: INFLIGHT.pop(session, None)
            if ephemeral:
                _cleanup_server_session_state([session])
            else:
                base_sid = session.split("~", 1)[0]
                if base_sid in _DEFERRED_SUPERSEDED_SIDS and INFLIGHT.get(base_sid, 0) == 0 and not any(v > 0 and k.startswith(base_sid + "~") for k, v in INFLIGHT.items()):
                    _DEFERRED_SUPERSEDED_SIDS.discard(base_sid)
                    try:
                        asyncio.get_running_loop().create_task(_drop_superseded_head_sid(base_sid))
                    except RuntimeError:
                        pass
    # D5: on a non-terminal end (disconnect, exception), releasing the reservation before sending cancel opens a gap in
    #   which a new request of the same conversation takes the same session and the late cancel kills it (the daemon
    #   cancel flags the session's latest request — hived.cpp op=="cancel"; reproduced with a fake daemon).
    #   So cancel is sent first (until the daemon ack, in one thread, once even if several paths call it) and the
    #   reservation is released in its completion callback. The callback still releases if an await is cancelled during
    #   ASGI cleanup, so the reservation can never leak.
    loop = asyncio.get_running_loop()
    daemon_rid = uuid.uuid4().hex  # D5: even if cancel is delayed by its 2 s timeout, it cannot hit the next request on the same session
    cancel_fut = None
    def send_cancel():
        nonlocal cancel_fut
        if cancel_fut is None:
            cancel_fut = loop.run_in_executor(None, DAEMON.cancel, session, daemon_rid)
            cancel_fut.add_done_callback(lambda _f: _release())
        return cancel_fut
    def release_session():
        if cancel_fut is not None and not cancel_fut.done():
            return  # the cancel completion callback releases it
        _release()
    async def wait_cancel():
        # Daemon.cancel has a 2 s connect/send/recv timeout — wait at most 2.5 s here; past that the callback releases the reservation
        with suppress(asyncio.CancelledError, asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(cancel_fut), 2.5)

    req_rec = {"t_recv": t_recv, "t_first": None, "endpoint": endpoint, "stream": stream, "max_tokens": sampling["max_tokens"], "session": session,
               "rid": rid, "daemon_rid": daemon_rid, "prompt_tokens": len(ids), "client": client_tags(request, body), "outcome": "closed", "done": None,
               "prep_ms": prep_ms, **({"priority": sampling["priority"]} if "priority" in sampling else {}), **diverge,
               **({"images": len(images), "image_bytes": len(blob)} if images else {}),
               # record thinking mode and effort so it can be checked whether the requested effort actually arrived
               "thinking_mode": thinking_mode, "effort": effort,
               # assistant turns of the history that arrived with their reasoning (reasoning_content, or Anthropic thinking blocks)
               **({"hist_reasoning": hr} if (hr := sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "assistant"
                                                       and (m.get("reasoning_content") or m.get("reasoning")))) else {}),
               # thinking cap as received (null if none) — whether it was forced is done.think_forced (daemon), also lifted to the top level below
               "think_cap": think_cap,
               # requested mode — whether the daemon actually served the filter is done.token_mask, lifted to "hanja_filter_served" where the
               #   done message is read (a request asking for the filter on a daemon without its family token mask is served unfiltered; 2026-10-31 review)
               **({"hanja_filter": f"on:{hanja_mode[1]:g}"} if hanja_mode[0] == "on" else {}),
               **({"prefix_extra": 1} if prefix_extra else {}),
               # allowed tool names: how many apply · mask_applied = the daemon constrained a tool-name span · allowed_violation = a returned call outside the list
               **({"allowed_tools_n": len(allowed_names), "mask_applied": False, "allowed_violation": False} if allowed_names else {}),
               **({"cut_leaks_stripped": cut_leaks} if cut_leaks else {}),
               **({"rag_assist": rag_pre_meta} if rag_pre_meta else {})}  # HIVE_CUT_LEAK_STRIP: preambles rendered empty in this prompt

    def note_allowed(called: list):
        """allowed_violation of the request record: a call that came back outside the list (no reject, no resample: the client decides)."""
        if allowed_names and any(n not in allowed_names and not any(a.endswith("::" + str(n)) for a in allowed_names) for n in called):
            req_rec["allowed_violation"] = True

    def note_cut_leak(content: str, has_tools: bool):
        """HIVE_CUT_LEAK_STRIP: the cap cut this response and it calls a tool — remember its content when it is a leaked preamble."""
        if has_tools and req_rec.get("think_forced") and CUT_LEAKS.note(content):
            req_rec["cut_leak_noted"] = True

    async def retry_tool_block(gen_ids: list, gen_cum: list, gen_raw: str, cut: int) -> dict:
        """The response's DSML block did not parse (broken_tool_block): continue from the end of the content before it, up to
        tool_retry_attempts() times, inside this request's session reservation and with its rid (a client cancel reaches the retry).
        Returns {"at": offset in the generated text from which "text" replaces it}: the new tail, or "" (block dropped) when every
        attempt failed. A DeepSeek daemon cannot rewind its live state, so each attempt re-reads from the nearest boundary snapshot."""
        k = tool_retry_cut(gen_cum, cut, gen_raw)
        kept = gen_cum[k - 1] if k else 0
        new_ids = ids + gen_ids[:k]
        base = {key: v for key, v in sampling.items()
                if not key.startswith("think_") and key not in ("stages", "history", "prefix_extra", "tool_mask", "json_mask")}
        if "mask_in_think" in base:
            base["mask_in_think"] = False  # the kept text ends after </think>
        if base.get("max_tokens"):
            base["max_tokens"] = max(1, base["max_tokens"] - k)
        tm = tool_mask_for(allowed_names, new_ids)
        if tm is not None:
            base["tool_mask"] = tm
        stops = set(sampling["stop_ids"])
        tries = req_rec.setdefault("tool_retry", [])
        for attempt in range(tool_retry_attempts()):
            s2 = dict(base)
            if s2.get("seed"):
                s2["seed"] = s2["seed"] + attempt + 1
            d2, text, end = Detok(), "", None
            t0 = time.time()
            try:
                async with aclosing(DAEMON.generate(session, new_ids, [], b"", rid=daemon_rid, **s2)) as src:
                    async for m in src:
                        if "id" in m:
                            if m["id"] not in stops:
                                text += d2.push(m["id"])
                        elif m.get("done") or m.get("error"):
                            end = m
                            break
            except (OSError, ValueError, RuntimeError) as e:
                end = {"error": str(e)[:200]}
            full = gen_raw[:kept] + text
            ok = bool(end and end.get("done") and end.get("finish") == "stop") and broken_tool_block(full, thinking_mode, tools) is None
            tries.append({"kept": k, "n": (end or {}).get("n"), "finish": (end or {}).get("finish"), "ok": ok,
                          "cached_prefix": (end or {}).get("cached_prefix"), "ms": round((time.time() - t0) * 1000, 1),
                          **({"error": str(end["error"])[:200]} if end and end.get("error") else {})})
            if ok:
                req_rec["tool_retry_ok"] = True
                # the content up to `cut` is already out (streams): the new tail replaces only what follows it
                return {"at": cut, "text": full[cut:]} if full[:cut] == gen_raw[:cut] else {"at": kept, "text": text}
            if not end or not end.get("done") or end.get("finish") == "cancel":
                break  # cancelled or failed: no further attempt
        req_rec["tool_retry_ok"] = False
        return {"at": cut, "text": ""}

    async def daemon_source():
        """DAEMON.generate — with images MediaTokens prepared, those hived already has go without their bytes (DaemonImages), and once more
        with every image's bytes if hived answers "images missing"."""
        extra = {"boundaries": hints} if hints else {}
        if not (images and len(image_keys) == len(images) and DaemonImages.enabled()):
            async with aclosing(DAEMON.generate(session, ids, images, blob, rid=daemon_rid, **extra, **sampling)) as src:
                async for m in src:
                    yield m
            return
        metas, payload, held = DAEMON_IMAGES.plan(images, blob, image_keys, diverge.get("diverge_at"))
        if held:
            req_rec.update(images_held=held, image_bytes=len(payload))
        while True:
            missing = accepted = False
            async with aclosing(DAEMON.generate(session, ids, metas, payload, rid=daemon_rid, **extra, **sampling)) as src:
                async for m in src:
                    if not accepted:
                        if held and m.get("error") == "images missing":
                            missing = True
                            break
                        if not m.get("error"):
                            DAEMON_IMAGES.learn(image_keys)
                        accepted = True
                    yield m
            if not missing:
                return
            DAEMON_IMAGES.forget()  # it does not have them (a restart) or needs them: send everything; learn again from the answer
            DAEMON_IMAGES.resent += 1
            metas, payload, held = [{**m, "key": k} for m, k in zip(images, image_keys)], blob, 0
            req_rec.update(images_resent=True, image_bytes=len(blob))

    # Families whose model emits dedicated single-token think start/end markers (e.g. Mistral 5 [THINK]/[\/THINK] ids 34/35):
    #   track thinking spans by token ID rather than leading string match so mid-stream or delayed [THINK] blocks always route
    #   to reasoning_content while literal "[THINK]" / "[/THINK]" text inside answers stays untouched.
    _tok_think_start, _tok_think_end = think_token_ids() if adapter_family() else (None, None)
    tok_think = bool(
        adapter_family()
        and getattr(ENC, "THINK_OPENED_BY_MODEL", False)
        and getattr(ENC, "OPEN_HEADER_RE", None) is None
        and _tok_think_start is not None
        and _tok_think_end is not None
    )

    async def run():
        det = Detok()
        stage_text = StageText(thinking_mode == "thinking") if STAGE_STATUS else None
        stop_ids = set(sampling["stop_ids"])
        stop_text = VisibleStop(body.get('stop'), thinking_mode == "thinking", tok_think=tok_think)  # D12: content only
        terminal = False
        generated = 0
        gen_ids: list = []   # generated ids without stop ids, the raw text they decode to, its length after each (broken tool block retry)
        gen_cum: list = []
        gen_raw = ""
        monitor_stop = asyncio.Event()
        async def watch_disconnect():
            # Measured (2 in ~60 requests): when monitor.cancel() at the end of a response lands inside the anyio CancelScope
            #   of Starlette's is_disconnected(), the cancellation is swallowed as a scope cancel, this loop never stops, and
            #   an unbounded `await monitor` would block forever so the last stream chunk is never sent (daemon done, client
            #   waiting in read_chunked — seen with py-spy). So the loop checks its own stop flag and the waiter is bounded.
            while not monitor_stop.is_set():
                if await request.is_disconnected():
                    await asyncio.shield(send_cancel())
                    return
                await asyncio.sleep(.1)
        # Watch streaming requests too — relying on Starlette's version-specific behaviour (listen_for_disconnect for ASGI
        #   spec < 2.4) fails on 2.4+, where a disconnect is only noticed when a send fails, so no cancel went out during
        #   long quiet stretches (prefill, held tool/stop/think-tag text). Cancel is sent once via send_cancel.
        monitor = (asyncio.create_task(watch_disconnect())
                   if hasattr(request, 'is_disconnected') else None)
        try:
            req_rec["t_send"] = time.time() * 1000.0  # with t_admit (the daemon's admitted line): where the time before the prefill goes
            async with aclosing(daemon_source()) as source:
                async for msg in source:
                    if "id" in msg:
                        if req_rec["t_first"] is None:
                            req_rec["t_first"] = time.time() * 1000.0
                        generated += 1
                        if msg["id"] in stop_ids:
                            continue
                        raw = det.push(msg["id"])
                        gen_ids.append(msg["id"])
                        gen_raw += raw
                        gen_cum.append(len(gen_raw))
                        if "lp" in msg:
                            lp_entry = {
                                "token": raw,
                                "logprob": float(msg["lp"]),
                                "bytes": list(raw.encode("utf-8")),
                            }
                            if "c" in msg:
                                lp_entry["conf"] = float(msg["c"])
                            if isinstance(msg.get("tlp"), list):
                                top_entries = []
                                for tid, tlp in msg["tlp"]:
                                    try:
                                        ttxt = TOK.decode([int(tid)], skip_special_tokens=False)
                                    except Exception:
                                        ttxt = ""
                                    top_entries.append({"token": ttxt, "logprob": float(tlp), "bytes": list(ttxt.encode("utf-8"))})
                                lp_entry["top_logprobs"] = top_entries
                            yield ("logprob", lp_entry)
                        if stage_text is not None and (stage_text.feed(raw) or generated == 1):  # the first id ends the prefill stage
                            stage_update(rid, stage=stage_text.stage, **({"tool_name": stage_text.tool} if stage_text.tool else {}))
                        if tok_think and msg["id"] == _tok_think_start:
                            pre = stop_text.enter_think()
                            if pre:
                                yield ("delta", pre)
                            if stop_text.stopped:
                                terminal = True
                                req_rec["outcome"] = "stop_sequence"
                                await asyncio.shield(send_cancel())
                                yield ('done', {'done': True, 'n': generated, 'finish': 'stop', 'stop_sequence': stop_text.matched})
                                break
                            yield ("think_open", raw)
                            continue
                        if tok_think and msg["id"] == _tok_think_end:
                            pre = stop_text.exit_think()
                            if pre:
                                yield ("delta", pre)
                            yield ("think_close", raw)
                            continue
                        piece = stop_text.push(raw)
                        if piece: yield ("delta", piece)
                        if stop_text.stopped:
                            terminal = True
                            req_rec["outcome"] = "stop_sequence"
                            await asyncio.shield(send_cancel())
                            yield ('done', {'done': True, 'n': generated, 'finish': 'stop', 'stop_sequence': stop_text.matched})
                            break
                    elif "admitted" in msg or "progress" in msg:  # sent with "stages" (admitted) / after each prefill chunk (progress)
                        if "admitted" in msg:
                            req_rec["t_admit"] = time.time() * 1000.0
                        if STAGE_STATUS:
                            if "admitted" in msg:
                                stage_prefill(rid, 0, total=max(0, int(msg.get("total") or 0) - int(msg.get("cached") or 0)), cached=int(msg.get("cached") or 0))
                            elif STAGES.get(rid, {}).get("stage") == "prefill":
                                stage_prefill(rid, max(0, int(msg.get("progress") or 0) - int(STAGES[rid].get("cached_tokens") or 0)),
                                              partial=bool(msg.get("partial")))
                        continue
                    elif msg.get("done"):
                        terminal = True
                        req_rec["done"] = msg
                        req_rec["outcome"] = "cancelled" if msg.get("finish") == "cancel" else "done"
                        if "think_forced" in msg:  # only requests with a thinking cap (the daemon sends it only then) — also at the record's top level for aggregation
                            req_rec["think_forced"] = bool(msg["think_forced"])
                            req_rec["think_tokens"] = msg.get("think_tokens")
                        if "allowed_tools_n" in req_rec:  # daemon's count of rows sampled through the tool-name constraint (absent: served unconstrained)
                            req_rec["mask_applied"] = bool((msg.get("tool_mask") or {}).get("rows"))
                        if "hanja_filter" in req_rec:  # answer-span filter: served only when the daemon has a token list (done.token_mask) — else unfiltered
                            req_rec["hanja_filter_served"] = bool(msg.get("token_mask"))
                        fix = None
                        if (msg.get("finish") == "stop" and not images and not body.get("stop") and tool_retry_attempts()
                                and (cut := broken_tool_block(gen_raw, thinking_mode, tools)) is not None):
                            fix = await retry_tool_block(gen_ids, gen_cum, gen_raw, cut)
                        tail = stop_text.finish()
                        if tail: yield ('delta', tail)
                        if fix is not None:
                            yield ("retool", fix)
                        if msg.get("finish") == "cancel":
                            # D13: a daemon cancel must not be reported as length (= max_tokens reached) — a cut answer would look
                            #   like a normal truncation. OpenAI has no cancel finish reason. If the client disconnected this never
                            #   arrives anyway; if it is still connected (external cancel), state honestly that the answer is
                            #   incomplete = an error (non-stream: 502 + partial_content; stream: error event).
                            yield ("error", "generation cancelled by the engine")
                        else:
                            yield ("done", msg)
                        break
                    elif msg.get("error"):
                        terminal = True
                        req_rec["outcome"] = "error"
                        req_rec["error"] = str(msg["error"])[:300]
                        if msg["error"] == "context overflow" and isinstance(msg.get("max_ctx"), int):  # missed by the pre-check (e.g. daemon config changed)
                            req_rec["outcome"] = "context_length_exceeded"
                            ob = overflow_body(msg["max_ctx"], int(msg.get("prompt_tokens") or len(ids)))
                            yield ("overflow", ob) if not stream else ("error", ob["error"]["message"])
                            break
                        yield ("error", msg["error"])
                        break
            if not terminal:
                req_rec["outcome"] = "error"
                req_rec["error"] = "daemon ended before completion"
                yield ('error', 'daemon ended before completion')
        except (OSError, ValueError, RuntimeError) as e:
            req_rec["outcome"] = "error"
            req_rec["error"] = str(e)[:300]
            yield ('error', str(e))
        finally:
            if STAGE_STATUS:
                stage_update(rid, stage="done" if req_rec["outcome"] in ("done", "stop_sequence", "rag_retry") else "error", ended=True)
            # HTTP status: streams are always 200 (errors are in-stream error events); non-stream: done/stop 200, error/cancel 502, closed midway (client disconnect) 499
            req_rec["t_done"] = time.time() * 1000.0
            req_rec["status"] = 200 if stream else {"done": 200, "stop_sequence": 200, "closed": 499, "context_length_exceeded": 400}.get(req_rec["outcome"], 502)
            if not req_rec.get("_defer_log"):  # streams log once at the very end of sse() (after the tool-call comparison)
                log_request(req_rec)
            try:
                if monitor:
                    monitor_stop.set()
                    monitor.cancel()
                    with suppress(asyncio.CancelledError): await asyncio.wait({monitor}, timeout=1.0)
                if not terminal: send_cancel()  # D5: cancel first, release afterwards (callback)
                if cancel_fut is not None: await wait_cancel()
            finally:
                release_session()

    async def complete_once():
        text_parts, think_parts, body_parts, lp_content, done = [], [], [], [], {}
        in_tok_think = False
        async with aclosing(run()) as source:
            async for kind, val in source:
                if hasattr(request, 'is_disconnected') and await request.is_disconnected():
                    return JSONResponse({'error': {'message': 'client disconnected'}}, status_code=499)
                if kind == "logprob":
                    lp_content.append(val)
                elif kind == "delta":
                    text_parts.append(val)
                    if tok_think:
                        (think_parts if in_tok_think else body_parts).append(val)
                elif kind == "think_open":
                    text_parts.append(val)
                    if think_parts and not think_parts[-1].endswith("\n"):
                        think_parts.append("\n")
                    in_tok_think = True
                elif kind == "think_close":
                    text_parts.append(val)
                    in_tok_think = False
                elif kind == "retool":  # broken tool block: the text from val["at"] on is replaced (retry_tool_block)
                    text_parts = ["".join(text_parts)[:val["at"]] + val["text"]]
                elif kind == "done":
                    done = val
                elif kind == "overflow":
                    return JSONResponse(val, status_code=400)
                elif kind == "error":
                    return JSONResponse({"error": {"message": val, "type": "server_error"}, 'partial_content': ''.join(text_parts)}, status_code=502)
        text = strip_eos("".join(text_parts))
        if tok_think:
            reasoning = strip_eos("".join(think_parts)).strip()
            body_text = strip_eos("".join(body_parts))
            tool_marker = getattr(ENC, "TOOL_START", "")
            k = body_text.find(tool_marker) if tool_marker else -1
            content, tool_part = (body_text, "") if k < 0 else (body_text[:k], body_text[k:])
            parsed = {"content": content.strip()}
            if reasoning:
                parsed["reasoning_content"] = reasoning
            if tool_part and hasattr(ENC, "parse_tool_calls"):
                calls = ENC.parse_tool_calls(tool_part, tools)
                if calls:
                    parsed["tool_calls"] = calls
        else:
            try:
                parsed = parse_completion(text + TOK.eos_token if done.get("finish") == "stop" else text, thinking_mode, tools)
            except Exception:
                # If the reference parser rejects the text (e.g. cut at max_tokens): thinking mode without </think> = all thinking; with it, split before/after
                if thinking_mode == "thinking":
                    j, end = _find_think_end(text)
                    parsed = {"reasoning_content": text, "content": ""} if j < 0 else {"reasoning_content": text[:j], "content": text[end:]}
                else:
                    parsed = {"content": text}
                # 2026-11-11: content that writes DSML itself and then a real tool block — the reference parser rejects the whole text
                #   (the notation in the content), so the block went out as text. The block is read on its own (as the stream does).
                if done.get("finish") == "stop" and tools and not adapter_family() and "content" in parsed and (thinking_mode != "thinking" or j >= 0):
                    base = len(text) - len(parsed["content"])
                    p = tool_block_head(text, base)
                    calls = tool_block_calls(text, p, tools) if p is not None else None
                    if calls:
                        parsed = {**parsed, "content": text[base:p].rstrip("\n"), "tool_calls": calls}
        message = {"role": "assistant", "content": parsed.get("content") or ""}
        note_cut_leak(message["content"], bool(parsed.get("tool_calls")))
        if not ephemeral and done.get("finish") == "stop" and not parsed.get("tool_calls"):
            if conv_key:
                REASONING_MEMO.record_raw_completion(conv_key, text)
            schedule_prerender(messages, tools, thinking_mode, effort, session, text, prerender_client(request))  # HIVE_TURN_PRERENDER (off = nothing)
        if parsed.get("reasoning_content"):
            message["reasoning_content"] = parsed["reasoning_content"]
        if parsed.get("tool_calls"):
            message["tool_calls"] = openai_tool_calls(parsed["tool_calls"])
            note_allowed([c["function"]["name"] for c in message["tool_calls"]])
            bad = invalid_tool_args([(c["function"]["name"], c["function"]["arguments"]) for c in message["tool_calls"]])
            if bad:
                req_rec["tool_args_invalid"] = bad
        return {
            "id": rid, "object": "chat.completion", "created": created, "model": "hive",
            **({"hanja_filter_served": bool(done.get("token_mask"))} if hanja_mode[0] == "on" else {}),
            "choices": [{"index": 0, "message": message,
                         **({"logprobs": {"content": lp_content}} if lp_content else {}),
                         "finish_reason": "tool_calls" if message.get("tool_calls") else ("stop" if done.get("finish") == "stop" else ("conf_stop" if done.get("finish") == "conf_stop" else "length")),
                         # D11: the matched stop string (vLLM's choices[].stop_reason convention) — only when one matched (default response shape unchanged)
                         **({"stop_reason": done["stop_sequence"]} if done.get("stop_sequence") else {})}],
            "usage": openai_usage(len(ids), done),
            "hive": {k: done.get(k) for k in ("prefill_ms", "decode_ms", "cached_prefix", "decode_hit", "decode_cpu", "decode_dma_rows", "cpu_wait_ms", "cpu_span_ms", "timing_scope", "batch_rows", "mtp_steps", "mtp_drafted", "mtp_accepted", "restore_ms")
                     + (("think_cap", "think_tokens", "think_forced") if "think_forced" in done else ())
                     + (("conf",) if "conf" in done else ())},
        }

    if not stream:
        # One request-log line, written after the parse (tool_args_invalid) — also on the early returns.
        req_rec["_defer_log"] = True
        try:
            return await complete_once()
        finally:
            req_rec.pop("_defer_log", None)
            log_request(req_rec)

    async def sse():
        # One request-log line per stream, written after the tail below (tool-call comparison) — also when the client disconnects.
        req_rec["_defer_log"] = True
        try:
            async with aclosing(sse_body()) as body_gen:
                async for piece in body_gen:
                    yield piece
        finally:
            req_rec.pop("_defer_log", None)
            log_request(req_rec)

    async def sse_body():
        # Streaming: text inside <think> goes out as reasoning_content, outside as content. DSML tool calls stream as tool_call deltas
        #   while they are generated (DsmlToolStream; HIVE_TOOL_STREAM=0 = parse at the end and send them in one piece).
        buf = ""
        is_af = adapter_family()
        ts = getattr(ENC, "THINK_START", "") if is_af else ""
        te = think_end()
        open_rx = getattr(ENC, "OPEN_HEADER_RE", None) if is_af else None
        may_open_hdr = getattr(ENC, "may_be_open_header", None) if is_af else None
        has_chan_rx = bool(is_af and getattr(ENC, "THINK_END_FULL_RE", None) is not None)
        wait_think = bool(ts and is_af and getattr(ENC, "THINK_OPENED_BY_MODEL", False)) and not tok_think
        in_think = (thinking_mode == "thinking") and not wait_think and not tok_think
        emitted_content = False
        tool_buf = ""
        in_tool = False
        tstream = None
        if os.environ.get("HIVE_TOOL_STREAM", "1") != "0":   # an adapter family streams its calls if it has a ToolStream (Gemma)
            tstream = DsmlToolStream(ENC) if not is_af else (ENC.ToolStream(ENC) if hasattr(ENC, "ToolStream") else None)
        done = {}
        gen_text = ""  # the generated text as one string (HIVE_TURN_PRERENDER parses it like the non-streaming path)
        # 2026-11-11 (DeepSeek): only DSML at a block head (tool_block_head_at) is held as a tool block; any other "<｜DSML｜" is content
        #   and goes out as it comes. A held block is given back as content — and the stream goes on — as soon as text follows its block
        #   end ("</｜DSML｜ calls>" + anything but whitespace): it was an example in an answer, not the response's tool block. A block
        #   without a block end stays held to the end of the response (that is where a real one ends, broken or not). Calls already sent
        #   as tool_call deltas are never taken back, as before. Adapter families: unchanged (their marker anywhere starts the block).
        narrow = not is_af
        calls_end = dsml_calls_end() if narrow else ""
        body_at = 0      # where the content starts in gen_text (after the reasoning)
        not_before = 0   # DSML before this offset of gen_text was found to be content
        held_nl = ""     # the newlines between the content and the held block (not content when it is a tool block)
        _j_ascii = json.dumps
        _j_utf8 = _RAG_JSON_UTF8
        _chunk_head = f'data: {{"id": {_j_ascii(rid)}, "object": "chat.completion.chunk", "created": {_j_ascii(created)}, "model": "hive", "choices": [{{"index": 0, "delta": {{'
        _chunk_tail = '}, "finish_reason": null}]}\n\n'

        def _content_chunk(txt: str) -> str:
            return f'{_chunk_head}"content": {_j_ascii(txt)}{_chunk_tail}'

        def _reason_chunk(txt: str) -> str:
            return f'{_chunk_head}"reasoning_content": {_j_ascii(txt)}{_chunk_tail}'

        def tool_chunks(piece):
            if tstream is None or tstream.broken:
                return []
            deltas = tstream.feed(piece)
            return [f'{_chunk_head}"tool_calls": {_j_utf8(deltas)}{_chunk_tail}'] if deltas else []
        rag_conf_win = deque(maxlen=64) if rag_stream_conf is not None else None
        rag_conf_checked = False
        rag_conf_seen = 0
        rag_conf_min = 1e9
        rag_retry_hits: list[dict] | None = None
        try:
            yield f'{_chunk_head}"role": "assistant"{_chunk_tail}'
            source = run()
            async for kind, val in source:
                if kind == "logprob":
                    if (
                        rag_stream_conf is not None
                        and rag_conf_win is not None
                        and not rag_conf_checked
                        and not emitted_content
                        and not in_tool
                        and isinstance(val, dict)
                        and "conf" in val
                    ):
                        rag_conf_win.append(float(val["conf"]))
                        rag_conf_seen += 1
                        if len(rag_conf_win) == 64:
                            avg_c = sum(rag_conf_win) / 64.0
                            if avg_c < rag_conf_min:
                                rag_conf_min = avg_c
                            if avg_c < rag_stream_conf["conf_threshold"]:
                                rag_conf_checked = True
                                _rag_err = None
                                _eff_q = _enrich_rag_query_from_cot(rag_stream_conf["query"], gen_text)
                                try:
                                    _hits, _rms = await loop.run_in_executor(
                                        None,
                                        _local_rag_search_sync,
                                        rag_stream_conf["url"],
                                        _eff_q,
                                        rag_stream_conf["top_k"],
                                        rag_stream_conf["min_score"],
                                        rag_stream_conf["timeout"],
                                    )
                                except Exception as _e:
                                    _hits, _rms, _rag_err = [], 0.0, str(_e)[:120]
                                if _hits:
                                    req_rec["outcome"] = "rag_retry"
                                    req_rec["rag_assist"] = {
                                        "mode": "conf_stream",
                                        "triggered": True,
                                        "min_conf": round(avg_c, 3),
                                        "rag_ms": round(_rms, 2),
                                        "hits": len(_hits),
                                        "top_score": round(float(_hits[0].get("score") or 0.0), 4),
                                    }
                                    rag_retry_hits = _hits
                                    break
                                req_rec["rag_assist"] = {
                                    "mode": "conf_stream",
                                    "triggered": False,
                                    "checked": True,
                                    "min_conf": round(avg_c, 3),
                                    "rag_ms": round(_rms, 2),
                                    "hits": 0,
                                    **({"error": _rag_err} if _rag_err else {}),
                                }
                    continue
                if kind == "retool":
                    # broken tool block (retry_tool_block): nothing of it went out unless calls were already streamed (those cannot be taken
                    #   back — keep the original then). Drop it and feed the new tail through the same path (content, tool block).
                    if tstream is not None and tstream.calls:
                        continue
                    gen_text, tool_buf, in_tool, buf, held_nl = gen_text[:val["at"]], "", False, "", ""
                    if tstream is not None:
                        tstream = DsmlToolStream(ENC)
                    kind, val = "delta", val["text"]
                    if not val:
                        continue
                if kind == "think_open":
                    gen_text += val
                    if not in_think and not in_tool:
                        if buf and (emitted_content or buf.strip()):
                            yield _content_chunk(buf)
                            emitted_content = True
                        buf = ""
                        wait_think = False
                        in_think = True
                    continue
                if kind == "think_close":
                    gen_text += val
                    if in_think:
                        if buf:
                            yield _reason_chunk(buf)
                            buf = ""
                        in_think = False
                        body_at = len(gen_text)
                    continue
                if kind == "delta":
                    gen_text += val
                    buf += val
                    while buf:
                        if wait_think:
                            if open_rx is not None:
                                om = open_rx.match(buf)
                                if om:
                                    recip = om.group(1) if om.lastindex else ""
                                    buf = buf[om.end():]
                                    wait_think = False
                                    in_think = (recip == "self")
                                    if not in_think:
                                        body_at = len(gen_text) - len(buf)
                                    continue
                                if may_open_hdr is not None and may_open_hdr(buf):
                                    break
                                wait_think = False
                                body_at = len(gen_text) - len(buf)
                            else:
                                if buf.startswith(ts):
                                    buf = buf[len(ts):]
                                    wait_think = False
                                    in_think = True
                                    continue
                                if ts.startswith(buf):
                                    break
                                stripped = buf.lstrip()
                                if not stripped:
                                    break
                                if stripped.startswith(ts):
                                    buf = stripped[len(ts):]
                                    wait_think = False
                                    in_think = True
                                    continue
                                if ts.startswith(stripped):
                                    break
                                wait_think = False
                                body_at = len(gen_text) - len(buf)
                        if in_think:
                            if tok_think:
                                yield _reason_chunk(buf)
                                buf = ""
                                break
                            j, end, recip = _find_think_end_recip(buf)
                            if j < 0:
                                # protect a partial tag
                                h = _think_end_hold(buf)
                                safe = buf[:-h] if h else buf
                                if safe:
                                    yield _reason_chunk(safe)
                                    buf = buf[len(safe):]
                                break
                            if j > 0:
                                yield _reason_chunk(buf[:j])
                            buf = buf[end:]
                            if recip == "self":
                                continue
                            in_think = False
                            body_at = len(gen_text) - len(buf)
                            continue
                        if in_tool:
                            tool_buf += buf
                            for c in tool_chunks(buf):
                                yield c
                            buf = ""
                            if narrow and not (tstream is not None and tstream.calls):
                                k = tool_buf.find(calls_end)
                                if k >= 0 and tool_buf[k + len(calls_end):].strip():
                                    # text after the block end: not the response's tool block — back to content, from the held newlines on
                                    not_before = len(gen_text) - len(tool_buf) + k + len(calls_end)
                                    buf, tool_buf, in_tool, held_nl = held_nl + tool_buf, "", False, ""
                                    if tstream is not None:
                                        tstream = DsmlToolStream(ENC)
                                    continue
                            break
                        if narrow:
                            j = buf.find(DSML_START)
                            while j >= 0:
                                q = len(gen_text) - len(buf) + j
                                if q >= not_before and tool_block_head_at(gen_text, body_at, q):
                                    break
                                j = buf.find(DSML_START, j + 1)  # DSML that does not start a block: content
                        else:
                            j, _ = _find_tool_start(buf)
                        if has_chan_rx:
                            cj, cend, crecip = _find_think_end_recip(buf)
                            if cj >= 0 and (j < 0 or cj < j):
                                if cj > 0:
                                    yield _content_chunk(buf[:cj])
                                buf = buf[cend:]
                                if crecip == "self":
                                    in_think = True
                                else:
                                    body_at = len(gen_text) - len(buf)
                                continue
                        if j >= 0:
                            # the reference format puts "\n\n" before the tool block ("{content}\n\n<｜DSML｜ calls>...") — those newlines are not content
                            pre = buf[:j].rstrip("\n")
                            if pre:
                                yield _content_chunk(pre)
                            held_nl, buf, in_tool = buf[len(pre):j], buf[j:], True
                            continue  # the block's text goes through the in_tool branch above (tool_call deltas, the block-end check)
                        if tok_think and not emitted_content and not buf.strip():
                            break
                        h = _tag_hold(buf, DSML_START) if narrow else _tool_tag_hold(buf)
                        if has_chan_rx:
                            h = max(h, _think_end_hold(buf))
                        safe = buf if not h else buf[:-h]
                        safe = safe[: len(safe.rstrip("\n"))]  # hold trailing newlines — they may start a "\n\n<｜DSML｜" tool block (emitted with the next piece or the final flush)
                        if safe:
                            emitted_content = True
                            yield _content_chunk(safe)
                            buf = buf[len(safe):]
                        break
                elif kind == "done":
                    done = val
                elif kind == "error":
                    # D13: OpenAI SSE error shape {"error": {"message", "type"}}
                    yield f"data: {json.dumps({'error': {'message': val, 'type': 'server_error'}})}\n\n"
                    yield "data: [DONE]\n\n"
                    return
        except asyncio.CancelledError:
            raise
        finally:
            if rag_stream_conf is not None and "rag_assist" not in req_rec:
                req_rec["rag_assist"] = {
                    "mode": "conf_stream",
                    "triggered": False,
                    "checked": False,
                    "min_conf": round(rag_conf_min, 3) if rag_conf_min < 1e8 else None,
                    "tokens_seen": rag_conf_seen,
                }
            if 'source' in locals(): await source.aclose()
            release_session()
        if rag_retry_hits and rag_stream_conf is not None:
            _orig_retry_msgs = list(body.get("messages") or [])
            if conv_key and not ephemeral and 0 <= rag_stream_conf["last_user_idx"] < len(_orig_retry_msgs):
                RAG_MEMO.record(conv_key, rag_stream_conf["last_user_idx"], _orig_retry_msgs[rag_stream_conf["last_user_idx"]], rag_retry_hits)
            aug_msgs = _inject_static_rag_context(_orig_retry_msgs, rag_stream_conf["last_user_idx"], rag_retry_hits)
            p2 = dict(body, messages=aug_msgs, rag_assist=False)
            resp2 = await chat(_SubRequest(p2, request, endpoint))
            if isinstance(resp2, StreamingResponse):
                skipped_role = False
                async for chunk in resp2.body_iterator:
                    if not skipped_role and isinstance(chunk, str) and '"role": "assistant"' in chunk and '"delta": {"role": "assistant"}' in chunk:
                        skipped_role = True
                        continue
                    yield chunk
                return
            yield f"data: {json.dumps({'error': {'message': 'rag retry failed', 'type': 'server_error'}})}\n\n"
            yield "data: [DONE]\n\n"
            return
        finish = "stop" if done.get("finish") == "stop" else "length"
        if buf:
            if is_af and hasattr(ENC, "strip_stream_tail"):
                buf = ENC.strip_stream_tail(buf)
        if buf:
            yield (_reason_chunk(buf) if in_think else _content_chunk(buf))
        sent = []
        if tool_buf:
            try:
                # the reference parser's tool start marker is "\n\n<｜DSML｜ calls" — re-attach the newlines stripped from the stream so it finds the block
                parsed = parse_completion(("\n\n" if not tool_buf.startswith("\n") else "") + tool_buf + TOK.eos_token, "chat", tools)
                calls = openai_tool_calls(parsed.get("tool_calls") or [])
            except Exception:
                calls = []
            if tstream is not None and tstream.calls:
                # calls were already streamed: they stay (a client cannot take them back) — record whether they equal the reference parse
                ref = [(c["function"]["name"], c["function"]["arguments"]) for c in calls]
                req_rec["tool_stream"] = "match" if ref == tstream.result() else ("incomplete" if not tstream.complete() else "mismatch")
                sent = tstream.result()
                if tstream.complete():
                    finish = "tool_calls"
            elif calls:
                sent = [(c["function"]["name"], c["function"]["arguments"]) for c in calls]
                deltas = [{"index": i, "id": c["id"], "type": "function", "function": c["function"]} for i, c in enumerate(calls)]
                yield f"data: {json.dumps({'id': rid, 'object': 'chat.completion.chunk', 'created': created, 'model': 'hive', 'choices': [{'index': 0, 'delta': {'tool_calls': deltas}, 'finish_reason': None}]})}\n\n"
                finish = "tool_calls"
            else:
                yield f"data: {json.dumps({'id': rid, 'object': 'chat.completion.chunk', 'created': created, 'model': 'hive', 'choices': [{'index': 0, 'delta': {'content': tool_buf}, 'finish_reason': None}]})}\n\n"
        if tool_buf and sent:
            note_allowed([n for n, _ in sent])
        bad = invalid_tool_args(sent) if tool_buf and sent else []
        if bad:
            req_rec["tool_args_invalid"] = bad
        note_cut_leak(content_before_tools(gen_text, thinking_mode), bool(sent))
        if not ephemeral and finish == "stop" and not tool_buf:
            if conv_key:
                REASONING_MEMO.record_raw_completion(conv_key, gen_text)
            schedule_prerender(messages, tools, thinking_mode, effort, session, strip_eos(gen_text), prerender_client(request))  # HIVE_TURN_PRERENDER (off = nothing)
        last = {'index': 0, 'delta': {}, 'finish_reason': finish, **({'stop_reason': done['stop_sequence']} if done.get('stop_sequence') and finish == 'stop' else {})}  # D11
        yield f"data: {json.dumps({'id': rid, 'object': 'chat.completion.chunk', 'created': created, 'model': 'hive', 'choices': [last], 'usage': openai_usage(len(ids), done), **({'hanja_filter_served': bool(done.get('token_mask'))} if hanja_mode[0] == 'on' else {})})}\n\n"
        yield "data: [DONE]\n\n"

    response = ClosingStreamingResponse(sse(), media_type="text/event-stream", on_close=release_session)
    response.prompt_tokens = len(ids)
    return response


async def anthropic_stream(response):
    """Translate the live OpenAI event stream; never collect the full completion."""
    _j_utf8 = _RAG_JSON_UTF8
    def event(kind, **data):
        return f'event: {kind}\ndata: {_j_utf8({"type": kind, **data})}\n\n'
    mid = 'msg_' + uuid.uuid4().hex[:24]
    index = -1
    current = None
    usage = {}
    finish = None
    stop_seq = None
    source = response.body_iterator
    try:
        yield event('message_start', message={'id': mid, 'type': 'message', 'role': 'assistant', 'model': 'hive',
                    'content': [], 'stop_reason': None, 'stop_sequence': None, 'usage': {'input_tokens': getattr(response,'prompt_tokens',0), 'output_tokens': 0}})
        async for chunk in source:
            if isinstance(chunk, bytes): chunk = chunk.decode()
            lines = (chunk[:-2],) if (chunk.startswith('data: ') and chunk.endswith('\n\n') and '\n' not in chunk[:-2]) else chunk.splitlines()
            for line in lines:
                if not line.startswith('data: '): continue
                payload = line[6:]
                if payload == '[DONE]': continue
                data = json.loads(payload)
                if data.get('error'):
                    err = data['error']  # D13: accept both {"error": {"message": ...}} and a plain string
                    yield event('error', error={'type': 'api_error', 'message': str(err.get('message', err) if isinstance(err, dict) else err)})
                    return
                usage = data.get('usage') or usage
                for choice in data.get('choices', ()):
                    delta = choice.get('delta', {})
                    finish = choice.get('finish_reason') or finish
                    stop_seq = choice.get('stop_reason') if isinstance(choice.get('stop_reason'), str) else stop_seq
                    rc_text = delta.get('reasoning_content')
                    if rc_text:
                        if current != 'thinking':
                            if current: yield event('content_block_stop', index=index)
                            index += 1; current = 'thinking'
                            yield event('content_block_start', index=index, content_block={'type': 'thinking', 'thinking': ''})
                        yield f'event: content_block_delta\ndata: {{"type": "content_block_delta", "index": {index}, "delta": {{"type": "thinking_delta", "thinking": {_j_utf8(rc_text)}}}}}\n\n'
                    c_text = delta.get('content')
                    if c_text:
                        if current != 'text':
                            if current: yield event('content_block_stop', index=index)
                            index += 1; current = 'text'
                            yield event('content_block_start', index=index, content_block={'type': 'text', 'text': ''})
                        yield f'event: content_block_delta\ndata: {{"type": "content_block_delta", "index": {index}, "delta": {{"type": "text_delta", "text": {_j_utf8(c_text)}}}}}\n\n'
                    for call in delta.get('tool_calls') or ():
                        fn = call.get('function') or {}
                        if call.get('id'):  # a new call (the first piece carries id and name; later pieces only arguments)
                            if current: yield event('content_block_stop', index=index)
                            index += 1; current = 'tool_use'
                            yield event('content_block_start', index=index, content_block={'type': 'tool_use', 'id': call['id'], 'name': fn.get('name'), 'input': {}})
                        if fn.get('arguments') and current == 'tool_use':
                            yield f'event: content_block_delta\ndata: {{"type": "content_block_delta", "index": {index}, "delta": {{"type": "input_json_delta", "partial_json": {_j_utf8(fn["arguments"])}}}}}\n\n'
        if current: yield event('content_block_stop', index=index)
        if finish is None:
            yield event('error', error={'type': 'api_error', 'message': 'stream ended before completion'})
            return
        reason = {'tool_calls': 'tool_use', 'stop': 'end_turn', 'length': 'max_tokens'}.get(finish, 'end_turn')
        if reason == 'end_turn' and stop_seq: reason = 'stop_sequence'  # D11
        else: stop_seq = None
        yield event('message_delta', delta={'stop_reason': reason, 'stop_sequence': stop_seq},
                    usage=anthropic_usage(usage))
        yield event('message_stop')
    finally:
        await source.aclose()
        if getattr(response,'on_close',None): response.on_close()


# ---- Anthropic Messages ---------------------------------------------------------------
# HIVE_ANTHROPIC_KEEP_THINKING (default on, "0" = off): an assistant turn's thinking blocks, which Anthropic clients replay with the
#   history, become that turn's reasoning_content — the same field the chat endpoint takes. Families whose template keeps history
#   reasoning (Qwen4: preserve_thinking) then render the turn as the model generated it, so the next prompt continues the session's own
#   tokens instead of falling back to the prompt checkpoint and reading the answer again. Off: the blocks are dropped as before.
ANTHROPIC_KEEP_THINKING = os.environ.get("HIVE_ANTHROPIC_KEEP_THINKING", "1") != "0"


def anthropic_to_openai(body: dict) -> tuple[list[dict], list | None]:
    """Anthropic messages -> OpenAI chat messages. One turn stays one message: its text (and images) plus every tool_use block as
    tool_calls; tool_result blocks become the tool messages that follow it (their block lists are reduced to their text). An assistant
    turn's thinking blocks become its reasoning_content (HIVE_ANTHROPIC_KEEP_THINKING)."""
    msgs = []
    if body.get("system"):
        sys_text = body["system"] if isinstance(body["system"], str) else "".join(b.get("text", "") for b in body["system"] if isinstance(b, dict))
        msgs.append({"role": "system", "content": sys_text})
    for m in body.get("messages", []):
        if not isinstance(m, dict):
            continue
        role, blocks = m.get("role", "user"), m.get("content")
        if not isinstance(blocks, list):
            msgs.append({"role": role, "content": blocks})
            continue
        parts, tool_calls, after, think = [], [], [], []
        for b in blocks:
            if not isinstance(b, dict):
                continue
            t = b.get("type")
            if t == "text":
                parts.append({"type": "text", "text": b.get("text", "")})
            elif t == "thinking":
                if isinstance(b.get("thinking"), str) and b["thinking"]:
                    think.append(b["thinking"])
            elif t == "image":
                parts.append({"type": "image", "source": b.get("source")})
            elif t == "tool_result":
                c = b.get("content")
                if isinstance(c, list):
                    c = "".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text")
                after.append({"role": "tool", "tool_call_id": b.get("tool_use_id"), "content": c if isinstance(c, str) else json.dumps(c)})
            elif t == "tool_use":
                tool_calls.append({"id": b.get("id"), "type": "function",
                                   "function": {"name": b.get("name", ""), "arguments": json.dumps(b.get("input") or {})}})
        if parts or tool_calls:
            msg = {"role": role, "content": parts if any(p["type"] == "image" for p in parts) else "".join(p["text"] for p in parts if p["type"] == "text")}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            if think and role == "assistant" and ANTHROPIC_KEEP_THINKING:
                msg["reasoning_content"] = "".join(think)
            msgs.append(msg)
        msgs.extend(after)
    tools = None
    if body.get("tools"):
        client_tools = [_anthropic_tool(t) for t in body["tools"] if isinstance(t, dict) and not _is_anthropic_server_tool(t)]
        tools = client_tools or None
    return msgs, tools


def _is_anthropic_server_tool(t: dict) -> bool:
    """Anthropic cloud-executed tools (e.g. web_search_20250305) carry a versioned type and no client input_schema."""
    tt = t.get("type")
    return isinstance(tt, str) and tt.strip() not in ("", "custom", "function") and "input_schema" not in t


def _anthropic_tool(t: dict) -> dict:
    fn = dict(name=t["name"], description=t.get("description", ""), parameters=t.get("input_schema", {}))
    return {"type": "function", "function": fn}


def _header_value(headers, key: str) -> str:
    if headers is None:
        return ""
    if hasattr(headers, "get"):
        v = headers.get(key)
        if v is None:
            for k, hv in (headers.items() if hasattr(headers, "items") else ()):
                if isinstance(k, str) and k.lower() == key.lower():
                    v = hv
                    break
        return str(v).strip() if v is not None else ""
    return ""


@app.post("/v1/messages")
async def anthropic_messages(request: Request):
    body, bad = await read_body(request)
    if bad is not None:
        return bad
    messages, tools = anthropic_to_openai(body)
    oa = {"messages": messages, "tools": tools, "max_tokens": body.get("max_tokens") or 0,
          "stream": bool(body.get('stream')),
          "stop": body.get('stop_sequences'), "user": (body.get('metadata') or {}).get('user_id')}
    for _k in ("temperature", "top_p", "top_k", "min_p", "max_thinking_tokens", "thinking_token_budget"):
        if body.get(_k) is not None:
            oa[_k] = body[_k]
    if body.get('hive_session_id'): oa['hive_session_id'] = body['hive_session_id']
    if body.get('store') is False: oa['store'] = False
    th = body.get("thinking")
    if isinstance(th, dict):
        t_type = str(th.get("type") or "").strip().lower()
        if t_type == "disabled":
            oa["reasoning_effort"] = "none"
        elif "budget_tokens" in th and th.get("budget_tokens") is not None:
            b = th["budget_tokens"]
            if not isinstance(b, bool) and isinstance(b, (int, float)):
                if b <= 0:
                    oa["reasoning_effort"] = "none"
                else:
                    oa["reasoning_effort"] = "low" if b < 2000 else ("medium" if b < 8000 else "high")
                    if oa.get("max_thinking_tokens") is None and oa.get("thinking_token_budget") is None:
                        oa["max_thinking_tokens"] = int(b)
    if isinstance(body.get("output_config"), dict) and body["output_config"].get("effort"):
        oa["reasoning_effort"] = body["output_config"]["effort"]
    req_headers = getattr(request, "headers", None)
    if not tools and "store" not in oa and _header_value(req_headers, "x-hive-aux-ephemeral").lower() in ("1", "true", "yes", "on"):
        oa["store"] = False
    hdr_eff = _header_value(req_headers, "x-hive-effort")
    def_eff = os.environ.get("HIVE_ANTHROPIC_DEFAULT_EFFORT", "").strip()
    is_explicit_th = isinstance(th, dict) and str(th.get("type") or "").strip().lower() in ("disabled", "enabled")
    if hdr_eff and not is_explicit_th:
        if hdr_eff.lower() == "default":
            if def_eff:
                oa["reasoning_effort"] = def_eff
        else:
            oa["reasoning_effort"] = hdr_eff
    elif oa.get("reasoning_effort") is None and def_eff:
        oa["reasoning_effort"] = def_eff
    if oa.get("max_thinking_tokens") is None and oa.get("thinking_token_budget") is None:
        hdr_cap = _header_value(req_headers, "x-hive-think-cap") or os.environ.get("HIVE_ANTHROPIC_THINK_CAP", "").strip()
        if hdr_cap:
            try:
                cap_i = int(float(hdr_cap))
                if cap_i > 0:
                    oa["max_thinking_tokens"] = cap_i
            except ValueError:
                pass

    class _R:
        hive_endpoint = "/v1/messages"  # endpoint field of the request-log JSONL
        headers = getattr(request, "headers", None)

        async def json(self):
            return oa
        async def is_disconnected(self):
            return await request.is_disconnected() if hasattr(request, 'is_disconnected') else False

    resp = await chat(_R())
    if isinstance(resp, JSONResponse):
        return resp
    if isinstance(resp, StreamingResponse):
        return ClosingStreamingResponse(anthropic_stream(resp), media_type='text/event-stream', on_close=resp.on_close)
    msg = resp["choices"][0]["message"]
    content = []
    if msg.get("reasoning_content"):
        content.append({"type": "thinking", "thinking": msg["reasoning_content"]})
    if msg.get("content"):
        content.append({"type": "text", "text": msg["content"]})
    for c in msg.get("tool_calls") or []:
        try:
            args = json.loads(c["function"]["arguments"])
        except Exception:
            args = {"_raw": c["function"]["arguments"]}
        content.append({"type": "tool_use", "id": c.get("id") or "toolu_" + uuid.uuid4().hex[:12], "name": c["function"]["name"], "input": args})
    stop = "tool_use" if msg.get("tool_calls") else ("end_turn" if resp["choices"][0]["finish_reason"] == "stop" else "max_tokens")
    stop_seq = resp["choices"][0].get("stop_reason") if stop == "end_turn" else None
    if stop_seq: stop = "stop_sequence"  # D11: match = stop_sequence + that string, otherwise null (the field is always present — Anthropic response shape)
    msg_id = "msg_" + uuid.uuid4().hex[:24]
    u = resp["usage"]
    out = dict(id=msg_id, type="message", role="assistant", model="hive", content=content,
               stop_reason=stop, stop_sequence=stop_seq or None, usage=anthropic_usage(u))
    return out


# ----------------------------------------------------------------------------------------------
def main():
    global CFG, ARGS, DAEMON
    parser = argparse.ArgumentParser(description="Eke Hive API server (OpenAI chat and Anthropic messages) in front of hived / hived_glm / hived_qwen.")
    parser.add_argument("--ckpt", default=os.environ.get("HIVE_CKPT"), help="checkpoint directory (default: $HIVE_CKPT)")
    parser.add_argument("--sock", default="/tmp/hive.sock", help="Unix socket of the running daemon")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8430, help="HTTP port (default: 8430)")
    a = parser.parse_args()
    if not a.ckpt:
        parser.error("--ckpt DIR (or HIVE_CKPT) is required")
    cfg_path = os.path.join(a.ckpt, "config.json")
    if not os.path.isfile(cfg_path) and os.path.isfile(os.path.join(a.ckpt, "params.json")):
        cfg_path = os.path.join(a.ckpt, "params.json")
    with open(cfg_path) as _cf:
        CFG = json.load(_cf)
    ARGS = VisionArgs(CFG)
    load_modules(a.ckpt)
    DAEMON = Daemon(a.sock)
    CONV_SESSIONS.load(os.path.join(os.path.dirname(os.path.abspath(a.sock)), "conv-sessions.json"))
    RAG_MEMO.load(os.path.join(os.path.dirname(os.path.abspath(a.sock)), "rag-memo.json"))
    REASONING_MEMO.load(os.path.join(os.path.dirname(os.path.abspath(a.sock)), "reasoning-memo.json"))
    if STAGE_STATUS:
        prefill_rate_load(os.path.join(os.path.dirname(os.path.abspath(a.sock)), "prefill-rate.json"))
    import uvicorn

    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
