# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Mistral Large 5 (NemoChonk Nano 95B-A7B & Flash 422B-A24B) family adapter for hive_server.py.

Implements:
- Zero-dependency Tekken v15 byte-level BPE tokenizer reading `tekken.json` directly (with `regex`).
- Mistral v15 chat serialization (`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]`,
  `[INST]`/`[/INST]`, `[THINK]`/`[/THINK]`, `[TOOL_CALLS]`/`[ARGS]`, `[TOOL_RESULTS]`).
- Reasoning effort mapping (`low`, `high`, `max`; default `high`).
- Pixtral multimodal image preprocessing (`patch=14`, `merge=2`, `max_image_size=1540`, CLIP mean/std,
  `[IMG]` / `[IMG_BREAK]` / `[IMG_END]` layout matching `Ml5Engine` and `Ml5Vision`).
- Streaming & non-streaming completion parser for `[THINK]`/`[/THINK]` and `[TOOL_CALLS]`/`[ARGS]`.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import urllib.request
from functools import lru_cache
from typing import Any

try:
    import regex as _regex_mod
except ImportError:  # pragma: no cover
    _regex_mod = None

TOK = None
FAMILY = "mistral_large5"

THINK_START = "[THINK]"
THINK_END = "[/THINK]"
THINK_OPENED_BY_MODEL = True
TOOL_START = "[TOOL_CALLS]"
TOOL_CALL_START = "[TOOL_CALLS]"
ARGS_MARKER = "[ARGS]"
CALL_ID_MARKER = "[CALL_ID]"

MEDIA_TYPES = ("image", "image_url", "video", "video_url")
IMAGE_PAD = "[IMG]"
IMAGE_BREAK = "[IMG_BREAK]"
IMAGE_END = "[IMG_END]"

STOP_IDS: list[int] = [2]
EOS_TEXTS: list[str] = ["</s>"]

_PATCH: int = 14
_MERGE: int = 2
_MAX_IMAGE_SIZE: int = 1540
_RESCALE_FACTOR: float = 1.0 / 255.0
# Standard Pixtral / OpenAI CLIP normalization constants
_IMAGE_MEAN: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
_IMAGE_STD: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)
_VALID_EFFORTS: tuple[str, ...] = ("low", "high", "max")
_DEFAULT_EFFORT: str = "high"


# ---- Pure-Python Tekken v15 BPE Tokenizer ---------------------------------------------------------------------------------------------
class _TekkenAddedToken:
    """Minimal HuggingFace AddedToken-compatible descriptor for hive_server TokenCache cut-point discovery."""

    __slots__ = ("content", "special", "lstrip", "rstrip")

    def __init__(self, content: str, special: bool = True) -> None:
        self.content = content
        self.special = special
        self.lstrip = False
        self.rstrip = False

    def __str__(self) -> str:
        return self.content


_SPELL_ESC = "\U0010fffd"
_SPELL_CODE0 = 0x100000


class _TekkenSpellings:
    """Protect literal control-token spellings inside user/tool text via same-length sentinels."""

    def __init__(self, spellings: list[str]):
        texts = sorted((s for s in spellings if len(s) >= 2), key=lambda x: (-len(x), x))
        self.code = {t: chr(_SPELL_CODE0 + k) for k, t in enumerate(texts)}
        self.text_of = {c: t for t, c in self.code.items()}
        self.find = re.compile("|".join(map(re.escape, texts))) if texts else None
        self.mark = (
            re.compile(re.escape(_SPELL_ESC) + "[" + chr(_SPELL_CODE0) + "-" + chr(_SPELL_CODE0 + len(texts) - 1) + "]")
            if texts
            else None
        )
        anchors = ("[", "<")
        need: list[str] = []
        for t in texts:
            a = next((a for a in anchors if a in t), None)
            if a is None:
                need = []
                break
            if a not in need:
                need.append(a)
        self.anchors = tuple(need) if need else None

    def _sentinel(self, m) -> str:
        t = m.group(0)
        return _SPELL_ESC + self.code[t] + _SPELL_ESC * (len(t) - 2)

    def protect(self, s: str) -> str:
        if not self.find:
            return s
        if _SPELL_ESC in s:
            s = s.replace(_SPELL_ESC, "\ufffd")
        elif (self.anchors is not None and not any(a in s for a in self.anchors)) or not self.find.search(s):
            return s
        return self.find.sub(self._sentinel, s)

    def unprotect(self, seg: str) -> str:
        if not self.mark or _SPELL_ESC not in seg:
            return seg
        out: list[str] = []
        prev = 0
        for m in self.mark.finditer(seg):
            i = m.start()
            if i < prev:
                continue
            t = self.text_of[m.group(0)[1]]
            if seg[i + 2 : i + len(t)] != _SPELL_ESC * (len(t) - 2):
                continue
            out.append(seg[prev:i])
            out.append(t)
            prev = i + len(t)
        if not out:
            return seg
        out.append(seg[prev:])
        return "".join(out)


class TekkenTokenizer:
    """Minimal, exact Tekken v15 byte-level BPE tokenizer loaded from `tekken.json`."""

    def __init__(self, path: str) -> None:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        cfg = data.get("config") or {}
        self.version: str = str(cfg.get("version", "v15"))
        self.num_special: int = int(cfg.get("default_num_special_tokens", 1000))
        self.vocab_size: int = int(cfg.get("default_vocab_size", cfg.get("num_vocab_tokens", 262144)))
        pattern_str: str = str(cfg.get("pattern") or r"\S+|\s+")
        if _regex_mod is not None:
            self._pat = _regex_mod.compile(pattern_str)
        else:
            self._pat = re.compile(r"\w+|[^\w\s]+|\s+")

        self.special_id_to_str: dict[int, str] = {}
        self.special_str_to_id: dict[str, int] = {}
        self.control_ids: set[int] = set()
        for entry in data.get("special_tokens") or []:
            rid = int(entry["rank"])
            s = str(entry["token_str"])
            self.special_id_to_str[rid] = s
            self.special_str_to_id[s] = rid
            if entry.get("is_control", False):
                self.control_ids.add(rid)

        # Build byte-level BPE tables (rank r -> token_id = r + num_special)
        self._bytes_to_rank: dict[bytes, int] = {}
        self._rank_to_bytes: list[bytes] = []
        vocab_entries = data.get("vocab") or []
        max_rank = self.vocab_size - self.num_special
        self._rank_to_bytes = [b""] * min(len(vocab_entries), max_rank)
        for entry in vocab_entries:
            r = int(entry["rank"])
            if r >= max_rank:
                continue
            b = base64.b64decode(entry["token_bytes"])
            self._rank_to_bytes[r] = b
            self._bytes_to_rank[b] = r

        # Regex matching any non-placeholder special token (longest first)
        named_specials = sorted(
            (s for s in self.special_str_to_id if not s.startswith("<SPECIAL_")),
            key=len,
            reverse=True,
        )
        self._special_re = re.compile("|".join(re.escape(s) for s in named_specials)) if named_specials else None
        self._hive_spellings = _TekkenSpellings(named_specials) if named_specials else None
        self.added_tokens_decoder: dict[int, _TekkenAddedToken] = {
            self.special_str_to_id[s]: _TekkenAddedToken(s, special=True) for s in named_specials
        }

        self.bos_token_id: int = self.special_str_to_id.get("<s>", 1)
        self.eos_token_id: int = self.special_str_to_id.get("</s>", 2)
        self.unk_token_id: int = self.special_str_to_id.get("<unk>", 0)
        self.pad_token_id: int = self.special_str_to_id.get("<pad>", 11)
        self.bos_token: str = "<s>"
        self.eos_token: str = "</s>"
        self.unk_token: str = "<unk>"
        self.pad_token: str = "<pad>"

        # Per-instance 2-generation flat dict cache for byte/str piece BPE merges (avoids lru_cache call overhead
        # and prevents latency spikes from abrupt full-cache clears at 262K unique pieces).
        self._bpe_cache: dict[bytes, tuple[int, ...]] = {}
        self._bpe_cache_prev: dict[bytes, tuple[int, ...]] = {}
        self._str_cache: dict[str, tuple[int, ...]] = {}
        self._str_cache_prev: dict[str, tuple[int, ...]] = {}
        self._bpe_piece_cached = self._bpe_piece_lookup
        self._str_piece_cached = self._encode_str_piece

    def _bpe_piece_lookup(self, piece: bytes) -> tuple[int, ...]:
        res = self._bpe_cache.get(piece)
        if res is None:
            res = self._bpe_cache_prev.get(piece)
            if res is None:
                res = self._bpe_piece(piece)
            if len(self._bpe_cache) >= 131072:
                self._bpe_cache_prev = self._bpe_cache
                self._bpe_cache = {}
            self._bpe_cache[piece] = res
        return res

    def _encode_str_piece(self, piece: str) -> tuple[int, ...]:
        res = self._str_cache.get(piece)
        if res is None:
            res = self._str_cache_prev.get(piece)
            if res is None:
                res = self._bpe_piece_lookup(piece.encode("utf-8"))
            if len(self._str_cache) >= 131072:
                self._str_cache_prev = self._str_cache
                self._str_cache = {}
            self._str_cache[piece] = res
        return res

    def _bpe_piece(self, piece: bytes) -> tuple[int, ...]:
        if not piece:
            return ()
        direct = self._bytes_to_rank.get(piece)
        if direct is not None:
            return (direct + self.num_special,)
        if len(piece) == 1:
            r = self._bytes_to_rank.get(piece)
            return ((r + self.num_special) if r is not None else self.unk_token_id,)

        # Standard tiktoken/Tekken BPE: repeatedly merge the adjacent pair with lowest rank
        parts = [bytes([b]) for b in piece]
        ranks = self._bytes_to_rank
        while len(parts) > 1:
            best_rank = None
            best_idx = -1
            for i in range(len(parts) - 1):
                r = ranks.get(parts[i] + parts[i + 1])
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            merged = parts[best_idx] + parts[best_idx + 1]
            parts[best_idx : best_idx + 2] = [merged]

        shift = self.num_special
        unk = self.unk_token_id
        return tuple((ranks[p] + shift) if p in ranks else unk for p in parts)

    def _encode_ordinary(self, text: str) -> list[int]:
        if not text:
            return []
        out: list[int] = []
        cache = self._str_cache
        prev = self._str_cache_prev
        cache_get = cache.get
        prev_get = prev.get
        bpe_lookup = self._bpe_piece_lookup
        extend = out.extend
        for s in self._pat.findall(text):
            t = cache_get(s)
            if t is None:
                t = prev_get(s)
                if t is None:
                    t = bpe_lookup(s.encode("utf-8"))
                if len(cache) >= 131072:
                    self._str_cache_prev = prev = cache
                    self._str_cache = cache = {}
                    cache_get = cache.get
                    prev_get = prev.get
                cache[s] = t
            extend(t)
        return out

    def _encode_ordinary_with_offsets(self, text: str, base: int, ids: list[int], offs: list[tuple[int, int]]) -> None:
        if not text:
            return
        enc = self._str_piece_cached
        shift = self.num_special
        r2b = self._rank_to_bytes
        for m in self._pat.finditer(text):
            s = m.group(0)
            st = base + m.start()
            en = base + m.end()
            tids = enc(s)
            nt = len(tids)
            if nt == 1:
                ids.append(tids[0])
                offs.append((st, en))
                continue
            ids.extend(tids)
            if s.isascii():
                cur = st
                for tid in tids:
                    r = tid - shift
                    ln = len(r2b[r]) if 0 <= r < len(r2b) else 1
                    nxt = min(en, cur + ln)
                    offs.append((cur, nxt))
                    cur = nxt
            else:
                # Map UTF-8 byte offsets of each sub-token back to exact Python character indices.
                b2c: list[int] = []
                for ci, ch in enumerate(s):
                    b2c.extend((ci,) * len(ch.encode("utf-8")))
                tot_b = len(b2c)
                bpos = 0
                for tid in tids:
                    r = tid - shift
                    blen = len(r2b[r]) if 0 <= r < len(r2b) else 1
                    c0 = b2c[bpos] if bpos < tot_b else len(s)
                    bnext = min(tot_b, bpos + blen)
                    c1 = (b2c[bnext - 1] + 1) if bnext > bpos and bnext - 1 < tot_b else c0
                    offs.append((st + c0, st + c1))
                    bpos = bnext

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False) -> dict[str, Any]:
        if not return_offsets_mapping:
            return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}
        ids: list[int] = []
        offs: list[tuple[int, int]] = []
        if add_special_tokens:
            ids.append(self.bos_token_id)
            offs.append((0, 0))
        if not text:
            return {"input_ids": ids, "offset_mapping": offs}
        unprot = self._hive_spellings.unprotect if self._hive_spellings is not None else (lambda s: s)
        if self._special_re is None:
            self._encode_ordinary_with_offsets(unprot(text), 0, ids, offs)
            return {"input_ids": ids, "offset_mapping": offs}
        pos = 0
        sp_map = self.special_str_to_id
        for m in self._special_re.finditer(text):
            ms = m.start()
            me = m.end()
            if ms > pos:
                self._encode_ordinary_with_offsets(unprot(text[pos:ms]), pos, ids, offs)
            ids.append(sp_map[m.group(0)])
            offs.append((ms, me))
            pos = me
        if pos < len(text):
            self._encode_ordinary_with_offsets(unprot(text[pos:]), pos, ids, offs)
        return {"input_ids": ids, "offset_mapping": offs}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return [self.bos_token_id] if add_special_tokens else []
        out: list[int] = [self.bos_token_id] if add_special_tokens else []
        unprot = self._hive_spellings.unprotect if self._hive_spellings is not None else (lambda s: s)
        if self._special_re is None:
            out.extend(self._encode_ordinary(unprot(text)))
            return out
        pos = 0
        for m in self._special_re.finditer(text):
            if m.start() > pos:
                out.extend(self._encode_ordinary(unprot(text[pos : m.start()])))
            out.append(self.special_str_to_id[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(self._encode_ordinary(unprot(text[pos:])))
        return out

    def decode(self, token_ids: list[int] | tuple[int, ...], skip_special_tokens: bool = False) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        chunks: list[str] = []
        buf = bytearray()
        shift = self.num_special
        r2b = self._rank_to_bytes
        sp = self.special_id_to_str
        ctrl = self.control_ids

        def flush() -> None:
            if buf:
                chunks.append(buf.decode("utf-8", errors="replace"))
                buf.clear()

        for tid in token_ids:
            tid = int(tid)
            if tid < shift:
                if skip_special_tokens and tid in ctrl:
                    continue
                if skip_special_tokens and tid in (self.bos_token_id, self.eos_token_id, self.pad_token_id):
                    continue
                s = sp.get(tid)
                if s is not None:
                    flush()
                    chunks.append(s)
            else:
                r = tid - shift
                if 0 <= r < len(r2b):
                    buf.extend(r2b[r])
        flush()
        return "".join(chunks)

    def convert_ids_to_tokens(self, ids: int | list[int]):
        if isinstance(ids, int):
            if ids < self.num_special:
                return self.special_id_to_str.get(ids, self.unk_token)
            r = ids - self.num_special
            if 0 <= r < len(self._rank_to_bytes):
                return self._rank_to_bytes[r].decode("utf-8", errors="replace")
            return self.unk_token
        return [self.convert_ids_to_tokens(int(i)) for i in ids]

    def convert_tokens_to_ids(self, tokens: str | list[str]):
        if isinstance(tokens, str):
            if tokens in self.special_str_to_id:
                return self.special_str_to_id[tokens]
            r = self._bytes_to_rank.get(tokens.encode("utf-8"))
            return (r + self.num_special) if r is not None else self.unk_token_id
        return [self.convert_tokens_to_ids(t) for t in tokens]

    def get_vocab(self) -> dict[str, int]:
        v = dict(self.special_str_to_id)
        shift = self.num_special
        for r, b in enumerate(self._rank_to_bytes):
            s = b.decode("utf-8", errors="replace")
            v.setdefault(s, r + shift)
        return v

    def __len__(self) -> int:
        return self.vocab_size


def load_tokenizer(ckpt: str) -> TekkenTokenizer:
    path = os.path.join(ckpt, "tekken.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"tekken.json not found in {ckpt}")
    return TekkenTokenizer(path)


# ---- Family init & defaults -----------------------------------------------------------------------------------------------------------
def init(tok, cfg: dict, ckpt: str | None = None) -> None:
    global TOK, STOP_IDS, EOS_TEXTS
    global _PATCH, _MERGE, _MAX_IMAGE_SIZE, _VALID_EFFORTS, _DEFAULT_EFFORT

    TOK = tok
    cfg = cfg or {}
    eos_id = getattr(tok, "eos_token_id", 2)
    STOP_IDS = [int(eos_id)]
    EOS_TEXTS = [getattr(tok, "eos_token", "</s>") or "</s>"]

    ve = cfg.get("vision_encoder")
    if isinstance(ve, dict):
        if ve.get("patch_size") is not None:
            _PATCH = int(ve["patch_size"])
        if ve.get("spatial_merge_size") is not None:
            _MERGE = int(ve["spatial_merge_size"])
        if ve.get("max_image_size") is not None:
            _MAX_IMAGE_SIZE = int(ve["max_image_size"])
        elif ve.get("image_size") is not None:
            _MAX_IMAGE_SIZE = int(ve["image_size"])

    if ckpt:
        tk_path = os.path.join(ckpt, "tekken.json")
        if os.path.isfile(tk_path):
            try:
                with open(tk_path, encoding="utf-8") as f:
                    tk = json.load(f)
                msb = tk.get("model_settings_builder") or {}
                re_cfg = msb.get("reasoning_effort") or {}
                vals = re_cfg.get("values")
                if isinstance(vals, list) and vals:
                    _VALID_EFFORTS = tuple(str(v) for v in vals)
                if isinstance(re_cfg.get("default"), str):
                    _DEFAULT_EFFORT = re_cfg["default"]
            except (OSError, ValueError):
                pass


# Official Mistral 5 recommended sampling defaults (README.md)
_DEFAULTS = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}


def defaults() -> dict:
    return dict(_DEFAULTS)


def nothink_mode() -> str:
    return "low"


def effort_from_request(body: dict) -> tuple[str, Any]:
    """Resolve (thinking_mode, reasoning_effort) for Mistral 5 ('low', 'high', 'max'; default 'high')."""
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
    effort_norm = effort.strip().lower() if isinstance(effort, str) else None
    if thinking is False or effort_norm in ("none", "minimal", "off", "disabled", "no_think"):
        return "thinking", "low"
    if effort_norm in _VALID_EFFORTS:
        return "thinking", effort_norm
    if effort_norm in ("medium", "med"):
        return "thinking", "high"
    if effort_norm in ("xhigh", "very_high"):
        return "thinking", "max"
    return "thinking", _DEFAULT_EFFORT


# ---- Mistral v15 Chat Serialization ---------------------------------------------------------------------------------------------------
def _content_text(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
    return "" if c is None else str(c)


def _format_user_content(content: Any, media: list[dict]) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    parts: list[str] = []
    for p in content:
        if isinstance(p, str):
            parts.append(p)
        elif isinstance(p, dict):
            t = p.get("type")
            if t in MEDIA_TYPES:
                if t in ("video", "video_url"):
                    raise ValueError("video input is not supported for mistral_large5")
                media.append(p)
                parts.append(IMAGE_PAD)
            elif t in ("text", "input_text"):
                parts.append(str(p.get("text", "")))
    return "".join(parts)


def _clean_tools_v15(tools: list[dict]) -> list[dict]:
    """Match mistral-common InstructTokenizerV15 tool serialization (strip function.strict)."""
    cleaned: list[dict] = []
    for t in tools:
        if not isinstance(t, dict):
            cleaned.append(t)
            continue
        item = dict(t)
        fn = item.get("function")
        if isinstance(fn, dict) and "strict" in fn:
            fn = dict(fn)
            fn.pop("strict", None)
            item["function"] = fn
        cleaned.append(item)
    return cleaned


def _format_tool_args_v15(args: Any) -> str:
    """Serialize tool arguments identically to mistral-common InstructTokenizerV13/V15."""
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
            return json.dumps(parsed, ensure_ascii=False)
        except (ValueError, RecursionError):
            return args
    return json.dumps(args if args is not None else {}, ensure_ascii=False)


def encode_messages(
    messages: list[dict],
    thinking_mode: str = "thinking",
    reasoning_effort=None,
    return_multi_modal_data: bool = False,
    **_,
):
    """Serialize OpenAI messages into official Mistral Tekken v15 (InstructTokenizerV15) prompt format.

    Matches mistral-common InstructTokenizerV15:
      - Leading system messages in [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
      - [AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS] and [MODEL_SETTINGS]...[/MODEL_SETTINGS] immediately
        before the first user message [INST]...[/INST]
      - Assistant tool calls as [TOOL_CALLS]<name>[ARGS]<json> (no [CALL_ID] in v13/v15)
      - Tool results as [TOOL_RESULTS]<content>[/TOOL_RESULTS] (no [CALL_ID] or [TOOL_CONTENT] in v13/v15)
    """
    eff = reasoning_effort if isinstance(reasoning_effort, str) and reasoning_effort in _VALID_EFFORTS else _DEFAULT_EFFORT
    if thinking_mode == "chat" and reasoning_effort is None:
        eff = "low"

    tools = None
    cleaned_msgs: list[dict] = []
    for m in messages:
        m = dict(m)
        if "tools" in m and m["tools"]:
            tools = m.pop("tools")
        elif "tools" in m:
            m.pop("tools")
        cleaned_msgs.append(m)

    tools_settings_prefix = ""
    if tools:
        tools_json = json.dumps(_clean_tools_v15(tools), ensure_ascii=False)
        tools_settings_prefix += f"[AVAILABLE_TOOLS]{tools_json}[/AVAILABLE_TOOLS]"
    settings_json = json.dumps({"reasoning_effort": eff}, ensure_ascii=False)
    tools_settings_prefix += f"[MODEL_SETTINGS]{settings_json}[/MODEL_SETTINGS]"

    out: list[str] = ["<s>"]
    media: list[dict] = []
    emitted_tools_settings = False
    has_user = any(m.get("role") == "user" for m in cleaned_msgs)

    for m in cleaned_msgs:
        role = m.get("role")
        if role == "system":
            txt = _content_text(m.get("content"))
            if txt:
                out.append(f"[SYSTEM_PROMPT]{txt}[/SYSTEM_PROMPT]")
        elif role == "user":
            if not emitted_tools_settings:
                out.append(tools_settings_prefix)
                emitted_tools_settings = True
            body = _format_user_content(m.get("content"), media)
            out.append(f"[INST]{body}[/INST]")
        elif role == "assistant":
            if not has_user and not emitted_tools_settings:
                out.append(tools_settings_prefix)
                emitted_tools_settings = True
            parts: list[str] = []
            rc = m.get("reasoning_content") or m.get("reasoning")
            if isinstance(rc, str) and rc:
                parts.append(f"{THINK_START}{rc}{THINK_END}")
            txt = _content_text(m.get("content"))
            if txt:
                parts.append(txt)
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                name = str(fn.get("name") or "")
                args = _format_tool_args_v15(fn.get("arguments", "{}"))
                if name:
                    parts.append(f"{TOOL_START}{name}{ARGS_MARKER}{args}")
            out.append("".join(parts) + "</s>")
        elif role == "tool":
            if not has_user and not emitted_tools_settings:
                out.append(tools_settings_prefix)
                emitted_tools_settings = True
            body = _format_user_content(m.get("content"), media)
            out.append(f"[TOOL_RESULTS]{body}[/TOOL_RESULTS]")

    if not emitted_tools_settings:
        out.append(tools_settings_prefix)

    prompt = "".join(out)
    if media and not return_multi_modal_data:
        raise ValueError("image parts need the multimodal path")
    return (prompt, {"images": media}) if return_multi_modal_data else prompt


# ---- Completion Parsing ([THINK]/[/THINK] and [TOOL_CALLS]...[CALL_ID]...[ARGS]...) --------------------------------------------------
def _extract_json_object(s: str, start: int = 0) -> tuple[str, int]:
    """Scan a balanced JSON object starting at the first '{' from `start`."""
    i = s.find("{", start)
    if i < 0:
        return s[start:].strip(), len(s)
    depth = 0
    in_str = False
    esc = False
    for j in range(i, len(s)):
        ch = s[j]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return s[i : j + 1], j + 1
    return s[i:].strip(), len(s)


def parse_tool_calls(text: str, tools=None) -> list[dict]:
    """Parse v11+/v15 Mistral `[TOOL_CALLS]name([CALL_ID]id)?[ARGS]{...}` sequence."""
    del tools
    calls: list[dict] = []
    pos = 0
    while True:
        idx = text.find(TOOL_START, pos)
        if idx < 0:
            break
        cur = idx + len(TOOL_START)
        args_idx = text.find(ARGS_MARKER, cur)
        if args_idx < 0:
            # Fallback for JSON-array style `[TOOL_CALLS][{"name": ..., "arguments": ...}]`
            rem = text[cur:].strip()
            if rem.startswith("["):
                try:
                    arr = json.loads(rem)
                    if isinstance(arr, list):
                        for item in arr:
                            if isinstance(item, dict) and item.get("name"):
                                a = item.get("arguments", {})
                                if not isinstance(a, str):
                                    a = json.dumps(a, ensure_ascii=False)
                                call: dict[str, Any] = {
                                    "type": "function",
                                    "function": {"name": str(item["name"]), "arguments": a},
                                }
                                if item.get("id"):
                                    call["id"] = str(item["id"])
                                calls.append(call)
                except ValueError:
                    pass
            break
        header = text[cur:args_idx]
        call_id = ""
        if CALL_ID_MARKER in header:
            name_part, _, id_part = header.partition(CALL_ID_MARKER)
            name = name_part.strip()
            call_id = id_part.strip()
        else:
            name = header.strip()
        arg_str, next_pos = _extract_json_object(text, args_idx + len(ARGS_MARKER))
        if name:
            call = {
                "type": "function",
                "function": {"name": name, "arguments": arg_str or "{}"},
            }
            if call_id:
                call["id"] = call_id
            calls.append(call)
        pos = next_pos
    return calls


def parse_message_from_completion_text(text: str, thinking_mode: str = "thinking", tools=None) -> dict:
    """Parse completion text into {content, [reasoning_content], [tool_calls]}."""
    del thinking_mode
    for e in EOS_TEXTS:
        text = text.replace(e, "")
    reason_parts: list[str] = []
    body_parts: list[str] = []
    if THINK_START in text:
        pos = 0
        while True:
            i = text.find(THINK_START, pos)
            if i < 0:
                body_parts.append(text[pos:])
                break
            if i > pos:
                body_parts.append(text[pos:i])
            start = i + len(THINK_START)
            j = text.find(THINK_END, start)
            if j < 0:
                reason_parts.append(text[start:])
                break
            reason_parts.append(text[start:j])
            pos = j + len(THINK_END)
        reasoning = "\n".join(p.strip() for p in reason_parts if p.strip())
        text = "".join(body_parts)
    elif THINK_END in text:
        j = text.find(THINK_END)
        reasoning, text = text[:j], text[j + len(THINK_END):]
    else:
        reasoning = ""

    k = text.find(TOOL_START)
    content, tool_part = (text, "") if k < 0 else (text[:k], text[k:])
    out: dict[str, Any] = {"content": content.strip()}
    if reasoning.strip():
        out["reasoning_content"] = reasoning.strip()
    calls = parse_tool_calls(tool_part, tools) if tool_part else []
    if calls:
        out["tool_calls"] = calls
    return out


# ---- Pixtral Multimodal Image Preprocessing -------------------------------------------------------------------------------------------
def pixtral_resize_dims(height: int, width: int, patch: int = 14, merge: int = 2, max_size: int = 1540) -> tuple[int, int]:
    """Resize (H, W) preserving aspect ratio to fit within max_size, rounded to multiples of patch * merge (28)."""
    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive")
    factor = patch * merge
    ratio = max(height / max_size, width / max_size)
    if ratio > 1.0:
        height = int(math.floor(height / ratio))
        width = int(math.floor(width / ratio))
    nh = max(factor, int(math.ceil(height / factor)) * factor)
    nw = max(factor, int(math.ceil(width / factor)) * factor)
    if nh > max_size:
        nh = (max_size // factor) * factor
    if nw > max_size:
        nw = (max_size // factor) * factor
    return nh, nw


def image_token_count(gh: int, gw: int) -> int:
    """Token span length for one Pixtral image: (gh/merge) rows of ((gw/merge) [IMG] + 1 [IMG_BREAK]/[IMG_END])."""
    return (gh // _MERGE) * (gw // _MERGE + 1)


def image_placeholder_text(gh: int, gw: int) -> str:
    mh, mw = gh // _MERGE, gw // _MERGE
    rows = [IMAGE_PAD * mw + (IMAGE_END if r == mh - 1 else IMAGE_BREAK) for r in range(mh)]
    return "".join(rows)


def image_span_ids(gh: int, gw: int, tok) -> list[int]:
    """Exact Pixtral token ID span for one image (used by hive_server MediaTokens fast path)."""
    mh, mw = gh // _MERGE, gw // _MERGE
    img_id = tok.convert_tokens_to_ids(IMAGE_PAD)
    brk_id = tok.convert_tokens_to_ids(IMAGE_BREAK)
    end_id = tok.convert_tokens_to_ids(IMAGE_END)
    row = [img_id] * mw
    out: list[int] = []
    for r in range(mh):
        out.extend(row)
        out.append(end_id if r == mh - 1 else brk_id)
    return out


_PIXTRAL_BF16_LUT_KEY: tuple | None = None
_PIXTRAL_BF16_LUT = None


def _get_pixtral_bf16_lut():
    """Precomputed [3, 256] uint16 BF16 LUT (round-to-nearest-even) for uint8 RGB -> normalized BF16."""
    global _PIXTRAL_BF16_LUT_KEY, _PIXTRAL_BF16_LUT
    key = (_RESCALE_FACTOR, _IMAGE_MEAN, _IMAGE_STD)
    if _PIXTRAL_BF16_LUT is not None and _PIXTRAL_BF16_LUT_KEY == key:
        return _PIXTRAL_BF16_LUT
    import numpy as np

    vals = np.arange(256, dtype=np.float32) * np.float32(_RESCALE_FACTOR)
    lut = np.empty((3, 256), dtype=np.uint16)
    for c in range(3):
        f = (vals - np.float32(_IMAGE_MEAN[c])) / np.float32(_IMAGE_STD[c])
        u = f.view(np.uint32)
        lsb = (u >> np.uint32(16)) & np.uint32(1)
        lut[c] = ((u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    _PIXTRAL_BF16_LUT = lut
    _PIXTRAL_BF16_LUT_KEY = key
    return lut


def _bf16_bytes(patches) -> bytes:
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
    return ("ml5", _PATCH, _MERGE, _MAX_IMAGE_SIZE, _RESCALE_FACTOR, _IMAGE_MEAN, _IMAGE_STD)


def image_part_patches(data: bytes) -> tuple[bytes, int, int]:
    """Decode one image -> (bf16 patch bytes [gh*gw, 3*14*14], gh, gw) via zero-float32 3x256 BF16 LUT."""
    import numpy as np
    from PIL import Image, UnidentifiedImageError

    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError(f"cannot identify image ({len(data)} bytes)") from e
    w, h = img.size
    th, tw = pixtral_resize_dims(h, w, patch=_PATCH, merge=_MERGE, max_size=_MAX_IMAGE_SIZE)
    if (tw, th) != (w, h):
        img = img.resize((tw, th), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.uint8)
    lut = _get_pixtral_bf16_lut()
    gh, gw = th // _PATCH, tw // _PATCH
    # Map uint8 [H, W, 3] -> uint16 BF16 [3, H, W] via 3x256 LUT, then reshape to [gh*gw, 3*P*P].
    c0 = lut[0][arr[:, :, 0]]
    c1 = lut[1][arr[:, :, 1]]
    c2 = lut[2][arr[:, :, 2]]
    x_bf16 = np.stack((c0, c1, c2), axis=0)
    patches = np.ascontiguousarray(
        x_bf16.reshape(3, gh, _PATCH, gw, _PATCH).transpose(1, 3, 0, 2, 4)
    )
    return patches.tobytes(), gh, gw


def prepare_inputs(prompt: str, media: list[dict], tok):
    """Expand [IMG] placeholders into Pixtral [IMG]/[IMG_BREAK]/[IMG_END] grids -> (token ids, metas, patch bytes)."""
    if not media:
        return tok.encode(prompt), [], b""
    pieces = [image_part_patches(image_part_bytes(p)) for p in media]
    parts = prompt.split(IMAGE_PAD)
    if len(parts) != len(pieces) + 1:
        raise ValueError("image parts and [IMG] placeholders do not match")
    expanded = parts[0] + "".join(
        image_placeholder_text(gh, gw) + after for (_, gh, gw), after in zip(pieces, parts[1:])
    )
    ids = tok.encode(expanded)
    img_id = tok.convert_tokens_to_ids(IMAGE_PAD)
    brk_id = tok.convert_tokens_to_ids(IMAGE_BREAK)
    end_id = tok.convert_tokens_to_ids(IMAGE_END)
    valid_ids = {img_id, brk_id, end_id}

    metas, blobs, i = [], [], 0
    for raw, gh, gw in pieces:
        n = image_token_count(gh, gw)
        while i < len(ids) and ids[i] != img_id:
            i += 1
        if i + n > len(ids) or any(ids[j] not in valid_ids for j in range(i, i + n)):
            raise ValueError("image token span not found in encoded prompt")
        metas.append({"start": i, "n_vit_h": gh, "n_vit_w": gw, "types": [1] * n, "nbytes": len(raw)})
        blobs.append(raw)
        i += n
    return ids, metas, b"".join(blobs)
