#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Multi-shard local Hybrid RAG server (tiered FTS5 + exact/AND-first + bge-m3 semantic rerank).

Auto-discovers every `*.db` shard inside `--db-dir` so background indexers (kowiki, enwiki_0..7,
kowikisource, kowikibooks, local_docs, devdocs, arxiv, rfc) hot-mount with zero downtime.

Fast & high-precision retrieval across 8M+ docs (~200-350ms total including bge-m3):
  1. Persistent per-thread RO SQLite connections (auto-reopen on mtime change).
  2. Language-aware shard routing (skip enwiki_* for pure-Hangul; skip kowiki* for pure-Latin).
  3. Function-word-only stopword filtering + distinctive term ranking (codes, proper nouns, length).
  4. High-precision tiered FTS5:
       Tier 1: Exact B-tree title match (preserved at top of candidate pool)
       Tier 2: FTS5 `title:` phrase / multi-term AND
       Tier 3: Full-text rare-term 3-AND / 2-AND (finds deep factual articles even if title differs)
       Tier 4: Narrow `title:` OR fallback only when high-precision tiers return few hits
     Disambiguation stubs are penalized so canonical articles always win.
  5. Compact balanced top-8 candidate pool sent to `bge-m3` for fast semantic rerank.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import math
import operator
import os
import re
import socket
import sqlite3
import threading
import time
import http.client
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

try:
    import numpy as _np
except ImportError:
    _np = None

TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣_.\-]{2,}")
HANGUL_RE = re.compile(r"[가-힣]")
LATIN_RE = re.compile(r"[A-Za-z]")
PHRASE_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9'\-]*(?:\s+(?:of|the|di|de|la|le|da|von|van|on|in|and|for|to))?(?:\s+[A-Z][A-Za-z0-9'\-]*){1,4})\b"
)
DISAMBIG_RE = re.compile(r"\((?:disambiguation|동음이의)\)$", re.I)
LEGAL_CUE_RE = re.compile(
    r"(?:법률|법령|시행령|시행규칙|조례|규칙|훈령|예규|고시|지침|세칙|규정|약관|"
    r"조항|제\s*\d+\s*조|제\s*\d+\s*항|판례|판결|대법원|헌법재판소|헌재|전원합의체|대판|"
    r"\d{2,4}[가나다라마바사아자차카타파하도노모두누부수우주추쿠투푸후]\d+|"
    r"과태료|벌금|징역|형사|민사|행정처분|행정심판|소송|손해배상|위자료|소멸시효|내용증명|압류|가압류|"
    r"근로기준|연차|유급휴가|퇴직금|통상임금|평균임금|주휴수당|최저임금|해고|부당해고|산재|육아휴직|4대보험|"
    r"임대차|전세|월세|보증금|대항력|우선변제|확정일자|명도|계약서|위약금|청약철회|환불|"
    r"세법|세율|소득세|법인세|부가가치세|부가세|양도세|양도소득세|상속세|증여세|취득세|재산세|종부세|연말정산|세액공제|소득공제|원천징수|ISA|IRP|연금저축|금융소득|해외주식|배당소득|실업급여|구직급여|피부양자|건강보험|예금자보호|전세보증|장기보유|"
    r"개인정보|가명정보|정보통신망|저작권|특허|상표권|부정경쟁|공정거래|하도급|"
    r"국세청|공정위|금융감독원|금감원|고용노동부|노동청|경찰청|검찰|법원|법무부|개인정보보호위원회|"
    r"민법|형법|상법|헌법|노동법|도로교통법|건축법|의료법|약사법|전자상거래법|표시광고법|관세법|출입국|"
    r"상속|유류분|이혼|양육비|친권|위반|불법|합법|처벌|고소|고발|신고의무|인허가|면허)"
)
ARTICLE_NO_RE = re.compile(r"제\s*(\d+)\s*조")
_WS_RE = re.compile(r"\s+")
_QUOTED_RE = re.compile(r"['\"]([^'\"]{3,60})['\"]")
_RFC_RE = re.compile(r"\brfc[\s\-]?(\d{3,5})\b", re.I)
_SLASH_SPEC_RE = re.compile(r"\b([A-Za-z]{2,10})/([0-9A-Za-z]{1,8})\b")
_DIGIT3_RE = re.compile(r"\d{3,}")
_ALNUM_KO_RE = re.compile(r"[0-9A-Za-z가-힣]+")
_NORM_TITLE_RE = re.compile(r"[\s_\-–—]+")
_TECH_QUERY_RE = re.compile(r"\bRFC[\s\-]?\d{3,5}\b|[A-Z]{2,}|\d{3,}")
MED_CUE_RE = re.compile(
    r"(?:의약품|약물|복약|복용|부작용|효능|금기|병용|성분|용법|용량|처방|식약처|DUR|"
    r"진통제|해열제|소염제|항생제|항히스타민|위장약|혈압약|당뇨약|고지혈증|수면제|항응고제|영양제|"
    r"타이레놀|아세트아미노펜|이부프로펜|덱시부프로펜|나프록센|아스피린|메트포르민|스타틴|아토르바스타틴|로수바스타틴|"
    r"암로디핀|로사르탄|발사르탄|오메프라졸|에소메프라졸|파모티딘|케이캡|펙수클루|세티리진|로라타딘|펙소페나딘|"
    r"아목시실린|시프로플록사신|독시사이클린|레보티록신|씬지로이드|와파린|졸피뎀|멜라토닌|비타민|오메가3|마그네슘|철분제|"
    r"혈압|혈당|당화혈색소|콜레스테롤|중성지방|간수치|신부전|고혈압|당뇨병|갑상선|건강검진|정상치|임부)"
)

# Strictly function/question words (never drop domain nouns like "numbers", "paper", "problem", "capital")
STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "where", "which", "who",
    "whom", "whose", "what", "why", "how", "is", "am", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "done", "doing", "have", "has", "had", "having", "will", "would", "shall",
    "should", "can", "could", "may", "might", "must", "not", "no", "nor", "so", "too", "very",
    "just", "only", "also", "even", "still", "yet", "already", "now", "here", "there", "this",
    "that", "these", "those", "it", "its", "itself", "he", "him", "his", "she", "her", "hers",
    "they", "them", "their", "theirs", "we", "us", "our", "ours", "you", "your", "yours", "my",
    "me", "mine", "of", "in", "on", "at", "to", "for", "with", "by", "from", "about", "into",
    "onto", "upon", "over", "under", "above", "below", "between", "among", "through", "during",
    "before", "after", "since", "until", "while", "as", "than", "like", "per", "via", "within",
    "without", "against", "across", "along", "around", "behind", "beyond", "near", "off", "out",
    "up", "down", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such",
    "many", "much", "own", "same", "tell", "give", "show", "explain", "describe", "answer",
    "concisely", "short", "sentence", "exact", "exactly", "please", "thank", "thanks", "know",
    "find", "wrote", "written", "write", "called", "known", "used", "using", "make", "made",
    # Korean question / generic / polite request stop words
    "무엇", "무엇인가", "무엇인가요", "무엇인지", "뭐야", "뭔가", "뭔가요", "얼마", "얼마인가", "얼마나", "어디",
    "어떻게", "어떤", "어떤가요", "어떤지", "언제", "누가", "누구", "왜", "각각", "답하라", "답해줘", "답변",
    "설명", "설명하라", "설명해", "설명해줘", "설명해주세요", "설명해주고", "설명 부탁",
    "알려", "알려주", "알려줘", "알려줘요", "알려주세요",
    "정리", "정리해", "정리해서", "정리해줘", "정리해주세요",
    "비교", "비교해", "비교해서", "비교해주세요", "요약", "요약해", "요약해서", "요약해줘", "요약해주세요",
    "방금", "보낸", "이야기한", "진행", "상황", "최근", "흐름",
    "작성", "작성해", "작성해주세요", "확인", "확인해", "확인해주세요", "찾아", "찾아줘", "찾아주세요",
    "말해", "말해줘", "말해주세요", "부탁", "부탁해", "부탁합니다", "부탁드립니다",
    "해주세요", "해줘", "해줘요", "주실래요", "줄래", "궁금", "궁금해", "궁금합니다",
    "추천해줘", "추천", "대한", "대해", "대해서", "대하여", "관한", "관해", "관해서",
    "따른", "기준", "바탕으로", "기반으로", "중심으로", "있는", "없는", "하는", "되는",
    "에서", "으로", "이다", "인가", "인가요", "몇", "오늘", "내일", "어제", "지금", "현재",
    "문장", "문장으로", "간단히", "간략히", "간략하게", "자세히", "자세하게", "상세히", "상세하게",
    "핵심", "핵심만", "정확한", "정확히", "이유", "이유를", "기간", "가장",
    "그리고", "하지만", "또는", "때문", "위해", "통해", "관련", "경우", "정도",
    "먹을지", "할지", "하나만", "1개만",
    "어때", "어때요", "어떨까", "어땠어", "봐줘", "보여줘", "열어줘", "해줄래", "있을까", "있어", "없어",
    "일정", "스케줄", "캘린더", "이메일", "알람", "타이머", "리마인더",
})

KO_MULTI_SUFFIX_RE = re.compile(
    r"(설명해주세요|알려주세요|정리해주세요|비교해주세요|요약해주세요|확인해주세요|찾아주세요|말해주세요|부탁드립니다|부탁합니다|"
    r"해주세요|해줘요|인가요|뭔가요|일까요|할까요|될까요|는지요|나요|가요|지요|죠|입니다|습니다|"
    r"에서는|으로는|에게는|으로부터|에서부터|까지도|보다는|에서도|으로도|이라서|이라고|이라는|이란|에서의|과의|와의|"
    r"이랑|하고|이나|이며|에서|으로|에게|까지|부터|보다|처럼|만큼|대한|관한)$"
)


def _hangul_jong(ch: str) -> int:
    o = ord(ch)
    return (o - 0xAC00) % 28 if 0xAC00 <= o <= 0xD7A3 else -1


def strip_ko_suffix(tok: str) -> str:
    if len(tok) < 3 or not HANGUL_RE.search(tok):
        return tok
    cur = tok
    s = KO_MULTI_SUFFIX_RE.sub("", cur)
    if len(s) >= 2 and s != cur:
        cur = s
    if len(cur) >= 3:
        last = cur[-1]
        jong = _hangul_jong(cur[-2])
        # Phonologically valid 1-syllable case particles only (prevents '베르누이'->'베르누', '추납제도'->'추납제', '원자로'->'원자')
        if last == "의":
            cur = cur[:-1]
        elif jong > 0 and last in ("은", "이", "을", "과"):
            cur = cur[:-1]
        elif jong == 0 and last in ("는", "가", "를", "와"):
            # Protect common Sino-Korean nouns ending in -가 (휴가, 국가, 평가, 주가, 물가, 허가, 추가, 증가, 불가, 참가, 작가)
            if not (last == "가" and cur.endswith(("휴가", "국가", "평가", "주가", "물가", "허가", "인가", "추가", "증가", "불가", "참가", "작가", "단가", "원가", "시가", "종가", "부가", "전문가"))):
                cur = cur[:-1]
        elif last == "에" and len(cur) >= 4:
            cur = cur[:-1]
    return cur


def extract_terms(query: str) -> tuple[list[str], list[str]]:
    """Return (prioritized_terms, extracted_phrases)."""
    phrases: list[str] = []
    for m in PHRASE_RE.findall(query):
        p = _WS_RE.sub(" ", m.strip()).lower()
        if len(p) >= 4 and p not in phrases:
            phrases.append(p)
        # Also add version without leading "Mount " / "Lake " / "The "
        for pref in ("mount ", "the "):
            if p.startswith(pref) and len(p) - len(pref) >= 3:
                sp = p[len(pref):]
                if sp not in phrases:
                    phrases.append(sp)

    for m in _QUOTED_RE.findall(query):
        p = m.strip().lower()
        if p and p not in phrases:
            phrases.append(p)

    for rm in _RFC_RE.findall(query):
        p = f"rfc {rm}"
        if p not in phrases:
            phrases.insert(0, p)

    # Preserve slash-delimited technical specs like HTTP/3, HTTP/2, TCP/IP, S/MIME as exact phrases
    for sm in _SLASH_SPEC_RE.findall(query):
        sp_slash = f"{sm[0].lower()}/{sm[1].lower()}"
        sp_space = f"{sm[0].lower()} {sm[1].lower()}"
        for p in (sp_slash, sp_space):
            if p not in phrases:
                phrases.insert(0, p)

    scored: dict[str, tuple[float, int]] = {}
    seq_terms: list[str] = []
    idx = 0
    for m in TOKEN_RE.finditer(query):
        raw = m.group(0).strip(".-_")
        if len(raw) < 2:
            continue
        low = strip_ko_suffix(raw.lower())
        if len(low) < 2 or low in STOPWORDS:
            continue
        seq_terms.append(low)

        has_digit = any(ch.isdigit() for ch in raw)
        is_hangul = bool(HANGUL_RE.search(raw))
        is_code_digit = has_digit and (not is_hangul or bool(_DIGIT3_RE.search(raw)))
        is_all_upper = raw.isupper() and len(raw) >= 2 and bool(LATIN_RE.search(raw))
        is_mid_cap = (m.start() > 0 and raw[0].isupper() and any(c.islower() for c in raw[1:]))
        is_start_cap = (m.start() == 0 and raw[0].isupper() and any(c.islower() for c in raw[1:]))

        score = (min(len(low), 6) if (is_hangul and not is_code_digit) else min(len(low), 14)) * 0.55
        if is_code_digit:
            score += 6.0
        elif has_digit:
            score += 1.5
        if is_all_upper:
            score += 5.5
        elif is_mid_cap:
            score += 5.0
        elif is_start_cap:
            score += 3.0
        if is_hangul and len(low) >= 2:
            score += 2.0
        # Subject-entity position prior: leading query nouns carry primary topic identity
        if idx == 0:
            score += 1.8
        elif idx == 1:
            score += 1.0

        prev = scored.get(low)
        if prev is None or score > prev[0]:
            scored[low] = (score, idx)
        idx += 1

    # Add adjacent & head-anchored content-term bigrams/trigrams ("meissner effect", "베르누이 방정식", "러더퍼드 산란")
    for i in range(min(len(seq_terms) - 1, 5)):
        bg = f"{seq_terms[i]} {seq_terms[i + 1]}"
        if bg not in phrases:
            phrases.append(bg)
        if i + 2 < len(seq_terms):
            tg = f"{seq_terms[i]} {seq_terms[i + 1]} {seq_terms[i + 2]}"
            if len(tg) <= 32 and tg not in phrases:
                phrases.append(tg)
    if len(seq_terms) >= 3:
        for j in range(2, min(len(seq_terms), 5)):
            skip_bg = f"{seq_terms[0]} {seq_terms[j]}"
            if skip_bg not in phrases:
                phrases.append(skip_bg)

    ordered = [k for k, _ in sorted(scored.items(), key=lambda kv: (-kv[1][0], kv[1][1]))]
    return ordered[:10], phrases[:10]


def shard_group(db_path: str) -> str:
    fn = os.path.basename(db_path).lower()
    if fn.startswith("enwiki"):
        return "enwiki"
    if fn.startswith("kowiki"):
        return "kowiki"
    if fn.startswith("kr_med"):
        return "med"
    if fn.startswith(("kr_law", "kr_admrule", "kr_precedent", "kr_guides", "kr_legal", "kr_tax")):
        return "legal"
    return "special"


def terms_for_shard(db_path: str, terms: list[str]) -> list[str]:
    if shard_group(db_path) == "enwiki":
        return [t for t in terms if not HANGUL_RE.search(t)]
    return terms


def fts_escape(term: str) -> str:
    return '"' + term.replace('"', "").replace("*", "") + '"'


def fts_prefix(term: str) -> str:
    clean = term.replace('"', "").replace("*", "")
    return f'"{clean}"*' if len(clean) >= 2 and HANGUL_RE.search(clean) else f'"{clean}"'


_BGE_DOWN_UNTIL: float = 0.0
_BGE_TLS = threading.local()
_BGE_URL_CACHE: dict[str, tuple[str, str, int, str]] = {}


class _NoDelayHTTPConnection(http.client.HTTPConnection):
    def connect(self) -> None:
        super().connect()
        if self.sock is not None:
            try:
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass


class _NoDelayHTTPSConnection(http.client.HTTPSConnection):
    def connect(self) -> None:
        super().connect()
        if self.sock is not None:
            try:
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass


def _parse_bge_target(bge_url: str) -> tuple[str, str, int, str]:
    got = _BGE_URL_CACHE.get(bge_url)
    if got is not None:
        return got
    parsed = urllib.parse.urlparse(bge_url)
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    path = parsed.path.rstrip("/") + "/v1/embeddings"
    res = (scheme, host, port, path)
    if len(_BGE_URL_CACHE) < 64:
        _BGE_URL_CACHE[bge_url] = res
    return res


def _get_bge_conn(bge_url: str, timeout: float) -> tuple[http.client.HTTPConnection, str]:
    scheme, host, port, path = _parse_bge_target(bge_url)
    key = (scheme, host, port)
    cached = getattr(_BGE_TLS, "conn", None)
    if cached is not None and cached[0] == key:
        conn = cached[1]
        conn.timeout = timeout
        return conn, path
    if cached is not None:
        try:
            cached[1].close()
        except Exception:
            pass
    cls = _NoDelayHTTPSConnection if scheme == "https" else _NoDelayHTTPConnection
    conn = cls(host, port, timeout=timeout)
    _BGE_TLS.conn = (key, conn)
    return conn, path


_BGE_HEADERS = {"Content-Type": "application/json", "Connection": "keep-alive"}


def embed_texts(bge_url: str, texts: list[str], timeout: float = 1.2) -> list[list[float]] | None:
    global _BGE_DOWN_UNTIL
    if not bge_url or not texts:
        return None
    now = time.monotonic()
    if now < _BGE_DOWN_UNTIL:
        return None
    payload = json.dumps({"model": "bge-m3", "input": texts}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    for attempt in range(2):
        try:
            conn, path = _get_bge_conn(bge_url, timeout)
            conn.request("POST", path, body=payload, headers=_BGE_HEADERS)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}")
            data = json.loads(raw)
            rows = data.get("data") or []
            if len(rows) > 1 and any(r.get("index", i) != i for i, r in enumerate(rows)):
                rows.sort(key=lambda r: int(r.get("index", 0)))
            vecs = [r.get("embedding") for r in rows]
            return vecs if len(vecs) == len(texts) and all(isinstance(v, list) and v for v in vecs) else None
        except Exception:
            cached = getattr(_BGE_TLS, "conn", None)
            if cached is not None:
                try:
                    cached[1].close()
                except Exception:
                    pass
                _BGE_TLS.conn = None
            if attempt == 0:
                continue
            _BGE_DOWN_UNTIL = time.monotonic() + 30.0
            return None
    return None


def cosine(a: list[float], b: list[float]) -> float:
    if _np is not None:
        va = _np.asarray(a, dtype=_np.float64)
        vb = _np.asarray(b, dtype=_np.float64)
        return float(_np.dot(va, vb)) / (float(_np.linalg.norm(va)) * float(_np.linalg.norm(vb)) + 1e-12)
    dot = sum(map(operator.mul, a, b))
    na = math.sqrt(sum(map(operator.mul, a, a)))
    nb = math.sqrt(sum(map(operator.mul, b, b)))
    return dot / (na * nb + 1e-12)


class MultiShardRAG:
    def __init__(self, db_dir: str, bge_url: str = ""):
        self.db_dir = db_dir
        self.bge_url = bge_url.strip()
        self.pool = ThreadPoolExecutor(max_workers=20)
        self._tls = threading.local()
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[tuple, tuple[float, dict[str, Any]]] = OrderedDict()
        self._shards_lock = threading.Lock()
        self._shards_cache: tuple[tuple[int, int], list[str], dict[str, str]] | None = None

    def _get_conn(self, db_path: str) -> sqlite3.Connection:
        cache: dict[str, tuple[float, float, sqlite3.Connection]] = getattr(self._tls, "conns", None)
        if cache is None:
            cache = {}
            self._tls.conns = cache
        now_m = time.monotonic()
        entry = cache.get(db_path)
        if entry is not None and (now_m - entry[1]) < 0.5:
            return entry[2]
        mtime = os.path.getmtime(db_path)
        if entry is not None and entry[0] == mtime:
            cache[db_path] = (mtime, now_m, entry[2])
            return entry[2]
        if entry is not None:
            try:
                entry[2].close()
            except Exception:
                pass
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.5)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA cache_size=-8192")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA mmap_size=4294967296")
        cache[db_path] = (mtime, now_m, conn)
        return conn

    def _list_shards_with_groups(self) -> tuple[list[str], dict[str, str]]:
        try:
            st = os.stat(self.db_dir)
        except OSError:
            return [], {}
        import stat as _stat
        if not _stat.S_ISDIR(st.st_mode):
            return [], {}
        sig = (st.st_mtime_ns, st.st_ctime_ns)
        cached = self._shards_cache
        if cached is not None and cached[0] == sig:
            return cached[1], cached[2]
        with self._shards_lock:
            cached = self._shards_cache
            if cached is not None and cached[0] == sig:
                return cached[1], cached[2]
            paths = sorted(
                os.path.join(self.db_dir, fn)
                for fn in os.listdir(self.db_dir)
                if fn.endswith(".db") and not fn.endswith(".building")
            )
            groups = {p: shard_group(p) for p in paths}
            self._shards_cache = (sig, paths, groups)
            return paths, groups

    def list_shards(self) -> list[str]:
        return list(self._list_shards_with_groups()[0])

    def _add_rows(self, rows: list[sqlite3.Row], seen_ids: set[int], hits: list[dict], boost: float, exact: bool = False) -> None:
        for row in rows:
            rid = row["id"]
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            title = row["title"]
            is_disambig = bool(DISAMBIG_RE.search(title))
            if exact:
                sc = 90.0 if not is_disambig else 15.0
            else:
                sc = max(0.0, -float(row["score"])) * boost
                if is_disambig:
                    sc *= 0.45
            hits.append({
                "title": title,
                "source": row["source"],
                "lang": row["lang"],
                "text": (row["body"] or row["lead"])[:1800],
                "bm25": sc,
                "exact_title": exact and not is_disambig,
            })

    def _fts_query(self, conn: sqlite3.Connection, fq: str, limit: int) -> list[sqlite3.Row]:
        if not fq:
            return []
        try:
            return conn.execute(
                """
                SELECT d.id, d.title, d.source, d.lang, d.lead, d.body,
                       bm25(docs_fts, 8.0, 2.0, 1.0) AS score
                FROM docs_fts
                JOIN docs d ON d.id = docs_fts.rowid
                WHERE docs_fts MATCH ?
                ORDER BY score
                LIMIT ?
                """,
                (fq, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []

    def _search_one(
        self,
        db_path: str,
        query: str,
        terms: list[str],
        phrases: list[str],
        per_shard: int,
        grp: str | None = None,
        non_ko_terms: list[str] | None = None,
        phrase_toks_list: list[list[str]] | None = None,
    ) -> list[dict]:
        if grp is None:
            grp = shard_group(db_path)
        if grp == "enwiki":
            s_terms = non_ko_terms if non_ko_terms is not None else [t for t in terms if not HANGUL_RE.search(t)]
        else:
            s_terms = terms
        if not s_terms:
            return []
        hits: list[dict] = []
        seen_ids: set[int] = set()
        try:
            conn = self._get_conn(db_path)

            # Tier 1: Exact B-tree title match (<0.1ms) — multi-term/code titles get full exact=True priority;
            # single-term sub-matches get strong title boost without crowding out specific compound articles.
            q_low = query.strip().lower()
            multi_titles: list[str] = []
            for ct in [q_low] + phrases:
                if ct and ct not in multi_titles:
                    multi_titles.append(ct)
            for ct in multi_titles:
                is_specific = (ct == q_low) or (" " in ct) or ("/" in ct) or (len(s_terms) == 1)
                rows = conn.execute(
                    "SELECT id, title, source, lang, lead, body, -52.0 AS score FROM docs WHERE title_lc = ? LIMIT 2",
                    (ct,),
                ).fetchall()
                if rows:
                    self._add_rows(rows, seen_ids, hits, boost=1.0, exact=is_specific)
            no_compound_hit = (len(hits) == 0)
            for ti, ct in enumerate([t for t in s_terms[:3] if len(t) >= 3 and t not in multi_titles]):
                rows = conn.execute(
                    "SELECT id, title, source, lang, lead, body, -42.0 AS score FROM docs WHERE title_lc = ? LIMIT 2",
                    (ct,),
                ).fetchall()
                if rows:
                    self._add_rows(rows, seen_ids, hits, boost=1.0, exact=(len(s_terms) == 1 or (no_compound_hit and ti == 0)))

            # Tier 1.5 (legal): prioritize exact article number + primary legal noun when specified
            if grp == "legal":
                art_nums = ARTICLE_NO_RE.findall(query)
                if art_nums:
                    non_art = [t for t in s_terms if not ARTICLE_NO_RE.search(t) and len(t) >= 2]
                    if non_art:
                        for an in art_nums[:2]:
                            fq_art = f'title : ("제{an}조" AND {fts_escape(non_art[0])})'
                            rows = self._fts_query(conn, fq_art, per_shard)
                            self._add_rows(rows, seen_ids, hits, boost=2.2)

            # Tier 2: High-precision FTS5 `title:` phrase / multi-term AND
            p_tok_groups = phrase_toks_list if phrase_toks_list is not None else [
                [t for t in _ALNUM_KO_RE.findall(p) if (len(t) >= 2 or t.isdigit()) and t not in STOPWORDS]
                for p in phrases[:4]
            ]
            for p_toks in p_tok_groups:
                if len(p_toks) >= 2:
                    fq_pt = "title : (" + " AND ".join(fts_escape(t) for t in p_toks[:4]) + ")"
                    rows = self._fts_query(conn, fq_pt, per_shard)
                    self._add_rows(rows, seen_ids, hits, boost=1.8)
                    if grp in ("special", "legal", "med") and len(hits) < per_shard:
                        fq_pb = " AND ".join(fts_escape(t) for t in p_toks[:4])
                        rows = self._fts_query(conn, fq_pb, per_shard)
                        self._add_rows(rows, seen_ids, hits, boost=1.55)

            if len(s_terms) >= 2:
                for i0, i1, bst in ((0, 1, 1.6), (0, 2, 1.5), (1, 2, 1.48)):
                    if i1 >= len(s_terms) or (i0 > 0 and len(hits) >= 2):
                        continue
                    fq_ta = f"title : ({fts_escape(s_terms[i0])} AND {fts_escape(s_terms[i1])})"
                    rows = self._fts_query(conn, fq_ta, per_shard)
                    self._add_rows(rows, seen_ids, hits, boost=bst)

            strong_title_hits = sum(1 for h in hits if h["exact_title"] or h["bm25"] >= 24.0)
            if strong_title_hits >= max(per_shard, 3):
                return hits

            # Tier 3: Full-text selective AND (always run before noisy `title: OR` so deep articles win!)
            if len(s_terms) >= 3:
                fq_a3 = " AND ".join(fts_escape(t) for t in s_terms[:3])
                rows = self._fts_query(conn, fq_a3, per_shard)
                self._add_rows(rows, seen_ids, hits, boost=1.45)

            if len(hits) < per_shard and len(s_terms) >= 2:
                fq_a2 = " AND ".join(fts_escape(t) for t in s_terms[:2])
                rows = self._fts_query(conn, fq_a2, per_shard)
                self._add_rows(rows, seen_ids, hits, boost=1.25)

            # Also try pairs (0, 2) and (1, 2) when term 0 or 1 is a broader modifier noun
            if len(hits) < per_shard and len(s_terms) >= 3:
                for i0, i1, bst in ((0, 2, 1.2), (1, 2, 1.18)):
                    if len(hits) >= per_shard:
                        break
                    fq_pair = f"{fts_escape(s_terms[i0])} AND {fts_escape(s_terms[i1])}"
                    rows = self._fts_query(conn, fq_pair, per_shard)
                    self._add_rows(rows, seen_ids, hits, boost=bst)

            # Tier 3b: Korean particle-inflected prefix AND ("마이스너"* AND "효과"*) when exact tokens miss body eojeols
            if len(hits) < 2 and len(s_terms) >= 2 and any(HANGUL_RE.search(t) for t in s_terms[:3]):
                for i0, i1 in ((0, 1), (0, 2), (1, 2)):
                    if i1 >= len(s_terms) or len(hits) >= per_shard:
                        break
                    fq_pf = f"{fts_prefix(s_terms[i0])} AND {fts_prefix(s_terms[i1])}"
                    rows = self._fts_query(conn, fq_pf, per_shard)
                    self._add_rows(rows, seen_ids, hits, boost=1.15)

            # Tier 4: Narrow `title:` OR fallback ONLY if high-precision tiers didn't fill quota
            if len(hits) < 2:
                fq_to = "title : (" + " OR ".join(fts_escape(t) for t in s_terms[:3]) + ")"
                rows = self._fts_query(conn, fq_to, per_shard)
                self._add_rows(rows, seen_ids, hits, boost=1.05)

            if len(hits) == 0:
                if grp == "special":
                    fq_or = " OR ".join(fts_escape(t) for t in s_terms[:5])
                    rows = self._fts_query(conn, fq_or, per_shard)
                    self._add_rows(rows, seen_ids, hits, boost=0.95)
                elif len(s_terms) >= 1 and len(s_terms[0]) >= 4:
                    fq_one = fts_escape(s_terms[0])
                    rows = self._fts_query(conn, fq_one, min(3, per_shard))
                    self._add_rows(rows, seen_ids, hits, boost=0.9)

        except Exception:
            pass
        if grp == "legal" and hits:
            art_nums = ARTICLE_NO_RE.findall(query)
            wants_sub = ("시행령" in query) or ("시행규칙" in query)
            for h in hits:
                t_str = str(h.get("title") or "")
                if art_nums:
                    t_arts = ARTICLE_NO_RE.findall(t_str)
                    if any(a in t_arts for a in art_nums):
                        h["bm25"] += 25.0
                if not wants_sub and ("시행령" in t_str or "시행규칙" in t_str):
                    h["bm25"] = max(0.0, h["bm25"] - 10.0)
        return hits

    def search(self, query: str, top_k: int = 5, use_rerank: bool = True, min_score: float = 0.0) -> dict[str, Any]:
        t0 = time.perf_counter()
        q_norm = " ".join(query.split())
        ck = (q_norm, int(top_k), bool(use_rerank), round(float(min_score), 3))
        now_m = time.monotonic()
        with self._cache_lock:
            ce = self._cache.get(ck)
            if ce is not None and (now_m - ce[0]) < 600.0:
                self._cache.move_to_end(ck)
                cached_out = dict(ce[1])
                cached_out["query"] = query
                cached_out["ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                cached_out["cached"] = True
                return cached_out
        shards, shard_groups = self._list_shards_with_groups()
        terms, phrases = extract_terms(query)
        if not terms:
            return {
                "ok": True, "query": query, "terms": [], "shards": [os.path.basename(s) for s in shards],
                "reranked": False, "max_score": 0.0, "max_sem": 0.0, "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "hits": [],
            }

        has_ko = bool(HANGUL_RE.search(query))
        non_ko_terms = [t for t in terms if not HANGUL_RE.search(t)]
        has_latin = bool(non_ko_terms)
        has_legal = has_ko and bool(LEGAL_CUE_RE.search(query))
        has_med = has_ko and bool(MED_CUE_RE.search(query))

        active_shards: list[str] = []
        for p in shards:
            grp = shard_groups.get(p) or shard_group(p)
            if grp == "enwiki" and not has_latin:
                continue
            if grp == "kowiki" and not has_ko:
                continue
            if grp == "legal" and not has_legal:
                continue
            if grp == "med" and not has_med:
                continue
            active_shards.append(p)
        if not active_shards:
            active_shards = shards

        per_shard = max(4, top_k)
        phrase_toks_list = [
            [t for t in _ALNUM_KO_RE.findall(p) if (len(t) >= 2 or t.isdigit()) and t not in STOPWORDS]
            for p in phrases[:4]
        ]
        grouped: dict[str, dict[tuple[str, str], dict]] = {"enwiki": {}, "kowiki": {}, "legal": {}, "med": {}, "special": {}}
        if len(active_shards) == 1:
            p0 = active_shards[0]
            g0 = shard_groups.get(p0) or shard_group(p0)
            bucket = grouped[g0]
            for h in self._search_one(p0, query, terms, phrases, per_shard, g0, non_ko_terms, phrase_toks_list):
                k = (h["source"], h["title"])
                if k not in bucket or h["bm25"] > bucket[k]["bm25"]:
                    bucket[k] = h
        else:
            futs = [
                (
                    p,
                    shard_groups.get(p) or shard_group(p),
                    self.pool.submit(
                        self._search_one,
                        p,
                        query,
                        terms,
                        phrases,
                        per_shard,
                        shard_groups.get(p) or shard_group(p),
                        non_ko_terms,
                        phrase_toks_list,
                    ),
                )
                for p in active_shards
            ]
            for _p, grp, f in futs:
                bucket = grouped[grp]
                for h in f.result():
                    k = (h["source"], h["title"])
                    if k not in bucket or h["bm25"] > bucket[k]["bm25"]:
                        bucket[k] = h

        # Normalize per-group BM25 using NON-exact BM25 max so synthetic exact_title score (90)
        # never suppresses genuinely relevant non-exact articles in the same shard group!
        pool_items: list[dict] = []
        quotas = {"enwiki": 3, "kowiki": 3, "legal": 4, "med": 4, "special": 3}
        for grp, cap in quotas.items():
            items = sorted(grouped[grp].values(), key=lambda x: (x["exact_title"], x["bm25"]), reverse=True)[:cap]
            if items:
                non_ex = [x["bm25"] for x in items if not x["exact_title"]]
                gmax = max(non_ex) if non_ex else (max(x["bm25"] for x in items) or 1.0)
                for x in items:
                    x["_norm_bm"] = 1.0 if x["exact_title"] else min(1.0, x["bm25"] / (gmax or 1.0))
                pool_items.extend(items)

        prefer_ko = bool(HANGUL_RE.search(query))
        seen_titles: set[str] = set()
        ranked: list[dict] = []
        # Guarantee top special-shard (rfc/local_docs/arxiv/devdocs) hits reach reranking alongside wiki hits,
        # and deduplicate identical normalized titles across shards (preferring query language).
        # Source-diverse legal_top (up to 2 from primary legal source + 1 each from other legal sources)
        legal_top: list[dict] = []
        if has_legal and grouped["legal"]:
            lsrc_cnt: dict[str, int] = {}
            ranked_legal = sorted(grouped["legal"].values(), key=lambda x: (x["exact_title"], x["bm25"]), reverse=True)
            primary_lsrc = str(ranked_legal[0].get("source") or "") if ranked_legal else ""
            for h in ranked_legal:
                lsrc = str(h.get("source") or "")
                cap_src = 2 if lsrc == primary_lsrc else 1
                if lsrc_cnt.get(lsrc, 0) < cap_src:
                    lsrc_cnt[lsrc] = lsrc_cnt.get(lsrc, 0) + 1
                    legal_top.append(h)
                    if len(legal_top) >= 4:
                        break
        med_top = sorted(grouped["med"].values(), key=lambda x: (x["exact_title"], x["bm25"]), reverse=True)[:3] if has_med else []
        special_top = sorted(grouped["special"].values(), key=lambda x: (x["exact_title"], x.get("_norm_bm", 0.0), x["bm25"]), reverse=True)[:2]
        ordered_pool = sorted(
            pool_items,
            key=lambda x: (
                x["exact_title"],
                1 if (prefer_ko and x.get("lang") == "ko") or (not prefer_ko and x.get("lang") == "en") else 0,
                x["_norm_bm"],
                x["bm25"],
            ),
            reverse=True,
        )
        rerank_cap = 6 if (has_legal or has_med or bool(special_top)) else 5
        for h in ordered_pool[:2] + med_top + legal_top + special_top + ordered_pool[2:]:
            norm_t = _NORM_TITLE_RE.sub("", str(h.get("title") or "").lower())
            if not norm_t or norm_t in seen_titles:
                continue
            seen_titles.add(norm_t)
            ranked.append(h)
            if len(ranked) >= rerank_cap:
                break

        # Fast lexical pre-gate: skip CPU reranker on pure Tier-4 fallback noise
        has_plausible = False
        if ranked:
            top_bm = max(float(h.get("bm25") or 0.0) for h in ranked)
            if any(h.get("exact_title") for h in ranked) or top_bm >= 28.0:
                has_plausible = True
            else:
                for h in ranked:
                    tl = str(h.get("title") or "").lower()
                    if sum(1 for tm in terms[:6] if len(tm) >= 2 and tm in tl) >= 2:
                        has_plausible = True
                        break

        reranked = False
        if use_rerank and self.bge_url and ranked and has_plausible:
            texts = [query[:140]] + [f"{h['title']}\n{h['text'][:130]}" for h in ranked]
            vecs = embed_texts(self.bge_url, texts, timeout=0.45)
            if vecs:
                if _np is not None:
                    arr = _np.asarray(vecs, dtype=_np.float64)
                    qv = arr[0]
                    dmat = arr[1:]
                    qn = float(_np.linalg.norm(qv))
                    dn = _np.linalg.norm(dmat, axis=1)
                    sems = ((dmat @ qv) / (qn * dn + 1e-12)).tolist()
                else:
                    qv0 = vecs[0]
                    qn0 = math.sqrt(sum(map(operator.mul, qv0, qv0)))
                    sems = [
                        sum(map(operator.mul, qv0, dv)) / (qn0 * math.sqrt(sum(map(operator.mul, dv, dv))) + 1e-12)
                        for dv in vecs[1:]
                    ]
                for h, sem in zip(ranked, sems):
                    h["sem"] = round(sem, 4)
                    # Calibrated multilingual-e5-small cosine onto [0, 1]: true matches (0.86..0.93) -> 0.86..1.00; unrelated (<0.79) -> <0.35
                    sem_cal = max(0.0, min(0.92, (sem - 0.81) / 0.05)) + 0.08 * max(0.0, min(1.0, (sem - 0.86) / 0.08))
                    h["score"] = round(
                        0.74 * sem_cal + 0.20 * h.get("_norm_bm", 0.5) + (0.06 if h["exact_title"] else 0.0),
                        4,
                    )
                ranked.sort(key=lambda x: (x["score"], x["sem"]), reverse=True)
                reranked = True

        if not reranked:
            q_has_tech = bool(_TECH_QUERY_RE.search(query))
            for h in ranked:
                t_low = str(h.get("title") or "").lower()
                bm = float(h.get("bm25") or 0.0)
                t_hits = sum(1 for tm in terms[:6] if len(tm) >= 2 and tm in t_low)
                is_compound_title = (" " in t_low) or ("/" in t_low) or ("-" in t_low) or ("–" in t_low)
                is_subpage = t_low.count("/") >= 2
                if h["exact_title"] and (is_compound_title or q_has_tech or len(t_low) >= 3 or len(terms) == 1):
                    lex_sc = 0.90 if (is_compound_title or t_hits >= 2 or q_has_tech) else (0.78 if (len(t_low) >= 4 or len(terms) <= 2) else 0.62)
                elif t_hits >= 2 and not is_subpage and bm >= 16.0:
                    lex_sc = min(0.88, 0.68 + 0.06 * min(t_hits, 3) + min(0.08, bm / 400.0))
                elif t_hits >= 1 and not is_subpage and len(terms) >= 2 and bm >= 34.0:
                    lex_sc = min(0.80, 0.52 + bm / 160.0)
                else:
                    lex_sc = min(0.55, bm / 80.0)
                h["score"] = round(lex_sc, 4)
                h["sem"] = 0.0
            ranked.sort(key=lambda x: (x["score"], x["bm25"]), reverse=True)

        for h in ranked:
            h.pop("_norm_bm", None)

        max_score = max((h["score"] for h in ranked), default=0.0)
        max_sem = max((h.get("sem", 0.0) for h in ranked), default=0.0)
        if min_score > 0.0:
            if reranked:
                sem_floor = 0.850 if min_score >= 0.80 else 0.80
                ranked = [
                    h for h in ranked
                    if (h["score"] >= min_score and h.get("sem", 0.0) >= sem_floor)
                    or h.get("sem", 0.0) >= 0.895
                ]
            else:
                ranked = [h for h in ranked if h["score"] >= min_score]

        ms = (time.perf_counter() - t0) * 1000.0
        result = {
            "ok": True,
            "query": query,
            "terms": terms,
            "shards": [os.path.basename(s) for s in active_shards],
            "reranked": reranked,
            "max_score": round(max_score, 4),
            "max_sem": round(max_sem, 4),
            "ms": round(ms, 2),
            "hits": ranked[:top_k],
        }
        with self._cache_lock:
            self._cache[ck] = (time.monotonic(), result)
            self._cache.move_to_end(ck)
            while len(self._cache) > 512:
                self._cache.popitem(last=False)
        return result

    def stats(self) -> dict[str, Any]:
        out = {}
        for p in self.list_shards():
            name = os.path.basename(p)
            try:
                conn = self._get_conn(p)
                cnt = conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
                out[name] = {"docs": cnt, "size_mb": round(os.path.getsize(p) / 1048576.0, 2)}
            except Exception as e:
                out[name] = {"error": str(e)}
        return {"ok": True, "bge_url": bool(self.bge_url), "shards": out}


class FastThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def get_request(self):
        conn, addr = super().get_request()
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        return conn, addr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-dir", default=os.environ.get("HIVE_RAG_DB_DIR", "./rag-db"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--embed-url", "--bge-url", dest="bge_url", default=os.environ.get("HIVE_RAG_EMBED_URL", os.environ.get("BGE_M3_URL", "")))
    args = ap.parse_args()

    rag = MultiShardRAG(args.db_dir, args.bge_url)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):
            pass

        def _send(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path.startswith("/health") or self.path.startswith("/stats"):
                self._send(200, rag.stats())
            else:
                self._send(404, {"ok": False})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(n)) if n > 0 else {}
            if self.path.startswith("/search"):
                q = str(body.get("query") or "")
                top_k = max(1, min(20, int(body.get("top_k") or 5)))
                use_rerank = bool(body.get("rerank", True))
                min_score = max(0.0, min(1.0, float(body.get("min_score") or 0.0)))
                self._send(200, rag.search(q, top_k=top_k, use_rerank=use_rerank, min_score=min_score))
            else:
                self._send(404, {"ok": False})

    srv = FastThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[local-rag] listening on http://{args.host}:{args.port} db_dir={args.db_dir} bge={args.bge_url or 'off'}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
