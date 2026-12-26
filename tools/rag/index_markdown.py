#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Generic Markdown / plain-text directory indexer for Eke Hive Local Hybrid RAG.

Indexes any directory tree of `.md`, `.mdx`, `.txt`, or `.rst` files (including cloned public
knowledge Git repositories, API docs, or legal/reference corpora) into a standard SQLite FTS5
shard (`docs` + `docs_fts`) that `tools/rag/rag_server.py` hot-mounts with zero downtime.

Usage:
    python3 tools/rag/index_markdown.py \\
        --src-dir ./my-docs \\
        --out-db ./rag-db/my_docs.db \\
        --source my-docs \\
        --lang en
"""
from __future__ import annotations

import argparse
import os
import re
import sqlite3
import time
from pathlib import Path

HEADING_RE = re.compile(r"(?m)^(#{1,4})\s+(.+?)\s*$")
ARTICLE_RE = re.compile(r"(?m)^(?:##\s*)?(제\d+조(?:의\d+)?(?:\([^)]*\))?)")
YAML_FRONT_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
WS_RE = re.compile(r"\n{3,}")

DEFAULT_EXTS = (".md", ".mdx", ".txt", ".rst")


def clean_markdown(text: str) -> str:
    text = YAML_FRONT_RE.sub("", text)
    text = MD_LINK_RE.sub(r"\1", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = WS_RE.sub("\n\n", text)
    return text.strip()


def split_chunks(title: str, text: str, max_chars: int, split_articles: bool) -> list[tuple[str, str]]:
    if not text:
        return []
    if split_articles:
        matches = list(ARTICLE_RE.finditer(text))
        if len(matches) >= 2:
            out: list[tuple[str, str]] = []
            for i, m in enumerate(matches):
                start = m.start()
                end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                art = m.group(1).strip()
                body = text[start:end].strip()
                if len(body) >= 30:
                    out.append((f"{title} {art}".strip(), body[:max_chars]))
            if out:
                return out

    # Split by markdown headings if large
    if len(text) > max_chars:
        heads = list(HEADING_RE.finditer(text))
        if len(heads) >= 2:
            out = []
            for i, m in enumerate(heads):
                start = m.start()
                end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
                sub_title = m.group(2).strip()
                body = text[start:end].strip()
                if len(body) >= 40:
                    sec_title = title if sub_title.lower() == title.lower() else f"{title} — {sub_title}"
                    for off in range(0, len(body), max_chars):
                        chunk = body[off : off + max_chars].strip()
                        if len(chunk) >= 40:
                            out.append((sec_title, chunk))
            if out:
                return out

    # Fixed-size paragraph-aware chunking
    if len(text) <= max_chars:
        return [(title, text)]
    chunks: list[tuple[str, str]] = []
    buf: list[str] = []
    cur_len = 0
    for para in text.split("\n\n"):
        p = para.strip()
        if not p:
            continue
        if cur_len + len(p) + 2 > max_chars and buf:
            chunks.append((title, "\n\n".join(buf)))
            buf = [p[:max_chars]]
            cur_len = len(buf[0])
        else:
            buf.append(p)
            cur_len += len(p) + 2
    if buf:
        chunks.append((title, "\n\n".join(buf)))
    return chunks


def init_schema(con: sqlite3.Connection) -> None:
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("PRAGMA temp_store=MEMORY")
    con.executescript(
        """
        CREATE TABLE docs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            title_lc TEXT NOT NULL,
            source TEXT NOT NULL,
            lang TEXT NOT NULL,
            lead TEXT NOT NULL,
            body TEXT NOT NULL,
            rel_path TEXT NOT NULL
        );
        CREATE INDEX idx_docs_title_lc ON docs(title_lc);
        CREATE VIRTUAL TABLE docs_fts USING fts5(
            title, body,
            content='docs', content_rowid='id',
            tokenize='unicode61 remove_diacritics 2'
        );
        """
    )


def index_directory(
    src_dir: Path,
    out_db: Path,
    source: str,
    lang: str,
    max_chars: int,
    split_articles: bool,
    exts: tuple[str, ...],
) -> tuple[int, int]:
    t0 = time.perf_counter()
    out_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = out_db.with_suffix(".db.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    con = sqlite3.connect(str(tmp_db))
    init_schema(con)

    n_files = 0
    n_docs = 0
    batch: list[tuple[str, str, str, str, str, str, str]] = []

    def flush():
        nonlocal n_docs
        if not batch:
            return
        con.executemany(
            "INSERT INTO docs(title, title_lc, source, lang, lead, body, rel_path) VALUES (?,?,?,?,?,?,?)",
            batch,
        )
        n_docs += len(batch)
        batch.clear()

    for root, dirs, files in os.walk(src_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in ("node_modules", "__pycache__"))
        for fn in sorted(files):
            if not fn.lower().endswith(exts):
                continue
            p = Path(root) / fn
            rel = str(p.relative_to(src_dir))
            try:
                raw = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            text = clean_markdown(raw)
            if len(text) < 40:
                continue
            # Prefer first H1 heading; fallback to file stem / parent folder
            m = HEADING_RE.search(text)
            title = m.group(2).strip() if (m and m.group(1) == "#") else p.stem.replace("_", " ").replace("-", " ")
            if len(title) < 2:
                title = p.parent.name
            n_files += 1
            for c_title, c_body in split_chunks(title, text, max_chars, split_articles):
                lead = re.sub(r"\s+", " ", c_body)[:280]
                batch.append((c_title, c_title.lower(), source, lang, lead, c_body, rel))
                if len(batch) >= 2000:
                    flush()
    flush()
    con.execute("INSERT INTO docs_fts(docs_fts) VALUES('rebuild')")
    con.execute("INSERT INTO docs_fts(docs_fts) VALUES('optimize')")
    con.commit()
    con.close()

    os.replace(tmp_db, out_db)
    dt = time.perf_counter() - t0
    mb = out_db.stat().st_size / 1048576.0
    print(f"[index_markdown] {out_db.name}: {n_files:,} files -> {n_docs:,} chunks ({mb:.1f} MB) in {dt:.1f}s")
    return n_files, n_docs


def main() -> None:
    ap = argparse.ArgumentParser(description="Index a Markdown/text directory into an Eke Hive RAG SQLite FTS5 shard.")
    ap.add_argument("--src-dir", required=True, help="Root directory containing Markdown/text files")
    ap.add_argument("--out-db", required=True, help="Output SQLite .db shard path")
    ap.add_argument("--source", default="local-docs", help="Short source label stored in docs.source")
    ap.add_argument("--lang", default="en", help="Primary language tag (e.g., en, ko, mixed)")
    ap.add_argument("--max-chars", type=int, default=2400, help="Maximum characters per indexed chunk")
    ap.add_argument("--split-articles", action="store_true", help="Split Korean statute-style articles (제N조)")
    ap.add_argument("--exts", default=",".join(DEFAULT_EXTS), help="Comma-separated file extensions to index")
    args = ap.parse_args()
    exts = tuple(e.strip().lower() for e in args.exts.split(",") if e.strip())
    index_directory(Path(args.src_dir), Path(args.out_db), args.source, args.lang, args.max_chars, args.split_articles, exts)


if __name__ == "__main__":
    main()
