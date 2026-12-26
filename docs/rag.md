# Local Hybrid RAG Platform

Eke Hive includes a built-in, zero-VRAM **Local Hybrid RAG platform** (`tools/rag/`) that works across **all served model families** (Muse Glimmer, DeepSeek-V4.1-Flash, GLM, Qwen, etc.). The repository ships the retrieval, reranking, and indexing platform; **you supply your own knowledge shards** (Markdown documentation, Git knowledge repositories, Wikipedia/DevDocs SQLite shards, or legal/reference corpora) in a local directory outside the repository.

---

## Architecture

```
Client request -> hive_server.py (pre-retrieval gate, fail-open)
                      │
                      ▼ HTTP POST http://127.0.0.1:8095/search (~20-50 ms)
               tools/rag/rag_server.py
                 ├─ Multi-shard SQLite FTS5 (auto-discovers *.db, zero-downtime hot-reload)
                 ├─ Domain & language-aware routing (legal shards gated on legal cues, exact article lookup)
                 ├─ Fast lexical pre-gate (skips CPU rerank on casual/non-matching queries in 1-12 ms)
                 └─ Optional semantic reranker (0 B VRAM, CPU FP32, Keep-Alive HTTP, offline-first cache)
                       │
                       ▼ HTTP POST http://127.0.0.1:8013/v1/embeddings (~15-35 ms, LRU cached)
                 tools/rag/embed_server.py (intfloat/multilingual-e5-small on CPU)
```

### Key Properties
- **Zero VRAM footprint**: Both `rag_server.py` (SQLite FTS5) and `embed_server.py` (`intfloat/multilingual-e5-small` on CPU with a 16,384-entry SHA-1 LRU cache) run strictly on CPU (`CUDA_VISIBLE_DEVICES=""`), keeping 100% of GPU memory available for model weights and KV cache.
- **Model-agnostic integration**: `server/hive_server.py` injects retrieved passages transparently before inference across every Eke Hive family, with **multi-turn KV cache preservation** (`RAG_MEMO`) so follow-up turns do not invalidate prefix KV caches.
- **Zero-downtime shard hot-mount**: Dropping or atomically replacing any `*.db` file in `--db-dir` is detected automatically via file `mtime` without restarting `rag_server.py`.
- **Fail-open latency protection**: If the RAG server is offline or exceeds `HIVE_LOCAL_RAG_TIMEOUT_S` (default `0.50 s`), `hive_server.py` bypasses retrieval cleanly with a 30-second backoff so chat latency never stalls.

---

## Quick Start

### 1. Index Your Own Corpus into a SQLite FTS5 Shard

Any Markdown, plain-text, or Git repository directory can be indexed with `tools/rag/index_markdown.py`:

```bash
# Index a documentation or notes folder
python3 tools/rag/index_markdown.py \
  --src-dir /path/to/your-docs \
  --out-db ./rag-db/my_docs.db \
  --source my-docs \
  --lang en

# Index a Korean statute/legal Markdown repository (article-level splitting on 제N조)
python3 tools/rag/index_markdown.py \
  --src-dir /path/to/legal-repo \
  --out-db ./rag-db/kr_law.db \
  --source kr-law \
  --lang ko \
  --split-articles
```

You can place as many `*.db` shards as you like inside `./rag-db/` (e.g., Wikipedia dumps, DevDocs, RFCs, internal engineering wikis, or public legal repositories).

#### SQLite Shard Schema
Custom indexers can write any `.db` shard following this standard schema:

```sql
CREATE TABLE docs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    title_lc TEXT NOT NULL,
    source TEXT NOT NULL,
    lang TEXT NOT NULL,
    lead TEXT NOT NULL,
    body TEXT NOT NULL,
    rel_path TEXT DEFAULT ''
);
CREATE INDEX idx_docs_title_lc ON docs(title_lc);
CREATE VIRTUAL TABLE docs_fts USING fts5(
    title, body,
    content='docs', content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);
```

### 2. Start the Local Hybrid RAG Platform

```bash
# Requires: torch, transformers, fastapi, uvicorn (for embed_server.py)
# rag_server.py itself uses only the Python standard library (sqlite3 + http.server)
HIVE_RAG_DB_DIR=./rag-db ./scripts/hive-rag-start.sh
```

To run FTS5-only without the CPU semantic reranker (zero third-party Python dependencies):

```bash
HIVE_RAG_DB_DIR=./rag-db HIVE_RAG_EMBED=0 ./scripts/hive-rag-start.sh
```

Verify health and test a query:

```bash
curl -s http://127.0.0.1:8095/health | python3 -m json.tool
curl -s -X POST http://127.0.0.1:8095/search \
  -H "Content-Type: application/json" \
  -d '{"query": "your test query", "top_k": 3, "min_score": 0.85}' | python3 -m json.tool
```

### 3. Connect Eke Hive (`hive-start.sh` / `hive_server.py`)

`scripts/hive-start.sh` automatically detects a running RAG server on `http://127.0.0.1:8095/health` and enables pre-retrieval unless explicitly disabled. You can also configure it via environment variables:

| Variable | Default | Description |
|---|---|---|
| `HIVE_LOCAL_RAG_DEFAULT` | `off` (auto `pre` when `:8095` is live) | Retrieval mode: `pre` (pre-retrieval injection) or `off` |
| `HIVE_LOCAL_RAG_URL` | `http://127.0.0.1:8095` | Base URL of `tools/rag/rag_server.py` |
| `HIVE_LOCAL_RAG_MIN_SCORE` | `0.85` | Calibrated score threshold (suppresses casual chat noise) |
| `HIVE_LOCAL_RAG_TOP_K` | `2` | Maximum passages injected per turn |
| `HIVE_LOCAL_RAG_TIMEOUT_S` | `0.50` | Per-request fail-open timeout in seconds |

#### Per-Request Override Header

Clients can override RAG behavior per request using the `X-Hive-Rag` HTTP header:
- `X-Hive-Rag: off` — disable retrieval for that request (recommended for benchmarks or pure creative writing).
- `X-Hive-Rag: pre` — force pre-retrieval even if the server default is `off`.

---

## Periodic Corpus Sync Pattern

Because `index_markdown.py` writes to a temporary `.db.tmp` file and atomically replaces the target `.db` via `os.replace`, you can refresh Git-backed corpora safely on a cron or `systemd` timer without restarting `rag_server.py` or `hived`:

```bash
git -C /path/to/public-repo pull --ff-only && \
python3 tools/rag/index_markdown.py \
  --src-dir /path/to/public-repo \
  --out-db ./rag-db/public_repo.db \
  --source public-repo \
  --lang ko
```
