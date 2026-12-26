#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
# Launch the Eke Hive Local Hybrid RAG platform (optional zero-VRAM CPU reranker + multi-shard FTS5 server).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DB_DIR="${HIVE_RAG_DB_DIR:-${ROOT}/rag-db}"
RAG_HOST="${HIVE_RAG_HOST:-127.0.0.1}"
RAG_PORT="${HIVE_RAG_PORT:-8095}"
EMBED_ON="${HIVE_RAG_EMBED:-1}"
EMBED_HOST="${HIVE_EMBED_HOST:-127.0.0.1}"
EMBED_PORT="${HIVE_EMBED_PORT:-8013}"
EMBED_MODEL="${HIVE_EMBED_MODEL:-intfloat/multilingual-e5-small}"
EMBED_THREADS="${HIVE_EMBED_THREADS:-16}"
EMBED_MAX_LENGTH="${HIVE_EMBED_MAX_LENGTH:-72}"
EMBED_PYTHON="${HIVE_EMBED_PYTHON:-python3}"
RAG_PYTHON="${HIVE_RAG_PYTHON:-python3}"

mkdir -p "$DB_DIR"

EMBED_PID=""
cleanup() {
  if [[ -n "$EMBED_PID" ]] && kill -0 "$EMBED_PID" 2>/dev/null; then
    kill "$EMBED_PID" 2>/dev/null || true
    wait "$EMBED_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

EMBED_URL=""
if [[ "$EMBED_ON" != "0" ]]; then
  EMBED_URL="http://${EMBED_HOST}:${EMBED_PORT}"
  echo "[hive-rag] starting CPU reranker (${EMBED_MODEL}, threads=${EMBED_THREADS}) on ${EMBED_URL}..."
  "$EMBED_PYTHON" -u "${ROOT}/tools/rag/embed_server.py" \
    --host "$EMBED_HOST" \
    --port "$EMBED_PORT" \
    --model "$EMBED_MODEL" \
    --threads "$EMBED_THREADS" \
    --max-length "$EMBED_MAX_LENGTH" &
  EMBED_PID=$!
  for _ in $(seq 1 60); do
    if curl -fsS "${EMBED_URL}/health" >/dev/null 2>&1; then
      break
    fi
    sleep 0.5
  done
fi

echo "[hive-rag] starting multi-shard FTS5 server on http://${RAG_HOST}:${RAG_PORT} (db_dir=${DB_DIR})..."
exec "$RAG_PYTHON" -u "${ROOT}/tools/rag/rag_server.py" \
  --db-dir "$DB_DIR" \
  --host "$RAG_HOST" \
  --port "$RAG_PORT" \
  ${EMBED_URL:+--embed-url "$EMBED_URL"}
