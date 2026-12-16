#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
# Start the System One decision server (server/decision/decision_server.py on libhive_decision.so) in its own container.
#   scripts/decision-start.sh [--build DIR] [--port P] [--max-tokens N] [--wait]
#   Normally reached through scripts/hive-start.sh when HIVE_CKPT contains decision_config.json (or HIVE_MODEL_FAMILY=decision).
#   Settings: config/decision.env (HIVE_CONTAINER hive_decision, HIVE_PORT 8442, HIVE_DECISION_MAX_TOKENS 16384).
#   HIVE_VRAM_LIMIT_MB caps the engine's startup footprint; HIVE_DECISION_EMBED_HOST=1 places embed_tokens in mapped host RAM.
#   HIVE_DRY_RUN=1 prints the resolved settings and stops.
set -u
. "$(dirname "$0")/lib.sh"
: "${HIVE_MODEL_FAMILY:=decision}"; export HIVE_MODEL_FAMILY
hive_load_config; hive_need_ckpt
BUILD=build
wait_ready=0
while [ $# -gt 0 ]; do
  case "$1" in
    --port) HIVE_PORT=$2; shift 2 ;;
    --max-tokens|--max-ctx) HIVE_DECISION_MAX_TOKENS=$2; shift 2 ;;
    --build) BUILD=$2; shift 2 ;;
    --wait) wait_ready=1; shift ;;
    *) echo "decision-start.sh: unknown argument '$1'" >&2; exit 1 ;;
  esac
done
: "${HIVE_PORT:=8442}" "${HIVE_DECISION_MAX_TOKENS:=16384}" "${HIVE_DECISION_SERVED_NAME:=karpo-decision-31b}" "${HIVE_BIND:=127.0.0.1}"
: "${HIVE_CONTAINER:=hive_decision}" "${HIVE_IMAGE:=eke-hive:latest}" "${HIVE_GPU:=0}" "${HIVE_DOCKER_RESTART:=no}"
LIB=engine/$BUILD/libhive_decision.so
vram_limit=${HIVE_VRAM_LIMIT_MB:-}
case "$vram_limit" in ""|0) vram_limit= ;; *[!0-9]*) echo "HIVE_VRAM_LIMIT_MB=$vram_limit is not a whole number of MiB — ignored" >&2; vram_limit= ;; esac
ARGS=(--ckpt "$HIVE_CKPT_MOUNT" --host "$HIVE_BIND" --port "$HIVE_PORT" --served-model-name "$HIVE_DECISION_SERVED_NAME"
      --max-tokens "$HIVE_DECISION_MAX_TOKENS" --lib "/hive/$LIB" ${vram_limit:+--vram-limit-mb "$vram_limit"})
case "${HIVE_DRY_RUN:-}" in ""|0) ;; *)
  echo "[dry-run] container $HIVE_CONTAINER · image $HIVE_IMAGE · gpu $HIVE_GPU · checkpoint $HIVE_CKPT -> $HIVE_CKPT_MOUNT"
  echo "[dry-run] library: $LIB$([ -f "$HIVE_ROOT/$LIB" ] || echo " (not built)")"
  echo "[dry-run] server: python3 server/decision/decision_server.py ${ARGS[*]}"
  exit 0 ;;
esac
[ -f "$HIVE_ROOT/$LIB" ] || { echo "$LIB not found — build the hive_decision target first" >&2; exit 1; }
need_mb=${vram_limit:-23000}
free_mb=$(nvidia-smi -i "$HIVE_GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
if [ -n "$free_mb" ] && [ "$free_mb" -lt "$need_mb" ]; then
  echo "free VRAM $free_mb MiB < needed $need_mb MiB — decision engine cannot start beside current GPU users" >&2; exit 1
fi
mkdir -p "$HIVE_STATE_DIR/logs"
docker rm -f "$HIVE_CONTAINER" >/dev/null 2>&1
TZ_MOUNT=()
[ -e /etc/localtime ] && TZ_MOUNT=(-v /etc/localtime:/etc/localtime:ro)
docker run -d --name "$HIVE_CONTAINER" --restart "$HIVE_DOCKER_RESTART" --gpus "device=$HIVE_GPU" -u "$(id -u):$(id -g)" \
  -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  ${HIVE_DECISION_EMBED_HOST:+-e HIVE_DECISION_EMBED_HOST="$HIVE_DECISION_EMBED_HOST"} \
  ${HIVE_DECISION_VISION:+-e HIVE_DECISION_VISION="$HIVE_DECISION_VISION"} \
  ${vram_limit:+-e HIVE_VRAM_LIMIT_MB="$vram_limit"} \
  "${TZ_MOUNT[@]}" \
  --network host \
  -v "$HIVE_CKPT":"$HIVE_CKPT_MOUNT":ro -v "$HIVE_ROOT":/hive -v "$HIVE_STATE_DIR":/out -w /hive \
  --entrypoint bash "$HIVE_IMAGE" -c 'exec python3 /hive/server/decision/decision_server.py "$@" >> /out/logs/decision_server.log 2>&1' decision "${ARGS[@]}" >/dev/null ||
  { echo "docker run failed" >&2; exit 1; }
echo "$HIVE_CONTAINER starting — log $HIVE_STATE_DIR/logs/decision_server.log · API $HIVE_BIND:$HIVE_PORT (/v1/systemone, /health)"
if [ "$wait_ready" = 1 ]; then
  for _ in $(seq 1 180); do
    curl -sf "http://$HIVE_BIND:$HIVE_PORT/health" >/dev/null 2>&1 && { echo "$HIVE_CONTAINER ready"; exit 0; }
    [ "$(docker container inspect -f '{{.State.Running}}' "$HIVE_CONTAINER" 2>/dev/null)" = true ] ||
      { echo "$HIVE_CONTAINER exited — tail of the log:" >&2; tail -15 "$HIVE_STATE_DIR/logs/decision_server.log" >&2; exit 1; }
    sleep 1
  done
  echo "$HIVE_CONTAINER not ready after 180 s" >&2; exit 1
fi
