#!/usr/bin/env bash
# Push ckpt/ to OSS every N minutes. Run inside tmux ckpt window.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source scripts/env.sh

INTERVAL="${CKPT_SYNC_INTERVAL_SEC:-600}"

if [[ -z "${CKPT_BACKEND:-}" || -z "${CKPT_REMOTE:-}" ]]; then
  echo "ERROR: set CKPT_BACKEND and CKPT_REMOTE in scripts/env.sh" >&2
  exit 1
fi

echo "ckpt sync: every ${INTERVAL}s -> $CKPT_REMOTE"
while true; do
  if [[ -d "$ROOT/ckpt" ]] && ls "$ROOT/ckpt"/ckpt_step_*.pt >/dev/null 2>&1; then
    echo "[$(date '+%F %T')] pushing ckpt..."
    bash "$ROOT/scripts/ckpt_push.sh" || echo "WARN: push failed, retry next round"
  else
    echo "[$(date '+%F %T')] no ckpt yet, skip"
  fi
  sleep "$INTERVAL"
done
