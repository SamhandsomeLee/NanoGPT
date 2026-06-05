#!/usr/bin/env bash
# Push ckpt/ to external storage. Configure ONE backend via env vars.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CKPT_DIR="${CKPT_DIR:-$ROOT/ckpt}"
CKPT_BACKEND="${CKPT_BACKEND:-}"

if [[ -z "$CKPT_BACKEND" ]]; then
  echo "ERROR: set CKPT_BACKEND to one of: local, oss, hf, scp" >&2
  echo "  local smoke test: CKPT_BACKEND=local CKPT_REMOTE=/tmp/nanogpt-ckpt-remote bash scripts/ckpt_push.sh" >&2
  exit 1
fi

if [[ ! -d "$CKPT_DIR" ]]; then
  echo "ERROR: CKPT_DIR not found: $CKPT_DIR" >&2
  exit 1
fi

case "$CKPT_BACKEND" in
  local)
    CKPT_REMOTE="${CKPT_REMOTE:-/tmp/nanogpt-ckpt-remote}"
    mkdir -p "$CKPT_REMOTE"
    rsync -a --delete "$CKPT_DIR/" "$CKPT_REMOTE/"
    echo "OK: pushed $CKPT_DIR -> $CKPT_REMOTE"
    ;;
  oss)
    : "${CKPT_REMOTE:?set CKPT_REMOTE=oss://YOUR_BUCKET/gpt-124m-ckpt/}"
    ossutil cp -r "$CKPT_DIR/" "$CKPT_REMOTE" --update
    echo "OK: pushed $CKPT_DIR -> $CKPT_REMOTE"
    ;;
  hf)
    : "${CKPT_REMOTE:?set CKPT_REMOTE=YOUR_HF_USERNAME/gpt-124m-ckpt}"
    hf upload "$CKPT_REMOTE" "$CKPT_DIR" --repo-type model
    echo "OK: pushed $CKPT_DIR -> hf://$CKPT_REMOTE"
    ;;
  scp)
    : "${CKPT_REMOTE:?set CKPT_REMOTE=user@host:~/backup/gpt-124m-ckpt/}"
    scp -r "$CKPT_DIR/" "$CKPT_REMOTE"
    echo "OK: pushed $CKPT_DIR -> $CKPT_REMOTE"
    ;;
  *)
    echo "ERROR: unknown CKPT_BACKEND=$CKPT_BACKEND (use local|oss|hf|scp)" >&2
    exit 1
    ;;
esac
