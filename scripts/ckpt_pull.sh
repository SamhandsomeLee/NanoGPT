#!/usr/bin/env bash
# Pull ckpt/ from external storage. Uses the same CKPT_BACKEND / CKPT_REMOTE as ckpt_push.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CKPT_DIR="${CKPT_DIR:-$ROOT/ckpt}"
CKPT_BACKEND="${CKPT_BACKEND:-}"

if [[ -z "$CKPT_BACKEND" ]]; then
  echo "ERROR: set CKPT_BACKEND to one of: local, oss, hf, scp" >&2
  exit 1
fi

mkdir -p "$CKPT_DIR"

case "$CKPT_BACKEND" in
  local)
    CKPT_REMOTE="${CKPT_REMOTE:-/tmp/nanogpt-ckpt-remote}"
    if [[ ! -d "$CKPT_REMOTE" ]]; then
      echo "ERROR: remote dir not found: $CKPT_REMOTE" >&2
      exit 1
    fi
    rsync -a --delete "$CKPT_REMOTE/" "$CKPT_DIR/"
    echo "OK: pulled $CKPT_REMOTE -> $CKPT_DIR"
    ;;
  oss)
    : "${CKPT_REMOTE:?set CKPT_REMOTE=oss://YOUR_BUCKET/gpt-124m-ckpt/}"
    ossutil cp -r "$CKPT_REMOTE" "$CKPT_DIR/" --update
    echo "OK: pulled $CKPT_REMOTE -> $CKPT_DIR"
    ;;
  hf)
    : "${CKPT_REMOTE:?set CKPT_REMOTE=YOUR_HF_USERNAME/gpt-124m-ckpt}"
    hf download "$CKPT_REMOTE" --local-dir "$CKPT_DIR" --repo-type model
    echo "OK: pulled hf://$CKPT_REMOTE -> $CKPT_DIR"
    ;;
  scp)
    : "${CKPT_REMOTE:?set CKPT_REMOTE=user@host:~/backup/gpt-124m-ckpt/}"
    scp -r "$CKPT_REMOTE"* "$CKPT_DIR/"
    echo "OK: pulled $CKPT_REMOTE -> $CKPT_DIR"
    ;;
  *)
    echo "ERROR: unknown CKPT_BACKEND=$CKPT_BACKEND (use local|oss|hf|scp)" >&2
    exit 1
    ;;
esac
