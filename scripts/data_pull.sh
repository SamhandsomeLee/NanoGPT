#!/usr/bin/env bash
# Pull data/sft/ from external storage (mirror ckpt_pull.sh).
#
# Example:
#   source scripts/env.sh
#   DATA_TIER=bins bash scripts/data_pull.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SFT_ROOT="${SFT_ROOT:-$ROOT/data/sft}"
STAGE_DIR="${STAGE_DIR:-/tmp/nanogpt-sft-pull}"
DATA_BACKEND="${DATA_BACKEND:-${CKPT_BACKEND:-}}"
DATA_REMOTE="${SFT_DATA_REMOTE:-${DATA_REMOTE:-}}"

if [[ -z "$DATA_BACKEND" ]]; then
  echo "ERROR: set DATA_BACKEND or CKPT_BACKEND (local|oss|hf|scp)" >&2
  exit 1
fi

mkdir -p "$SFT_ROOT" "$STAGE_DIR"

DATA_DIR="$STAGE_DIR" CKPT_DIR="$STAGE_DIR" CKPT_BACKEND="$DATA_BACKEND" CKPT_REMOTE="$DATA_REMOTE" \
  bash "$ROOT/scripts/ckpt_pull.sh"

if [[ -z "$(find "$STAGE_DIR" -type f | head -1)" ]]; then
  echo "ERROR: remote appears empty: $DATA_REMOTE" >&2
  exit 1
fi

# Merge into project data/sft (do not delete unrelated local tiers).
shopt -s nullglob
for item in "$STAGE_DIR"/*; do
  name="$(basename "$item")"
  mkdir -p "$SFT_ROOT/$name"
  if [[ -d "$item" ]]; then
    cp -a "$item/." "$SFT_ROOT/$name/"
  else
    cp -a "$item" "$SFT_ROOT/$name"
  fi
done

echo "OK: pulled $DATA_REMOTE -> $SFT_ROOT"
du -sh "$SFT_ROOT"/* 2>/dev/null || true
