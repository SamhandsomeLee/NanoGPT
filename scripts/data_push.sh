#!/usr/bin/env bash
# Push data/sft/ to external storage (mirror ckpt_push.sh).
#
# Tiers (set DATA_TIER):
#   bins       — chat_only + full .bin only (~192MB, enough to train)
#   converted  — + converted JSONL (~547MB, can re-pack bins locally)
#   all        — + raw JSONL (~766MB, full reproducibility without re-download)
#
# Example:
#   source scripts/env.sh
#   DATA_TIER=bins bash scripts/data_push.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SFT_ROOT="${SFT_ROOT:-$ROOT/data/sft}"
STAGE_DIR="${STAGE_DIR:-/tmp/nanogpt-sft-push}"
DATA_BACKEND="${DATA_BACKEND:-${CKPT_BACKEND:-}}"
DATA_REMOTE="${SFT_DATA_REMOTE:-${DATA_REMOTE:-}}"
DATA_TIER="${DATA_TIER:-bins}"

if [[ -z "$DATA_BACKEND" ]]; then
  echo "ERROR: set DATA_BACKEND or CKPT_BACKEND (local|oss|hf|scp)" >&2
  exit 1
fi

if [[ ! -d "$SFT_ROOT" ]]; then
  echo "ERROR: SFT_ROOT not found: $SFT_ROOT" >&2
  exit 1
fi

rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"

case "$DATA_TIER" in
  bins)
    for sub in chat_only full; do
      if [[ -d "$SFT_ROOT/$sub" ]]; then
        mkdir -p "$STAGE_DIR/$sub"
        cp -a "$SFT_ROOT/$sub/"*.bin "$SFT_ROOT/$sub/meta.json" "$STAGE_DIR/$sub/" 2>/dev/null || true
      fi
    done
    ;;
  converted)
    for sub in chat_only full converted; do
      [[ -d "$SFT_ROOT/$sub" ]] && cp -a "$SFT_ROOT/$sub" "$STAGE_DIR/"
    done
    ;;
  all)
    cp -a "$SFT_ROOT/." "$STAGE_DIR/"
    ;;
  *)
    echo "ERROR: DATA_TIER must be bins|converted|all (got $DATA_TIER)" >&2
    exit 1
    ;;
esac

if [[ -z "$(find "$STAGE_DIR" -type f | head -1)" ]]; then
  echo "ERROR: nothing to push under $STAGE_DIR (run prepare_sft_* first?)" >&2
  exit 1
fi

echo "staging tier=$DATA_TIER -> $STAGE_DIR"
du -sh "$STAGE_DIR"

DATA_DIR="$STAGE_DIR" CKPT_DIR="$STAGE_DIR" CKPT_BACKEND="$DATA_BACKEND" CKPT_REMOTE="$DATA_REMOTE" \
  bash "$ROOT/scripts/ckpt_push.sh"

echo "OK: pushed SFT data tier=$DATA_TIER -> $DATA_REMOTE"
