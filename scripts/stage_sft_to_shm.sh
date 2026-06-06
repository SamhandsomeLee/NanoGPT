#!/usr/bin/env bash
# Copy SFT .bin shards to /dev/shm for fast training IO.
#
# Usage:
#   bash scripts/stage_sft_to_shm.sh chat_only
#   bash scripts/stage_sft_to_shm.sh full
#   export SFT_DATA_DIR=/dev/shm/sft_chat_only
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODE="${1:-chat_only}"
SRC="${SFT_SRC:-$ROOT/data/sft/$MODE}"
DST="${SFT_SHM_DIR:-/dev/shm/sft_$MODE}"

if [[ "$MODE" != "chat_only" && "$MODE" != "full" ]]; then
  echo "ERROR: mode must be chat_only or full (got $MODE)" >&2
  exit 1
fi

for f in train.tokens.bin train.labels.bin val.tokens.bin val.labels.bin; do
  if [[ ! -f "$SRC/$f" ]]; then
    echo "ERROR: missing $SRC/$f (run prepare_sft_bin.py or data_pull.sh first)" >&2
    exit 1
  fi
done

mkdir -p "$DST"
cp -f "$SRC/"*.bin "$SRC/meta.json" "$DST/"
echo "OK: staged $SRC -> $DST"
du -sh "$DST"
echo "export SFT_DATA_DIR=$DST"
