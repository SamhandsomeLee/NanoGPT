#!/usr/bin/env bash
# PT-D1: chat-only SFT in tmux-friendly foreground process.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source scripts/env.sh

mkdir -p logs ckpt/pretrain ckpt/sft_chat

# Stage bins to /dev/shm for IO (no-op copy if already there).
bash scripts/stage_sft_to_shm.sh chat_only
export SFT_DATA_DIR=/dev/shm/sft_chat_only

# Preserve pretrain base separately from SFT checkpoints.
if [[ ! -f ckpt/pretrain/ckpt_final.pt ]]; then
  latest="$(ls -1 ckpt/ckpt_step_*.pt 2>/dev/null | sort -V | tail -1 || true)"
  if [[ -z "$latest" ]]; then
    echo "ERROR: no pretrain ckpt in ckpt/; train pretrain first or set --init-from" >&2
    exit 1
  fi
  cp "$latest" ckpt/pretrain/ckpt_final.pt
  echo "init base -> ckpt/pretrain/ckpt_final.pt (from $(basename "$latest"))"
fi

export TRAIN_LOG_CSV="${TRAIN_LOG_CSV:-$ROOT/logs/sft_chat.csv}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export CKPT_DIR="$ROOT/ckpt/sft_chat"

exec python -m src.train_sft \
  --data-dir "$SFT_DATA_DIR" \
  --ckpt-dir "$CKPT_DIR" \
  --init-from "$ROOT/ckpt/pretrain/ckpt_final.pt" \
  --micro-batch 32 \
  --seq-len 1024 \
  --grad-accum 4 \
  --epochs 3 \
  --peak-lr 2e-5 \
  --min-lr 2e-6 \
  --warmup-steps 50 \
  --weight-decay 0.0 \
  --clip-grad 1.0 \
  --eval-every 200 \
  --val-batches 20 \
  --dtype bf16 \
  --use-compile \
  "$@"
