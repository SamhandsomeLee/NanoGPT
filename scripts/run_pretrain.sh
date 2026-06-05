#!/usr/bin/env bash
# GPT-124M pretrain on A100-40G (classic hyperparams). Run from project root or tmux.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source scripts/env.sh

mkdir -p logs ckpt

# wandb optional; use disabled if not installed
export WANDB_MODE="${WANDB_MODE:-disabled}"

exec python -m src.train_pretrain \
  --micro-batch 32 \
  --seq-len 1024 \
  --grad-accum 16 \
  --total-steps 5000 \
  --peak-lr 6e-4 \
  --min-lr 6e-5 \
  --warmup-steps 150 \
  --weight-decay 0.1 \
  --adam-eps 1e-8 \
  --clip-grad 1.0 \
  --dtype bf16 \
  --use-compile \
  --eval-every 250 \
  --val-batches 20 \
  "$@"
