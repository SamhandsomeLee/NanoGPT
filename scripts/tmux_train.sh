#!/usr/bin/env bash
# Manage a persistent tmux session for long training on remote A100.
#
# Usage:
#   bash scripts/tmux_train.sh          # attach if exists, else create
#   bash scripts/tmux_train.sh new      # force new session
#   bash scripts/tmux_train.sh attach   # attach only (fail if missing)
#   bash scripts/tmux_train.sh status   # list session / GPU snapshot
#
# Inside tmux:
#   Ctrl+D              detach (training keeps running)
#   Ctrl+B then d       detach (default tmux)
#   Ctrl+B then c       new window (e.g. ckpt sync)
#   Ctrl+B then 1/2     switch window
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SESSION="${TMUX_TRAIN_SESSION:-nanogpt-train}"
WINDOW_TRAIN="${TMUX_TRAIN_WINDOW:-train}"
WINDOW_CKPT="${TMUX_CKPT_WINDOW:-ckpt}"

cmd="${1:-start}"

session_exists() {
  tmux has-session -t "$SESSION" 2>/dev/null
}

create_session() {
  tmux new-session -d -s "$SESSION" -n "$WINDOW_TRAIN" -c "$ROOT"
  tmux send-keys -t "$SESSION:$WINDOW_TRAIN" \
    "cd '$ROOT' && source scripts/env.sh && echo 'tmux train window ready. Run your training command here.'" C-m
  tmux new-window -t "$SESSION" -n "$WINDOW_CKPT" -c "$ROOT"
  tmux send-keys -t "$SESSION:$WINDOW_CKPT" \
    "cd '$ROOT' && source scripts/env.sh && echo 'ckpt window: bash scripts/tmux_ckpt_sync.sh'" C-m
  tmux select-window -t "$SESSION:$WINDOW_TRAIN"
  echo "created tmux session: $SESSION"
  echo "  window 1 ($WINDOW_TRAIN): training"
  echo "  window 2 ($WINDOW_CKPT): checkpoint sync"
}

case "$cmd" in
  start)
    if session_exists; then
      echo "attaching existing session: $SESSION"
      exec tmux attach -t "$SESSION"
    fi
    create_session
    exec tmux attach -t "$SESSION"
    ;;
  new)
    if session_exists; then
      echo "session $SESSION already exists; use: tmux attach -t $SESSION" >&2
      exit 1
    fi
    create_session
    exec tmux attach -t "$SESSION"
    ;;
  attach)
    if ! session_exists; then
      echo "no session $SESSION; run: bash scripts/tmux_train.sh" >&2
      exit 1
    fi
    exec tmux attach -t "$SESSION"
    ;;
  status)
    echo "tmux sessions:"
    tmux ls 2>/dev/null || echo "  (none)"
    echo ""
    if session_exists; then
      echo "session $SESSION windows:"
      tmux list-windows -t "$SESSION"
    fi
    echo ""
    if command -v nvidia-smi >/dev/null 2>&1; then
      nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader
    fi
    ;;
  *)
    echo "usage: $0 [start|new|attach|status]" >&2
    exit 1
    ;;
esac
