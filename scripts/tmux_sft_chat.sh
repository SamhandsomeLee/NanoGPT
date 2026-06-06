#!/usr/bin/env bash
# Launch PT-D1 SFT in a detached tmux session (train + ckpt sync windows).
#
# Usage:
#   bash scripts/tmux_sft_chat.sh          # start (or attach if running)
#   bash scripts/tmux_sft_chat.sh attach
#   bash scripts/tmux_sft_chat.sh status
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SESSION="${TMUX_SFT_SESSION:-nanogpt-sft-chat}"
WINDOW_TRAIN="${TMUX_SFT_WINDOW:-sft}"
WINDOW_CKPT="${TMUX_CKPT_WINDOW:-ckpt}"

cmd="${1:-start}"

session_exists() {
  tmux has-session -t "$SESSION" 2>/dev/null
}

create_and_run() {
  tmux new-session -d -s "$SESSION" -n "$WINDOW_TRAIN" -c "$ROOT"
  tmux send-keys -t "$SESSION:$WINDOW_TRAIN" \
    "cd '$ROOT' && bash scripts/run_sft_chat.sh" C-m
  tmux new-window -t "$SESSION" -n "$WINDOW_CKPT" -c "$ROOT"
  tmux send-keys -t "$SESSION:$WINDOW_CKPT" \
    "cd '$ROOT' && source scripts/env.sh && export CKPT_DIR='$ROOT/ckpt/sft_chat' && bash scripts/tmux_ckpt_sync.sh" C-m
  tmux select-window -t "$SESSION:$WINDOW_TRAIN"
  echo "started PT-D1 in tmux session: $SESSION"
  echo "  attach: tmux attach -t $SESSION"
  echo "  logs:   tail -f logs/sft_chat.csv"
}

case "$cmd" in
  start)
    if session_exists; then
      echo "session $SESSION already running; attaching"
      exec tmux attach -t "$SESSION"
    fi
    create_and_run
    exec tmux attach -t "$SESSION"
    ;;
  attach)
    exec tmux attach -t "$SESSION"
    ;;
  status)
    tmux ls 2>/dev/null || echo "(no tmux sessions)"
    if session_exists; then
      tmux list-windows -t "$SESSION"
      echo "--- recent log ---"
      tail -5 "$ROOT/logs/sft_chat.csv" 2>/dev/null || true
    fi
    ;;
  *)
    echo "usage: $0 [start|attach|status]" >&2
    exit 1
    ;;
esac
