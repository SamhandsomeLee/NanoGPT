#!/usr/bin/env bash
# Interactive multi-turn chat (PT-F prep).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

exec python scripts/chat.py "$@"
