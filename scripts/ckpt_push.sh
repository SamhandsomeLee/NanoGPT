#!/usr/bin/env bash
# Stage 0.3 / 5: push ckpt/ to external storage. Edit ONE backend below.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CKPT_DIR="${CKPT_DIR:-$ROOT/ckpt}"

# --- Option A: Aliyun OSS ---
# ossutil cp -r "$CKPT_DIR/" "oss://YOUR_BUCKET/gpt-124m-ckpt/" --update

# --- Option B: Hugging Face Hub ---
# huggingface-cli upload YOUR_REPO "$CKPT_DIR" --repo-type model

# --- Option C: scp to local machine ---
# scp -r "$CKPT_DIR/" user@host:~/backup/gpt-124m-ckpt/

echo "Edit scripts/ckpt_push.sh with your backend, then run from project root."
exit 1
