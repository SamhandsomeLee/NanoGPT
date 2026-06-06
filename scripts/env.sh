#!/usr/bin/env bash
# Source before download / train:  source scripts/env.sh
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-300}"
# A100: stage bins to RAM disk, then point dataloader here
#   bash scripts/stage_data_to_shm.sh
#   export DATA_DIR=/dev/shm
export DATA_DIR="${DATA_DIR:-}"

# Checkpoint external sync (edit for your backend)
export CKPT_BACKEND="${CKPT_BACKEND:-oss}"
export CKPT_REMOTE="${CKPT_REMOTE:-oss://nanogpt/gpt-124m-ckpt/}"
export CKPT_SYNC_INTERVAL_SEC="${CKPT_SYNC_INTERVAL_SEC:-600}"

# SFT data external sync (separate OSS prefix from ckpt)
export DATA_BACKEND="${DATA_BACKEND:-$CKPT_BACKEND}"
export SFT_DATA_REMOTE="${SFT_DATA_REMOTE:-oss://nanogpt/gpt-124m-data/sft/}"
# DATA_TIER=bins|converted|all — see scripts/data_push.sh
export DATA_TIER="${DATA_TIER:-bins}"

# tmux session name for long training
export TMUX_TRAIN_SESSION="${TMUX_TRAIN_SESSION:-nanogpt-train}"

# Training logs: local CSV always; wandb optional (offline by default)
export TRAIN_LOG_CSV="${TRAIN_LOG_CSV:-$PWD/logs/train.csv}"
export WANDB_MODE="${WANDB_MODE:-offline}"      # offline | online | disabled
export WANDB_PROJECT="${WANDB_PROJECT:-nanogpt-124m}"
# export WANDB_RUN_NAME="pretrain-$(date +%m%d-%H%M)"

# Git SSH: key lives on persistent network disk; relink after instance restore
GIT_SSH_STORE="${GIT_SSH_STORE:-/mnt/ssh}"
GIT_SSH_KEY_NAME="${GIT_SSH_KEY_NAME:-id_ed25519}"
if [[ -f "${GIT_SSH_STORE}/${GIT_SSH_KEY_NAME}" ]]; then
  mkdir -p ~/.ssh && chmod 700 ~/.ssh
  ln -sf "${GIT_SSH_STORE}/${GIT_SSH_KEY_NAME}" ~/.ssh/"${GIT_SSH_KEY_NAME}"
  ln -sf "${GIT_SSH_STORE}/${GIT_SSH_KEY_NAME}.pub" ~/.ssh/"${GIT_SSH_KEY_NAME}.pub"
  if ! grep -q github.com ~/.ssh/known_hosts 2>/dev/null; then
    ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null || true
  fi
fi
