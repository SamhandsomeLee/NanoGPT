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

# tmux session name for long training
export TMUX_TRAIN_SESSION="${TMUX_TRAIN_SESSION:-nanogpt-train}"

# Training logs: local CSV always; wandb optional (offline by default)
export TRAIN_LOG_CSV="${TRAIN_LOG_CSV:-$PWD/logs/train.csv}"
export WANDB_MODE="${WANDB_MODE:-offline}"      # offline | online | disabled
export WANDB_PROJECT="${WANDB_PROJECT:-nanogpt-124m}"
# export WANDB_RUN_NAME="pretrain-$(date +%m%d-%H%M)"
