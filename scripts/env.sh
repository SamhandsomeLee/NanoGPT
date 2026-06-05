#!/usr/bin/env bash
# Source before download / train:  source scripts/env.sh
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-300}"
# A100: stage bins to RAM disk, then point dataloader here
#   bash scripts/stage_data_to_shm.sh
#   export DATA_DIR=/dev/shm
export DATA_DIR="${DATA_DIR:-}"
