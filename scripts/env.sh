#!/usr/bin/env bash
# Source before download / train:  source scripts/env.sh
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-300}"
# Training data path on A100 (optional): copy .bin to shm first
# export DATA_DIR=/dev/shm
