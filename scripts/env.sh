#!/usr/bin/env bash
# Source before download / train:  source scripts/env.sh
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
# Training data path on A100 (optional): copy .bin to shm first
# export DATA_DIR=/dev/shm
