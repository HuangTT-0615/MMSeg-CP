#!/usr/bin/env bash
set -euo pipefail

DATA_PATH=${1:-"data/Infant-PWMl-CP"}
PRETRAINED_PATH=${2:-"pretrained_weights"}

python train.py \
  --data_path "${DATA_PATH}" \
  --pretrained_weight_path "${PRETRAINED_PATH}" \
  --fold 0 \
  --num_epochs 100 \
  --batch_size 2
