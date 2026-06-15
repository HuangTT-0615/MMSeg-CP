#!/usr/bin/env bash
set -euo pipefail

DATA_PATH=${1:-"data/Infant-PWMl-CP"}
PRETRAINED_PATH=${2:-"pretrained_weights"}

for FOLD in 0 1 2 3 4; do
  python train.py \
    --data_path "${DATA_PATH}" \
    --pretrained_weight_path "${PRETRAINED_PATH}" \
    --fold "${FOLD}" \
    --num_epochs 100 \
    --batch_size 2
done
