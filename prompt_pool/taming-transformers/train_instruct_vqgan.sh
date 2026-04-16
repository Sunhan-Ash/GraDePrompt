#!/usr/bin/env bash
set -ex
python main.py \
    --base configs/instruct_vqgan.yaml \
    --project instruct_vqgan \
    --train \
    --seed 2024
