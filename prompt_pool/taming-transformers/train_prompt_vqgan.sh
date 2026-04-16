#!/usr/bin/env bash
set -ex
python main.py \
    --base configs/prompt_vqgan.yaml \
    --project prompt_vqgan \
    --train \
    --seed 2024
