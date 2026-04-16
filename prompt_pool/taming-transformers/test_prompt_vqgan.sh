#!/usr/bin/env bash
set -ex
python main.py \
    --base configs/prompt_vqgan.yaml \
    --project prompt_vqgan \
    --resume ../../weights/vqgan/epoch=000034.ckpt \
    --seed 2024
