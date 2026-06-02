#!/usr/bin/env bash
set -ex
python main.py \
    --base configs/prompt_vqgan.yaml \
    --project prompt_vqgan \
    --resume /data/xusunhan/AIR/fundus_xsh/PromptIR-main/prompt_pool/taming-transformers/logs/2025-12-17T20-27-41_prompt_vqgan/checkpoints/epoch=000034.ckpt \
    --seed 2024
