# GroDePrompt

This folder contains the training and testing code for GroDePrompt.

## Environment Snapshot (Conda: `DARCOT`)

- OS: `Linux-5.15.0-130-generic-x86_64-with-glibc2.17`
- Python: `3.8.20`
- Python path: `/data/xusunhan/miniconda3/envs/DARCOT/bin/python`
- pip: `24.2`

Runtime package versions (checked inside `DARCOT`):

- `torch`: `2.4.1+cu121`
- `torchvision`: `0.19.1+cu121`
- `lightning`: `2.3.3`
- `torchmetrics`: `1.5.2`
- `timm`: `1.0.22`
- `numpy`: `1.24.4`
- `opencv-python`: `4.12.0`
- `pillow`: `10.4.0`

CUDA status:

- `torch.cuda.is_available()`: `True`
- `torch.version.cuda`: `12.1`

## Quick Start

### 1) Activate environment

```bash
conda activate DARCOT
```

### 2) Train

```bash
python train.py
```

### 3) Test

```bash
python test.py \
  --cuda 0 \
  --mode 4 \
  --test_dir /path/to/test_data \
  --output_path output/test_GroDePrompt/ \
  --ckpt_name /path/to/checkpoint.ckpt
```

## Links (To Be Added)

- Pretrained Model: [TODO_ADD_PRETRAINED_MODEL_LINK](#)
- Visual Results: [TODO_ADD_VISUAL_RESULTS_LINK](#)

## Optional: Export Full Environment

If you need a complete dependency snapshot:

```bash
conda env export -n DARCOT > environment_darcot.yml
conda list -n DARCOT
```
