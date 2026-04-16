# GroDePrompt

This folder contains the training and testing code for GroDePrompt.

## Environment

Recommended runtime:

- Python 3.8
- PyTorch 2.4.1 with CUDA 12.1
- torchvision 0.19.1
- lightning 2.3.3
- torchmetrics 1.5.2
- timm 1.0.22
- numpy 1.24.4
- opencv-python 4.12.0
- pillow 10.4.0

## Required External Files

Large pretrained weights and datasets are not included in this anonymous code package. Place them in the project-relative locations below, or pass explicit paths with command-line arguments.

External files are split into three Baidu Netdisk packages:

| Package | Contents | Link | Extraction code |
| --- | --- | --- | --- |
| ckpt | Pretrained weights and checkpoints | https://pan.baidu.com/s/1kLJwQ1WNkBOo2og3AAoBDQ?pwd=73c9 | `73c9` |
| results | Evaluation results | https://pan.baidu.com/s/1c2xtr9kwE0Dnl2eQQy2UIw?pwd=sfgq | `sfgq` |
| train_data | Training data | https://pan.baidu.com/s/1lrnjxZOEwayp57mqluXfYw?pwd=i8ke | `i8ke` |

```text
GroDePrompt/
  weights/
    RETFound_mae_natureCFP.pth
    vqgan/
      epoch=000034.ckpt
      last_1024.ckpt
  data/
    data_dir/
      type_1/type_1_image_paths.txt
      ...
      type_7/type_7_image_paths.txt
    train/
      001/{degrade,GT}/
      010/{degrade,GT}/
      011/{degrade,GT}/
      100/{degrade,GT}/
      101/{degrade,GT}/
      110/{degrade,GT}/
      111/{degrade,GT}/
    test/
      degrade/
      GT/
```

## Train

```bash
python train.py \
  --retfound_path weights/RETFound_mae_natureCFP.pth \
  --vqgan_ckpt_path weights/vqgan/epoch=000034.ckpt
```

Optional resume:

```bash
python train.py --resume --resume_path checkpoints/last.ckpt
```

## Test

```bash
python test.py \
  --cuda 0 \
  --mode 4 \
  --test_dir data/test \
  --output_path output/test_GroDePrompt \
  --ckpt_name checkpoints/best.ckpt \
  --retfound_path weights/RETFound_mae_natureCFP.pth
```

## Notes For Anonymous Review

- Defaults use project-relative paths only.
- WandB logging is disabled unless `--wblogger` is set.
- Generated caches, local logs, and personal environment paths should not be included in the submission archive.
