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

Download the external files from Baidu Netdisk:

| Package | Contents | Download | Extraction code |
| --- | --- | --- | --- |
| Weights | Four files, including `epoch=000034.ckpt` | [Download weights](https://pan.baidu.com/s/1k8m-fnq2Y16s7ToGFyMCAQ?pwd=624t) | `624t` |
| Results | `results` | [Download results](https://pan.baidu.com/s/1EdCPfV2T_kqnHZYGlDIaHw?pwd=u5gt) | `u5gt` |
| Training data | `EyeQ_train.zip` | [Download training data](https://pan.baidu.com/s/1lUgF1z1Recp5uWT8OQ19_A?pwd=b88j) | `b88j` |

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

The test loader filters training-only `prompt_loss.*` tensors from Lightning checkpoints and loads the restoration network weights directly into `GroDePrompt_model`. Extra legacy tensors in old checkpoints are reported and ignored; missing restoration-network tensors are treated as an error.

## Notes For Anonymous Review

- Defaults use project-relative paths only.
- WandB logging is disabled unless `--wblogger` is set.
- Generated caches, local logs, datasets, and large pretrained weights should not be included in the submission archive.
