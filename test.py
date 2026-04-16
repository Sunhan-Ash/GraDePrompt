import argparse
import os
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import lightning.pytorch as pl
from torch.utils.data import DataLoader
from torchmetrics import StructuralSimilarityIndexMeasure
from torchvision.utils import save_image
from tqdm import tqdm

from net.model import GroDePrompt_model
from utils.fundus_dataset import FundusTestDataset

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def batch_psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    psnr = 10.0 * torch.log10(1.0 / (mse + eps))
    return psnr


def compute_psnr_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    ssim_metric: StructuralSimilarityIndexMeasure,
) -> Tuple[float, float, int]:
    bsz = pred.shape[0]
    psnr_val = batch_psnr(pred, target).mean().item()
    ssim_val = ssim_metric(pred, target).item()
    return psnr_val, ssim_val, bsz


class GroDePromptTestModel(pl.LightningModule):
    """Minimal Lightning wrapper for loading GroDePrompt checkpoints."""

    def __init__(self, prompt_path=None, retfound_path=None):
        super().__init__()
        self.net = GroDePrompt_model(prompt_path=prompt_path, retfound_path=retfound_path)
        self.loss_fn_l1 = nn.L1Loss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        restored, _ = self.net(x)
        return restored


def test_fundus(net: GroDePromptTestModel, dataset: FundusTestDataset, testopt):
    output_path = testopt.output_path
    print("save in", output_path)
    os.makedirs(output_path, exist_ok=True)

    testloader = DataLoader(
        dataset,
        batch_size=1,
        pin_memory=True,
        shuffle=False,
        num_workers=testopt.num_workers,
    )

    psnr = AverageMeter()
    ssim = AverageMeter()
    device = torch.device("cuda", testopt.cuda)
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    with torch.no_grad():
        for ([degraded_name], degrad_patch, clean_patch) in tqdm(testloader):
            degrad_patch = degrad_patch.to(device, non_blocking=True)
            clean_patch = clean_patch.to(device, non_blocking=True)

            restored = net(degrad_patch)
            temp_psnr, temp_ssim, n_items = compute_psnr_ssim(restored, clean_patch, ssim_metric)
            psnr.update(temp_psnr, n_items)
            ssim.update(temp_ssim, n_items)

            save_path = os.path.join(output_path, degraded_name[0])
            save_image(restored.clamp(0, 1), save_path)

    print("PSNR: %.2f, SSIM: %.4f" % (psnr.avg, ssim.avg))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--mode", type=int, default=4, help="4 for fundus test")
    parser.add_argument(
        "--test_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "data", "test"),
    )
    parser.add_argument("--output_path", type=str, default="output/test_GroDePrompt/")
    parser.add_argument("--ckpt_name", type=str, default="", help="checkpoint path (.ckpt)")
    parser.add_argument("--prompt_path", type=str, default=os.path.join(PROJECT_ROOT, "prompt_pool", "prompt.pt"))
    parser.add_argument("--retfound_path", type=str, default=os.path.join(PROJECT_ROOT, "weights", "RETFound_mae_natureCFP.pth"))
    parser.add_argument("--num_workers", type=int, default=0)
    testopt = parser.parse_args()

    if not testopt.ckpt_name:
        raise ValueError("Please provide --ckpt_name for testing.")

    np.random.seed(0)
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this test script. Please run on a GPU machine.")
    torch.cuda.set_device(testopt.cuda)

    print("CKPT name:", testopt.ckpt_name)
    try:
        net = GroDePromptTestModel.load_from_checkpoint(
            testopt.ckpt_name,
            strict=True,
            prompt_path=testopt.prompt_path,
            retfound_path=testopt.retfound_path,
        ).cuda()
    except RuntimeError as err:
        print(f"[WARN] strict load failed, retry with strict=False.\nReason: {err}")
        net = GroDePromptTestModel.load_from_checkpoint(
            testopt.ckpt_name,
            strict=False,
            prompt_path=testopt.prompt_path,
            retfound_path=testopt.retfound_path,
        ).cuda()
    net.eval()

    if testopt.mode == 4:
        testset = FundusTestDataset(testopt)
        test_fundus(net, testset, testopt)
    else:
        raise ValueError("Only mode=4 (fundus) is supported in GroDePrompt/test.py.")
