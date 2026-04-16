"""Loss modules for prompt supervision.

This file provides two utilities:
- `DegradationPromptLoss`: computes MSE loss between predicted prompt and the
  prompt target extracted by a frozen VQGAN encoder.
- `getDegradePrompt`: returns the prompt target itself for analysis/debug.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
import sys
import os


# Use project-local taming-transformers path after migration.
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
taming_path = os.path.join(project_root, "prompt_pool", "taming-transformers")
sys.path.append(taming_path)
from taming.models.vqgan import VQModel

class DegradationPromptLoss(nn.Module):
    """Supervise prompt prediction using frozen VQGAN feature differences.

    Target prompt is defined as:
        target_prompt = VQ(clean_img) - VQ(degraded_img)
    """

    def __init__(self, vqgan_config_path, vqgan_ckpt_path):
        """
        Args:
            vqgan_config_path (str): VQGAN 配置文件路径
            vqgan_ckpt_path (str): VQGAN 权重文件路径
        """
        super().__init__()

        print(f"Initializing DegradationPromptLoss...")
        if not os.path.exists(vqgan_config_path):
            raise FileNotFoundError(f"VQGAN config not found: {vqgan_config_path}")
        if not os.path.exists(vqgan_ckpt_path):
            raise FileNotFoundError(
                f"VQGAN checkpoint not found: {vqgan_ckpt_path}. "
                "Place the checkpoint in weights/vqgan/ or pass --vqgan_ckpt_path."
            )

        # 1. 加载配置
        config = OmegaConf.load(vqgan_config_path)
        model_params = config.model.params
        model_params["ckpt_path"] = None

        # 2. 实例化 VQModel (先在 CPU 上初始化)
        self.vqgan = VQModel(**model_params)

        # 3. 加载权重
        # map_location='cpu' 很重要，防止多卡初始化时抢占显存
        sd = torch.load(vqgan_ckpt_path, map_location="cpu")["state_dict"]
        self.vqgan.load_state_dict(sd, strict=False)

        # 4. 冻结参数
        self.vqgan.eval()
        for param in self.vqgan.parameters():
            param.requires_grad = False

        # 5. [优化] 删除不需要的 Decoder 部分以节省显存
        # 我们只需要 Encoder 提取特征
        if hasattr(self.vqgan, 'decoder'):
            del self.vqgan.decoder
            print("VQGAN Decoder removed to save memory.")

    def forward(self, clean_img, degraded_img, predicted_prompt):
        """
        Args:
            clean_img: [B, 3, H, W]
            degraded_img: [B, 3, H, W]
            predicted_prompt: [B, C, H, W]
        """
        # Keep VQGAN on the same device as runtime input.
        target_device = clean_img.device

        # 检查 VQGAN 的参数是否在这个设备上
        # 我们只需要检查第一个参数的位置
        vqgan_device = next(self.vqgan.parameters()).device

        if vqgan_device != target_device:
            # 将 VQGAN 移动到当前输入数据所在的 GPU
            self.vqgan = self.vqgan.to(target_device)

        # Step 1: extract target prompt using frozen encoder.
        with torch.no_grad():
            # 确保 VQGAN 处于 eval 模式 (虽然 init 里设了，但为了保险)
            self.vqgan.eval()

            # 编码
            clean_img = F.interpolate(clean_img, (512, 512), mode="bilinear")
            degraded_img = F.interpolate(degraded_img, (512, 512), mode="bilinear")
            feat_clean, _, _ = self.vqgan.encode(clean_img)
            feat_deg, _, _ = self.vqgan.encode(degraded_img)

            # 计算目标差值
            target_prompt = feat_clean - feat_deg

        # Step 2: shape safety check.
        if predicted_prompt.shape != target_prompt.shape:
            raise ValueError(f"Shape mismatch! Target: {target_prompt.shape}, Pred: {predicted_prompt.shape}")

        # Step 3: prompt regression loss.
        loss = F.mse_loss(predicted_prompt, target_prompt)

        return loss


class getDegradePrompt(nn.Module):
    """Return VQGAN-derived degradation prompt without loss computation."""

    def __init__(self, vqgan_config_path, vqgan_ckpt_path):
        """
        Args:
            vqgan_config_path (str): VQGAN 配置文件路径
            vqgan_ckpt_path (str): VQGAN 权重文件路径
        """
        super().__init__()

        print(f"Initializing DegradationPromptLoss...")

        # 1. 加载配置
        if not os.path.exists(vqgan_config_path):
            raise FileNotFoundError(f"VQGAN config not found: {vqgan_config_path}")
        if not os.path.exists(vqgan_ckpt_path):
            raise FileNotFoundError(
                f"VQGAN checkpoint not found: {vqgan_ckpt_path}. "
                "Place the checkpoint in weights/vqgan/ or pass --vqgan_ckpt_path."
            )
        config = OmegaConf.load(vqgan_config_path)
        model_params = config.model.params
        model_params["ckpt_path"] = None

        # 2. 实例化 VQModel (先在 CPU 上初始化)
        self.vqgan = VQModel(**model_params)

        # 3. 加载权重
        # map_location='cpu' 很重要，防止多卡初始化时抢占显存
        sd = torch.load(vqgan_ckpt_path, map_location="cpu")["state_dict"]
        self.vqgan.load_state_dict(sd, strict=False)

        # 4. 冻结参数
        self.vqgan.eval()
        for param in self.vqgan.parameters():
            param.requires_grad = False

        # 5. [优化] 删除不需要的 Decoder 部分以节省显存
        # 我们只需要 Encoder 提取特征
        if hasattr(self.vqgan, 'decoder'):
            del self.vqgan.decoder
            print("VQGAN Decoder removed to save memory.")

    def forward(self, clean_img, degraded_img):
        """
        Args:
            clean_img: [B, 3, H, W]
            degraded_img: [B, 3, H, W]
            predicted_prompt: [B, C, H, W]
        """
        # Keep VQGAN on current device.
        target_device = clean_img.device

        # 检查 VQGAN 的参数是否在这个设备上
        # 我们只需要检查第一个参数的位置
        vqgan_device = next(self.vqgan.parameters()).device

        if vqgan_device != target_device:
            # 将 VQGAN 移动到当前输入数据所在的 GPU
            self.vqgan = self.vqgan.to(target_device)

        # --- Step 1: 提取特征 (No Grad) ---
        with torch.no_grad():
            # 确保 VQGAN 处于 eval 模式 (虽然 init 里设了，但为了保险)
            self.vqgan.eval()

            # 编码
            clean_img = F.interpolate(clean_img, (512, 512), mode="bilinear")
            degraded_img = F.interpolate(degraded_img, (512, 512), mode="bilinear")
            feat_clean, _, _ = self.vqgan.encode(clean_img)
            feat_deg, _, _ = self.vqgan.encode(degraded_img)

            # 计算目标差值
            target_prompt = feat_clean - feat_deg


        return target_prompt
