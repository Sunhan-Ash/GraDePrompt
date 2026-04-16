"""Visual prompt utilities for GroDePrompt.

This module intentionally keeps only the prompt-pool loader and the
RETFound-based fusion block used by the released model.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Union

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def _parse_dtype(dtype: Union[str, torch.dtype, None]) -> torch.dtype:
    if dtype is None:
        return torch.float32
    if isinstance(dtype, torch.dtype):
        return dtype
    normalized = dtype.lower().replace("torch.", "")
    table = {
        "float": torch.float32,
        "float32": torch.float32,
        "fp32": torch.float32,
        "half": torch.float16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if normalized not in table:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return table[normalized]


class PromptPool(nn.Module):
    """Small container for prompt prototypes."""

    def __init__(self, prompt_bank: torch.Tensor, tasks: Optional[List[str]] = None):
        super().__init__()
        if prompt_bank.ndim != 4:
            raise ValueError(f"prompt_bank must be [N, C, H, W], got {tuple(prompt_bank.shape)}")
        self.register_buffer("prompt_bank", prompt_bank.float())
        self.tasks = tasks


def save_prompt_pool(pool: PromptPool, path: str) -> None:
    torch.save({"tasks": pool.tasks, "protos": pool.prompt_bank.detach().cpu()}, path)


def load_prompt_pool(
    path: str,
    device: Union[str, torch.device] = "cuda",
    dtype: Union[str, torch.dtype, None] = None,
) -> PromptPool:
    """Load prompt prototypes from a Tensor or checkpoint dictionary."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Prompt pool not found: {path}")

    map_location = device if torch.cuda.is_available() or str(device) == "cpu" else "cpu"
    obj = torch.load(path, map_location=map_location)

    tasks = None
    if isinstance(obj, dict):
        if "protos" in obj:
            prompt_bank = obj["protos"]
            tasks = obj.get("tasks")
        elif "prompt_bank" in obj:
            prompt_bank = obj["prompt_bank"]
            tasks = obj.get("tasks")
        elif "state_dict" in obj and "prompt_bank" in obj["state_dict"]:
            prompt_bank = obj["state_dict"]["prompt_bank"]
            tasks = obj.get("tasks")
        else:
            keys = ", ".join(str(k) for k in obj.keys())
            raise ValueError(f"Unsupported prompt pool dictionary keys: {keys}")
    elif torch.is_tensor(obj):
        prompt_bank = obj
    else:
        raise TypeError(f"Unsupported prompt pool type: {type(obj)}")

    if not torch.is_tensor(prompt_bank):
        raise TypeError(f"prompt_bank must be a Tensor, got {type(prompt_bank)}")

    pool = PromptPool(prompt_bank.to(dtype=_parse_dtype(dtype)), tasks=tasks)
    pool.to(device=device)
    pool.eval()
    return pool


class RETFoundPromptFusion(nn.Module):
    """Generate prompt feature maps from RETFound image features."""

    def __init__(
        self,
        prompt_pool_path: str,
        retfound_path: Optional[str] = None,
        crop_size: int = 224,
        crop_overlap: float = 0.5,
    ):
        super().__init__()
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        retfound_path = retfound_path or os.path.join(project_root, "weights", "RETFound_mae_natureCFP.pth")
        if not os.path.exists(retfound_path):
            raise FileNotFoundError(
                f"RETFound weights not found: {retfound_path}. "
                "Place RETFound_mae_natureCFP.pth in weights/ or pass --retfound_path."
            )

        prompt_device = "cuda" if torch.cuda.is_available() else "cpu"
        prompt_pool = load_prompt_pool(prompt_pool_path, device=prompt_device)
        self.register_buffer("prompt_bank", prompt_pool.prompt_bank.clone())
        self.num_bases = self.prompt_bank.shape[0]
        self.channels = self.prompt_bank.shape[1]

        self.feature_extractor = timm.create_model(
            "vit_large_patch16_224",
            pretrained=False,
            num_classes=0,
            global_pool="token",
        )
        self.feature_dim = getattr(self.feature_extractor, "num_features", 1024)

        map_location = "cuda" if torch.cuda.is_available() else "cpu"
        checkpoint = torch.load(retfound_path, map_location=map_location, weights_only=False)
        state_dict = checkpoint.get("model", checkpoint.get("state_dict", checkpoint)) if isinstance(checkpoint, dict) else checkpoint
        state_dict = {
            k.replace("module.", "", 1): v
            for k, v in state_dict.items()
            if not k.replace("module.", "", 1).startswith("head")
        }
        msg = self.feature_extractor.load_state_dict(state_dict, strict=False)
        print(f"RETFound weights loaded: {msg}")

        self.feature_extractor.eval()
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

        self.modulation_net = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, self.num_bases * self.channels),
        )
        self.refine_net = nn.Sequential(
            nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, self.channels),
            nn.SiLU(),
            nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1),
        )

        self.crop_size = crop_size
        self.crop_overlap = crop_overlap
        self.register_buffer("norm_mean", torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))
        self.register_buffer("norm_std", torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))

    def _crop_patches(self, image: torch.Tensor) -> tuple[torch.Tensor, int]:
        bsz, _, height, width = image.shape
        crop = self.crop_size
        if height < crop or width < crop:
            scale = max(crop / height, crop / width)
            new_size = (max(crop, int(round(height * scale))), max(crop, int(round(width * scale))))
            image = F.interpolate(image, size=new_size, mode="bilinear", align_corners=False)
            _, _, height, width = image.shape

        stride = max(1, int(crop * (1.0 - self.crop_overlap)))
        ys = list(range(0, height - crop + 1, stride))
        xs = list(range(0, width - crop + 1, stride))
        if ys[-1] != height - crop:
            ys.append(height - crop)
        if xs[-1] != width - crop:
            xs.append(width - crop)

        patches = [image[:, :, y : y + crop, x : x + crop] for y in ys for x in xs]
        return torch.cat(patches, dim=0), len(ys) * len(xs)

    def _preprocess(self, patches: torch.Tensor) -> torch.Tensor:
        if patches.shape[-2:] != (self.crop_size, self.crop_size):
            patches = F.interpolate(patches, size=(self.crop_size, self.crop_size), mode="bilinear", align_corners=False)
        return (patches - self.norm_mean.to(patches.device)) / self.norm_std.to(patches.device)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        bsz, _, height, width = image.shape
        patches, num_patches = self._crop_patches(image)
        patches = self._preprocess(patches)

        with torch.no_grad():
            features = self.feature_extractor(patches)
            if features.ndim == 3:
                features = features.mean(dim=1)
            features = features.view(bsz, num_patches, -1).mean(dim=1)

        weights = self.modulation_net(features).view(bsz, self.num_bases, self.channels, 1, 1)
        weights = torch.softmax(weights, dim=1)
        mixed_prompt = torch.sum(weights * self.prompt_bank.unsqueeze(0), dim=1)
        final_prompt = mixed_prompt + self.refine_net(mixed_prompt)

        target_size = (max(1, height // 16), max(1, width // 16))
        if final_prompt.shape[-2:] != target_size:
            final_prompt = F.interpolate(final_prompt, size=target_size, mode="bilinear", align_corners=False)
        return final_prompt