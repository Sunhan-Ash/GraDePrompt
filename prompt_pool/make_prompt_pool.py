"""prompt_pool/make_prompt_pool.py

Lightweight module notes added for project readability.
"""

from __future__ import annotations
import os
import sys
import argparse
import multiprocessing as mp
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch
from torch import nn, Tensor
from tqdm import tqdm
import distortion_aug
from prompt import PROMPTS_NUMPY,get_ground,PROMPT_AUGS

current_dir = os.path.dirname(os.path.abspath(__file__))
taming_path = os.path.join(current_dir, 'taming-transformers')



def get_prompt_numpy(task: str,image) -> np.ndarray:
    """
    从 TE42 的 PROMPTS_NUMPY 生成一个带退化的 prompt，返回 HWC, uint8, RGB。
    和你贴的脚本逻辑一致，只是函数名改了一下避免冲突。
    """
    assert task in PROMPT_AUGS, f"{task} is not in {set(PROMPT_AUGS.keys())}"

    augment = PROMPT_AUGS[task]
    # albumentations 风格
    if augment.__class__.__module__.startswith("albumentations"):
        prompt = augment(image=image)["image"]
    else:
        prompt = augment(image=image)

    prompt = np.asarray(prompt)
    assert prompt.dtype == np.uint8, (prompt.shape, prompt.dtype)
    return prompt  # HWC, uint8

# =========================
# 2. Numpy ↔ Torch, 以及 ground 生成
# =========================

def numpy_rgb_to_tensor(img: np.ndarray) -> Tensor:
    """
    HWC, uint8 [0,255] -> CHW, float32 [0,1]
    """
    assert img.ndim == 3 and img.shape[2] == 3, f"Expect HWC RGB, got {img.shape}"
    t = torch.from_numpy(img).permute(2, 0, 1).contiguous().float() / 255.0
    return t  # [3,H,W], float32


def resize_numpy(img: np.ndarray, size: int) -> np.ndarray:
    """
    使用 PyTorch / PIL 都行，这里直接用 torch.nn.functional。
    """
    import torch.nn.functional as F

    t = numpy_rgb_to_tensor(img).unsqueeze(0)  # [1,3,H,W]
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    t = (t.squeeze(0).clamp(0, 1) * 255.0).byte().permute(1, 2, 0).cpu().numpy()
    return t  # HWC, uint8


# def get_ground_numpy(image_size: int) -> np.ndarray:
#     """
#     ground 使用的是原始 PROMPTS_NUMPY，resize 到 image_size。
#     """
#     ground = PROMPTS_NUMPY  # HWC, uint8
#     if ground.shape[0] != image_size or ground.shape[1] != image_size:
#         ground = resize_numpy(ground, image_size)
#     return ground  # HWC, uint8

# =========================
# 3. VQGAN 退化编码器
# =========================

class DegradationEncoder(nn.Module):
    """
    ground, prompt -> VQGAN encoder -> z_prompt - z_ground

    输入: ground/prompt: [3,H,W] 或 [B,3,H,W]，数值范围应匹配 VQGAN 训练时的范围。
    输出: 若 B=1 -> [C_lat,H_lat,W_lat]；否则 [B,C_lat,H_lat,W_lat]
    """

    def __init__(self, vqgan: nn.Module):
        super().__init__()
        self.vqgan = vqgan

    @torch.no_grad()
    def encode_pair(
        self,
        ground: Tensor,
        prompt: Tensor,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        assert ground.shape == prompt.shape, f"ground/prompt shape mismatch: {ground.shape} vs {prompt.shape}"

        if ground.dim() == 3:
            ground = ground.unsqueeze(0)  # [1,3,H,W]
            prompt = prompt.unsqueeze(0)

        ground = ground.to(device=device, dtype=dtype, non_blocking=True)
        prompt = prompt.to(device=device, dtype=dtype, non_blocking=True)

        x = torch.cat([ground, prompt], dim=0)  # [2B,3,H,W]

        # 假设 vqgan.encode 返回 (z_e, _, _)，z_e: [2B,C_lat,H_lat,W_lat]
        instruct_embeds = self.vqgan.encode(x)[0]
        # instruct_embeds = instruct_embeds.flatten(-2).permute(0, 2, 1)
        ground_embeds, instruct_embeds = instruct_embeds.chunk(2, dim=0)
        deg = instruct_embeds - ground_embeds

        # z_g, z_p = z_e.chunk(2, dim=0)
        # deg = z_p - z_g  # [B,C_lat,H_lat,W_lat]
        return deg.squeeze(0)  # B=1 -> [C_lat,H_lat,W_lat]


# =========================
# 4. 针对一个 task，多次采样 → 平均
# =========================

def build_single_degradation_proto(
    task: str,
    deg_encoder: DegradationEncoder,
    num_samples: int,
    image_size: int,
    device: str,
    dtype: torch.dtype,
) -> Tensor:
    """
    对某个退化 task（如 'fundus_illumination'）重复 num_samples 次：
      1) ground = resize(PROMPTS_NUMPY)
      2) prompt = get_prompt_numpy(task)
      3) ground/prompt -> VQGAN.encode -> z_p - z_g
    然后对所有差分 latent 取平均，得到该 task 的退化原型：
      proto: [C_lat, H_lat, W_lat]
    """
    deg_latents: List[Tensor] = []

    pbar = tqdm(range(num_samples), desc=f"Task: {task}")
    for _ in pbar:
        # 1) ground
        ground_np = get_ground(mode='test')
        # ground_np = get_ground_numpy(image_size=image_size)      # HWC, uint8
        prompt_np = get_prompt_numpy(task,ground_np)                       # HWC, uint8
        if prompt_np.shape[0] != image_size or prompt_np.shape[1] != image_size:
            prompt_np = resize_numpy(prompt_np, image_size)

        # 2) 转 tensor
        ground_t = numpy_rgb_to_tensor(ground_np)   # [3,H,W], float32 [0,1]
        prompt_t = numpy_rgb_to_tensor(prompt_np)   # [3,H,W], float32 [0,1]

        # 3) 编码 & 差分
        deg_latent = deg_encoder.encode_pair(
            ground=ground_t,
            prompt=prompt_t,
            device=device,
            dtype=dtype,
        )  # [C_lat,H_lat,W_lat]
        deg_latents.append(deg_latent.cpu())

    stack = torch.stack(deg_latents, dim=0)  # [N,C,H_lat,W_lat]
    proto = stack.mean(dim=0)               # [C,H_lat,W_lat]
    print(f"[build_single_degradation_proto] {task}: "
          f"num_samples={num_samples}, proto.shape={tuple(proto.shape)}")
    return proto


# =========================
# 5. 遍历所有 task，构建 prompt_pool.pt
# =========================

def build_prompt_pool(
    vqgan: nn.Module,
    save_path: str,
    num_samples_per_task: int,
    image_size: int,
    device: str,
    dtype: torch.dtype,
) -> Dict[str, Tensor]:
    """
    使用 TE42/Defusion 风格的 PROMPTS_NUMPY + distortion_aug，
    直接在 VQGAN latent 空间生成 prompt_pool 并保存。

    保存格式：
        {
          "tasks": [task_name_1, ..., task_name_N],
          "protos": Tensor[N,C_lat,H_lat,W_lat]
        }
    """
    deg_encoder = DegradationEncoder(vqgan=vqgan).to(device)

    task_names = list(PROMPT_AUGS.keys())
    print(f"Found {len(task_names)} tasks in PROMPT_AUGS.")

    protos: List[Tensor] = []
    for task in task_names:
        proto = build_single_degradation_proto(
            task=task,
            deg_encoder=deg_encoder,
            num_samples=num_samples_per_task,
            image_size=image_size,
            device=device,
            dtype=dtype,
        )
        protos.append(proto)

    protos_tensor = torch.stack(protos, dim=0)  # [N,C_lat,H_lat,W_lat]

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"tasks": task_names, "protos": protos_tensor},
        str(save_path),
    )

    print(f"[build_prompt_pool] saved to: {save_path}")
    print(f"  tasks: {task_names}")
    print(f"  protos.shape: {tuple(protos_tensor.shape)}")

    return {"tasks": task_names, "protos": protos_tensor}

# =========================
# 6. 加载 VQGAN
# =========================
sys.path.append(taming_path)
from omegaconf import OmegaConf
from taming.models.vqgan import VQModel 
def load_vqgan(
    checkpoint_path: str,
    config_path: str = "taming-transformers/configs/prompt_vqgan.yaml",
    device: str = "cuda",
) -> nn.Module:
    """
    根据训练时的 instruct_vqgan.yaml 配置初始化 VQModel，
    然后用 checkpoint_path 里的权重加载模型。

    假设：
      - config_path 指向你训练时用的 configs/instruct_vqgan.yaml
      - yaml 结构中含有:
            model:
              target: taming.models.instruct_vqgan.VQModel
              params: {...}   # 这里就是 VQModel 的初始化参数
      - checkpoint_path 指向的 last_1024.ckpt 是一个
            state_dict（或包含 'state_dict' 键）的权重文件
    """

    # 1. 读取 config，拿到 model.params（就是 VQModel 的 kwargs）
    cfg = OmegaConf.load(config_path)
    if "model" not in cfg:
        raise KeyError(f"`model` not found in config: {config_path}")

    model_cfg = cfg["model"]
    if "params" not in model_cfg:
        raise KeyError(f"`model.params` not found in config: {config_path}")

    model_params = dict(model_cfg["params"])

    # 关键点：训练时 yaml 里已经写了 ckpt_path，我们现在是「离线推理/重建模型」，
    #        不需要在构造 VQModel 时再从 ckpt 里加载一个预训练，就把这个字段删掉。
    #        否则 VQModel() 构造函数内部可能又尝试 load 一个 ckpt。
    if "ckpt_path" in model_params:
        print(f"[load_vqgan] Remove ckpt_path from model params: {model_params['ckpt_path']}")
        model_params.pop("ckpt_path")

    # 2. 初始化 VQModel（结构和训练时完全一样）
    print("[load_vqgan] Instantiating VQModel with params:", model_params)
    model = VQModel(**model_params)

    # 3. 加载 checkpoint 的 state_dict
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    print("[load_vqgan] checkpoint type:", type(ckpt))

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    elif isinstance(ckpt, dict):
        # 假设是纯 state_dict
        state_dict = ckpt
    else:
        raise TypeError(f"Unexpected checkpoint object type: {type(ckpt)}")

    # 有些 Lightning ckpt 的 key 会带 'model.' 前缀，稳妥起见做一次 strip
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("model."):
            new_k = k[len("model."):]
        else:
            new_k = k
        new_state_dict[new_k] = v

    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
    print(f"[load_vqgan] missing keys: {missing}")
    print(f"[load_vqgan] unexpected keys: {unexpected}")

    model.to(device)
    model.eval()
    return model

# =========================
# 7. 命令行入口
# =========================

def parse_args():
    parser = argparse.ArgumentParser("Build VQGAN prompt pool from TE42-style prompts")

    parser.add_argument("--vqgan_ckpt", type=str, required=True,
                        help="Path to trained VQGAN checkpoint.")
    parser.add_argument("--vqgan_config", type=str, required=True,
                        help="Path to trained VQGAN config.")
    parser.add_argument("--output", type=str, required=True,
                        help="Path to save prompt.pt (prompt pool).")

    parser.add_argument("--num_samples_per_task", type=int, default=20,
                        help="How many (ground, prompt) pairs to average for each task.")
    parser.add_argument("--image_size", type=int, default=256,
                        help="Image size fed into VQGAN.")
    parser.add_argument("--device", type=str, default="cuda",
                        help="cuda or cpu")
    parser.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "fp16"],
                        help="Computation dtype.")

    return parser.parse_args()


def main():
    args = parse_args()

    device = args.device
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32

    # 1. 加载 VQGAN
    vqgan = load_vqgan(
    checkpoint_path=args.vqgan_ckpt,
    config_path=args.vqgan_config,
    device=device,
)
    # vqgan = load_vqgan(args.vqgan_ckpt, device=device)
    vqgan.eval()

    # 2. 构建并保存 prompt_pool
    build_prompt_pool(
        vqgan=vqgan,
        save_path=args.output,
        num_samples_per_task=args.num_samples_per_task,
        image_size=args.image_size,
        device=device,
        dtype=dtype,
    )


if __name__ == "__main__":
    main()

# 使用方法
# python build_vqgan_prompt_pool_from_te42.py \
#   --vqgan_ckpt /data/xusunhan/AIR/fundus_xsh/PromptIR-main/prompt_pool/taming-transformers/logs/2025-12-17T20-27-41_prompt_vqgan/checkpoints/epoch=000034.ckpt \
#   --output /data/xusunhan/AIR/fundus_xsh/PromptIR-main/prompt_pool/prompt.pt \
#   --num_samples_per_task 100 \
#   --image_size 512 \
#   --device cuda：1