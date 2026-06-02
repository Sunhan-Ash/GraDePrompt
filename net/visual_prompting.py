import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict
import open_clip
from typing import Any, Dict, Union
# from __future__ import annotations
from dataclasses import dataclass
import gc
import os
import timm
from typing import Literal, Dict, Any

WeightMode = Literal["softmax", "sigmoid_norm", "none"]

@dataclass
class PromptCfg:
    channels: int = 48
    base_h: int = 64
    base_w: int = 64
    init_std: float = 0.02

    # weights are classifier outputs [B,3] (unnormalized):
    # - softmax: force competition (sum=1), good if exactly one degradation dominates
    # - sigmoid_norm: multi-label friendly (independent presence) then renormalize to sum=1 for stable scale
    # - none: use raw weights directly (can blow up scale; not recommended unless you manage scale yourself)
    weight_mode: WeightMode = "sigmoid_norm"
    eps: float = 1e-6

class PromptPool(nn.Module):
    """
    prompt_bank: [3, 48, Hp, Wp]
    """
    def __init__(self, cfg: PromptCfg):
        super().__init__()
        self.cfg = cfg
        # self.prompt_bank = nn.Parameter(
        #     torch.randn(3, cfg.channels, cfg.base_h, cfg.base_w) * cfg.init_std
        # )
        self.register_buffer(
            "prompt_bank",
            torch.randn(3, cfg.channels, cfg.base_h, cfg.base_w) * cfg.init_std
        )

    def normalize_weights(self, w: torch.Tensor) -> torch.Tensor:
        assert w.ndim == 2 and w.shape[1] == 3, f"weights must be [B,3], got {tuple(w.shape)}"

        if self.cfg.weight_mode == "softmax":
            return F.softmax(w, dim=-1)

        if self.cfg.weight_mode == "sigmoid_norm":
            w = torch.sigmoid(w)  # multi-label friendly
            return w / (w.sum(dim=-1, keepdim=True) + self.cfg.eps)

        if self.cfg.weight_mode == "none":
            return w

        raise ValueError(f"Unknown weight_mode: {self.cfg.weight_mode}")

    def forward(
        self,
        weights: torch.Tensor,     # [B,3] logits/scores (unnormalized)
        target_h: int,
        target_w: int,
        resize_mode: str = "bilinear",
    ) -> torch.Tensor:
        """
        Return:
            mixed_prompt: [B,48,target_h,target_w]
        """
        w = self.normalize_weights(weights)  # [B,3]
        B = w.shape[0]

        # bank: [1,3,48,Hp,Wp] -> [B,3,48,Hp,Wp]
        bank = self.prompt_bank.unsqueeze(0).expand(B, -1, -1, -1, -1)

        # mix: w [B,3] -> [B,3,1,1,1]
        mixed = (bank * w.view(B, 3, 1, 1, 1)).sum(dim=1)  # [B,48,Hp,Wp]

        if (mixed.shape[-2], mixed.shape[-1]) != (target_h, target_w):
            mixed = F.interpolate(mixed, size=(target_h, target_w), mode=resize_mode, align_corners=False)
        return mixed

    # ---- save/load helpers ----
    def to_ckpt(self) -> Dict[str, Any]:
        return {"state_dict": self.state_dict(), "cfg": self.cfg.__dict__}

    @staticmethod
    def from_ckpt(ckpt: Dict[str, Any], map_location: Union[str, torch.device] = "cpu") -> "PromptPool":
        cfg = PromptCfg(**ckpt["cfg"])
        pool = PromptPool(cfg)
        pool.load_state_dict(ckpt["state_dict"])
        return pool


def save_prompt_pool(pool: PromptPool, path: str) -> None:
    torch.save(pool.to_ckpt(), path)

def _parse_dtype(dtype: Union[str, torch.dtype, None]) -> torch.dtype:
    if dtype is None:
        return torch.float32
    if isinstance(dtype, torch.dtype):
        return dtype
    # 字符串转 dtype
    if isinstance(dtype, str):
        dtype = dtype.lower()
        if dtype in ["fp16", "float16", "half"]:
            return torch.float16
        if dtype in ["bf16", "bfloat16"]:
            return torch.bfloat16
        if dtype in ["fp32", "float32"]:
            return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype}")

# def _parse_dtype(dtype_like: Any) -> torch.dtype:
#     if dtype_like is None:
#         return torch.float32
#     if isinstance(dtype_like, torch.dtype):
#         return dtype_like
#     if isinstance(dtype_like, str):
#         s = dtype_like.replace("torch.", "").lower()
#         mapping = {
#             "float32": torch.float32,
#             "fp32": torch.float32,
#             "float": torch.float32,
#             "float16": torch.float16,
#             "fp16": torch.float16,
#             "half": torch.float16,
#             "bfloat16": torch.bfloat16,
#             "bf16": torch.bfloat16,
#             "float64": torch.float64,
#             "fp64": torch.float64,
#             "double": torch.float64,
#         }
#         if s in mapping:
#             return mapping[s]
#     raise TypeError(f"Unrecognized dtype: {dtype_like} ({type(dtype_like)})")


# def load_prompt_pool(
#     path: str,
#     device: Union[str, torch.device] = "cpu",
#     dtype: Union[str, torch.dtype, None] = None,
# ) -> nn.Module:
#     """
#     Support:
#       A) prompt.pt == Tensor prompt_bank: [3,48,Hp,Wp]
#       B) prompt.pt == dict with keys: state_dict/cfg (your ckpt format)
#     """
#     obj = torch.load(path, map_location="cpu")  # 先安全地在CPU解pickle
#     obj = obj['protos']
#
#     # -------- Case A: simplest tensor file --------
#     if torch.is_tensor(obj):
#         prompt_bank = obj  # [3,48,Hp,Wp]
#         # 这里给一个最小可用的“壳”，你项目里如果已有 PromptPool 类，建议还是用你的类
#         pool = nn.Module()
#         # pool.prompt_bank = nn.Parameter(prompt_bank)  # type: ignore[attr-defined]
#         pool.register_buffer("prompt_bank", prompt_bank.float())
#         pool.to(device=device, dtype=_parse_dtype(dtype))
#         pool.eval()
#         return pool
#
#     # -------- Case B: ckpt dict --------
#     if isinstance(obj, dict) and ("state_dict" in obj or "cfg" in obj):
#         ckpt: Dict[str, Any] = obj
#
#         # 关键：不要让 cfg 里的 dtype/device 这种字符串污染 PromptCfg
#         cfg_dict = dict(ckpt.get("cfg", {}))
#         cfg_dict.pop("dtype", None)
#         cfg_dict.pop("device", None)
#
#         # 如果你确实需要从 cfg 里带 dtype，就在这里 parse
#         if dtype is None and "dtype" in ckpt.get("cfg", {}):
#             dtype = ckpt["cfg"]["dtype"]
#
#         pool = PromptPool(PromptCfg(**cfg_dict))  # <-- 你的类
#         pool.load_state_dict(ckpt["state_dict"], strict=True)
#
#         pool.to(device=device, dtype=_parse_dtype(dtype))
#         pool.eval()
#         return pool
#
#     raise TypeError(f"Unknown prompt file format: {type(obj)}. Expect Tensor or ckpt dict.")

def load_prompt_pool(
    path: str,
    device: Union[str, torch.device] = "cuda",
    dtype: Union[str, torch.dtype, None] = None,
) -> nn.Module:
    """
    加载你当前格式的 prompt_pool:

    prompt_pool.pt 内容为:
      {
        "tasks": List[str],
        "protos": Tensor [N, C, H, W]
      }

    返回一个简单的 nn.Module:
      - 具有 buffer: prompt_bank: [N, C, H, W]
      - 具有属性: tasks: List[str] (非参数，只是方便查询)
      - 完全冻结，不会被优化器更新
    """
    obj = torch.load(path, map_location="cpu")

    # ---- 安全检查 ----
    if isinstance(obj, dict) and "protos" in obj:
        protos = obj["protos"]
        tasks = obj.get("tasks", None)
    elif torch.is_tensor(obj):
        # 兼容纯 Tensor 情况：直接 torch.save(tensor, path)
        protos = obj
        tasks = None
    else:
        raise ValueError(
            f"Unsupported prompt_pool format in {path}. "
            f"Expected dict with key 'protos' or a Tensor, got type={type(obj)} keys={getattr(obj, 'keys', lambda: [])()}"
        )

    if not torch.is_tensor(protos):
        raise TypeError(f"'protos' must be a Tensor, got {type(protos)}")

    # ---- 构造一个最简壳 Module ----
    pool = nn.Module()
    pool.register_buffer("prompt_bank", protos.to(dtype=_parse_dtype(dtype)))
    # 仅作为属性挂上去，方便你调试 / 使用
    pool.tasks = tasks

    pool.to(device=device)
    pool.eval()
    return pool

# class ResidualPromptInterface(nn.Module):
#     """
#     在线模块：用于加载预计算的 Visual Prompts 并根据分类器结果进行加权融合。
#     支持 Debug 模式（使用随机 Tensor）。
#     """
#     def __init__(
#         self,
#         prompt_path: Optional[str] = None,
#         num_classes: int = 3,
#         mapping_config: Optional[Dict[int, int]] = None,
#         target_channels: Optional[int] = None,
#         # --- Debug 参数 ---
#         debug: bool = False,
#         dummy_prompts: int = 3,      # Debug模式下模拟几个Prompt
#         dummy_channels: int = 4,     # Debug模式下模拟的通道数 (VQGAN通常是3, 4, 8)
#         dummy_size: int = 64         # Debug模式下模拟的空间尺寸
#     ):
#         super().__init__()
#
#         self.debug = debug
#
#         if self.debug:
#             print(f"[VisualPrompt] ⚠️ DEBUG MODE ON: Using random tensors instead of file.")
#             # 生成随机 Tensor: [N, C, H, W]
#             # 使用 randn 模拟正态分布的 latent 特征
#             mock_pool = torch.randn(dummy_prompts, dummy_channels, dummy_size, dummy_size)
#             self.register_buffer('prompt_pool', mock_pool)
#         else:
#             # 正常模式：加载文件
#             if prompt_path is None:
#                 raise ValueError("prompt_path must be provided when debug=False")
#             try:
#                 loaded_prompts = torch.load(prompt_path, map_location='cpu')
#                 loaded_prompts = loaded_prompts["protos"]
#                 print(f"[VisualPrompt] Loaded prompts from {prompt_path}, shape: {loaded_prompts.shape}")
#                 self.register_buffer('prompt_pool', loaded_prompts.float())
#             except FileNotFoundError:
#                 raise FileNotFoundError(f"[VisualPrompt] File {prompt_path} not found.")
#
#         # 获取当前 Pool 的维度信息
#         self.num_prompts = self.prompt_pool.shape[0]
#         self.prompt_channels = self.prompt_pool.shape[1]
#
#         # --- 以下逻辑保持不变 ---
#
#         # 构建映射矩阵 (Classifier Classes -> Prompt Types)
#         mapping_matrix = torch.zeros(num_classes, self.num_prompts)
#
#         if mapping_config is None:
#             # 默认一一对应，如果 num_classes != num_prompts 会截断或报错，这里简单处理
#             limit = min(num_classes, self.num_prompts)
#             for i in range(limit):
#                 mapping_matrix[i, i] = 1.0
#         else:
#             for class_idx, prompt_idx in mapping_config.items():
#                 if 0 <= prompt_idx < self.num_prompts:
#                     mapping_matrix[class_idx, prompt_idx] = 1.0
#
#         self.register_buffer('class_mapping', mapping_matrix)
#
#         # # 通道投影 (1x1 Conv)
#         # if target_channels is not None and target_channels != self.prompt_channels:
#         #     print(f"[VisualPrompt] Adding projection layer: {self.prompt_channels} -> {target_channels}")
#         #     self.proj = nn.Conv2d(self.prompt_channels, target_channels, kernel_size=1)
#         # else:
#         #     self.proj = nn.Identity()
#
#     def forward(self, logits: torch.Tensor, target_size: Optional[Tuple[int, int]] = None) -> torch.Tensor:
#         # 1. 计算权重 [B, Num_Classes]
#         probs = F.softmax(logits, dim=1)
#
#         # 2. 映射权重 [B, 9] @ [9, 3] -> [B, 3]
#         prompt_weights = torch.matmul(probs, self.class_mapping)
#         prompt_weights = prompt_weights / (prompt_weights.sum(dim=1, keepdim=True) + 1e-8)
#
#         # 3. 空间加权融合 [B, N] x [N, C, H, W] -> [B, C, H, W]
#         c_visual = torch.einsum('bn, nchw -> bchw', prompt_weights, self.prompt_pool)
#
#         # 4. 通道投影
#         # c_visual = self.proj(c_visual)
#
#         # # 5. 空间尺寸对齐
#         # if target_size is not None:
#         #     if c_visual.shape[-2:] != target_size:
#         #         c_visual = F.interpolate(c_visual, size=target_size, mode='bilinear', align_corners=False)
#
#         return c_visual

class ResidualPromptInterface(nn.Module):
    """
    在线模块：用于加载预计算的 Visual Prompts 并根据分类器结果进行加权融合。
    支持 Debug 模式（使用随机 Tensor）。
    """

    def __init__(
            self,
            prompt_path: Optional[str] = None,
            num_classes: int = 3,
            mapping_config: Optional[Dict[int, int]] = None,
            target_channels: Optional[int] = None,
            # --- Debug 参数 ---
            debug: bool = False,
            dummy_prompts: int = 3,  # Debug模式下模拟几个Prompt
            dummy_channels: int = 4,  # Debug模式下模拟的通道数 (VQGAN通常是3, 4, 8)
            dummy_size: int = 64,  # Debug模式下模拟的空间尺寸
    ):
        super().__init__()

        self.debug = debug

        # 1. 加载 / 构造 prompt_pool: [N, C, H, W]
        if self.debug:
            print("[VisualPrompt] DEBUG MODE ON: Using random tensors instead of file.")
            mock_pool = torch.randn(dummy_prompts, dummy_channels, dummy_size, dummy_size)
            self.register_buffer("prompt_pool", mock_pool)
        else:
            if prompt_path is None:
                raise ValueError("prompt_path must be provided when debug=False")
            try:
                loaded_obj = torch.load(prompt_path, map_location="cuda")
            except FileNotFoundError:
                raise FileNotFoundError(f"[VisualPrompt] File {prompt_path} not found.")

            if isinstance(loaded_obj, dict) and "protos" in loaded_obj:
                loaded_prompts = loaded_obj["protos"]
            elif torch.is_tensor(loaded_obj):
                # 兼容直接保存 Tensor 的情况
                loaded_prompts = loaded_obj
            else:
                raise ValueError(
                    f"[VisualPrompt] Unsupported format in {prompt_path}, "
                    f"expect dict with 'protos' or Tensor, got {type(loaded_obj)}"
                )

            if not torch.is_tensor(loaded_prompts):
                raise TypeError(f"[VisualPrompt] 'protos' must be a Tensor, got {type(loaded_prompts)}")

            print(f"[VisualPrompt] Loaded prompts from {prompt_path}, shape: {loaded_prompts.shape}")
            self.register_buffer("prompt_pool", loaded_prompts.float())

        # 2. 维度信息
        self.num_prompts = self.prompt_pool.shape[0]  # N
        self.prompt_channels = self.prompt_pool.shape[1]  # C

        # 3. 构建映射矩阵 (Classifier Classes -> Prompt Types)
        mapping_matrix = torch.zeros(num_classes, self.num_prompts)

        if mapping_config is None:
            limit = min(num_classes, self.num_prompts)
            for i in range(limit):
                mapping_matrix[i, i] = 1.0
            print(f"[VisualPrompt] Default class->prompt mapping: 0..{limit - 1} -> 0..{limit - 1}")
        else:
            for class_idx, prompt_idx in mapping_config.items():
                if not (0 <= class_idx < num_classes):
                    raise ValueError(f"class_idx {class_idx} out of range [0, {num_classes})")
                if not (0 <= prompt_idx < self.num_prompts):
                    raise ValueError(f"prompt_idx {prompt_idx} out of range [0, {self.num_prompts})")
                mapping_matrix[class_idx, prompt_idx] = 1.0
            print(f"[VisualPrompt] Using custom class->prompt mapping: {mapping_config}")

        self.register_buffer("class_mapping", mapping_matrix)

        # 4. 通道投影 (可选)
        if target_channels is not None and target_channels != self.prompt_channels:
            print(f"[VisualPrompt] Adding projection layer: {self.prompt_channels} -> {target_channels}")
            self.proj = nn.Conv2d(self.prompt_channels, target_channels, kernel_size=1)
        else:
            self.proj = nn.Identity()

    def forward(
            self,
            logits: torch.Tensor,
            target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """
        Args:
            logits: [B, num_classes]
            target_size: 如果提供，则会把输出 resize 到这个空间尺寸
        Returns:
            c_visual: [B, C_out, H', W']
        """
        # 1. class 概率 [B, Num_Classes]
        probs = F.softmax(logits, dim=1)

        # 2. class -> prompt 权重映射 [B, Nc] @ [Nc, Np] -> [B, Np]
        prompt_weights = torch.matmul(probs, self.class_mapping)
        prompt_weights = prompt_weights / (prompt_weights.sum(dim=1, keepdim=True) + 1e-8)

        # 3. 空间加权融合 [B, N] x [N, C, H, W] -> [B, C, H, W]
        c_visual = torch.einsum("bn, nchw -> bchw", prompt_weights, self.prompt_pool)

        # # 4. 通道投影
        # c_visual = self.proj(c_visual)
        #
        # # 5. 空间尺寸对齐（如有需要）
        # if target_size is not None and c_visual.shape[-2:] != target_size:
        #     c_visual = F.interpolate(c_visual, size=target_size, mode="bilinear", align_corners=False)

        return c_visual


class RobustMLPHead(nn.Module):
    def __init__(self, input_dim, class_num, hidden_dim=512, dropout=0.5):
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),  # 加上 BN，训练更稳
            nn.ReLU(),
            nn.Dropout(dropout),  # 加上 Dropout，防止过拟合
            nn.Linear(hidden_dim, class_num)
        )

    def forward(self, x):
        # x: [B, Input_Dim] (已经做过 Mean Pooling 的特征)
        return self.main(x)


# 方案 B: 注意力聚合 (适合局部瑕疵检测)
class AttentionHead(nn.Module):
    def __init__(self, input_dim, class_num, hidden_dim=512):
        super().__init__()
        # 用来计算每个 Patch 的重要性分数
        self.attn_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        # 最后的分类器
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, class_num)
        )

    def forward(self, x):
        # x: [B, N_patches, Input_Dim] (注意：这里输入的是序列，没做 Mean Pooling)

        # 1. 计算权重 [B, N, 1]
        scores = self.attn_net(x)
        weights = F.softmax(scores, dim=1)

        # 2. 加权求和 [B, Input_Dim]
        # 广播机制: [B, N, 1] * [B, N, Dim] -> Sum over N
        weighted_feat = torch.sum(weights * x, dim=1)

        # 3. 分类
        logits = self.classifier(weighted_feat)

        return logits, weights  # 把权重也返回出去，方便可视化


class AttentionPoolingHead(nn.Module):
    def __init__(self, input_dim, class_num, hidden_dim=512):
        super().__init__()
        # 1. 注意力计算层：计算每个 Patch 的分数
        self.attention_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)  # 输出每个 Patch 的权重分数
        )

        # 2. 分类 MLP (保持简单即可)
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, class_num)
        )

    def forward(self, x):
        # x shape: [B, N_patches, Embed_Dim]

        # --- Step 1: 计算 Attention Weights ---
        # [B, N, Dim] -> [B, N, 1]
        attn_scores = self.attention_net(x)
        # 在 Patch 维度 (dim=1) 做 Softmax，保证权重和为 1
        attn_weights = F.softmax(attn_scores, dim=1)

        # --- Step 2: 加权求和 (Weighted Sum) ---
        # [B, N, 1] * [B, N, Dim] -> [B, N, Dim] -> sum(dim=1) -> [B, Dim]
        # 这样，重要的 Patch 会对最终特征贡献更大
        weighted_features = torch.sum(attn_weights * x, dim=1)

        # --- Step 3: 分类 ---
        logits = self.classifier(weighted_features)

        return logits, attn_weights  # 还可以把权重返回出来，可视化看看模型关注哪里


class CLIP_Predictor(nn.Module):
    def __init__(self, class_num, pretrained_clip_path=None, my_ckpt_path=None, head_type="mlp"):
        super().__init__()
        # 1. 加载 OpenCLIP 基础模型
        # 注意：这里建议先加载到 CPU，避免多卡初始化时显存爆炸，之后再 .to(device)
        self.head_type = head_type
        print("Loading OpenCLIP backbone...")
        # 如果没有传入路径，请确保你的环境能联网下载，或者硬编码你的路径
        # clip_path = pretrained_clip_path if pretrained_clip_path else "/data/xusunhan/AIR/fundus_xsh/PromptIR-main/pretrain_ckpt/open_clip_model.safetensors"
        self.register_buffer('mean', torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))
        model, _, _ = open_clip.create_model_and_transforms(
            "ViT-B-16",
            device='cpu',
            pretrained='openai'
        )
        self.embed_dim = model.visual.output_dim
        print(f"Model Embedding Dimension: {self.embed_dim}")
        # model,_,_ = open_clip.create_model_and_transforms("ViT-H-14", device=torch.device('cpu'), pretrained="/data/xusunhan/AIR/fundus_xsh/PromptIR-main/pretrain_ckpt/open_clip_model.safetensors")
        del model.transformer
        self.model = model.visual
        self.fc1 = nn.Linear(self.embed_dim, 512)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(512, class_num)
        if head_type == "mlp":
            # MLP 需要输入 [B, Dim]，所以 forward 里要做 Mean Pooling
            self.head = RobustMLPHead(self.embed_dim, class_num)
        elif head_type == "attention":
            # Attention 需要输入 [B, N, Dim]，它自己会做聚合
            self.head = AttentionHead(self.embed_dim, class_num)
        else:
            raise ValueError(f"Unknown head_type: {head_type}")
        if my_ckpt_path:
            self.load_checkpoint(my_ckpt_path)

    def get_crop_patches(self, image, patch_size=224, overlap=0.5):
        """
        将大图切分成重叠的小块 (Sliding Window Crop)。

        Args:
            image: [B, 3, H, W] 输入图像 (e.g., 512x512)
            patch_size: int, 切块大小 (CLIP 默认为 224)
            overlap: float, 重叠率 (0.0 ~ 1.0)

        Returns:
            patches: [B * N, 3, 224, 224]
            (注意：这里是在 Batch 维度堆叠，因为 CLIP 只能处理 3 通道)
        """
        B, C, H, W = image.shape

        # 1. 计算步长 (Stride)
        # 步长越小，重叠越多，Patch 数量越多
        stride = int(patch_size * (1 - overlap))

        # 2. 使用 unfold 进行滑动窗口切分 (这是 PyTorch 的黑魔法，比 for 循环快 10 倍)
        # unfold(维度, 窗口大小, 步长)
        # 输出: [B, C, N_rows, W, patch_size]
        patches = image.unfold(2, patch_size, stride).unfold(3, patch_size, stride)

        # 此时 patches 的维度是: [B, C, N_rows, N_cols, patch_h, patch_w]
        # 比如输入 512, patch 224, stride 112 -> [B, 3, 3, 3, 224, 224] (3x3=9块)

        # 3. 调整维度顺序
        # -> [B, N_rows, N_cols, C, patch_h, patch_w]
        patches = patches.permute(0, 2, 3, 1, 4, 5)

        # 4. 合并维度以送入模型
        # -> [B * N_patches, C, patch_h, patch_w]
        # 这里的 -1 会自动计算总的 Patch 数量 (N_rows * N_cols)
        patches = patches.reshape(-1, C, patch_size, patch_size)

        return patches

    def freeze(self):
        self.model.eval()
        for param in self.parameters():
            param.requires_grad = False

    def freeze_clip(self):
        for name, param in self.named_parameters():
            if 'model' in name:
                param.requires_grad = False
            else:
                param.requires_grad = True
                print(name + 'will be updated!')

    def forward(self, image):
        B = image.shape[0]
        crop_image = self.get_crop_patches(image=image)
        fea_patches = self.model(crop_image)  # b,1024
        fea_patches = fea_patches.view(B, -1, self.embed_dim)
        fea = fea_patches.mean(dim=1)

        if self.head_type == "mlp":
            # 路径 A: 先平均，再分类
            global_feat = fea_patches.mean(dim=1)  # Mean Pooling
            logits = self.head(global_feat)
            return global_feat, logits

        elif self.head_type == "attention":
            # 路径 B: 直接把序列扔进去，让它自己找重点
            logits, attn_weights = self.head(fea_patches)

            # 为了保持接口一致，我们可以返回加权后的特征作为 global_feat
            # [B, N, 1] * [B, N, Dim] -> sum -> [B, Dim]
            global_feat = torch.sum(attn_weights * fea_patches, dim=1)

            return global_feat, logits  # 你也可以选择返回 attn_weights 用于可视化
        # return fea, cls

    def save_checkpoint(self, path):
        """保存当前模型的权重"""
        print(f"Saving classifier checkpoint to {path}...")
        torch.save(self.state_dict(), path)

    def load_checkpoint(self, path):
        """加载权重，带简单的错误检查"""
        if not os.path.exists(path):
            print(f"Warning: Checkpoint {path} not found! Using random initialization.")
            return

        print(f"Loading classifier checkpoint from {path}...")
        try:
            state_dict = torch.load(path, map_location='cpu')
            self.load_state_dict(state_dict)
            print("Checkpoint loaded successfully.")
        except Exception as e:
            print(f"Error loading checkpoint: {e}")

    def train_mode_finetune(self):
        """
        阶段一模式：冻结 CLIP Backbone，只训练 FC 层。
        用于你自己单独训练这个分类器时。
        """
        self.train()  # 开启 Dropout / BN
        for name, param in self.named_parameters():
            if 'model' in name:  # 冻结 CLIP visual encoder
                param.requires_grad = False
            else:  # 训练 FC1, FC2
                param.requires_grad = True
        print("Mode: Finetuning (CLIP Frozen, FC Trainable)")

    def eval_mode_frozen(self):
        """
        阶段二模式：全冻结。
        用于作为大模型的一个模块时。
        """
        self.eval()  # 关闭 Dropout / BN
        for param in self.parameters():
            param.requires_grad = False
        print("Mode: Fully Frozen (Ready for Integration)")


class CLIPPromptFusion(nn.Module):
    def __init__(
            self,
            prompt_pool_path,  # 传入你 load_prompt_pool 返回的对象
            clip_model_name='ViT-B/32',
            vqgan_embed_dim=256,
            crop_size=224,
            crop_overlap=0.5
    ):
        super().__init__()
        prompt_pool_module = load_prompt_pool(prompt_pool_path, device="cuda")
        # --- 1. 获取冻结的 Prompt Bank ---
        if not hasattr(prompt_pool_module, 'prompt_bank'):
            raise AttributeError("Provided prompt_pool_module missing 'prompt_bank' buffer.")

        # [3, 256, 16, 16]
        self.register_buffer('prompt_bank', prompt_pool_module.prompt_bank.clone())

        self.num_bases = self.prompt_bank.shape[0]  # 3
        self.channels = self.prompt_bank.shape[1]  # 256

        # --- 2. CLIP Encoder ---
        print(f"Loading CLIP: {clip_model_name}...")
        # self.clip_model, _ = clip.load(clip_model_name, device='cpu', jit=False)
        clip_model, _, _ = open_clip.create_model_and_transforms(
            model_name = clip_model_name,
            device = 'cpu',
            pretrained ='openai'
        )
        self.clip_dim = clip_model.visual.output_dim
        self.clip_model = clip_model.visual
        self.clip_model.eval()
        for p in self.clip_model.parameters():
            p.requires_grad = False
          # 512
        del clip_model
        gc.collect()

        # --- 3. 高维调制网络 (Modulation Network) ---
        # Input: [B, 512] (聚合后的 CLIP 特征)
        # Output: [B, 3 * 256] (每个 Basis 的每个 Channel 都有独立权重)
        self.modulation_net = nn.Sequential(
            nn.Linear(self.clip_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, self.num_bases * self.channels),
            # 无 Softmax，允许任意强度的激活或抑制
        )

        # --- 4. 细化网络 (Refinement) ---
        self.refine_net = nn.Sequential(
            nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, self.channels),
            nn.SiLU(),
            nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1)
        )

        # Crop 参数
        self.crop_size = crop_size
        self.crop_overlap = crop_overlap

        # CLIP 预处理参数
        self.register_buffer('clip_mean', torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer('clip_std', torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

    def get_crop_patches(self, image):
        """
        你的切块逻辑，稍微修改以适应内部调用
        Returns:
            patches: [B * N, 3, 224, 224]
            num_patches: int (N) 用于后续 reshape
        """
        B, C, H, W = image.shape
        patch_size = self.crop_size

        # 如果图像比 patch 还小，直接 Resize (兜底策略)
        if H < patch_size or W < patch_size:
            resized = F.interpolate(image, size=(patch_size, patch_size), mode='bicubic', align_corners=False)
            return resized, 1

        stride = int(patch_size * (1 - self.crop_overlap))

        # 计算行和列的 patch 数量
        n_rows = (H - patch_size) // stride + 1
        n_cols = (W - patch_size) // stride + 1

        # Unfold
        patches = image.unfold(2, patch_size, stride).unfold(3, patch_size, stride)
        # [B, C, n_rows, n_cols, h, w] -> [B, n_rows, n_cols, C, h, w]
        patches = patches.permute(0, 2, 3, 1, 4, 5)
        # -> [B * N, C, h, w]
        patches = patches.reshape(-1, C, patch_size, patch_size)

        num_patches = n_rows * n_cols
        return patches, num_patches

    def _extract_clip_features(self, img):
        """
        处理 Resize/Crop 逻辑并提取特征
        """
        B, C, H, W = img.shape

        # 1. 预处理 (Crop or Resize)
        if H < self.crop_size or W < self.crop_size:
            # Case A: 小图 -> Resize
            patches = F.interpolate(img, size=(self.crop_size, self.crop_size), mode='bicubic', align_corners=False)
            num_patches = 1
        else:
            # Case B: 大图 -> Crop Patches
            patches, num_patches = self.get_crop_patches(img)

        # 2. 归一化 (Normalize)
        # 注意：patches 可能是 [B, 3, 224, 224] 也可能是 [B*N, 3, 224, 224]
        patches = (patches - self.clip_mean) / self.clip_std

        # 3. CLIP Encode
        with torch.no_grad():
            # [Total_Patches, 512]
            patch_feats = self.clip_model(patches)
            patch_feats = patch_feats / patch_feats.norm(dim=1, keepdim=True)

        # 4. 特征聚合 (Aggregation)
        if num_patches > 1:
            # 将 [B*N, 512] 变回 [B, N, 512]
            patch_feats = patch_feats.view(B, num_patches, -1)
            # 取平均 (Mean Pooling) -> [B, 512]
            # 这一步意味着：综合考虑所有局部块的退化情况，得出一个全局评分
            global_feat = patch_feats.mean(dim=1)
        else:
            global_feat = patch_feats

        return global_feat

    def forward(self, img):
        """
        Args:
            img: [B, 3, H, W] 任意尺寸输入
        Returns:
            final_prompt: [B, 256, 16, 16]
        """
        B = img.shape[0]

        # 1. 获取全局 CLIP 特征 [B, 512]
        clip_feat = self._extract_clip_features(img)

        # 2. 生成高维调制向量 [B, 3 * 256]
        modulation_vector = self.modulation_net(clip_feat)

        # Reshape: [B, 3, 256, 1, 1]
        modulation_weights = modulation_vector.view(B, self.num_bases, self.channels, 1, 1)

        # 3. 混合 (Mixing)
        # prompt_bank: [3, 256, 16, 16] -> [1, 3, 256, 16, 16]
        bank_expanded = self.prompt_bank.unsqueeze(0)

        # Channel-wise Weighting
        # [B, 3, 256, 16, 16]
        weighted_bases = bank_expanded * modulation_weights

        # 4. 聚合 (Sum over bases)
        # [B, 256, 16, 16]
        mixed_prompt = torch.sum(weighted_bases, dim=1)

        # 5. 细化 (Refinement with Residual)
        final_prompt = mixed_prompt + self.refine_net(mixed_prompt)

        return final_prompt
    

class AttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # 一个轻量级的打分网络
        self.attention_net = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),              # 激活函数增加非线性
            nn.Linear(dim // 2, 1)  # 输出每个 patch 的分数
        )

    def forward(self, x):
        # x: [B, N, D] (Batch, Num_patches, Dim)
        
        # 1. 计算原始分数 [B, N, 1]
        attn_scores = self.attention_net(x)
        
        # 2. 归一化为概率分布 (Softmax over N)
        # 这样所有 patch 的权重加起来等于 1
        attn_weights = F.softmax(attn_scores, dim=1)
        
        # 3. 加权求和
        # [B, N, 1] * [B, N, D] -> [B, N, D] -> sum(dim=1) -> [B, D]
        weighted_features = torch.sum(attn_weights * x, dim=1)
        
        return weighted_features


class RETFoundPromptFusion(nn.Module):
    def __init__(
            self,
            prompt_pool_path,       # 传入 prompt pool 路径
            retfound_path='/data/xusunhan/AIR/fundus_xsh/PromptIR-main/pretrain_ckpt/RETFound_mae_natureCFP.pth',          # 新增：传入 RETFound 权重路径 (.pth)
            crop_size=224,
            crop_overlap=0.5
    ):
        super().__init__()
        
        # --- 1. 获取冻结的 Prompt Bank (保持不变) ---
        prompt_pool_module = load_prompt_pool(prompt_pool_path, device="cpu")
        if not hasattr(prompt_pool_module, 'prompt_bank'):
            raise AttributeError("Provided prompt_pool_module missing 'prompt_bank' buffer.")

        # [3, 256, 16, 16]
        self.register_buffer('prompt_bank', prompt_pool_module.prompt_bank.clone())
        self.num_bases = self.prompt_bank.shape[0]  # 3
        self.channels = self.prompt_bank.shape[1]   # 256

        # --- 2. RETFound Encoder (替换 CLIP) ---
        print(f"Loading RETFound from {retfound_path}...")
        
        # 创建 ViT-Large 骨架
        self.feature_extractor = timm.create_model(
            'vit_large_patch16_224',
            pretrained=False,
            num_classes=0,      # 移除分类头
            global_pool='token' # 使用 [CLS] token 作为特征
        )


        
        # 加载权重
        try:
            checkpoint = torch.load(retfound_path, map_location="cpu", weights_only=False)
            # 处理权重字典可能存在的 'model' 键或 'module.' 前缀
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            else:
                state_dict = checkpoint
            
            # 移除可能导致不匹配的 head 参数
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith('head')}
            
            msg = self.feature_extractor.load_state_dict(state_dict, strict=False)
            print(f"RETFound weights loaded: {msg}")
        except Exception as e:
            print(f"Error loading RETFound weights: {e}")
            raise e

        # 冻结参数
        self.feature_extractor.eval()
        for p in self.feature_extractor.parameters():
            p.requires_grad = False
        
        # RETFound (ViT-Large) 的输出维度通常是 1024
        self.feature_dim = 1024 
        # self.aggregator = AttentionPool(self.feature_dim)
        # --- 3. 高维调制网络 (Modulation Network) ---
        # Input: [B, 1024] (RETFound 特征)
        # Output: [B, 3 * 256]
        self.modulation_net = nn.Sequential(
            nn.Linear(self.feature_dim, 512), # 先降维，保持中间层大小一致
            nn.LeakyReLU(0.2),
            nn.Linear(512, self.num_bases * self.channels),
        )

        # --- 4. 细化网络 (Refinement) (保持不变) ---
        self.refine_net = nn.Sequential(
            nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, self.channels),
            nn.SiLU(),
            nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1)
        )

        # Crop 参数
        self.crop_size = crop_size
        self.crop_overlap = crop_overlap

        # RETFound/MAE 预处理参数 (0.5, 0.5, 0.5)
        self.register_buffer('norm_mean', torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))
        self.register_buffer('norm_std', torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))

    def get_crop_patches(self, image):
        """
        切块逻辑 (保持不变)
        """
        B, C, H, W = image.shape
        patch_size = self.crop_size

        if H < patch_size or W < patch_size:
            resized = F.interpolate(image, size=(patch_size, patch_size), mode='bicubic', align_corners=False)
            return resized, 1

        stride = int(patch_size * (1 - self.crop_overlap))
        n_rows = (H - patch_size) // stride + 1
        n_cols = (W - patch_size) // stride + 1

        patches = image.unfold(2, patch_size, stride).unfold(3, patch_size, stride)
        patches = patches.permute(0, 2, 3, 1, 4, 5)
        patches = patches.reshape(-1, C, patch_size, patch_size)

        num_patches = n_rows * n_cols
        return patches, num_patches

    def _extract_features(self, img):
        """
        替换原有的 _extract_clip_features
        """
        B, C, H, W = img.shape

        # 1. 预处理 (Crop or Resize)
        if H < self.crop_size or W < self.crop_size:
            patches = F.interpolate(img, size=(self.crop_size, self.crop_size), mode='bicubic', align_corners=False)
            num_patches = 1
        else:
            patches, num_patches = self.get_crop_patches(img)

        # 2. 归一化 (使用 RETFound 的 mean/std)
        patches = (patches - self.norm_mean) / self.norm_std

        # 3. RETFound Encode
        with torch.no_grad():
            # [Total_Patches, 1024]
            patch_feats = self.feature_extractor(patches)
            # 可选：是否像 CLIP 一样做 L2 Norm？通常 ViT 特征不做 L2 Norm 也可以，
            # 但为了保持数值稳定性，加上也没问题。这里先保持原样不做，或者只做 LayerNorm。
            # 如果发现训练不稳定，可以把下面这行注释打开：
            # patch_feats = F.normalize(patch_feats, dim=1)

        # 4. 特征聚合 (Aggregation)
        if num_patches > 1:
            # [B*N, 1024] -> [B, N, 1024]
            patch_feats = patch_feats.view(B, num_patches, -1)
            # Mean Pooling -> [B, 1024]
            global_feat = patch_feats.mean(dim=1)
            # global_feat = self.aggregator(patch_feats)
        else:
            global_feat = patch_feats

        return global_feat

    def forward(self, img):
        """
        Args:
            img: [B, 3, H, W]
        Returns:
            final_prompt: [B, 256, 16, 16]
        """
        B = img.shape[0]

        # 1. 获取全局 RETFound 特征 [B, 1024]
        img_feat = self._extract_features(img)

        # 2. 生成高维调制向量 [B, 3 * 256]
        modulation_vector = self.modulation_net(img_feat)

        # Reshape: [B, 3, 256, 1, 1]
        modulation_weights = modulation_vector.view(B, self.num_bases, self.channels, 1, 1)

        # 3. 混合 (Mixing)
        bank_expanded = self.prompt_bank.unsqueeze(0)
        weighted_bases = bank_expanded * modulation_weights

        # 4. 聚合
        mixed_prompt = torch.sum(weighted_bases, dim=1)

        # 5. 细化
        final_prompt = mixed_prompt + self.refine_net(mixed_prompt)

        return final_prompt
    

class ResNet50PromptFusion(nn.Module):
    def __init__(
            self,
            prompt_pool_path,
            crop_size=224,
            crop_overlap=0.5
    ):
        super().__init__()

        # --- 1. 获取冻结的 Prompt Bank (保持不变) ---
        prompt_pool_module = load_prompt_pool(prompt_pool_path, device="cuda")
        if not hasattr(prompt_pool_module, 'prompt_bank'):
            raise AttributeError("Provided prompt_pool_module missing 'prompt_bank' buffer.")

        # [3, 256, 16, 16]
        self.register_buffer('prompt_bank', prompt_pool_module.prompt_bank.clone())
        self.num_bases = self.prompt_bank.shape[0]
        self.channels = self.prompt_bank.shape[1]

        # --- 2. ResNet50 Encoder (可训练) ---
        print("Loading trainable ResNet50...")

        # 输出维度: [B, 2048]
        self.feature_extractor = timm.create_model(
            'resnet50',
            pretrained=False,
            num_classes=0,
            global_pool='avg'
        )

        # 不冻结，参与训练
        self.feature_extractor.train()
        for p in self.feature_extractor.parameters():
            p.requires_grad = True

        self.feature_dim = 2048

        # --- 3. 高维调制网络 ---
        self.modulation_net = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, self.num_bases * self.channels),
        )

        # --- 4. 细化网络 ---
        self.refine_net = nn.Sequential(
            nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, self.channels),
            nn.SiLU(),
            nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1)
        )

        # Crop 参数
        self.crop_size = crop_size
        self.crop_overlap = crop_overlap

        # ResNet50 的 ImageNet 标准归一化
        self.register_buffer('norm_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('norm_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def get_crop_patches(self, image):
        """
        image: [B, 3, H, W]
        return:
            patches: [B*N, 3, crop_size, crop_size]
            num_patches: int
        """
        B, C, H, W = image.shape
        patch_size = self.crop_size

        if H < patch_size or W < patch_size:
            resized = F.interpolate(image, size=(patch_size, patch_size), mode='bicubic', align_corners=False)
            return resized, 1

        stride = int(patch_size * (1 - self.crop_overlap))
        stride = max(stride, 1)

        n_rows = (H - patch_size) // stride + 1
        n_cols = (W - patch_size) // stride + 1

        patches = image.unfold(2, patch_size, stride).unfold(3, patch_size, stride)
        patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
        patches = patches.view(-1, C, patch_size, patch_size)

        num_patches = n_rows * n_cols
        return patches, num_patches

    def _extract_features(self, img):
        """
        使用 ResNet50 提取图像全局特征
        img: [B, 3, H, W]
        return: [B, 2048]
        """
        B, C, H, W = img.shape

        # 1. Crop / Resize
        if H < self.crop_size or W < self.crop_size:
            patches = F.interpolate(img, size=(self.crop_size, self.crop_size), mode='bicubic', align_corners=False)
            num_patches = 1
        else:
            patches, num_patches = self.get_crop_patches(img)

        # 2. Normalize for ResNet50
        patches = (patches - self.norm_mean) / self.norm_std

        # 3. Encode
        # 注意：这里不能用 torch.no_grad()，因为 ResNet50 是要训练的
        patch_feats = self.feature_extractor(patches)  # [B*N, 2048]

        # 4. Aggregate
        if num_patches > 1:
            patch_feats = patch_feats.view(B, num_patches, -1)  # [B, N, 2048]
            global_feat = patch_feats.mean(dim=1)               # [B, 2048]
        else:
            global_feat = patch_feats

        return global_feat

    def forward(self, img):
        """
        Args:
            img: [B, 3, H, W]
        Returns:
            final_prompt: [B, 256, 16, 16]
        """
        B = img.shape[0]

        # 1. 全局 ResNet50 特征 [B, 2048]
        img_feat = self._extract_features(img)

        # 2. 调制向量 [B, 3 * 256]
        modulation_vector = self.modulation_net(img_feat)

        # [B, 3, 256, 1, 1]
        modulation_weights = modulation_vector.view(B, self.num_bases, self.channels, 1, 1)

        # 3. 混合 basis
        bank_expanded = self.prompt_bank.unsqueeze(0)   # [1, 3, 256, 16, 16]
        weighted_bases = bank_expanded * modulation_weights

        # 4. 聚合
        mixed_prompt = torch.sum(weighted_bases, dim=1)  # [B, 256, 16, 16]

        # 5. 细化
        final_prompt = mixed_prompt + self.refine_net(mixed_prompt)

        return final_prompt


class RandomLearnableBasisPromptFusion(nn.Module):
    def __init__(
            self,
            prompt_pool_path,
            retfound_path='/data/xusunhan/AIR/fundus_xsh/PromptIR-main/pretrain_ckpt/RETFound_mae_natureCFP.pth',
            crop_size=224,
            crop_overlap=0.5,
            num_bases=3,
            channels=256,
            basis_size=32
    ):
        super().__init__()

        # --- 1. 随机初始化可学习 Prompt Basis ---
        # shape: [3, 256, 16, 16]
        self.num_bases = num_bases
        self.channels = channels
        self.basis_size = basis_size

        # 常见的小初始化，避免初值过大导致训练不稳定
        random_prompt_bank = torch.randn(
            self.num_bases,
            self.channels,
            self.basis_size,
            self.basis_size
        ) * 0.02

        self.prompt_bank = nn.Parameter(random_prompt_bank)

        # --- 2. RETFound Encoder (保持不变，冻结) ---
        print(f"Loading RETFound from {retfound_path}...")

        self.feature_extractor = timm.create_model(
            'vit_large_patch16_224',
            pretrained=False,
            num_classes=0,
            global_pool='token'
        )

        try:
            checkpoint = torch.load(retfound_path, map_location='cuda', weights_only=False)
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            else:
                state_dict = checkpoint

            state_dict = {k: v for k, v in state_dict.items() if not k.startswith('head')}

            msg = self.feature_extractor.load_state_dict(state_dict, strict=False)
            print(f"RETFound weights loaded: {msg}")
        except Exception as e:
            print(f"Error loading RETFound weights: {e}")
            raise e

        self.feature_extractor.eval()
        for p in self.feature_extractor.parameters():
            p.requires_grad = False

        # RETFound feature dim
        self.feature_dim = 1024

        # --- 3. 调制网络 ---
        # Input:  [B, 1024]
        # Output: [B, 3 * 256]
        self.modulation_net = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, self.num_bases * self.channels),
        )

        # --- 4. 细化网络 ---
        self.refine_net = nn.Sequential(
            nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, self.channels),
            nn.SiLU(),
            nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1)
        )

        # Crop 参数
        self.crop_size = crop_size
        self.crop_overlap = crop_overlap

        # RETFound / MAE normalization
        self.register_buffer('norm_mean', torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))
        self.register_buffer('norm_std', torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))

    def get_crop_patches(self, image):
        """
        image: [B, 3, H, W]
        return:
            patches: [B*N, 3, crop_size, crop_size]
            num_patches: int
        """
        B, C, H, W = image.shape
        patch_size = self.crop_size

        if H < patch_size or W < patch_size:
            resized = F.interpolate(
                image,
                size=(patch_size, patch_size),
                mode='bicubic',
                align_corners=False
            )
            return resized, 1

        stride = int(patch_size * (1 - self.crop_overlap))
        stride = max(stride, 1)

        n_rows = (H - patch_size) // stride + 1
        n_cols = (W - patch_size) // stride + 1

        patches = image.unfold(2, patch_size, stride).unfold(3, patch_size, stride)
        patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
        patches = patches.view(-1, C, patch_size, patch_size)

        num_patches = n_rows * n_cols
        return patches, num_patches

    def _extract_features(self, img):
        """
        使用冻结 RETFound 提取图像特征
        img: [B, 3, H, W]
        return: [B, 1024]
        """
        B, C, H, W = img.shape

        # 1. Crop / Resize
        if H < self.crop_size or W < self.crop_size:
            patches = F.interpolate(
                img,
                size=(self.crop_size, self.crop_size),
                mode='bicubic',
                align_corners=False
            )
            num_patches = 1
        else:
            patches, num_patches = self.get_crop_patches(img)

        # 2. Normalize
        patches = (patches - self.norm_mean) / self.norm_std

        # 3. Encode
        with torch.no_grad():
            patch_feats = self.feature_extractor(patches)  # [B*N, 1024]

        # 4. Aggregate
        if num_patches > 1:
            patch_feats = patch_feats.view(B, num_patches, -1)  # [B, N, 1024]
            global_feat = patch_feats.mean(dim=1)               # [B, 1024]
        else:
            global_feat = patch_feats

        return global_feat

    def forward(self, img):
        """
        Args:
            img: [B, 3, H, W]
        Returns:
            final_prompt: [B, 256, 16, 16]
        """
        B = img.shape[0]

        # 1. 全局 RETFound 特征
        # [B, 1024]
        img_feat = self._extract_features(img)

        # 2. 调制向量
        # [B, 3*256]
        modulation_vector = self.modulation_net(img_feat)

        # [B, 3, 256, 1, 1]
        modulation_weights = modulation_vector.view(B, self.num_bases, self.channels, 1, 1)

        # 3. basis mixing
        # prompt_bank: [3, 256, 16, 16]
        # -> [1, 3, 256, 16, 16]
        bank_expanded = self.prompt_bank.unsqueeze(0)

        # [B, 3, 256, 16, 16]
        weighted_bases = bank_expanded * modulation_weights

        # 4. 聚合
        # [B, 256, 16, 16]
        mixed_prompt = torch.sum(weighted_bases, dim=1)

        # 5. 细化
        final_prompt = mixed_prompt + self.refine_net(mixed_prompt)

        return final_prompt
