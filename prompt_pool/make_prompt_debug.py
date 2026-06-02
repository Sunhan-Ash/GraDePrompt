"""prompt_pool/make_prompt_debug.py

Lightweight module notes added for project readability.
"""

import torch

def make_prompt_pt(path: str = "prompt.pt", hp: int = 64, wp: int = 64, seed: int = 0) -> None:
    torch.manual_seed(seed)

    # prompt_bank: [3, 48, Hp, Wp]
    prompt_bank = torch.randn(3, 48, hp, wp) * 0.02

    # 最简单的格式：就存一个tensor（或你也可以存dict，见下）
    torch.save(prompt_bank, path)
    print(f"saved: {path}, shape={tuple(prompt_bank.shape)}, dtype={prompt_bank.dtype}")

if __name__ == "__main__":
    make_prompt_pt("/data/xusunhan/AIR/fundus_xsh/PromptIR-main/prompt_pool/prompt.pt", hp=512, wp=512)
