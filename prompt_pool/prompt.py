"""prompt_pool/prompt.py

Lightweight module notes added for project readability.
"""

from __future__ import annotations

import albumentations
import copy
import glob
from functools import partial
import random
import os
from PIL import Image
import numpy as np
import torch
import torch.utils.data
from typing import Literal
import distortion_aug

# from .utils import pil_load_rgb

__all__ = [
    "PROMPT_STRATEGIES",
    "get_train_collate_fn",
]


PROMPT_PATH = "/data/xusunhan/AIR/fundus_xsh/PromptIR-main/prompt_pool/assets/prompts"

PROMPT_AUGS = {
    "fundus_illumination":distortion_aug.fundus_illumination,
    "fundus_Blur":distortion_aug.fundus_Blur,
    "fundus_Spot":distortion_aug.fundus_Spot,
}

PROMPTS_NUMPY = {  # type -> numpy HWC uint8
    "circle": [],
    "color": [],
    "random": [],
    "texture": [],
}
for p in glob.glob(os.path.join(PROMPT_PATH, "*")):
    prompt_type = p.split(os.path.sep)[-1].split("-")[1]
    image = Image.open(p)
    if not image.mode == "RGB":
        image = image.convert("RGB")
    image = np.array(image).astype(np.uint8)
    PROMPTS_NUMPY[prompt_type].append(image)

PROMPT_SIZE = 512
PROMPT_CROP_SIZE = 256

GROUND_TRANSFORMS = {
    "train": albumentations.Compose([
        albumentations.SmallestMaxSize(max_size=PROMPT_SIZE),
        albumentations.RandomCrop(height=PROMPT_CROP_SIZE, width=PROMPT_CROP_SIZE),
        albumentations.HorizontalFlip(always_apply=False, p=0.5),
    ]),
    "test": albumentations.Compose([
        albumentations.SmallestMaxSize(max_size=PROMPT_SIZE),
        albumentations.CenterCrop(height=PROMPT_CROP_SIZE, width=PROMPT_CROP_SIZE),
    ]),
}


def get_ground(mode: Literal["train", "test"]) -> np.ndarray:
    r"""Gets a gounding image (wo. distortions) as NumPy array of uint8, HWC format, RGB."""

    preprocessor = GROUND_TRANSFORMS[mode]

    # Sample and assemble a random prompt
    images = [random.choice(v) for v in PROMPTS_NUMPY.values()]
    crops = []
    for crop in images:
        crop = preprocessor(image=crop)["image"]
        assert crop.shape[:2] == (PROMPT_CROP_SIZE, PROMPT_CROP_SIZE), crop.shape
        crops.append(crop)

    # Randomly combine crops
    random.shuffle(crops)
    ground = np.zeros((PROMPT_SIZE, PROMPT_SIZE, 3), dtype=crops[0].dtype)
    ground[:PROMPT_CROP_SIZE, :PROMPT_CROP_SIZE, :] = crops[0]  # tl
    ground[:PROMPT_CROP_SIZE, PROMPT_CROP_SIZE:, :] = crops[1]  # tr
    ground[PROMPT_CROP_SIZE:, :PROMPT_CROP_SIZE, :] = crops[2]  # bl
    ground[PROMPT_CROP_SIZE:, PROMPT_CROP_SIZE:, :] = crops[3]  # br

    return ground


def add_empty_collate_fn(batch: list[dict]) -> dict:
    batch2 = copy.deepcopy(batch)
    for data in batch:
        data['task'] = ''
        data['hq_path'] = data['lq_path']
        data['hq_image'] = data['lq_image']
        data['hq_tensor'] = data['lq_tensor']
    batch.extend(batch2)
    random.shuffle(batch)
    return torch.utils.data.default_collate(batch)


def shuffle_collate_fn(batch: list[dict]) -> dict:
    # Guard against dumbass that forgets to shuffle the train data.
    random.shuffle(batch)
    # Shuffle tasks of the second half.
    first_half, second_half = batch[:round(len(batch)/2)], batch[round(len(batch)/2):]
    shuffled_tasks = [data['task'] for data in second_half]
    random.shuffle(shuffled_tasks)
    for data, new_task in zip(second_half, shuffled_tasks):
        if data['task'] != new_task:
            data['task'] = new_task
            data['hq_path'] = data['lq_path']
            data['hq_image'] = data['lq_image']
            data['hq_tensor'] = data['lq_tensor']
    # Extend the second half into the first half.
    first_half.extend(second_half)
    # Final shuffle and collate.
    random.shuffle(first_half)
    return torch.utils.data.default_collate(first_half)


def cfg_collate_fn(batch: list[dict], cfg_drop_prob: float = 0.1) -> dict:
    # Randomly sample the indices to drop prompts.
    drop_ids = np.arange(len(batch))[np.random.random_sample(len(batch)) < cfg_drop_prob].tolist()
    # Drop prompts by substituting them with empties.
    for index in drop_ids:
        batch[index]['task']            = ''
        raise NotImplementedError
        # batch[index]['prompt_image']    = PROMPT_IMG.copy()
        # batch[index]['prompt_tensor']   = PROMPT_TENSOR.clone()
    return torch.utils.data.default_collate(batch)


PROMPT_STRATEGIES = {
    'add_empty': add_empty_collate_fn,
    'shuffle': shuffle_collate_fn,
    'no': torch.utils.data.default_collate,
}


def get_train_collate_fn(prompt_strategy: str = 'no', cfg_drop_prob: float = 0):
    r"""Gets a collate function for training.

    Args:
        prompt_strategy (str):
            One of the following strategies:
            - `add_empty`: the returned collate function repeats the batch
              but replaces prompts with emprty prompts, and replaces HQs by LQs.
            - `shuffle`: shuffle half of the prompts, and replaces HQs by LQs
              if the prompts mismatch after shuffling.
            - `no` (default): normal.
    """
    if cfg_drop_prob > 0:
        assert prompt_strategy == 'no', f'`{prompt_strategy=}` must be `no` when `{cfg_drop_prob=}` > 0'
        return partial(cfg_collate_fn, cfg_drop_prob=cfg_drop_prob)

    collate_fn = PROMPT_STRATEGIES.get(prompt_strategy, None)

    if collate_fn is None:
        raise ValueError(f'unknown strategy "{prompt_strategy}"; expects one of {list(PROMPT_STRATEGIES)}')

    return collate_fn
