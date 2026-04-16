"""prompt_pool/taming-transformers/taming/data/prompt.py

Lightweight module notes added for project readability.
"""

from __future__ import annotations
import albumentations
import glob
import numpy as np
import os
from PIL import Image
import random
from torch.utils.data import Dataset
from typing import Callable

import sys; sys.path.append("..")
import distortion_aug


PROMPT_AUGS: dict[str, Callable] = {
    key: getattr(distortion_aug, key)
    for key in distortion_aug.__all__
}


class PromptPaths(Dataset):
    def __init__(self, paths: list[str], num_samples, size=None, random_crop=False, random_flip=False):
        assert size % 2 == 0, size
        crop_size = size // 2

        self.num_samples = num_samples
        self.size = size
        self.random_crop = random_crop
        self.tasks = list(filter(lambda x: x != "nop", PROMPT_AUGS.keys()))

        self.paths = {
            "circle": [],
            "color": [],
            "random": [],
            "texture": [],
        }
        for p in paths:
            prompt_type = p.split(os.path.sep)[-1].split("-")[1]
            self.paths[prompt_type].append(p)

        if size is not None and size > 0:
            augments = [albumentations.SmallestMaxSize(max_size=size)]
            if not random_crop:
                augments.append(albumentations.CenterCrop(height=crop_size, width=crop_size))
            else:
                augments.append(albumentations.RandomCrop(height=crop_size, width=crop_size))
            if random_flip:
                augments.append(albumentations.HorizontalFlip(always_apply=False, p=0.5))
            self.preprocessor = albumentations.Compose(augments)
        else:
            self.preprocessor = lambda **kwargs: kwargs

    def __len__(self):
        return self.num_samples

    def draw_sample(self):
        # Randomly draw one crop from each part and assemble them
        paths = [random.choice(v) for v in self.paths.values()]
        assert len(paths) == 4, paths
        crop_size = self.size // 2
        
        crops = []
        for p in paths:
            crop = Image.open(p)
            if not crop.mode == "RGB":
                crop = crop.convert("RGB")
            crop = np.array(crop).astype(np.uint8)
            crop = self.preprocessor(image=crop)["image"]
            assert crop.shape[:2] == (crop_size, crop_size), (crop.shape, crop_size)
            crops.append(crop)
        
        # Randomly combine crops
        random.shuffle(crops)
        orig_image = np.zeros((self.size, self.size, 3), dtype=crops[0].dtype)
        orig_image[:crop_size, :crop_size, :] = crops[0]  # tl
        orig_image[:crop_size, crop_size:, :] = crops[1]  # tr
        orig_image[crop_size:, :crop_size, :] = crops[2]  # bl
        orig_image[crop_size:, crop_size:, :] = crops[3]  # br

        # Randomly sample several distortions
        if random.random() > 0.1:
            num_distorts = random.choice((1, 1, 2, 3))
            indexes = np.random.permutation(len(self.tasks))[:num_distorts]
            tasks = [self.tasks[i] for i in indexes]
        else:
            tasks = ["nop"]
        image = orig_image
        for task in tasks:
            augment = PROMPT_AUGS[task]
            if augment.__class__.__module__.startswith("albumentations"):
                image = augment(image=image)["image"]
            else:
                image = augment(image=image)

        orig_image = (orig_image / 127.5 - 1.0).astype(np.float32)
        image = (image / 127.5 - 1.0).astype(np.float32)
        return image, orig_image

    def __getitem__(self, i):
        image, orig_image = self.draw_sample()
        example = {"image": image, "orig_image": orig_image}
        return example


class PromptBase(Dataset):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.data = None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        example = self.data[i]
        return example


class PromptTrain(PromptBase):
    def __init__(self, base_dir, num_samples, size, random_crop, random_flip):
        super().__init__()
        paths = glob.glob(f"{base_dir}/*")
        self.data = PromptPaths(paths=paths, num_samples=num_samples, size=size, random_crop=random_crop, random_flip=random_flip)


class PromptTest(PromptBase):
    def __init__(self, base_dir, num_samples, size, random_crop, random_flip):
        super().__init__()
        paths = glob.glob(f"{base_dir}/*")
        self.data = PromptPaths(paths=paths, num_samples=num_samples, size=size, random_crop=random_crop, random_flip=random_flip)

