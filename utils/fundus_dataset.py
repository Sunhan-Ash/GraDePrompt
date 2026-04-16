"""utils/fundus_dataset.py

Lightweight module notes added for project readability.
"""

import os
import random
import copy
from PIL import Image
import numpy as np
import collections
from torch.utils.data import Dataset
from torchvision.transforms import ToPILImage, Compose, RandomCrop, ToTensor
import torch
import re
from utils.image_utils import random_augmentation, crop_img
from utils.degradation_utils import Degradation
import torch.nn.functional as F
import torch.distributed as dist
from torchvision import transforms
import torchvision.transforms.functional as TF
def myprint(message, local_rank=0):
    # Print once on rank-0 in DDP; print directly in single-process mode.
    if dist.is_initialized():
        if dist.get_rank() == local_rank:
            print(message)
    else:
        print(message)

class TrainDataset(Dataset):
    """Main training dataset for 7 degradation types.

    Each sample returns:
      ([clean_name, de_id], degrad_patch, clean_patch)
    where patch tensors are [3, patch_size, patch_size] in [0,1].
    """

    def __init__(self, args, noise_combine=False):
        super(TrainDataset, self).__init__()
        self.args = args
        self.rs_ids = []
        self.hazy_ids = []
        self.D = Degradation(args)
        self.de_temp = 0
        self.de_type = self.args.de_type
        myprint(f"training degradation types, including: {self.de_type}")

        self.noise_combine = noise_combine
        if not noise_combine:
            # self.de_dict = {'denoise_15': 0, 'denoise_25': 1, 'denoise_50': 2, 'derain': 3, 'dehaze': 4, 'deblur': 5, 'lowlight': 6, 'single': 7}
            # self.de_type = {'type_1':0, 'type_2':1, 'type_3':2, 'type_4':3, 'type_5':4, 'type_6':5, 'type_7':6, 'single':7}
            self.de_type = {'type_1': 0, 'type_2': 1, 'type_3': 2, 'type_4': 3, 'type_5': 4, 'type_6': 5, 'type_7': 6}
            myprint(f"degradation type labels: {self.de_type}")
        else:
            # noise is one degradaton category
            # self.de_dict_combine = {'denoise_15': 0, 'denoise_25': 0, 'denoise_50': 0, 'derain': 1, 'dehaze': 2, 'deblur': 3, 'lowlight': 4}
            self.de_type = {'type_1': 0, 'type_2': 1, 'type_3': 2, 'type_4': 3, 'type_5': 4, 'type_6': 5, 'type_7': 6}
            myprint(self.de_type)

        self._init_ids()
        self._merge_ids()

        # simple transform
        self.crop_transform = Compose([
            ToPILImage(),
            RandomCrop(args.patch_size),
        ])

        self.toTensor = ToTensor()

    def _init_ids(self):
        # Initialize per-type file lists based on enabled `de_type`.
        if 'type_1' in self.de_type:
            myprint('... init type_1 train dataset')
            self._init_type_1_ids()
        if 'type_2' in self.de_type:
            myprint('... init type_2 train dataset')
            self._init_type_2_ids()
        if 'type_3' in self.de_type:
            myprint('... init type_3 train dataset')
            self._init_type_3_ids()

        if 'type_4' in self.de_type:
            myprint('... init type_4 train dataset')
            self._init_type_4_ids()

        if 'type_5' in self.de_type:
            myprint('... init type_5 train dataset')
            self._init_type_5_ids()

        if 'type_6' in self.de_type:
            myprint('... init type_6 train dataset')
            self._init_type_6_ids()

        if 'type_7' in self.de_type:
            myprint('... init type_7 train dataset')
            self._init_type_7_ids()

        if 'single' in self.de_type:
            myprint('... init single train dataset')
            self._init_single_ids()

        # print(f"self.de_type type: {type(self.de_type)}")
        # print(f"self.de_type content: {self.de_type}")
        # print(f"Length: {len(self.de_type)}")

        # 确保只对列表进行shuffle
        if isinstance(self.de_type, dict):
            # 如果是字典，判断是否真的需要shuffle
            # 如果需要随机化类型顺序：
            keys_list = list(self.de_type.keys())
            random.shuffle(keys_list)
            print(f"Shuffled keys: {keys_list}")
            # 根据您的实际需求处理shuffled keys
        else:
            # 如果是列表，正常shuffle
            random.shuffle(self.de_type)

    def _init_type_1_ids(self):
        # type_1
        temp_ids = []
        t1 = os.path.join(self.args.data_file_dir, "type_1/type_1_image_paths.txt")
        temp_ids += [self.args.type_1_dir + id_.strip() for id_ in open(t1)]
        self.t1_ids = [{"clean_id": x, "de_type": 0} for x in temp_ids]

        self.t1_counter = 0
        self.num_t1 = len(self.t1_ids)
        myprint("Total Type_1 Ids : {}".format(self.num_t1))

    def _init_type_2_ids(self):
        # type_2
        temp_ids = []
        t2 = os.path.join(self.args.data_file_dir, "type_2/type_2_image_paths.txt")
        temp_ids += [self.args.type_2_dir + id_.strip() for id_ in open(t2)]
        self.t2_ids = [{"clean_id": x, "de_type": 1} for x in temp_ids]

        self.t2_counter = 0
        self.num_t2 = len(self.t2_ids)
        myprint("Total Type_2 Ids : {}".format(self.num_t2))

    def _init_type_3_ids(self):
        # type_3
        temp_ids = []
        t3 = os.path.join(self.args.data_file_dir, "type_3/type_3_image_paths.txt")
        temp_ids += [self.args.type_1_dir + id_.strip() for id_ in open(t3)]
        self.t3_ids = [{"clean_id": x, "de_type": 2} for x in temp_ids]

        self.t3_counter = 0
        self.num_t3 = len(self.t3_ids)
        myprint("Total Type_3 Ids : {}".format(self.num_t3))

    def _init_type_4_ids(self):
        # type_4
        temp_ids = []
        t4 = os.path.join(self.args.data_file_dir, "type_4/type_4_image_paths.txt")
        temp_ids += [self.args.type_4_dir + id_.strip() for id_ in open(t4)]
        self.t4_ids = [{"clean_id": x, "de_type": 3} for x in temp_ids]

        self.t4_counter = 0
        self.num_t4 = len(self.t4_ids)
        myprint("Total Type_4 Ids : {}".format(self.num_t4))

    def _init_type_5_ids(self):
        # type_5
        temp_ids = []
        t5 = os.path.join(self.args.data_file_dir, "type_5/type_5_image_paths.txt")
        temp_ids += [self.args.type_5_dir + id_.strip() for id_ in open(t5)]
        self.t5_ids = [{"clean_id": x, "de_type": 4} for x in temp_ids]

        self.t5_counter = 0
        self.num_t5 = len(self.t5_ids)
        myprint("Total Type_5 Ids : {}".format(self.num_t5))

    def _init_type_6_ids(self):
        # type_6
        temp_ids = []
        t6 = os.path.join(self.args.data_file_dir, "type_6/type_6_image_paths.txt")
        temp_ids += [self.args.type_6_dir + id_.strip() for id_ in open(t6)]
        self.t6_ids = [{"clean_id": x, "de_type": 5} for x in temp_ids]

        self.t6_counter = 0
        self.num_t6 = len(self.t6_ids)
        myprint("Total Type_6 Ids : {}".format(self.num_t6))

    def _init_type_7_ids(self):
        # type_1
        temp_ids = []
        t7 = os.path.join(self.args.data_file_dir, "type_7/type_7_image_paths.txt")
        temp_ids += [self.args.type_7_dir + id_.strip() for id_ in open(t7)]
        self.t7_ids = [{"clean_id": x, "de_type": 6} for x in temp_ids]

        self.t7_counter = 0
        self.num_t7 = len(self.t7_ids)
        myprint("Total Type_7 Ids : {}".format(self.num_t7))

    def _init_single_ids(self):
        temp_ids = []
        image_list = os.listdir(os.path.join(self.args.single_dir, 'degraded/'))
        temp_ids = image_list
        self.single_ids = [{"clean_id": x, "de_type": 7} for x in temp_ids]
        self.single_ids = self.single_ids * 5
        self.num_single = len(self.single_ids)
        myprint("Total single Ids : {}".format(self.num_single))

    def _crop_patch(self, img_1, img_2):
        H = img_1.shape[0]
        W = img_1.shape[1]
        ind_H = random.randint(0, H - self.args.patch_size)
        ind_W = random.randint(0, W - self.args.patch_size)

        patch_1 = img_1[ind_H:ind_H + self.args.patch_size, ind_W:ind_W + self.args.patch_size]
        patch_2 = img_2[ind_H:ind_H + self.args.patch_size, ind_W:ind_W + self.args.patch_size]

        return patch_1, patch_2

    def _merge_ids(self):
        # Merge all enabled type lists into one training pool.
        self.sample_ids = []
        if "type_1" in self.de_type:
            self.sample_ids += self.t1_ids
        if "type_2" in self.de_type:
            self.sample_ids += self.t2_ids
        if "type_3" in self.de_type:
            self.sample_ids += self.t3_ids
        if "type_4" in self.de_type:
            self.sample_ids += self.t4_ids
        if "type_5" in self.de_type:
            self.sample_ids += self.t5_ids
        if "type_6" in self.de_type:
            self.sample_ids += self.t6_ids
        if "type_7" in self.de_type:
            self.sample_ids += self.t7_ids
        if 'single' in self.de_type:
            self.sample_ids += self.single_ids
        myprint(f"...total sample ids: {len(self.sample_ids)}")

    def _resample_ids(self, sample_num):
        """
        automatically resample ids of different types
        """
        raise NotImplementedError("not provided yet")

    def __getitem__(self, idx):
        # Pick one sample and load paired degraded/GT images for its type.
        sample = self.sample_ids[idx]
        de_id = sample["de_type"]
        if de_id == 0:
            name = sample["clean_id"].split('/')[-1]
            degrade_path = os.path.join(self.args.type_1_dir, 'degrade/', name)
            GT_path = os.path.join(self.args.type_1_dir, 'GT/', name)
            degrad_img = crop_img(np.array(
                Image.open(degrade_path).convert('RGB')),
                base=16)
            clean_img = crop_img(np.array(
                Image.open(GT_path).convert('RGB')),
                base=16)
            clean_name = name
        if de_id == 1:
            name = sample["clean_id"].split('/')[-1]
            degrade_path = os.path.join(self.args.type_2_dir, 'degrade/', name)
            GT_path = os.path.join(self.args.type_2_dir, 'GT/', name)
            degrad_img = crop_img(np.array(
                Image.open(degrade_path).convert('RGB')),
                base=16)
            clean_img = crop_img(np.array(
                Image.open(GT_path).convert('RGB')),
                base=16)
            clean_name = name
        if de_id == 2:
            name = sample["clean_id"].split('/')[-1]
            degrade_path = os.path.join(self.args.type_3_dir, 'degrade/', name)
            GT_path = os.path.join(self.args.type_3_dir, 'GT/', name)
            degrad_img = crop_img(np.array(
                Image.open(degrade_path).convert('RGB')),
                base=16)
            clean_img = crop_img(np.array(
                Image.open(GT_path).convert('RGB')),
                base=16)
            clean_name = name
        if de_id == 3:
            name = sample["clean_id"].split('/')[-1]
            degrade_path = os.path.join(self.args.type_4_dir, 'degrade/', name)
            GT_path = os.path.join(self.args.type_4_dir, 'GT/', name)
            degrad_img = crop_img(np.array(
                Image.open(degrade_path).convert('RGB')),
                base=16)
            clean_img = crop_img(np.array(
                Image.open(GT_path).convert('RGB')),
                base=16)
            clean_name = name
        if de_id == 4:
            name = sample["clean_id"].split('/')[-1]
            degrade_path = os.path.join(self.args.type_5_dir, 'degrade/', name)
            GT_path = os.path.join(self.args.type_5_dir, 'GT/', name)
            degrad_img = crop_img(np.array(
                Image.open(degrade_path).convert('RGB')),
                base=16)
            clean_img = crop_img(np.array(
                Image.open(GT_path).convert('RGB')),
                base=16)
            clean_name = name
        if de_id == 5:
            name = sample["clean_id"].split('/')[-1]
            degrade_path = os.path.join(self.args.type_6_dir, 'degrade/', name)
            GT_path = os.path.join(self.args.type_6_dir, 'GT/', name)
            degrad_img = crop_img(np.array(
                Image.open(degrade_path).convert('RGB')),
                base=16)
            clean_img = crop_img(np.array(
                Image.open(GT_path).convert('RGB')),
                base=16)
            clean_name = name
        if de_id == 6:
            name = sample["clean_id"].split('/')[-1]
            degrade_path = os.path.join(self.args.type_7_dir, 'degrade/', name)
            GT_path = os.path.join(self.args.type_7_dir, 'GT/', name)
            degrad_img = crop_img(np.array(
                Image.open(degrade_path).convert('RGB')),
                base=16)
            clean_img = crop_img(np.array(
                Image.open(GT_path).convert('RGB')),
                base=16)
            clean_name = name
        # Random aligned crop + shared augmentation on degraded/clean pair.
        degrad_patch, clean_patch = random_augmentation(*self._crop_patch(degrad_img, clean_img))
        clean_patch = self.toTensor(clean_patch)
        degrad_patch = self.toTensor(degrad_patch)
        # Return format consumed directly by train.py training_step.
        return [clean_name, de_id], degrad_patch, clean_patch

    def __len__(self):
        return len(self.sample_ids)

# ================ The Testing Dataset ==================
class FundusTestDataset(Dataset):
    """Validation/Test dataset for paired fundus images.

    Returns:
      ([clean_name], degrad_img, clean_img)
    with tensors shaped [3, H, W].
    """
    def __init__(self, args, addnoise=False, sigma=None, is_test=True, is_val=False):
        super().__init__()
        temp_ids = []
        image_list = os.listdir(os.path.join(args.test_dir, 'degrade/'))
        temp_ids = image_list
        self.fundus_ids = [{"clean_id": x, "de_type": 4} for x in temp_ids]
        self.num = len(self.fundus_ids)
        myprint("TEST fundus Ids : {}".format(self.num))
        # self.transform = transform
        self.is_test = is_test
        self.args = args
        self.addnoise = addnoise
        self.toTensor = ToTensor()
        self.transform = transforms.Resize((256, 256), interpolation=Image.BICUBIC)

    def __len__(self):
        return self.num

    def _crop_patch(self, img_1, img_2):
        H = img_1.shape[0]
        W = img_1.shape[1]
        ind_H = random.randint(0, H - self.args.patch_size)
        ind_W = random.randint(0, W - self.args.patch_size)

        patch_1 = img_1[ind_H:ind_H + self.args.patch_size, ind_W:ind_W + self.args.patch_size]
        patch_2 = img_2[ind_H:ind_H + self.args.patch_size, ind_W:ind_W + self.args.patch_size]

        return patch_1, patch_2

    def __getitem__(self, idx):
        sample = self.fundus_ids[idx]
        name = sample["clean_id"].split('/')[-1]
        degrad_img = crop_img(
            np.array(Image.open(os.path.join(self.args.test_dir, 'degrade/', name)).convert('RGB')),
            base=16)
        clean_img = crop_img(
            np.array(Image.open(os.path.join(self.args.test_dir, 'GT/', name)).convert('RGB')),
            base=16)
        clean_name = name
        # if self.addnoise:
        #     degrad_img, _ = self._add_gaussian_noise(degrad_img)
        # degrad_patch, clean_patch = random_augmentation(*self._crop_patch(degrad_img, clean_img))
        # Keep full image resolution for evaluation (no random crop here).
        clean_img, degrad_img = self.toTensor(clean_img), self.toTensor(degrad_img)
        # print("clean_img min&max:",clean_img.min().item(), clean_img.max().item())
        # print("degrade_img min&max:",degrad_img.min().item(), degrad_img.max().item())
        # clean_name = self.lowlight_ids[idx]

        return [clean_name], degrad_img, clean_img

    @staticmethod
    def _check_image(lst):
        for x in lst:
            splits = x.split('.')
            if splits[-1] not in ['png', 'jpg', 'jpeg']:
                raise ValueError

    def _add_gaussian_noise(self, clean_patch):
        noise = np.random.randn(*clean_patch.shape)
        noisy_patch = np.clip(clean_patch + noise * self.sigma, 0, 255).astype(np.uint8)
        return noisy_patch, clean_patch
# ---- other dataset ----


class AirNetCustomDataset(Dataset):
    """
    基于用户提供的 7 类离线数据，适配 AirNet 的训练接口。
    
    Features:
    1. 读取 type_1 到 type_7 的数据列表。
    2. 在 __getitem__ 中对同一对 (Degrade, GT) 进行两次随机裁剪，生成 (Patch1, Patch2)。
    3. 返回格式完全兼容 AirNet 官方代码。
    """

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.patch_size = args.patch_size
        
        # 存储所有样本的列表，格式: [(degrad_path, clean_path, de_id), ...]
        self.sample_list = []
        
        # -------------------------------------------------------
        # 1. 数据加载逻辑 (基于你原来的 File 2 修改)
        # -------------------------------------------------------
        # 假设 args.de_type 是一个包含 ['type_1', 'type_2', ...] 的列表
        # 或者我们直接硬编码遍历 1 到 7
        
        # 映射关系: type_1 -> 0, type_2 -> 1, ... type_7 -> 6
        # 这样 AirNet 就会认为有 7 种任务
        
        print(f"Loading data from {args.data_file_dir} ...")
        
        for i in range(1, 8): # 遍历 type_1 到 type_7
            type_name = f"type_{i}"
            # 如果 args.de_type 限制了只训练某几类，这里可以加个判断
            # if type_name not in args.de_type: continue

            de_id = i - 1  # 0-indexed ID
            
            # 读取 txt 文件
            txt_path = os.path.join(args.data_file_dir,f"{type_name}", f"{type_name}_image_paths.txt")
            if not os.path.exists(txt_path):
                print(f"[Warning] File not found: {txt_path}, skipping...")
                continue

            with open(txt_path, 'r') as f:
                lines = f.readlines()
                
            for line in lines:
                # 你的 txt 格式似乎是文件名，需要拼接路径
                # 假设 txt 里是 "image_name.png"
                name = line.split("/")[-1].strip()
                
                # 构造完整路径 (根据你 File 2 的逻辑推断)
                # 假设目录结构是: args.type_1_dir/degrade/xxx.png 和 args.type_1_dir/GT/xxx.png
                # 注意：你需要确保 args 里有 type_1_dir ... type_7_dir 属性
                # 或者我们可以用一个通用的 base_dir 拼接
                
                # 这里为了通用性，我假设 args 里面有 type_X_dir
                # 如果没有，你可以改成 args.data_root + f'/type_{i}/'
                base_dir = getattr(args, f"{type_name}_dir") 
                
                degrad_path = os.path.join(base_dir, 'degrade', name)
                clean_path = os.path.join(base_dir, 'GT', name)
                
                self.sample_list.append((degrad_path, clean_path, de_id))

        print(f"Total samples loaded: {len(self.sample_list)}")
        
        # 混洗数据
        random.shuffle(self.sample_list)
    def _crop_patch(self, img_1, img_2):
        H = img_1.shape[0]
        W = img_1.shape[1]
        ind_H = random.randint(0, H - self.args.patch_size)
        ind_W = random.randint(0, W - self.args.patch_size)

        patch_1 = img_1[ind_H:ind_H + self.args.patch_size, ind_W:ind_W + self.args.patch_size]
        patch_2 = img_2[ind_H:ind_H + self.args.patch_size, ind_W:ind_W + self.args.patch_size]

        return patch_1, patch_2

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        # 1. 获取路径和 ID
        degrad_path, clean_path, de_id = self.sample_list[idx]
        
        # 2. 读取图片 (防御性编程: 确保读进来是 RGB)
        try:
            degrad_img = Image.open(degrad_path).convert('RGB')
            clean_img = Image.open(clean_path).convert('RGB')
        except Exception as e:
            print(f"[Error] Failed to load {degrad_path}: {e}")
            # 如果读取失败，随机换一张 (避免训练中断)
            return self.__getitem__(random.randint(0, len(self) - 1))

        # 3. 获取文件名 (AirNet 需要这个做 meta info)
        clean_name = os.path.basename(clean_path).split('.')[0]

        # 4. 生成 Patch 1 (随机裁剪 + 翻转)
        degrad_patch_1, clean_patch_1 = self._crop_and_augment(degrad_img, clean_img)

        # 5. 生成 Patch 2 (再次随机裁剪 + 翻转 - 这里的关键是位置可能不同)
        degrad_patch_2, clean_patch_2 = self._crop_and_augment(degrad_img, clean_img)

        # 6. 转 Tensor [C, H, W] 并归一化到 [0, 1]
        degrad_patch_1 = TF.to_tensor(degrad_patch_1)
        degrad_patch_2 = TF.to_tensor(degrad_patch_2)
        clean_patch_1 = TF.to_tensor(clean_patch_1)
        clean_patch_2 = TF.to_tensor(clean_patch_2)

        # 7. Return AirNet-style tuple:
        # 格式: [clean_name, de_id], degrad_1, degrad_2, clean_1, clean_2
        return [clean_name, de_id], degrad_patch_1, degrad_patch_2, clean_patch_1, clean_patch_2

    def _crop_and_augment(self, degrad_img, clean_img):
        """
        辅助函数：对一对图片进行同步的随机裁剪和随机翻转/旋转
        """
        W, H = degrad_img.size
        p_size = self.patch_size

        # --- Padding (防御性编程) ---
        # 如果图片比 patch_size 小，先 pad 一下，防止报错
        if W < p_size or H < p_size:
            pad_w = max(0, p_size - W)
            pad_h = max(0, p_size - H)
            degrad_img = TF.pad(degrad_img, (0, 0, pad_w, pad_h), padding_mode='reflect')
            clean_img = TF.pad(clean_img, (0, 0, pad_w, pad_h), padding_mode='reflect')
            W, H = degrad_img.size

        # --- Random Crop ---
        i = random.randint(0, H - p_size)
        j = random.randint(0, W - p_size)

        d_patch = TF.crop(degrad_img, i, j, p_size, p_size)
        c_patch = TF.crop(clean_img, i, j, p_size, p_size)

        # --- Random Augmentation (Flip & Rotate) ---
        # 1. Horizontal Flip
        if random.random() < 0.5:
            d_patch = TF.hflip(d_patch)
            c_patch = TF.hflip(c_patch)
        
        # 2. Vertical Flip
        if random.random() < 0.5:
            d_patch = TF.vflip(d_patch)
            c_patch = TF.vflip(c_patch)

        # 3. Random Rotate 90
        if random.random() < 0.5:
            d_patch = TF.rotate(d_patch, 90)
            c_patch = TF.rotate(c_patch, 90)

        return d_patch, c_patch



if __name__ == '__main__':
    pass