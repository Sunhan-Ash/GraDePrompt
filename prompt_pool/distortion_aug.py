"""prompt_pool/distortion_aug.py

Lightweight module notes added for project readability.
"""

from __future__ import annotations

import albumentations as A
import numpy as np
from imgaug import augmenters as iaa
from imgaug.augmenters.blend import blend_alpha
from PIL import Image
import cv2
# import numpy as np
import random

# import Automold as am

# from .underwater_syrealnet import underwater


__all__ = [
    "nop",
    "fundus_illumination",
    "fundus_Blur",
    "fundus_Spot",
]

def nop(image: np.ndarray):
    """
    Args:
        image (ndarray): HWC, uint8
    """
    return image.copy()



class IlluminationOperator:
    """
    基础退化 1: DE_ILLUMINATION (光照不均)
    
    【无 Mask 实现原理】
    使用 "乘法光照 (Multiplicative Illumination)"。
    我们生成一个光照强度图 (Light Map)，然后将其与原图相乘。
    数学特性：Background(0) * Light(x) = 0。
    这样黑色背景永远保持黑色，不需要 Mask 裁剪。
    """
    def __init__(self):
        pass

    def __call__(self, image):
        h, w = image.shape[:2]
        
        # 1. 生成光照中心 (模拟光源位置)
        # 让光源中心在图像中心附近游走
        center_x = w / 2 + random.uniform(-w * 0.2, w * 0.2)
        center_y = h / 2 + random.uniform(-h * 0.2, h * 0.2)
        
        # 2. 生成坐标网格
        x = np.arange(w)
        y = np.arange(h)
        xx, yy = np.meshgrid(x, y)
        
        # 3. 计算高斯光照分布 (模拟 Vignetting 暗角效果 或 聚光灯效果)
        # 距离中心的距离平方
        dist_sq = (xx - center_x) ** 2 + (yy - center_y) ** 2
        
        # 随机光照衰减系数 (控制光圈大小)
        # sigma 越大，光照越均匀；sigma 越小，聚光灯效果越明显
        sigma = max(w, h) * random.uniform(0.4, 0.8)
        
        # 生成光照图 (范围 0.0 ~ 1.0)
        # 这里的逻辑是：中心亮(1.0)，四周暗
        light_map = np.exp(-dist_sq / (2 * sigma ** 2))
        
        # 调整光照图的基准亮度，避免四周太黑
        # 比如让最暗的地方也有 0.5 的亮度
        base_brightness = random.uniform(0.3, 0.7)
        light_map = light_map * (1 - base_brightness) + base_brightness
        
        # 扩展维度以匹配 HWC
        if len(image.shape) == 3:
            light_map = light_map[:, :, np.newaxis]
            
        # 4. 应用光照 (乘法融合)
        image = image.astype(np.float32)
        out_image = image * light_map
        
        return np.clip(out_image, 0, 255).astype(np.uint8)


class BlurOperator:
    """
    基础退化 2: DE_BLUR (模糊)
    
    【无 Mask 实现原理】
    卷积操作是全局的。
    黑色背景区域 (0,0,0) 经过高斯模糊或均值模糊后，依然接近 (0,0,0)。
    """
    def __init__(self):
        # 预定义一些核大小
        self.k_sizes = [3, 5, 7, 9, 11, 13, 15]

    def _get_motion_kernel(self, kernel_size):
        """生成运动模糊核"""
        kernel = np.zeros((kernel_size, kernel_size))
        if random.random() < 0.5:
            # 水平运动
            kernel[int((kernel_size - 1) / 2), :] = np.ones(kernel_size)
        else:
            # 垂直运动
            kernel[:, int((kernel_size - 1) / 2)] = np.ones(kernel_size)
        kernel /= kernel_size
        return kernel

    def __call__(self, image):
        # 随机选择模糊类型
        blur_type = random.choice(['gaussian', 'motion', 'uniform'])
        k_size = random.choice(self.k_sizes)

        if blur_type == 'gaussian':
            sigma = random.uniform(1.0, 5.0)
            return cv2.GaussianBlur(image, (k_size, k_size), sigma)
            
        elif blur_type == 'motion':
            kernel = self._get_motion_kernel(k_size)
            return cv2.filter2D(image, -1, kernel)
            
        elif blur_type == 'uniform':
            return cv2.blur(image, (k_size, k_size))
            
        return image


class SpotOperator:
    """
    基础退化 3: DE_SPOT (斑点/伪影)
    
    【无 Mask 实现原理】
    直接在图像坐标系内随机生成斑点。
    不判断是否在眼球区域。
    (注：如果斑点落在黑色背景上，会被视为镜头上的灰尘或伪影，这是允许的)
    """
    def __init__(self):
        pass

    def __call__(self, image):
        h, w = image.shape[:2]
        out_image = image.copy()
        
        # 随机斑点数量
        num_spots = random.randint(3, 15)
        
        for _ in range(num_spots):
            # 1. 随机位置 (全图范围)
            center_x = random.randint(0, w - 1)
            center_y = random.randint(0, h - 1)
            
            # 2. 随机半径
            radius = random.randint(2, 10)
            
            # 3. 随机颜色 (模拟亮斑或暗斑)
            # 模式 A: 亮斑 (Exudates / Reflections)
            # 模式 B: 暗斑 (Hemorrhages / Dust)
            if random.random() < 0.5:
                # 亮斑 (偏黄白色)
                color = (random.randint(150, 255), random.randint(150, 255), random.randint(100, 200))
                # 使用 addWeighted 模拟半透明效果，比直接画实心圆更自然
                overlay = out_image.copy()
                cv2.circle(overlay, (center_x, center_y), radius, color, -1)
                alpha = random.uniform(0.3, 0.7)
                out_image = cv2.addWeighted(overlay, alpha, out_image, 1 - alpha, 0)
            else:
                # 暗斑 (黑色/深红色)
                color = (random.randint(0, 50), random.randint(0, 50), random.randint(0, 50))
                cv2.circle(out_image, (center_x, center_y), radius, color, -1)

        return out_image

fundus_illumination = IlluminationOperator()
fundus_Blur = BlurOperator()
fundus_Spot = SpotOperator()

class FundusDegradation:
    """
    主退化类：组合三种基础退化
    """
    def __init__(self):
        self.illumination_op = IlluminationOperator()
        self.blur_op = BlurOperator()
        self.spot_op = SpotOperator()

    def __call__(self, image):
        """
        Args:
            image: numpy array [H, W, C], uint8
        """
        # 防御性编程：确保是 uint8
        if image.dtype != np.uint8:
             image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)

        x = image.copy()

        # 定义操作池
        ops = [self.illumination_op, self.blur_op, self.spot_op]
        
        # 随机打乱顺序
        random.shuffle(ops)

        # 依次应用 (每个操作有一定概率触发，或者全部触发，取决于你的需求)
        # 这里设置为：每个操作都有 80% 的概率被执行，模拟混合退化
        for op in ops:
            if random.random() < 0.8:
                x = op(x)

        return x
