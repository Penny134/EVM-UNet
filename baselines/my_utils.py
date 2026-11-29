"""精简自包含工具模块（baseline 专用，不依赖项目其他文件）。

从项目 utils.py 提取 baseline 训练所需的最小集合，保证与 EVM-UNet
完全一致：
- 归一化 myNormalize（DRIVE/Kvasir 参数与 utils.py 相同）
- 数据增强 myToTensor / myResize / myRandomHorizontalFlip /
  myRandomVerticalFlip / myRandomRotation
- 损失 BCELoss / DiceLoss / BceDiceLoss
- set_seed / get_logger / log_config_info
"""

import os
import random
import logging
import logging.handlers
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


# ---------------------------------------------------------------------------
# 随机种子
# ---------------------------------------------------------------------------
def set_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


# ---------------------------------------------------------------------------
# 日志
# ---------------------------------------------------------------------------
def get_logger(name, log_dir):
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if logger.handlers:  # 避免重复添加
        return logger
    info_name = os.path.join(log_dir, '{}.info.log'.format(name))
    info_handler = logging.handlers.TimedRotatingFileHandler(info_name,
                                                             when='D',
                                                             encoding='utf-8')
    info_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(message)s',
                                  datefmt='%Y-%m-%d %H:%M:%S')
    info_handler.setFormatter(formatter)
    logger.addHandler(info_handler)
    return logger


def log_config_info(config, logger):
    for k, v in config.__dict__.items():
        if k[0] == '_':
            continue
        logger.info(f'{k}: {v}')


# ---------------------------------------------------------------------------
# 损失
# ---------------------------------------------------------------------------
class BCELoss(nn.Module):
    def __init__(self):
        super(BCELoss, self).__init__()
        self.bceloss = nn.BCELoss()

    def forward(self, pred, target):
        size = pred.size(0)
        pred_ = pred.view(size, -1)
        target_ = target.view(size, -1)
        return self.bceloss(pred_, target_)


class DiceLoss(nn.Module):
    def __init__(self):
        super(DiceLoss, self).__init__()

    def forward(self, pred, target):
        smooth = 1
        size = pred.size(0)
        pred_ = pred.view(size, -1)
        target_ = target.view(size, -1)
        intersection = pred_ * target_
        dice_score = (2 * intersection.sum(1) + smooth) / \
                     (pred_.sum(1) + target_.sum(1) + smooth)
        dice_loss = 1 - dice_score.sum() / size
        return dice_loss


class BceDiceLoss(nn.Module):
    def __init__(self, wb=1, wd=1):
        super(BceDiceLoss, self).__init__()
        self.bce = BCELoss()
        self.dice = DiceLoss()
        self.wb = wb
        self.wd = wd

    def forward(self, pred, target):
        bceloss = self.bce(pred, target)
        diceloss = self.dice(pred, target)
        return self.wd * diceloss + self.wb * bceloss


# ---------------------------------------------------------------------------
# 数据 transform（与项目 utils.py 完全一致）
# ---------------------------------------------------------------------------
class myToTensor:
    def __call__(self, data):
        image, mask = data
        return torch.tensor(image).permute(2, 0, 1), torch.tensor(mask).permute(2, 0, 1)


class myResize:
    def __init__(self, size_h=256, size_w=256):
        self.size_h = size_h
        self.size_w = size_w

    def __call__(self, data):
        image, mask = data
        return (TF.resize(image, [self.size_h, self.size_w], interpolation=InterpolationMode.BILINEAR),
                TF.resize(mask,  [self.size_h, self.size_w], interpolation=InterpolationMode.NEAREST))


class myRandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, data):
        image, mask = data
        if random.random() < self.p:
            return TF.hflip(image), TF.hflip(mask)
        return image, mask


class myRandomVerticalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, data):
        image, mask = data
        if random.random() < self.p:
            return TF.vflip(image), TF.vflip(mask)
        return image, mask


class myRandomRotation:
    def __init__(self, p=0.5, degree=[0, 360]):
        self.angle = random.uniform(degree[0], degree[1])
        self.p = p

    def __call__(self, data):
        image, mask = data
        if random.random() < self.p:
            return (TF.rotate(image, self.angle, interpolation=InterpolationMode.BILINEAR),
                    TF.rotate(mask,  self.angle, interpolation=InterpolationMode.NEAREST))
        return image, mask


class myNormalize:
    """数据集均值/方差归一化（参数与项目 utils.py 一致）。"""

    def __init__(self, data_name, train=True):
        # 数据集名归一化：isic2018/ISIC2018/isic18 -> isic18（统一走项目原 key）
        ds = str(data_name).lower()
        if ds == 'isic2018':
            ds = 'isic18'
        elif ds == 'isic2017':
            ds = 'isic17'
        if ds == 'drive':
            if train:
                self.mean, self.std = 79.091, 54.912
            else:
                self.mean, self.std = 80.299, 54.156
        elif ds == 'kvasir-seg':
            if train:
                self.mean, self.std = 96.941, 71.933
            else:
                self.mean, self.std = 94.349, 72.268
        elif ds == 'isic18':
            if train:
                self.mean, self.std = 157.561, 26.706
            else:
                self.mean, self.std = 149.034, 32.022
        elif ds == 'isic17':
            if train:
                self.mean, self.std = 159.922, 28.871
            else:
                self.mean, self.std = 148.429, 25.748
        else:
            self.mean, self.std = 127.5, 63.0

    def __call__(self, data):
        img, msk = data
        img_normalized = (img - self.mean) / self.std
        img_normalized = ((img_normalized - np.min(img_normalized))
                          / (np.max(img_normalized) - np.min(img_normalized))) * 255.
        return img_normalized, msk


# 便于 torchvision.transforms.Compose 引用
__all__ = ['set_seed', 'get_logger', 'log_config_info',
           'BCELoss', 'DiceLoss', 'BceDiceLoss',
           'myNormalize', 'myToTensor', 'myResize',
           'myRandomHorizontalFlip', 'myRandomVerticalFlip', 'myRandomRotation']
