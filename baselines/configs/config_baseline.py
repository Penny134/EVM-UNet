"""Baseline 模型统一训练配置（自包含，仅依赖本目录 my_utils.py）。

统一训练配置（与 EVM-UNet 的 configs/config_setting.py 对齐，保证公平对比）:
  - DRIVE:      batch_size=8,  epochs=300
  - Kvasir-SEG: batch_size=16, epochs=300
  - 输入尺寸 256x256（Swin-Unet 内部 224，对外 256）
  - 优化器 AdamW(lr=1e-3, betas=(0.9,0.999), eps=1e-8, weight_decay=1e-2)
  - 调度器 CosineAnnealingLR(T_max=epochs, eta_min=1e-5)
  - 损失 BceDiceLoss(wb=1, wd=1)
  - seed=42
"""

import os
from types import SimpleNamespace

import torch
from torchvision import transforms

from my_utils import (myNormalize, myToTensor, myResize,
                      myRandomHorizontalFlip, myRandomVerticalFlip, myRandomRotation,
                      BceDiceLoss)

# 数据集 -> (batch_size, epochs)，与 EVM-UNet configs/config_setting.py 对齐；
# key 同时作为数据目录名（<data_root>/<key>/train|val/{images,masks}）
DATASET_PARAMS = {
    'DRIVE':      {'batch_size': 8,  'epochs': 300},
    'Kvasir-SEG': {'batch_size': 16, 'epochs': 300},
    'isic2018':   {'batch_size': 32, 'epochs': 300},
    'isic2017':   {'batch_size': 32, 'epochs': 300},
}


def _candidate_data_roots(data_root):
    """返回可能的数据根目录列表（解决 AutoDL 双路径问题）。

    AutoDL 上 /autodl-tmp 与 /root/autodl-tmp 通常是同一数据盘的软链，
    但偶尔不一致。传入任一路径都自动补上另一前缀再尝试。
    """
    roots = [data_root]
    norm = os.path.abspath(os.path.expanduser(data_root)).replace('\\', '/')
    if norm.startswith('/autodl-tmp'):
        roots.append('/root' + norm)
    elif norm.startswith('/root/autodl-tmp'):
        roots.append(norm[len('/root'):])
    # 去重保留顺序
    seen, out = set(), []
    for r in roots:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def make_config(dataset='DRIVE', network='unet', data_root='./data/',
                swin_pretrained=None, epochs=None, batch_size=None, input_size=256):
    """构建统一训练配置对象。

    Args:
        dataset: 'DRIVE' 或 'Kvasir-SEG'
        network: 'unet' / 'unetpp' / 'attention_unet' / 'swin_unet'
        data_root: 数据根目录（内含 <dataset>/train|val/images|masks），默认 './data/'
        swin_pretrained: Swin-Unet 预训练权重路径（仅 swin_unet 使用）
        epochs / batch_size: 覆盖默认值（可选）
        input_size: 输入尺寸（默认 256）
    """
    if dataset not in DATASET_PARAMS:
        raise ValueError(f'未知数据集 {dataset}，可选: {list(DATASET_PARAMS.keys())}')

    dp = DATASET_PARAMS[dataset]
    epochs = epochs if epochs is not None else dp['epochs']
    batch_size = batch_size if batch_size is not None else dp['batch_size']

    # 双路径探测：/autodl-tmp 与 /root/autodl-tmp 任一路径都能找到数据
    data_path = None
    for root in _candidate_data_roots(data_root):
        cand = os.path.join(root, dataset) + os.sep
        if os.path.isdir(cand):
            data_path = cand
            data_root = root
            break
    if data_path is None:
        tried = list(dict.fromkeys(
            os.path.join(r, dataset) for r in _candidate_data_roots(data_root)))
        raise FileNotFoundError(
            '找不到数据集目录，已尝试:\n  ' + '\n  '.join(tried) + '\n'
            '请先确认数据真实位置，例如运行:\n'
            '  ls -d /autodl-tmp/*/data/* 2>/dev/null\n'
            '  find / -maxdepth 5 -type d -name DRIVE 2>/dev/null | head\n'
            '再用 --data-root 指向实际目录。')

    cfg = SimpleNamespace()

    # ---------- 数据集 ----------
    cfg.datasets = dataset
    cfg.data_root = data_root
    cfg.data_path = data_path
    cfg.epochs = epochs
    cfg.batch_size = batch_size
    cfg.input_size_h = input_size
    cfg.input_size_w = input_size

    # ---------- 模型 ----------
    cfg.network = network
    cfg.num_classes = 1
    cfg.input_channels = 3
    cfg.swin_pretrained = swin_pretrained

    # ---------- 训练通用 ----------
    cfg.num_workers = 4
    cfg.seed = 42
    cfg.gpu_id = '0'
    cfg.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg.print_interval = 20
    cfg.save_interval = 100
    cfg.threshold = 0.5

    # ---------- 损失 ----------
    cfg.criterion = BceDiceLoss(wb=1, wd=1)

    # ---------- 数据增强 / 归一化（与 EVM-UNet 完全一致）----------
    cfg.train_transformer = transforms.Compose([
        myNormalize(dataset, train=True),
        myToTensor(),
        myRandomHorizontalFlip(p=0.5),
        myRandomVerticalFlip(p=0.5),
        myRandomRotation(p=0.5, degree=[0, 360]),
        myResize(input_size, input_size),
    ])
    cfg.test_transformer = transforms.Compose([
        myNormalize(dataset, train=False),
        myToTensor(),
        myResize(input_size, input_size),
    ])

    # ---------- 优化器（AdamW）----------
    cfg.opt = 'AdamW'
    cfg.lr = 0.001
    cfg.betas = (0.9, 0.999)
    cfg.eps = 1e-8
    cfg.weight_decay = 1e-2
    cfg.amsgrad = False

    # ---------- 调度器（CosineAnnealingLR）----------
    cfg.sch = 'CosineAnnealingLR'
    cfg.T_max = epochs
    cfg.eta_min = 1e-5
    cfg.last_epoch = -1

    return cfg
