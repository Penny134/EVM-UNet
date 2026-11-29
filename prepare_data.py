# -*- coding: utf-8 -*-
"""
数据准备脚本：将 DRIVE 和 Kvasir-SEG 整理为标准目录结构
标准结构（与原 VM-UNet 的 ISIC 数据集一致）：
    data/<dataset_name>/
        train/
            images/
            masks/
        val/
            images/
            masks/
"""

import os
import shutil
from PIL import Image
import numpy as np

# ============================================================
# 1. DRIVE 数据集整理
# ============================================================
def prepare_DRIVE(base_dir):
    """
    DRIVE 原始结构:
        DRIVE/training/images/   (*.tif)   -> train/images/
        DRIVE/training/1st_manual/ (*.gif) -> train/masks/
        DRIVE/test/images/       (*.tif)   -> val/images/
        DRIVE/test/1st_manual/   (*.gif)   -> val/masks/
    """
    print("=" * 60)
    print("Preparing DRIVE dataset...")
    print("=" * 60)

    splits = [
        ('training', 'train'),
        ('test', 'val'),
    ]

    for src_split, dst_split in splits:
        src_img_dir = os.path.join(base_dir, 'DRIVE', src_split, 'images')
        src_mask_dir = os.path.join(base_dir, 'DRIVE', src_split, '1st_manual')

        dst_img_dir = os.path.join(base_dir, 'DRIVE', dst_split, 'images')
        dst_mask_dir = os.path.join(base_dir, 'DRIVE', dst_split, 'masks')

        os.makedirs(dst_img_dir, exist_ok=True)
        os.makedirs(dst_mask_dir, exist_ok=True)

        # 获取图像列表并排序
        img_files = sorted(os.listdir(src_img_dir))
        mask_files = sorted(os.listdir(src_mask_dir))

        assert len(img_files) == len(mask_files), \
            f"DRIVE {src_split}: images({len(img_files)}) != masks({len(mask_files)})"

        for img_f, mask_f in zip(img_files, mask_files):
            # 图像：直接复制（保持 .tif 格式，PIL 可读）
            src_img = os.path.join(src_img_dir, img_f)
            # 统一命名为 .png 方便管理
            base_name = img_f.replace('.tif', '').replace('_training', '').replace('_test', '')
            dst_img = os.path.join(dst_img_dir, base_name + '.png')

            # 转换为 PNG 并保存
            img = Image.open(src_img).convert('RGB')
            img.save(dst_img)

            # 掩码：从 .gif 转换为 .png
            src_mask = os.path.join(src_mask_dir, mask_f)
            dst_mask = os.path.join(dst_mask_dir, base_name + '.png')

            mask = Image.open(src_mask).convert('L')
            # 确保二值化（0 或 255）
            mask_np = np.array(mask)
            mask_np = np.where(mask_np > 127, 255, 0).astype(np.uint8)
            mask = Image.fromarray(mask_np, mode='L')
            mask.save(dst_mask)

        print(f"  {dst_split}: {len(img_files)} images processed")

    print("DRIVE dataset prepared!\n")


# ============================================================
# 2. Kvasir-SEG 数据集整理
# ============================================================
def prepare_Kvasir(base_dir, train_ratio=0.8, seed=42):
    """
    Kvasir-SEG 原始结构:
        Kvasir-SEG/Kvasir-SEG/images/ (*.jpg)
        Kvasir-SEG/Kvasir-SEG/masks/  (*.jpg)
    整理为 80% train / 20% val
    """
    print("=" * 60)
    print("Preparing Kvasir-SEG dataset...")
    print("=" * 60)

    src_img_dir = os.path.join(base_dir, 'Kvasir-SEG', 'Kvasir-SEG', 'images')
    src_mask_dir = os.path.join(base_dir, 'Kvasir-SEG', 'Kvasir-SEG', 'masks')

    img_files = sorted(os.listdir(src_img_dir))
    mask_files = sorted(os.listdir(src_mask_dir))

    assert len(img_files) == len(mask_files), \
        f"Kvasir-SEG: images({len(img_files)}) != masks({len(mask_files)})"

    # 固定随机种子保证可复现
    rng = np.random.RandomState(seed)
    indices = np.arange(len(img_files))
    rng.shuffle(indices)

    n_train = int(len(img_files) * train_ratio)
    train_indices = sorted(indices[:n_train])
    val_indices = sorted(indices[n_train:])

    for split, idx_list in [('train', train_indices), ('val', val_indices)]:
        dst_img_dir = os.path.join(base_dir, 'Kvasir-SEG', split, 'images')
        dst_mask_dir = os.path.join(base_dir, 'Kvasir-SEG', split, 'masks')
        os.makedirs(dst_img_dir, exist_ok=True)
        os.makedirs(dst_mask_dir, exist_ok=True)

        for idx in idx_list:
            img_f = img_files[idx]
            mask_f = mask_files[idx]

            # 图像：直接复制（.jpg 格式，PIL 可读）
            src_img = os.path.join(src_img_dir, img_f)
            dst_img = os.path.join(dst_img_dir, img_f)
            shutil.copy2(src_img, dst_img)

            # 掩码：转换为二值 PNG
            src_mask = os.path.join(src_mask_dir, mask_f)
            base_name = os.path.splitext(mask_f)[0]
            dst_mask = os.path.join(dst_mask_dir, base_name + '.png')

            mask = Image.open(src_mask).convert('L')
            mask_np = np.array(mask)
            mask_np = np.where(mask_np > 127, 255, 0).astype(np.uint8)
            mask = Image.fromarray(mask_np, mode='L')
            mask.save(dst_mask)

        print(f"  {split}: {len(idx_list)} images processed")

    print("Kvasir-SEG dataset prepared!\n")


# ============================================================
# 3. 计算归一化参数（mean / std）
# ============================================================
def compute_normalization(base_dir, dataset_name):
    """计算指定数据集训练集的 mean 和 std（0-255 范围）"""
    train_img_dir = os.path.join(base_dir, dataset_name, 'train', 'images')
    img_files = sorted(os.listdir(train_img_dir))

    all_pixels = []
    for f in img_files:
        img = np.array(Image.open(os.path.join(train_img_dir, f)).convert('RGB'), dtype=np.float64)
        all_pixels.append(img.reshape(-1, 3))

    all_pixels = np.concatenate(all_pixels, axis=0)
    mean = all_pixels.mean(axis=0).mean()  # 标量平均
    std = all_pixels.std(axis=0).mean()

    # 也计算 val 集
    val_img_dir = os.path.join(base_dir, dataset_name, 'val', 'images')
    val_files = sorted(os.listdir(val_img_dir))
    val_pixels = []
    for f in val_files:
        img = np.array(Image.open(os.path.join(val_img_dir, f)).convert('RGB'), dtype=np.float64)
        val_pixels.append(img.reshape(-1, 3))
    val_pixels = np.concatenate(val_pixels, axis=0)
    val_mean = val_pixels.mean(axis=0).mean()
    val_std = val_pixels.std(axis=0).mean()

    print(f"  {dataset_name}:")
    print(f"    train: mean={mean:.3f}, std={std:.3f}")
    print(f"    val:   mean={val_mean:.3f}, std={val_std:.3f}")
    return mean, std, val_mean, val_std


if __name__ == '__main__':
    base_dir = './data'

    # 1. 整理 DRIVE
    prepare_DRIVE(base_dir)

    # 2. 整理 Kvasir-SEG
    prepare_Kvasir(base_dir)

    # 3. 计算归一化参数
    print("=" * 60)
    print("Computing normalization parameters...")
    print("=" * 60)
    for ds in ['DRIVE', 'Kvasir-SEG']:
        compute_normalization(base_dir, ds)

    print("\nAll datasets prepared!")
