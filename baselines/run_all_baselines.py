"""批量训练 4 个 baseline 模型 × 指定数据集。

用法（在 AutoDL 云端，本目录内执行）:
    # DRIVE + Kvasir-SEG（默认，8 组合）
    python run_all_baselines.py --data-root /autodl-tmp/你的data目录

    # 只跑 ISIC2018 + ISIC2017（也是 8 组合）
    python run_all_baselines.py --datasets isic2018,isic2017 \
        --data-root /autodl-tmp/你的data目录

    # 后台跑
    nohup python run_all_baselines.py --datasets isic2018,isic2017 \
        --data-root /autodl-tmp/你的data目录 > run_isic.log 2>&1 &
"""

import argparse
import os
import subprocess
import sys

ALL_DATASETS = ['DRIVE', 'Kvasir-SEG', 'isic2018', 'isic2017']
MODELS = ['unet', 'attention_unet', 'unetpp', 'swin_unet']

# Swin 预训练权重（本目录 pretrained/ 下，不存在则自动从零训练）
HERE = os.path.dirname(os.path.abspath(__file__))
SWIN_PRETRAINED = os.path.join(HERE, 'pretrained', 'swin_tiny_patch4_window7_224.pth')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=str, default='./data/',
                        help='数据根目录（默认 ./data/）')
    parser.add_argument('--datasets', type=str, default='DRIVE,Kvasir-SEG',
                        help='要跑的数据集，逗号分隔；可选 DRIVE,Kvasir-SEG,isic2018,isic2017')
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    for d in datasets:
        if d not in ALL_DATASETS:
            raise ValueError(f'未知数据集 {d}，可选: {ALL_DATASETS}')

    total = len(datasets) * len(MODELS)
    idx = 0
    for ds in datasets:
        for m in MODELS:
            idx += 1
            print('=' * 70)
            print(f'[{idx}/{total}] 训练 {m} 于 {ds}')
            print('=' * 70)

            cmd = [sys.executable, 'train_baselines.py',
                   '--dataset', ds, '--model', m,
                   '--data-root', args.data_root]
            if m == 'swin_unet' and os.path.isfile(SWIN_PRETRAINED):
                cmd += ['--swin-pretrained', SWIN_PRETRAINED]
            elif m == 'swin_unet':
                print('[warn] 未找到 Swin 预训练权重，将从头训练（结果会偏低）')
            if m == 'swin_unet':
                # Swin/Transformer 需要低 lr + warmup 才能正常收敛
                cmd += ['--lr', '1e-4', '--warmup-epochs', '10']

            ret = subprocess.call(cmd)
            if ret != 0:
                print(f'[error] {m} 于 {ds} 训练失败（退出码 {ret}）')
            print()


if __name__ == '__main__':
    main()
