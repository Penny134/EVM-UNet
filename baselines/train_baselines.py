"""Baseline 模型统一训练入口（自包含，上传本目录到 AutoDL 即可运行）。

在 DRIVE / Kvasir-SEG 上训练 4 个对比模型（U-Net / Attention U-Net / U-Net++ /
Swin-Unet），使用与 EVM-UNet 完全一致的训练配置，输出 6 个指标
（Loss + Dice + mIoU + Acc + Sen + Spe）以及 Params(M)、Time(ms)。

用法示例（在 baseline_run/ 目录内执行）:
    # DRIVE 上训练 U-Net
    python train_baselines.py --dataset DRIVE --model unet

    # Kvasir-SEG 上训练 Swin-Unet（自动加载 ./pretrained/ 下的权重）
    python train_baselines.py --dataset Kvasir-SEG --model swin_unet

    # 指定数据根目录（数据在别处时）
    python train_baselines.py --dataset DRIVE --model unetpp \
        --data-root /autodl-tmp/data/

    # 快速试跑（验证环境）
    python train_baselines.py --dataset DRIVE --model unet --epochs 2

输出:
    results_baselines/<dataset>_<model>_<时间>/
        log/train.info.log          训练日志
        checkpoints/best-epoch*-dice*.pth
    results_baselines/summary.csv   所有运行的 6 指标 + Params + Time 汇总
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from tqdm import tqdm

# 非终端运行（nohup 后台 / 重定向到文件）时禁用进度条，避免日志文件被进度条刷屏
_TQDM_DISABLE = not (hasattr(sys, 'stderr') and sys.stderr.isatty())

from my_dataset import NPY_datasets
from my_utils import set_seed, get_logger, log_config_info
from configs.config_baseline import make_config
from models_baseline import UNet, NestedUNet, AttentionUNet2D, SwinUNet

MODEL_FACTORY = {
    'unet': UNet,
    'unetpp': NestedUNet,
    'attention_unet': AttentionUNet2D,
    'swin_unet': SwinUNet,
}

# Swin 预训练权重默认位置（本目录下）
DEFAULT_SWIN_PT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'pretrained', 'swin_tiny_patch4_window7_224.pth')


# ---------------------------------------------------------------------------
# 模型构建
# ---------------------------------------------------------------------------
def build_model(network, config):
    if network == 'unet':
        return UNet(n_channels=3, n_classes=1, bilinear=True)
    elif network == 'unetpp':
        return NestedUNet(num_classes=1, input_channels=3, deep_supervision=False)
    elif network == 'attention_unet':
        return AttentionUNet2D(in_channels=3, n_classes=1)
    elif network == 'swin_unet':
        model = SwinUNet(num_classes=1, in_chans=3)  # 内部固定 img_size=224
        pt = config.swin_pretrained
        if pt is None and os.path.isfile(DEFAULT_SWIN_PT):
            pt = DEFAULT_SWIN_PT
            print(f'[swin] 自动使用默认权重: {pt}')
        model.load_from(pt)
        return model
    else:
        raise ValueError(f'未知模型 {network}，可选: {list(MODEL_FACTORY.keys())}')


# ---------------------------------------------------------------------------
# 6 指标计算（与项目 engine.py 一致）
# ---------------------------------------------------------------------------
def compute_metrics(preds, gts, threshold=0.5):
    y_pre = np.where(preds >= threshold, 1, 0)
    y_true = np.where(gts >= 0.5, 1, 0)
    confusion = confusion_matrix(y_true, y_pre, labels=[0, 1])
    TN, FP = confusion[0, 0], confusion[0, 1]
    FN, TP = confusion[1, 0], confusion[1, 1]

    accuracy = (TP + TN) / (TP + TN + FP + FN + 1e-8)
    sensitivity = TP / (TP + FN + 1e-8)
    specificity = TN / (TN + FP + 1e-8)
    dice = 2 * TP / (2 * TP + FP + FN + 1e-8)
    miou = TP / (TP + FP + FN + 1e-8)

    return {
        'Dice': dice, 'mIoU': miou, 'Acc': accuracy,
        'Sen': sensitivity, 'Spe': specificity,
    }


def _to_numpy_out(out):
    if isinstance(out, tuple):
        out = out[0]
    return out.squeeze(1).cpu().detach().numpy()


# ---------------------------------------------------------------------------
# 训练 / 验证
# ---------------------------------------------------------------------------
def train_one_epoch(train_loader, model, criterion, optimizer, epoch, config, logger):
    model.train()
    loss_list = []
    for iter, data in enumerate(train_loader):
        images, targets = data
        images = images.to(config.device, non_blocking=True).float()
        targets = targets.to(config.device, non_blocking=True).float()

        out = model(images)
        loss = criterion(out, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_list.append(loss.item())

        if iter % config.print_interval == 0:
            now_lr = optimizer.state_dict()['param_groups'][0]['lr']
            log_info = (f'train: epoch {epoch}, iter {iter}, '
                        f'loss {np.mean(loss_list):.4f}, lr {now_lr}')
            print(log_info)
            logger.info(log_info)
    return np.mean(loss_list)


def val_one_epoch(val_loader, model, criterion, epoch, config, logger):
    model.eval()
    preds, gts, loss_list = [], [], []
    with torch.no_grad():
        for data in tqdm(val_loader, desc=f'Val epoch {epoch}', disable=_TQDM_DISABLE):
            img, msk = data
            img = img.to(config.device, non_blocking=True).float()
            msk = msk.to(config.device, non_blocking=True).float()

            out = model(img)
            loss = criterion(out, msk)
            loss_list.append(loss.item())

            gts.append(msk.squeeze(1).cpu().detach().numpy())
            preds.append(_to_numpy_out(out))

    preds = np.concatenate([p.reshape(-1) for p in preds])
    gts = np.concatenate([g.reshape(-1) for g in gts])

    metrics = compute_metrics(preds, gts, threshold=config.threshold)
    metrics['Loss'] = np.mean(loss_list)

    log_info = (f'val epoch {epoch}: loss {metrics["Loss"]:.4f}, '
                f'Dice {metrics["Dice"]:.4f}, mIoU {metrics["mIoU"]:.4f}, '
                f'Acc {metrics["Acc"]:.4f}, Sen {metrics["Sen"]:.4f}, '
                f'Spe {metrics["Spe"]:.4f}')
    print(log_info)
    logger.info(log_info)
    return metrics


# ---------------------------------------------------------------------------
# Params / Time 测量
# ---------------------------------------------------------------------------
def measure_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


def measure_time(model, device, input_size, warmup=10, n_iter=50):
    model.eval()
    x = torch.randn(1, 3, input_size, input_size).to(device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device == 'cuda':
            torch.cuda.synchronize()
        times = []
        for _ in range(n_iter):
            if device == 'cuda':
                torch.cuda.synchronize()
            t0 = time.time()
            model(x)
            if device == 'cuda':
                torch.cuda.synchronize()
            times.append(time.time() - t0)
    return float(np.mean(times)) * 1000.0


# ---------------------------------------------------------------------------
# 结果汇总
# ---------------------------------------------------------------------------
def write_summary(csv_path, row):
    fieldnames = ['dataset', 'model', 'Loss', 'Dice', 'mIoU', 'Acc', 'Sen', 'Spe',
                  'Params_M', 'Time_ms', 'best_epoch', 'run_dir']
    write_header = not os.path.exists(csv_path)
    with open(csv_path, 'a', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    print(f'[summary] 已写入 {csv_path}')


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Baseline 模型统一训练（自包含）')
    parser.add_argument('--dataset', type=str, default='DRIVE',
                        choices=['DRIVE', 'Kvasir-SEG', 'isic2018', 'isic2017'],
                        help='数据集: DRIVE / Kvasir-SEG / isic2018 / isic2017')
    parser.add_argument('--model', type=str, default='unet',
                        choices=list(MODEL_FACTORY.keys()), help='模型')
    parser.add_argument('--data-root', type=str, default='./data/',
                        help='数据根目录（内含 <dataset>/train|val/{images,masks}），默认 ./data/')
    parser.add_argument('--swin-pretrained', type=str, default=None,
                        help='Swin-Unet 预训练权重路径（默认自动用 ./pretrained/ 下的）')
    parser.add_argument('--epochs', type=int, default=None, help='覆盖默认 epochs')
    parser.add_argument('--batch-size', type=int, default=None, help='覆盖默认 batch_size')
    parser.add_argument('--input-size', type=int, default=256, help='输入尺寸')
    parser.add_argument('--gpu', type=str, default='0', help='GPU id')
    parser.add_argument('--val-batch-size', type=int, default=4, help='验证 batch size')
    parser.add_argument('--lr', type=float, default=None,
                        help='学习率（默认用 config 的 1e-3；Swin-Unet 建议 1e-4）')
    parser.add_argument('--warmup-epochs', type=int, default=0,
                        help='线性 warmup 轮数（Swin-Unet 建议 10），>0 时启用')
    args = parser.parse_args()

    # 构建配置（检查数据目录）
    config = make_config(dataset=args.dataset, network=args.model,
                         data_root=args.data_root,
                         swin_pretrained=args.swin_pretrained,
                         epochs=args.epochs, batch_size=args.batch_size,
                         input_size=args.input_size)

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    set_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 结果目录
    run_dir = os.path.join(
        'results_baselines',
        f'{config.datasets}_{config.network}_' +
        datetime.now().strftime('%Y%m%d_%H%M%S'))
    log_dir = os.path.join(run_dir, 'log')
    ckpt_dir = os.path.join(run_dir, 'checkpoints')
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    logger = get_logger('train', log_dir)
    log_config_info(config, logger)
    print(f'[run] 结果目录: {run_dir}')
    print(f'[run] 数据集: {config.datasets} | 模型: {config.network} | '
          f'epochs: {config.epochs} | batch_size: {config.batch_size}')

    # ---------- 数据集 ----------
    train_dataset = NPY_datasets(config.data_path, config, train=True)
    num_workers = 0 if os.name == 'nt' else config.num_workers
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size,
                              shuffle=True, pin_memory=True, num_workers=num_workers)
    val_dataset = NPY_datasets(config.data_path, config, train=False)
    val_loader = DataLoader(val_dataset, batch_size=args.val_batch_size,
                            shuffle=False, pin_memory=True, num_workers=num_workers)
    print(f'[data] train: {len(train_dataset)} | val: {len(val_dataset)}')

    # ---------- 模型 ----------
    model = build_model(config.network, config)
    model = model.to(config.device)

    params = measure_params(model)
    print(f'[model] {config.network} Params: {params:.4f}M')

    criterion = config.criterion
    lr = args.lr if args.lr is not None else config.lr
    warmup = args.warmup_epochs if args.warmup_epochs is not None else 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  betas=config.betas, eps=config.eps,
                                  weight_decay=config.weight_decay)
    if warmup > 0:
        # 前 warmup 个 epoch 线性升到 lr，之后余弦衰减到 ~0（适合 Swin/Transformer）
        def _lr_lambda(e):
            if e < warmup:
                return (e + 1) / warmup
            prog = (e - warmup) / max(1, config.epochs - warmup)
            return 0.5 * (math.cos(math.pi * min(prog, 1.0)) + 1.0)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        print(f'[lr] 使用 lr={lr} + warmup {warmup} epochs + cosine 衰减（Swin/Transformer 友好）')
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.T_max, eta_min=config.eta_min)
        if lr != config.lr:
            print(f'[lr] 使用自定义 lr={lr}（无 warmup）')
    config.lr = lr

    writer = SummaryWriter(os.path.join(run_dir, 'summary'))

    # ---------- 训练循环 ----------
    max_dice = 0.0
    best_epoch = 0
    best_metrics = None
    print('#---------- Training ----------#')
    for epoch in range(1, config.epochs + 1):
        torch.cuda.empty_cache()
        train_loss = train_one_epoch(train_loader, model, criterion, optimizer,
                                     epoch, config, logger)
        scheduler.step()

        metrics = val_one_epoch(val_loader, model, criterion, epoch, config, logger)

        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('val/loss', metrics['Loss'], epoch)
        writer.add_scalar('val/dice', metrics['Dice'], epoch)

        if metrics['Dice'] > max_dice:
            max_dice = metrics['Dice']
            best_epoch = epoch
            best_metrics = dict(metrics)
            torch.save(model.state_dict(), os.path.join(ckpt_dir, 'best.pth'))
            logger.info(f'[best] 保存最佳模型 @ Epoch {epoch}, Dice {max_dice:.4f}')

    # ---------- 训练结束后测 Params / Time ----------
    print('#---------- 测量 Params / Time ----------#')
    params = measure_params(model)
    elapsed_ms = measure_time(model, config.device, config.input_size_h)
    print(f'[metrics] Params: {params:.4f}M | Time: {elapsed_ms:.2f}ms')

    if best_metrics is not None and os.path.exists(os.path.join(ckpt_dir, 'best.pth')):
        os.rename(
            os.path.join(ckpt_dir, 'best.pth'),
            os.path.join(ckpt_dir, f'best-epoch{best_epoch}-dice{max_dice:.4f}.pth'))

    # ---------- 汇总结果 ----------
    if best_metrics is None:
        print('[warn] 未产生最佳模型（可能训练未完成）')
        return

    row = {
        'dataset': config.datasets,
        'model': config.network,
        'Loss': round(best_metrics['Loss'], 6),
        'Dice': round(best_metrics['Dice'], 6),
        'mIoU': round(best_metrics['mIoU'], 6),
        'Acc': round(best_metrics['Acc'], 6),
        'Sen': round(best_metrics['Sen'], 6),
        'Spe': round(best_metrics['Spe'], 6),
        'Params_M': round(params, 4),
        'Time_ms': round(elapsed_ms, 2),
        'best_epoch': best_epoch,
        'run_dir': run_dir,
    }
    summary_csv = os.path.join('results_baselines', 'summary.csv')
    os.makedirs('results_baselines', exist_ok=True)
    write_summary(summary_csv, row)

    json_path = os.path.join(run_dir, 'metrics.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(row, f, indent=2, ensure_ascii=False)
    print(f'[done] 结果已保存: {json_path}')

    print('\n' + '=' * 60)
    print(f'最终结果  {config.datasets} / {config.network}  (best epoch {best_epoch})')
    print(f'  Loss: {best_metrics["Loss"]:.4f}')
    print(f'  Dice: {best_metrics["Dice"]:.4f}   mIoU: {best_metrics["mIoU"]:.4f}')
    print(f'  Acc:  {best_metrics["Acc"]:.4f}   Sen: {best_metrics["Sen"]:.4f}  '
          f'Spe: {best_metrics["Spe"]:.4f}')
    print(f'  Params: {params:.4f} M   Time: {elapsed_ms:.2f} ms')
    print('=' * 60)


if __name__ == '__main__':
    main()
