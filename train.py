import torch
from torch.utils.data import DataLoader
from dataset.dataset import NPY_datasets
from tensorboardX import SummaryWriter
from models.vmunet import VMUNet

from engine import *
import os
import sys

from utils import *
from configs.config_setting import setting_config

import warnings
warnings.filterwarnings("ignore")



def main(config):

    print('#----------Creating logger----------#')
    sys.path.append(config.work_dir + '/')
    log_dir = os.path.join(config.work_dir, 'log')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints')
    resume_model = os.path.join(checkpoint_dir, 'latest.pth')
    outputs = os.path.join(config.work_dir, 'outputs')
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if not os.path.exists(outputs):
        os.makedirs(outputs)

    global logger
    logger = get_logger('train', log_dir)
    global writer
    writer = SummaryWriter(config.work_dir + 'summary')

    log_config_info(config, logger)





    print('#----------GPU init----------#')
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu_id
    set_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    device = config.device  # 'cuda' or 'cpu'





    print('#----------Preparing dataset----------#')
    train_dataset = NPY_datasets(config.data_path, config, train=True)
    train_loader = DataLoader(train_dataset,
                                batch_size=config.batch_size, 
                                shuffle=True,
                                pin_memory=True,
                                num_workers=config.num_workers)
    val_dataset = NPY_datasets(config.data_path, config, train=False)
    val_loader = DataLoader(val_dataset,
                                batch_size=1,
                                shuffle=False,
                                pin_memory=True, 
                                num_workers=config.num_workers,
                                drop_last=True)





    print('#----------Prepareing Model----------#')
    model_cfg = config.model_config
    if config.network == 'vmunet':
        model = VMUNet(
            num_classes=model_cfg['num_classes'],
            input_channels=model_cfg['input_channels'],
            depths=model_cfg['depths'],
            depths_decoder=model_cfg['depths_decoder'],
            drop_path_rate=model_cfg['drop_path_rate'],
            load_ckpt_path=model_cfg['load_ckpt_path'],
        )
        model.load_from()
        
    else: raise Exception('network in not right!')
    model = model.to(device)

    cal_params_flops(model, config.input_size_h, logger)





    print('#----------Prepareing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)





    print('#----------Set other params----------#')
    min_loss = 999
    max_dice = 0  # ✅ 新增：追踪最佳Dice
    start_epoch = 1
    min_epoch = 1
    best_epoch = 1  # ✅ 新增

    # ✅ Early Stopping 参数
    es_patience = 999  # 连续50个epoch Dice不改善则停止
    es_counter = 0  # 计数器

    if config.only_test_and_save_figs:
        checkpoint = torch.load(config.best_ckpt_path, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint)
        config.work_dir = config.img_save_path
        if not os.path.exists(config.work_dir + 'outputs/'):
            os.makedirs(config.work_dir + 'outputs/')
        loss = test_one_epoch(
                val_loader,
                model,
                criterion,
                logger,
                config,
            )
        return






        # ---------- resume 逻辑保持不变 ----------
    if os.path.exists(resume_model):
        checkpoint = torch.load(resume_model, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        saved_epoch = checkpoint['epoch']
        start_epoch += saved_epoch
        min_loss = checkpoint['min_loss']
        min_epoch = checkpoint['min_epoch']
        loss = checkpoint['loss']
        # ✅ 兼容旧checkpoint（旧版可能没有max_dice）
        max_dice = checkpoint.get('max_dice', 0)
        best_epoch = checkpoint.get('best_epoch', min_epoch)
        logger.info(f'resuming from epoch {saved_epoch}, '
                    f'min_loss: {min_loss:.4f}, max_dice: {max_dice:.4f}')




    step = 0
    print('#----------Training----------#')
    for epoch in range(start_epoch, config.epochs + 1):
        torch.cuda.empty_cache()

        # ── 训练 ──
        step = train_one_epoch(
            train_loader, model, criterion,
            optimizer, scheduler,
            epoch, step, logger, config, writer
        )

        # ── 验证（现在返回 loss 和 dice）──
        loss, dice = val_one_epoch(        # ✅ 接收两个返回值
            val_loader, model, criterion,
            epoch, logger, config
        )

        # ── TensorBoard 记录 ──
        writer.add_scalar('val/loss', loss, epoch)
        writer.add_scalar('val/dice', dice, epoch)

        # ── 以 Dice 为准保存最优模型 ──
        if dice > max_dice:
            torch.save(model.state_dict(),
                       os.path.join(checkpoint_dir, 'best.pth'))
            max_dice   = dice
            best_epoch = epoch
            es_counter = 0    # ✅ 重置计数器
            logger.info(f'✅ 保存最佳模型 @ Epoch {epoch}, '
                        f'Dice: {dice:.4f}, Loss: {loss:.4f}')
        else:
            es_counter += 1
            logger.info(f'⚠️  EarlyStopping: {es_counter}/{es_patience} '
                        f'(Best Dice: {max_dice:.4f} @ Epoch {best_epoch})')

        # ── 同时也追踪 min_loss（保持原逻辑）──
        if loss < min_loss:
            min_loss  = loss
            min_epoch = epoch

        # ── 保存 latest checkpoint ──
        torch.save({
            'epoch':                epoch,
            'min_loss':             min_loss,
            'min_epoch':            min_epoch,
            'max_dice':             max_dice,       # ✅ 新增
            'best_epoch':           best_epoch,     # ✅ 新增
            'loss':                 loss,
            'model_state_dict':     model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
        }, os.path.join(checkpoint_dir, 'latest.pth'))

        # ── Early Stopping 判断 ──
        if es_counter >= es_patience:
            logger.info(f'\n🛑 Early Stopping 触发！')
            logger.info(f'   最佳 Epoch : {best_epoch}')
            logger.info(f'   最佳 Dice  : {max_dice:.4f}')
            logger.info(f'   对应 Loss  : {loss:.4f}')
            break

    if os.path.exists(os.path.join(checkpoint_dir, 'best.pth')):
        print('#----------Testing----------#')
        best_weight = torch.load(config.work_dir + 'checkpoints/best.pth', map_location=torch.device('cpu'))
        model.load_state_dict(best_weight)
        loss = test_one_epoch(
                val_loader,
                model,
                criterion,
                logger,
                config,
            )
        os.rename(
            os.path.join(checkpoint_dir, 'best.pth'),
            os.path.join(checkpoint_dir,
                f'best-epoch{best_epoch}'  # ✅ 用best_epoch
                f'-dice{max_dice:.4f}'  # ✅ 用dice命名
                f'-loss{min_loss:.4f}.pth'))


if __name__ == '__main__':
    config = setting_config
    main(config)