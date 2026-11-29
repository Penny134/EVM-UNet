# EVM-UNet 论文代码包

本目录是小论文《基于状态空间模型的医学图像分割方法研究》的投稿代码，涵盖论文中全部实验：
主模型训练、消融实验、对比网络、加噪鲁棒性、尺度（多尺度）分析、数据统计、效率测量与定性对比图。

## 目录结构

```
code_submission/
├── train.py                      # 主训练入口
├── engine.py                     # train/val/test 循环与指标
├── utils.py                      # 数据增强、损失、归一化、指标（掩码缩放用最近邻）
├── prepare_data.py               # 把原始数据集整理成标准目录
├── measure_inference_speed.py    # 推理延迟（latency）测量
├── noise_robustness.py           # 加噪鲁棒性实验（只推理，不重训）
├── scale_stratification.py       # 尺度分层评估（与 noise_robustness.py 同目录运行）
├── export_qualitative.py         # 定性对比图导出
├── measure_flops.py              # Params / FLOPs 测量
├── requirements.txt
├── configs/config_setting.py     # 训练配置（切换数据集/种子等）
├── dataset/dataset.py            # 数据加载器
├── models/vmunet/                # 完整模型 EVM-UNet（= +CARAFE+AG）
│   ├── __init__.py
│   ├── vmunet.py                 # 主干（FPN-CARAFE 写回 + attention gate）
│   ├── vmamba.py                 # VSSM 骨干
│   ├── grid_attention_layer.py   # 注意力门控
│   ├── networks_other.py
│   └── selective_scan_cpu.py
├── ablation_variants/            # 消融的 4 个模型变体
│   ├── 源code/                   # VM-UNet（基线）
│   ├── carafe/                   # +CARAFE
│   ├── ag/                       # +AG
│   └── carafe+ag/                # +CARAFE+AG（= models/vmunet）
├── baselines/                    # 4 个对比网络（自包含）
│   ├── train_baselines.py
│   ├── run_all_baselines.py
│   ├── my_dataset.py / my_utils.py
│   ├── measure_all6.py
│   ├── configs/config_baseline.py
│   └── models_baseline/{unet,unetpp,attention_unet,swin_unet}.py
└── data_stats/                   # 数据集多尺度/背景统计（自包含）
    ├── dataset_stats.py
    ├── make_dataset_stats_figure.py
    └── make_multiscale_summary.py
```

## 环境与依赖

```bash
pip install -r requirements.txt
# mamba_ssm / causal_conv1d 需按 CUDA 版本单独安装（见 VM-UNet 官方仓库）
```

预训练权重（不在本包内，需自行下载后放入对应目录）：

- `pre_trained_weights/vmamba_small_e238_ema.pth` —— VM-UNet 官方 ImageNet 预训练权重；
- `baselines/pretrained/swin_tiny_patch4_window7_224.pth` —— Swin-Unet 的 ImageNet 权重。

若预训练权重缺失，`config_setting.py` 会自动降级为从头训练（结果会偏低）。

## 数据布局

`prepare_data.py` 会把各数据集整理成统一结构：

```
data/<数据集>/
    train/{images,masks}/
    val/{images,masks}/
```

DRIVE 为官方 20/20 划分；Kvasir-SEG 为 800/200；ISIC 2017/2018 为 70/30 自划分。图像统一缩放到 256×256。

## 复现各实验

### 1. 数据准备

```bash
python prepare_data.py   # 整理 DRIVE 与 Kvasir-SEG（ISIC 需另备）
```

### 2. 主训练（单个模型）

在 `configs/config_setting.py` 中把 `datasets` 设为 `isic17 / isic18 / DRIVE / Kvasir-SEG`，然后：

```bash
python train.py
```

- 训练输出到 `results/vmunet_<数据集>_<时间戳>/`，权重为 `checkpoints/best-epoch*-dice*.pth`，日志为 `log/train.info.log`。
- `models/vmunet/` 默认是完整模型（+CARAFE+AG）。

### 3. 消融实验（4 变体）

把 `ablation_variants/<变体>/` 里的 `.py` 拷进 `models/vmunet/`，再 `python train.py`：

| 变体目录 | 论文名称 |
|---|---|
| `ablation_variants/源code/` | VM-UNet |
| `ablation_variants/carafe/` | +CARAFE |
| `ablation_variants/ag/` | +AG |
| `ablation_variants/carafe+ag/` | +CARAFE+AG |

### 4. 对比网络（U-Net / UNet++ / Attention U-Net / Swin-Unet）

```bash
cd baselines
python run_all_baselines.py --datasets DRIVE,Kvasir-SEG --data-root <数据根>
# 或单跑：python train_baselines.py --dataset DRIVE --model unet --data-root <数据根>
```

### 5. 加噪鲁棒性（只推理）

```bash
python noise_robustness.py --ckpt <best.pth> --tag VM-UNet \
    --dataset isic18 --data ./data/isic2018 --out ./noise_out
# 四个模型各跑一次（--tag 分别为 VM-UNet / +AG / +CARAFE / +CARAFE+AG）
python noise_robustness.py --plot ./noise_out/noise_results.csv --out ./noise_out
```

### 6. 尺度分层 / 多尺度分析

```bash
python scale_stratification.py --discover <results目录> --data-root <数据根> --out <out>
```

### 7. 数据集多尺度与背景统计

```bash
cd data_stats
python dataset_stats.py --root <数据根/DRIVE> --name DRIVE --split val
python make_dataset_stats_figure.py ...
```

### 8. 效率测量

```bash
python measure_flops.py                 # Params / FLOPs
python measure_inference_speed.py --ds all   # 推理延迟
```

### 9. 定性对比图

```bash
python export_qualitative.py --dataset isic17 --ckpt-root <ckpt根> --data <数据> --out <out>
```

## 关于掩码缩放插值（重要）

`utils.py` 与 `baselines/my_utils.py` 中，图像用双线性（`InterpolationMode.BILINEAR`）、
二值标签用最近邻（`InterpolationMode.NEAREST`）缩放。

- **DRIVE 消融**已用最近邻掩码重跑（论文表 tab:ablation 的 DRIVE 块即为此结果）。
- **ISIC 2017/2018 与 Kvasir-SEG** 的消融/加噪/尺度/对比结果，论文中仍来自早期「掩码用双线性」的运行，
  若要用本包完全复现那部分旧数值，需把 `utils.py`、`baselines/my_utils.py` 里 `myResize`/`myRandomRotation`
  的 `InterpolationMode.NEAREST`（掩码侧）改回 `InterpolationMode.BILINEAR`。
