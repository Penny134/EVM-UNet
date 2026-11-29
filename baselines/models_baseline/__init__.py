"""Baseline 分割模型统一接口。

4 个模型均输出 (B, 1, H, W) 的 sigmoid 概率，与 EVM-UNet 训练管线对齐：
- unet.UNet
- unetpp.NestedUNet
- attention_unet.AttentionUNet2D
- swin_unet.SwinUNet
"""

from .unet import UNet
from .unetpp import NestedUNet
from .attention_unet import AttentionUNet2D
from .swin_unet import SwinUNet

__all__ = ['UNet', 'NestedUNet', 'AttentionUNet2D', 'SwinUNet']
