# ============================================================
# vmunet.py —— VMUNet + FPN_CARAFE 正确融合版
# FPN_CARAFE 插入在 Encoder 与 Decoder 之间（bottleneck处）
# 不干扰 skip connection，保持原始特征传递机制完整
# ============================================================

import os
import torch
import torch.nn as nn
from torch.nn import ModuleList

from mmcv.cnn import ConvModule, build_upsample_layer
from mmcv.ops import CARAFEPack                    # ← 修正后的导入
from mmengine.model import BaseModule, xavier_init  # ← 修正后的导入

from .vmamba import VSSM

# ============================================================
# 1. FPN_CARAFE 定义（包导入修正，核心逻辑与源码完全一致）
# ============================================================
class FPN_CARAFE(BaseModule):
    """FPN with CARAFE upsample operator.
    仅修改了包导入路径以适配新版mmcv/mmengine，
    核心逻辑与原始CARAFE论文实现完全一致。
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 num_outs,
                 start_level=0,
                 end_level=-1,
                 norm_cfg=None,
                 act_cfg=None,
                 order=('conv', 'norm', 'act'),
                 upsample_cfg=dict(
                     type='carafe',
                     up_kernel=5,
                     up_group=1,
                     encoder_kernel=3,
                     encoder_dilation=1),
                 init_cfg=None):
        assert init_cfg is None, \
            'To prevent abnormal initialization behavior, ' \
            'init_cfg is not allowed to be set'
        super(FPN_CARAFE, self).__init__(init_cfg)
        assert isinstance(in_channels, list)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.with_bias = norm_cfg is None
        self.upsample_cfg = upsample_cfg.copy()
        self.upsample = self.upsample_cfg.get('type')
        self.relu = nn.ReLU(inplace=False)

        self.order = order
        assert order in [('conv', 'norm', 'act'), ('act', 'conv', 'norm')]

        assert self.upsample in [
            'nearest', 'bilinear', 'deconv', 'pixel_shuffle', 'carafe', None
        ]
        if self.upsample in ['deconv', 'pixel_shuffle']:
            assert hasattr(
                self.upsample_cfg,
                'upsample_kernel') and self.upsample_cfg.upsample_kernel > 0
            self.upsample_kernel = self.upsample_cfg.pop('upsample_kernel')

        if end_level == -1 or end_level == self.num_ins - 1:
            self.backbone_end_level = self.num_ins
            assert num_outs >= self.num_ins - start_level
        else:
            self.backbone_end_level = end_level + 1
            assert end_level < self.num_ins
            assert num_outs == end_level - start_level + 1
        self.start_level = start_level
        self.end_level = end_level

        self.lateral_convs = ModuleList()
        self.fpn_convs = ModuleList()
        self.upsample_modules = ModuleList()

        for i in range(self.start_level, self.backbone_end_level):
            l_conv = ConvModule(
                in_channels[i],
                out_channels,
                1,
                norm_cfg=norm_cfg,
                bias=self.with_bias,
                act_cfg=act_cfg,
                inplace=False,
                order=self.order)
            fpn_conv = ConvModule(
                out_channels,
                out_channels,
                3,
                padding=1,
                norm_cfg=self.norm_cfg,
                bias=self.with_bias,
                act_cfg=act_cfg,
                inplace=False,
                order=self.order)
            if i != self.backbone_end_level - 1:
                upsample_cfg_ = self.upsample_cfg.copy()
                if self.upsample == 'deconv':
                    upsample_cfg_.update(
                        in_channels=out_channels,
                        out_channels=out_channels,
                        kernel_size=self.upsample_kernel,
                        stride=2,
                        padding=(self.upsample_kernel - 1) // 2,
                        output_padding=(self.upsample_kernel - 1) // 2)
                elif self.upsample == 'pixel_shuffle':
                    upsample_cfg_.update(
                        in_channels=out_channels,
                        out_channels=out_channels,
                        scale_factor=2,
                        upsample_kernel=self.upsample_kernel)
                elif self.upsample == 'carafe':
                    upsample_cfg_.update(channels=out_channels, scale_factor=2)
                else:
                    align_corners = (None
                                     if self.upsample == 'nearest' else False)
                    upsample_cfg_.update(
                        scale_factor=2,
                        mode=self.upsample,
                        align_corners=align_corners)
                upsample_module = build_upsample_layer(upsample_cfg_)
                self.upsample_modules.append(upsample_module)
            self.lateral_convs.append(l_conv)
            self.fpn_convs.append(fpn_conv)

        # add extra conv layers (e.g., RetinaNet)
        extra_out_levels = (
            num_outs - self.backbone_end_level + self.start_level)
        if extra_out_levels >= 1:
            for i in range(extra_out_levels):
                in_channels = (
                    self.in_channels[self.backbone_end_level - 1]
                    if i == 0 else out_channels)
                extra_l_conv = ConvModule(
                    in_channels,
                    out_channels,
                    3,
                    stride=2,
                    padding=1,
                    norm_cfg=norm_cfg,
                    bias=self.with_bias,
                    act_cfg=act_cfg,
                    inplace=False,
                    order=self.order)
                if self.upsample == 'deconv':
                    upsampler_cfg_ = dict(
                        in_channels=out_channels,
                        out_channels=out_channels,
                        kernel_size=self.upsample_kernel,
                        stride=2,
                        padding=(self.upsample_kernel - 1) // 2,
                        output_padding=(self.upsample_kernel - 1) // 2)
                elif self.upsample == 'pixel_shuffle':
                    upsampler_cfg_ = dict(
                        in_channels=out_channels,
                        out_channels=out_channels,
                        scale_factor=2,
                        upsample_kernel=self.upsample_kernel)
                elif self.upsample == 'carafe':
                    upsampler_cfg_ = dict(
                        channels=out_channels,
                        scale_factor=2,
                        **self.upsample_cfg)
                else:
                    align_corners = (None
                                     if self.upsample == 'nearest' else False)
                    upsampler_cfg_ = dict(
                        scale_factor=2,
                        mode=self.upsample,
                        align_corners=align_corners)
                upsampler_cfg_['type'] = self.upsample
                upsample_module = build_upsample_layer(upsampler_cfg_)
                extra_fpn_conv = ConvModule(
                    out_channels,
                    out_channels,
                    3,
                    padding=1,
                    norm_cfg=self.norm_cfg,
                    bias=self.with_bias,
                    act_cfg=act_cfg,
                    inplace=False,
                    order=self.order)
                self.upsample_modules.append(upsample_module)
                self.fpn_convs.append(extra_fpn_conv)
                self.lateral_convs.append(extra_l_conv)

    def init_weights(self):
        """Initialize the weights of module."""
        super(FPN_CARAFE, self).init_weights()
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                xavier_init(m, distribution='uniform')
        for m in self.modules():
            if isinstance(m, CARAFEPack):
                m.init_weights()

    def slice_as(self, src, dst):
        """Slice ``src`` as ``dst``."""
        assert (src.size(2) >= dst.size(2)) and (src.size(3) >= dst.size(3))
        if src.size(2) == dst.size(2) and src.size(3) == dst.size(3):
            return src
        else:
            return src[:, :, :dst.size(2), :dst.size(3)]

    def tensor_add(self, a, b):
        """Add tensors ``a`` and ``b`` that might have different sizes."""
        if a.size() == b.size():
            c = a + b
        else:
            c = a + self.slice_as(b, a)
        return c

    def forward(self, inputs):
        """Forward function."""
        assert len(inputs) == len(self.in_channels)

        # build laterals
        laterals = []
        for i, lateral_conv in enumerate(self.lateral_convs):
            if i <= self.backbone_end_level - self.start_level:
                input = inputs[min(i + self.start_level, len(inputs) - 1)]
            else:
                input = laterals[-1]
            lateral = lateral_conv(input)
            laterals.append(lateral)

        # build top-down path
        for i in range(len(laterals) - 1, 0, -1):
            if self.upsample is not None:
                upsample_feat = self.upsample_modules[i - 1](laterals[i])
            else:
                upsample_feat = laterals[i]
            laterals[i - 1] = self.tensor_add(laterals[i - 1], upsample_feat)

        # build outputs
        num_conv_outs = len(self.fpn_convs)
        outs = []
        for i in range(num_conv_outs):
            out = self.fpn_convs[i](laterals[i])
            outs.append(out)
        return tuple(outs)

# ============================================================
# 2. BottleneckFusion —— 在Encoder输出的bottleneck上做融合
#    用FPN的最深层输出(最小尺度,最多语义)来增强bottleneck
#    输入: bottleneck (NHWC, 768通道)
#    输出: enhanced_bottleneck (NHWC, 768通道)
#    ↑ 保持与VSSM Decoder完全兼容，不改变任何skip connection
# ============================================================
class BottleneckFusion(nn.Module):
    """
    利用FPN多尺度融合的最深层语义来增强bottleneck特征。

    设计思路：
      Encoder输出的skip_list中最深层特征(skip_list[-1], 768ch)
      即是bottleneck，经过FPN_CARAFE多尺度融合后，
      取FPN输出中语义最强的最深层(out[-1])来增强bottleneck。
      通道数始终保持768，与VSSM Decoder的期望输入完全匹配。

    数据流：
      skip_list (NHWC×4) → [permute→NCHW] → FPN_CARAFE
      → FPN最深层输出(NCHW, 256ch) → projection(256→768)
      → [permute→NHWC] → bottleneck增强
    """

    def __init__(self, encoder_channels=None):
        super().__init__()
        if encoder_channels is None:
            encoder_channels = [96, 192, 384, 768]

        # FPN_CARAFE: 接收4个尺度的Encoder特征
        # 输出4个尺度的256通道特征
        self.fpn = FPN_CARAFE(
            in_channels=encoder_channels,   # [96, 192, 384, 768]
            out_channels=256,
            num_outs=4,
        )

        # 将FPN最深层输出(256ch)投影回bottleneck通道数(768ch)
        # 用于与原始bottleneck做残差融合
        self.bottleneck_proj = nn.Sequential(
            nn.Conv2d(256, encoder_channels[-1], kernel_size=1, bias=False),
            nn.BatchNorm2d(encoder_channels[-1]),
            nn.ReLU(inplace=True),
        )

    def forward(self, bottleneck_nhwc, skip_list_nhwc):
        """
        Args:
            bottleneck_nhwc: VSSM Encoder最终输出
                             shape: (B, H/32, W/32, 768), NHWC
            skip_list_nhwc:  Encoder各阶段skip特征列表
                             [96,192,384,768], 均为NHWC

        Returns:
            enhanced_bottleneck: 增强后的bottleneck
                                 shape: (B, H/32, W/32, 768), NHWC
                                 ← 与VSSM Decoder期望格式完全一致
        """
        # Step1: NHWC → NCHW，送入FPN
        fpn_inputs = [
            feat.permute(0, 3, 1, 2).contiguous()
            for feat in skip_list_nhwc
        ]  # 4× NCHW: [96,192,384,768]

        # Step2: FPN多尺度融合
        # 输出4个尺度，均为256通道
        fpn_outs = self.fpn(fpn_inputs)
        # fpn_outs[-1]: 最深层，(B, 256, H/32, W/32)，语义最强

        # Step3: 将FPN最深层输出投影到768通道
        fpn_deep = self.bottleneck_proj(fpn_outs[-1])
        # shape: (B, 768, H/32, W/32)

        # Step4: NCHW → NHWC
        fpn_deep_nhwc = fpn_deep.permute(0, 2, 3, 1).contiguous()
        # shape: (B, H/32, W/32, 768)

        # Step5: 残差融合（不替换bottleneck，而是叠加）
        # 原始bottleneck保留完整信息，FPN提供多尺度语义补充
        enhanced_bottleneck = bottleneck_nhwc + fpn_deep_nhwc

        return enhanced_bottleneck
        # ↑ NHWC, 768ch，可直接送入VSSM.forward_features_up()

# ============================================================
# 3. VMUNet 主模型
# ============================================================
class VMUNet(nn.Module):
    """
    VMUNet with FPN_CARAFE bottleneck enhancement.

    架构设计（正确插入位置）：

    Input
      │
      ▼
    VSSM Encoder (forward_features)
      ├── skip_list[0]: (B,H/4,W/4,96)    NHWC ──────────────┐
      ├── skip_list[1]: (B,H/8,W/8,192)   NHWC ─────────────┐│
      ├── skip_list[2]: (B,H/16,W/16,384) NHWC ────────────┐││
      └── skip_list[3]/bottleneck: (B,H/32,W/32,768) NHWC ─┐│││
                                                             ││││
      ▼                                                      ││││
    BottleneckFusion ←─────────────────────────────────────── ┘┘┘┘
      (FPN_CARAFE多尺度融合→增强bottleneck，skip_list原样保留)
      │
      ▼ enhanced_bottleneck (B,H/32,W/32,768) NHWC
      │
      ▼                         原始skip_list（未经任何修改）
    VSSM Decoder (forward_features_up) ←──────────────────────┘
      │
      ▼
    Final Head (forward_final)
      │
      ▼
    Output (B, num_classes, H, W)
    """

    def __init__(self,
                 input_channels=3,
                 num_classes=1,
                 depths=[2, 2, 9, 2],
                 depths_decoder=[2, 9, 2, 2],
                 drop_path_rate=0.2,
                 load_ckpt_path=None):
        super().__init__()

        self.load_ckpt_path = load_ckpt_path
        self.num_classes = num_classes

        # ----- 原始VSSM backbone（与源码完全一致）-----
        self.vmunet = VSSM(
            in_chans=input_channels,
            num_classes=num_classes,
            depths=depths,
            depths_decoder=depths_decoder,
            drop_path_rate=drop_path_rate,
        )

        # ----- 新增：Bottleneck增强模块 -----
        # 插入在Encoder输出与Decoder输入之间
        # 不触碰skip_list，只增强bottleneck
        self.bottleneck_fusion = BottleneckFusion(
            encoder_channels=[96, 192, 384, 768]
        )

    # ------------------------------------------------------------------
    # forward：核心数据流
    # ------------------------------------------------------------------
    def forward(self, x):
        # 原始源码的单通道兼容处理（完全保留）
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        # ── Step 1: VSSM Encoder ──
        # bottleneck: (B, H/32, W/32, 768)  NHWC
        # skip_list:  4个NHWC特征，通道数=[96,192,384,768]
        bottleneck, skip_list = self.vmunet.forward_features(x)

        # ── Step 2: Bottleneck增强（FPN_CARAFE在此处发挥作用）──
        # skip_list 原样传入，仅bottleneck被FPN多尺度信息增强
        # enhanced_bottleneck 仍为 (B, H/32, W/32, 768) NHWC
        enhanced_bottleneck = self.bottleneck_fusion(bottleneck, skip_list)

        # ── Step 3: VSSM Decoder（skip_list完全未动）──
        # forward_features_up 期望:
        #   x:         (B, H/32, W/32, 768) NHWC  ← enhanced_bottleneck
        #   skip_list: 原始Encoder skip特征        ← 未经任何变换
        x = self.vmunet.forward_features_up(enhanced_bottleneck, skip_list)

        # ── Step 4: Final Head ──
        x = self.vmunet.forward_final(x)

        # ── Step 5: 输出（与源码完全一致）──
        if self.num_classes == 1:
            return torch.sigmoid(x)
        else:
            return x

    # ------------------------------------------------------------------
    # load_from：完整保留源码的预训练权重加载逻辑
    # 恢复了Decoder权重的层名映射（layers.x → layers_up.x）
    # ------------------------------------------------------------------
    def load_from(self):
        if self.load_ckpt_path is not None:
            # ── 加载Encoder权重（与源码完全一致）──
            model_dict = self.vmunet.state_dict()
            modelCheckpoint = torch.load(self.load_ckpt_path)
            pretrained_dict = modelCheckpoint['model']

            new_dict = {k: v for k, v in pretrained_dict.items()
                        if k in model_dict.keys()}
            model_dict.update(new_dict)
            print('Total model_dict: {}, Total pretrained_dict: {}, '
                  'update: {}'.format(
                      len(model_dict), len(pretrained_dict), len(new_dict)))
            self.vmunet.load_state_dict(model_dict)

            not_loaded_keys = [k for k in pretrained_dict.keys()
                               if k not in new_dict.keys()]
            print('Not loaded keys:', not_loaded_keys)
            print("encoder loaded finished!")

            # ── 加载Decoder权重（与源码完全一致，含层名映射）──
            model_dict = self.vmunet.state_dict()
            modelCheckpoint = torch.load(self.load_ckpt_path)
            pretrained_odict = modelCheckpoint['model']
            pretrained_dict = {}
            for k, v in pretrained_odict.items():
                if 'layers.0' in k:
                    new_k = k.replace('layers.0', 'layers_up.3')
                    pretrained_dict[new_k] = v
                elif 'layers.1' in k:
                    new_k = k.replace('layers.1', 'layers_up.2')
                    pretrained_dict[new_k] = v
                elif 'layers.2' in k:
                    new_k = k.replace('layers.2', 'layers_up.1')
                    pretrained_dict[new_k] = v
                elif 'layers.3' in k:
                    new_k = k.replace('layers.3', 'layers_up.0')
                    pretrained_dict[new_k] = v

            new_dict = {k: v for k, v in pretrained_dict.items()
                        if k in model_dict.keys()}
            model_dict.update(new_dict)
            print('Total model_dict: {}, Total pretrained_dict: {}, '
                  'update: {}'.format(
                      len(model_dict), len(pretrained_dict), len(new_dict)))
            self.vmunet.load_state_dict(model_dict)

            not_loaded_keys = [k for k in pretrained_dict.keys()
                               if k not in new_dict.keys()]
            print('Not loaded keys:', not_loaded_keys)
            print("decoder loaded finished!")
