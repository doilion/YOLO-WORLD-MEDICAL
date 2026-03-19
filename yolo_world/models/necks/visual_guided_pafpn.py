"""
Visual-Guided PAFPN

基于YOLO-World PAFPN，增加visual_guidance特征增强机制。

核心思想:
- SAVPE提供的visual_guidance [B, 512, H/8, W/8]包含空间语义信息
- 通过Gated Fusion机制增强backbone特征
- 在PAFPN处理前对P3特征进行调制

维度变化:
- P3输入: [B, 256, H/8, W/8]
- visual_guidance: [B, 512, H/8, W/8]
- P3增强后: [B, 256, H/8, W/8]

Reference:
    YOLOE: Real-Time Seeing Anything
    https://arxiv.org/abs/2503.07465
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.logging import print_log
from typing import List, Union
from torch import Tensor
from mmdet.utils import ConfigType, OptMultiConfig

from mmyolo.registry import MODELS
from .yolo_world_pafpn import YOLOWorldPAFPN


class VisualGuidanceAdapter(nn.Module):
    """
    视觉引导适配器

    使用gated fusion机制融合visual_guidance到backbone特征。

    Gated Fusion:
    1. Gate生成: visual_guidance → Conv → Sigmoid → gate [B, C, H, W]
    2. 特征调制: feature_enhanced = feature + feature * gate

    Args:
        in_channels (int): 输入特征通道数 (P3=256)
        guidance_channels (int): 视觉引导通道数 (512)
        reduction_ratio (int): 通道缩减比例，默认4

    Input:
        feature: [B, in_channels, H, W] - P3特征
        visual_guidance: [B, guidance_channels, H, W] - SAVPE视觉引导

    Output:
        enhanced_feature: [B, in_channels, H, W] - 增强后的P3特征
    """

    def __init__(
        self,
        in_channels=256,
        guidance_channels=512,
        reduction_ratio=4
    ):
        super().__init__()

        self.in_channels = in_channels
        self.guidance_channels = guidance_channels

        # Gate生成网络: 从visual_guidance生成门控信号
        # 分两步: 先降维再升维，降低参数量
        mid_channels = in_channels // reduction_ratio

        self.gate_net = nn.Sequential(
            # Step 1: 降维 + 激活
            nn.Conv2d(guidance_channels, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True),

            # Step 2: 升维到目标通道数
            nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),

            # Step 3: Sigmoid生成0-1门控
            nn.Sigmoid()
        )

        # 初始化: 使用小权重，初始gate接近0.5
        for m in self.gate_net.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=0.1)

    def forward(self, feature, visual_guidance):
        """
        前向传播

        Args:
            feature (Tensor): [B, in_channels, H, W] 输入特征
            visual_guidance (Tensor): [B, guidance_channels, H, W] 视觉引导

        Returns:
            Tensor: [B, in_channels, H, W] 增强后的特征
        """
        # 验证维度
        assert feature.shape[-2:] == visual_guidance.shape[-2:], (
            f"特征图尺寸不匹配: feature {feature.shape[-2:]}, "
            f"visual_guidance {visual_guidance.shape[-2:]}"
        )

        # 生成门控信号: [B, in_channels, H, W]
        gate = self.gate_net(visual_guidance)

        # Gated Fusion: feature + feature * gate
        # 等价于: feature * (1 + gate)
        # 当gate=0时，保持原特征；当gate=1时，特征翻倍
        enhanced = feature + feature * gate

        return enhanced


@MODELS.register_module()
class VisualGuidedYOLOWorldPAFPN(YOLOWorldPAFPN):
    """
    视觉引导的YOLO-World PAFPN

    在YOLOWorldPAFPN基础上，增加visual_guidance特征增强。

    处理流程:
    1. 如果提供visual_guidance，使用VisualGuidanceAdapter增强P3特征
    2. 将增强后的特征传入原始PAFPN流程
    3. 保持YOLOWorldPAFPN的所有其他功能

    Args:
        in_channels (List[int]): 输入通道数 [256, 512, 512]
        out_channels (Union[List[int], int]): 输出通道数
        guide_channels (int): 文本特征维度 (512)
        embed_channels (List[int]): 嵌入维度 [128, 256, 256]
        num_heads (List[int]): 注意力头数 [4, 8, 8]
        use_visual_guidance (bool): 是否启用视觉引导增强，默认True
        guidance_channels (int): 视觉引导通道数，默认512
        其他参数: 继承自YOLOWorldPAFPN

    Input:
        img_feats: List[Tensor], (P3, P4, P5)
        txt_feats: Tensor, [B, num_classes, guide_channels]
        visual_guidance: Tensor (optional), [B, 512, H/8, W/8]

    Output:
        tuple: 3个尺度的融合特征 (与YOLOWorldPAFPN一致)
    """

    def __init__(
        self,
        in_channels: List[int],
        out_channels: Union[List[int], int],
        guide_channels: int,
        embed_channels: List[int],
        num_heads: List[int],
        use_visual_guidance: bool = True,
        guidance_channels: int = 512,
        guidance_reduction_ratio: int = 4,
        **kwargs
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            guide_channels=guide_channels,
            embed_channels=embed_channels,
            num_heads=num_heads,
            **kwargs
        )

        self.use_visual_guidance = use_visual_guidance

        # 创建视觉引导适配器 (仅用于P3特征)
        if self.use_visual_guidance:
            self.visual_adapter = VisualGuidanceAdapter(
                in_channels=in_channels[0],  # P3通道数 (256)
                guidance_channels=guidance_channels,  # 512
                reduction_ratio=guidance_reduction_ratio
            )
            print_log(
                f'VisualGuidanceAdapter已启用: '
                f'P3 {in_channels[0]} <- '
                f'guidance {guidance_channels}',
                logger='current')
        else:
            self.visual_adapter = None

    def forward(
        self,
        img_feats: List[Tensor],
        txt_feats: Tensor = None,
        visual_guidance: Tensor = None
    ) -> tuple:
        """
        前向传播

        Args:
            img_feats: List[Tensor], (P3, P4, P5)
                P3: [B, 256, H/8, W/8]
                P4: [B, 512, H/16, W/16]
                P5: [B, 512, H/32, W/32]
            txt_feats: Tensor, [B, num_classes, 512]
            visual_guidance: Tensor (optional), [B, 512, H/8, W/8]

        Returns:
            tuple: (P3_out, P4_out, P5_out)
        """
        # Step 1: 如果提供visual_guidance，增强P3特征
        if visual_guidance is not None and self.use_visual_guidance and self.visual_adapter is not None:
            p3_original = img_feats[0]

            # 使用VisualGuidanceAdapter增强P3
            p3_enhanced = self.visual_adapter(p3_original, visual_guidance)

            # 替换P3特征
            img_feats = [p3_enhanced, img_feats[1], img_feats[2]]

        # Step 2: 调用父类YOLOWorldPAFPN的forward方法
        # 这将执行正常的PAFPN + 文本融合流程
        return super().forward(img_feats, txt_feats)

    def __repr__(self):
        repr_str = super().__repr__()
        if self.use_visual_guidance:
            repr_str += f"\n  VisualGuidanceAdapter: {self.visual_adapter}"
        return repr_str
