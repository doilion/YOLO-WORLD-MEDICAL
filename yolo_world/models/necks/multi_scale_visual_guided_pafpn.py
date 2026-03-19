"""
Multi-Scale Visual-Guided PAFPN

基于VisualGuidedYOLOWorldPAFPN，扩展为支持P3+P4+P5的多尺度Visual Guidance。

适用场景:
- 数据集大目标占主导 (>60%)
- 目标尺度分布较均匀
- 需要同时提升P3/P4/P5的检测性能

与单尺度版本的区别:
- 单尺度: 只增强P3 (49K参数)
- 多尺度: 增强P3+P4+P5 (179K参数)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.logging import print_log
from typing import List, Union, Tuple
from torch import Tensor
from mmdet.utils import ConfigType, OptMultiConfig

from mmyolo.registry import MODELS
from .yolo_world_pafpn import YOLOWorldPAFPN


class MultiScaleVisualGuidanceAdapter(nn.Module):
    """
    多尺度视觉引导适配器

    支持不同分辨率的visual_guidance和feature融合。
    会自动将visual_guidance调整到与feature相同的分辨率。

    Args:
        in_channels (int): 输入特征通道数 (P3=256, P4=512, P5=512)
        guidance_channels (int): 视觉引导通道数 (512)
        reduction_ratio (int): 通道缩减比例，默认4
        scale_name (str): 尺度名称，用于日志 (P3/P4/P5)

    Input:
        feature: [B, in_channels, H, W] - 任意尺度的特征
        visual_guidance: [B, guidance_channels, H', W'] - 引导特征

    Output:
        enhanced_feature: [B, in_channels, H, W] - 增强后的特征
    """

    def __init__(
        self,
        in_channels: int,
        guidance_channels: int = 512,
        reduction_ratio: int = 4,
        scale_name: str = "P?"
    ):
        super().__init__()

        self.in_channels = in_channels
        self.guidance_channels = guidance_channels
        self.scale_name = scale_name

        # Gate生成网络
        mid_channels = in_channels // reduction_ratio

        self.gate_net = nn.Sequential(
            # Step 1: 降维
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

    def forward(self, feature: Tensor, visual_guidance: Tensor) -> Tensor:
        """
        前向传播

        Args:
            feature (Tensor): [B, in_channels, H, W] 输入特征
            visual_guidance (Tensor): [B, guidance_channels, H', W'] 视觉引导

        Returns:
            Tensor: [B, in_channels, H, W] 增强后的特征
        """
        # Step 1: 如果分辨率不匹配，调整visual_guidance大小
        if visual_guidance.shape[-2:] != feature.shape[-2:]:
            visual_guidance = F.interpolate(
                visual_guidance,
                size=feature.shape[-2:],
                mode='bilinear',
                align_corners=False
            )

        # Step 2: 生成门控信号
        gate = self.gate_net(visual_guidance)  # [B, in_channels, H, W]

        # Step 3: Gated Fusion
        # enhanced = feature + feature * gate
        # 等价于: feature * (1 + gate)
        enhanced = feature + feature * gate

        return enhanced

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(\n"
            f"  scale={self.scale_name},\n"
            f"  in_channels={self.in_channels},\n"
            f"  guidance_channels={self.guidance_channels}\n"
            f")"
        )


@MODELS.register_module()
class MultiScaleVisualGuidedYOLOWorldPAFPN(YOLOWorldPAFPN):
    """
    多尺度视觉引导的YOLO-World PAFPN

    在YOLOWorldPAFPN基础上，为P3/P4/P5都添加visual_guidance增强。

    处理流程:
    1. 使用MultiScaleVisualGuidanceAdapter分别增强P3/P4/P5
    2. visual_guidance会自动resize到各个尺度
    3. 将增强后的特征传入原始PAFPN流程

    Args:
        in_channels (List[int]): 输入通道数 [256, 512, 512]
        out_channels (Union[List[int], int]): 输出通道数
        guide_channels (int): 文本特征维度 (512)
        embed_channels (List[int]): 嵌入维度 [128, 256, 256]
        num_heads (List[int]): 注意力头数 [4, 8, 8]
        use_visual_guidance (bool): 是否启用视觉引导增强，默认True
        guidance_channels (int): 视觉引导通道数，默认512
        guidance_scales (List[int]): 启用guidance的尺度索引 [0,1,2]=P3+P4+P5
        guidance_reduction_ratio (int): Gate网络降维比例，默认4
        其他参数: 继承自YOLOWorldPAFPN

    Input:
        img_feats: List[Tensor], (P3, P4, P5)
            P3: [B, 256, H/8, W/8]
            P4: [B, 512, H/16, W/16]
            P5: [B, 512, H/32, W/32]
        txt_feats: Tensor, [B, num_classes, guide_channels]
        visual_guidance: Tensor (optional), [B, 512, H/8, W/8]

    Output:
        tuple: 3个尺度的融合特征 (与YOLOWorldPAFPN一致)

    Example:
        >>> neck = MultiScaleVisualGuidedYOLOWorldPAFPN(
        ...     in_channels=[256, 512, 512],
        ...     out_channels=[256, 512, 512],
        ...     guide_channels=512,
        ...     embed_channels=[128, 256, 256],
        ...     num_heads=[4, 8, 8],
        ...     guidance_scales=[0, 1, 2]  # P3+P4+P5
        ... )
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
        guidance_scales: List[int] = [0, 1, 2],  # P3, P4, P5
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
        self.guidance_scales = guidance_scales

        # 为指定的尺度创建visual guidance adapters
        self.visual_adapters = nn.ModuleList()

        if self.use_visual_guidance:
            scale_names = ['P3', 'P4', 'P5']
            for i, channels in enumerate(in_channels):
                if i in guidance_scales:
                    adapter = MultiScaleVisualGuidanceAdapter(
                        in_channels=channels,
                        guidance_channels=guidance_channels,
                        reduction_ratio=guidance_reduction_ratio,
                        scale_name=scale_names[i]
                    )
                    self.visual_adapters.append(adapter)
                    print_log(
                        f'MultiScaleVisualGuidance'
                        f'Adapter已启用: '
                        f'{scale_names[i]} {channels}'
                        f' <- guidance '
                        f'{guidance_channels}',
                        logger='current')
                else:
                    self.visual_adapters.append(None)
        else:
            self.visual_adapters = [None] * len(in_channels)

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
        # Step 1: 如果提供visual_guidance，增强各个尺度的特征
        if visual_guidance is not None and self.use_visual_guidance:
            enhanced_feats = []

            for i, (feat, adapter) in enumerate(zip(img_feats, self.visual_adapters)):
                if adapter is not None:
                    # 使用adapter增强该尺度的特征
                    enhanced = adapter(feat, visual_guidance)
                    enhanced_feats.append(enhanced)
                else:
                    # 该尺度未启用guidance，保持原样
                    enhanced_feats.append(feat)

            img_feats = enhanced_feats

        # Step 2: 调用父类YOLOWorldPAFPN的forward方法
        # 这将执行正常的PAFPN + 文本融合流程
        return super().forward(img_feats, txt_feats)

    def __repr__(self):
        repr_str = super().__repr__()
        if self.use_visual_guidance:
            repr_str += f"\n  Visual Guidance Scales: {self.guidance_scales}"
            for i, adapter in enumerate(self.visual_adapters):
                if adapter is not None:
                    repr_str += f"\n  [{i}] {adapter}"
        return repr_str
