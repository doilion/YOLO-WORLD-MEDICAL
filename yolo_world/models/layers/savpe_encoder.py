"""
Semantic-Activated Visual Prompt Encoder (SAVPE)

基于YOLOE论文的SAVPE设计，适配YOLO-World医学细胞检测项目。

核心差异 vs YOLOE原文:
- YOLOE: 编码外部visual prompts (用户提供的mask)
- 本项目: 从backbone特征自动提取视觉条件

双输出设计:
1. visual_condition [B, 512]: 引导Sparsemax文本聚合
2. visual_guidance [B, 512, H, W]: 增强PAFPN中的backbone特征

Reference:
    YOLOE: Real-Time Seeing Anything
    https://arxiv.org/abs/2503.07465
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from mmdet.utils import OptMultiConfig


class SAVPEEncoder(BaseModule):
    """
    Semantic-Activated Visual Prompt Encoder

    双分支架构:
    1. Semantic Branch: 多尺度卷积提取语义特征 (保留空间维度)
    2. Activation Branch: 生成分组激活权重

    Args:
        in_channels (list): 多尺度特征通道数 [P3, P4, P5], 默认 [256, 512, 512]
        embed_dims (int): 输出嵌入维度，默认 512
        num_groups (int): 激活分支的分组数，默认 16
        output_stride (int): visual_guidance的输出stride，默认 8 (P3尺寸)
        init_cfg (OptMultiConfig): 初始化配置

    Input:
        img_feats: (P3, P4, P5) 多尺度backbone特征
            P3: [B, 256, H/8, W/8]
            P4: [B, 512, H/16, W/16]
            P5: [B, 512, H/32, W/32]

    Output:
        visual_condition: [B, 512] - 全局条件向量，引导文本聚合
        visual_guidance: [B, 512, H/8, W/8] - 空间引导特征，增强backbone

    Example:
        >>> encoder = SAVPEEncoder(
        ...     in_channels=[256, 512, 512],
        ...     embed_dims=512,
        ...     num_groups=16
        ... )
        >>> P3 = torch.randn(2, 256, 80, 80)
        >>> P4 = torch.randn(2, 512, 40, 40)
        >>> P5 = torch.randn(2, 512, 20, 20)
        >>> img_feats = (P3, P4, P5)
        >>> visual_condition, visual_guidance = encoder(img_feats)
        >>> print(visual_condition.shape)  # [2, 512]
        >>> print(visual_guidance.shape)   # [2, 512, 80, 80]
    """

    def __init__(
        self,
        in_channels=[256, 512, 512],
        embed_dims=512,
        num_groups=16,
        output_stride=8,
        init_cfg: OptMultiConfig = None
    ):
        super().__init__(init_cfg)

        self.in_channels = in_channels
        self.embed_dims = embed_dims
        self.num_groups = num_groups
        self.output_stride = output_stride

        # Semantic Branch: 多尺度卷积 (NOT 全局池化!)
        # 为每个尺度创建独立的卷积层，提取语义特征
        self.semantic_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, embed_dims, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(embed_dims),
                nn.SiLU(inplace=True)
            ) for c in in_channels
        ])

        # Activation Branch: 生成分组激活权重
        # 在低维空间(num_groups通道)处理，降低计算开销
        self.activation_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, num_groups, kernel_size=1, bias=False),
                nn.BatchNorm2d(num_groups)
            ) for c in in_channels
        ])

        # 验证分组数是否合理
        assert embed_dims % num_groups == 0, (
            f"embed_dims ({embed_dims}) 必须能被 num_groups ({num_groups}) 整除"
        )
        self.channels_per_group = embed_dims // num_groups

    def forward(self, img_feats):
        """
        前向传播

        Args:
            img_feats (tuple): (P3, P4, P5) backbone多尺度特征

        Returns:
            visual_condition (Tensor): [B, embed_dims] - 全局条件向量
            visual_guidance (Tensor): [B, embed_dims, H, W] - 空间引导特征
        """
        # 确保输入格式正确
        assert isinstance(img_feats, (tuple, list)) and len(img_feats) == 3, (
            f"期望3个尺度的特征 (P3, P4, P5)，但得到 {len(img_feats)} 个"
        )

        # 以P3尺寸为目标尺寸 (stride=8, 最高分辨率)
        target_size = img_feats[0].shape[-2:]
        B = img_feats[0].shape[0]

        # ========== Step 1: Semantic Branch ==========
        # 多尺度语义特征提取与融合
        semantic_feats = []
        for feat, conv in zip(img_feats, self.semantic_convs):
            s = conv(feat)  # [B, embed_dims, H_i, W_i]

            # 插值到目标尺寸
            if s.shape[-2:] != target_size:
                s = F.interpolate(
                    s,
                    size=target_size,
                    mode='bilinear',
                    align_corners=False
                )
            semantic_feats.append(s)

        # 多尺度融合: 简单相加 (也可以考虑加权融合)
        S = sum(semantic_feats)  # [B, embed_dims, H, W]

        # ========== Step 2: Activation Branch ==========
        # 生成分组激活权重
        activation_feats = []
        for feat, conv in zip(img_feats, self.activation_convs):
            w = conv(feat)  # [B, num_groups, H_i, W_i]

            # 插值到目标尺寸
            if w.shape[-2:] != target_size:
                w = F.interpolate(
                    w,
                    size=target_size,
                    mode='bilinear',
                    align_corners=False
                )
            activation_feats.append(w)

        # 多尺度融合激活
        W = sum(activation_feats)  # [B, num_groups, H, W]

        # 在空间维度上归一化 (每个group的权重在空间上sum=1)
        W = W.reshape(B, self.num_groups, -1)  # [B, A, H*W]
        W = F.softmax(W, dim=-1)  # 空间维度归一化
        W = W.reshape(B, self.num_groups, *target_size)  # [B, A, H, W]

        # ========== Step 3: 分组聚合 → visual_condition ==========
        # 将语义特征分成num_groups组，每组独立加权聚合
        groups = []
        for i in range(self.num_groups):
            start = i * self.channels_per_group
            end = start + self.channels_per_group

            S_i = S[:, start:end]  # [B, D/A, H, W]
            W_i = W[:, i:i+1]  # [B, 1, H, W]

            # 加权全局池化
            G_i = (S_i * W_i).sum(dim=[-2, -1])  # [B, D/A]
            groups.append(G_i)

        # 拼接所有组
        visual_condition = torch.cat(groups, dim=1)  # [B, embed_dims]

        # L2归一化 (用于余弦相似度计算)
        visual_condition = F.normalize(visual_condition, p=2, dim=1)

        # ========== Step 4: 生成 visual_guidance ==========
        # 使用平均激活权重调制语义特征，保留空间信息
        W_avg = W.mean(dim=1, keepdim=True)  # [B, 1, H, W]
        visual_guidance = S * W_avg  # [B, embed_dims, H, W]

        return visual_condition, visual_guidance

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(\n"
            f"  in_channels={self.in_channels},\n"
            f"  embed_dims={self.embed_dims},\n"
            f"  num_groups={self.num_groups},\n"
            f"  output_stride={self.output_stride}\n"
            f")"
        )
