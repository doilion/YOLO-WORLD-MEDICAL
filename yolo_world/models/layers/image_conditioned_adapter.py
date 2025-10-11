# Copyright (c) Tencent Inc. All rights reserved.
"""
Image-Conditioned Text Adapter for YOLO-World

This module implements a lightweight adapter that conditions text embeddings
on image features, inspired by CoCoOp (Conditional Context Optimization).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageConditionedTextAdapter(nn.Module):
    """图像条件文本适配器（增强版，带LayerNorm）
    
    轻量级MLP网络，将图像全局特征映射为条件向量，用于对类别的多个描述进行加权。
    
    核心思想：让文本embedding随图像内容动态变化，同一类别在不同图像下有不同表示。
    
    增强特性：
    - LayerNorm：提升训练稳定性
    - GELU激活：更平滑的梯度
    - Residual connection：保留原始信息
    
    Args:
        img_channels (int): 图像特征维度，默认512（P5层GAP后）
        text_channels (int): 文本特征维度，默认512（CLIP text embedding）
        hidden_dim (int): MLP隐藏层维度，默认256
        dropout (float): Dropout比例，默认0.1
        init_scale (float): 参数初始化缩放因子，默认1e-3（小初始化减少训练初期影响）
        use_layer_norm (bool): 是否使用LayerNorm，默认True
        use_residual (bool): 是否使用残差连接，默认True
    
    Input:
        img_global_feat: [B, img_channels] 图像全局特征
    
    Output:
        condition: [B, text_channels] 归一化的条件向量，用于与文本embedding计算相似度
    
    示例:
        >>> adapter = ImageConditionedTextAdapter(512, 512, 256)
        >>> img_feat = torch.randn(2, 512)  # batch_size=2
        >>> condition = adapter(img_feat)
        >>> condition.shape
        torch.Size([2, 512])
    """
    
    def __init__(
        self,
        img_channels: int = 512,
        text_channels: int = 512,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        init_scale: float = 1e-3,
        use_layer_norm: bool = True,
        use_residual: bool = True
    ):
        super().__init__()
        
        self.img_channels = img_channels
        self.text_channels = text_channels
        self.hidden_dim = hidden_dim
        self.use_layer_norm = use_layer_norm
        self.use_residual = use_residual
        
        # 第一层：Linear + LayerNorm + GELU
        self.fc1 = nn.Linear(img_channels, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim) if use_layer_norm else nn.Identity()
        self.act = nn.GELU()  # GELU比ReLU更平滑
        self.dropout = nn.Dropout(dropout)
        
        # 第二层：Linear + LayerNorm
        self.fc2 = nn.Linear(hidden_dim, text_channels)
        self.ln2 = nn.LayerNorm(text_channels) if use_layer_norm else nn.Identity()
        
        # 残差投影（如果维度不同）
        if use_residual and img_channels != text_channels:
            self.residual_proj = nn.Linear(img_channels, text_channels)
            nn.init.normal_(self.residual_proj.weight, std=init_scale * 0.1)
            nn.init.zeros_(self.residual_proj.bias)
        else:
            self.residual_proj = None
        
        # 小初始化：让adapter在训练初期影响较小
        self._init_weights(init_scale)
    
    def _init_weights(self, init_scale: float):
        """初始化权重，使用小的标准差"""
        nn.init.normal_(self.fc1.weight, std=init_scale)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=init_scale)
        nn.init.zeros_(self.fc2.bias)
    
    def forward(self, img_global_feat: torch.Tensor) -> torch.Tensor:
        """前向传播
        
        Args:
            img_global_feat: [B, img_channels] 图像全局特征
        
        Returns:
            condition: [B, text_channels] 归一化的条件向量
        """
        identity = img_global_feat
        
        # MLP变换
        x = self.fc1(img_global_feat)  # [B, hidden_dim]
        x = self.ln1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)  # [B, text_channels]
        x = self.ln2(x)
        
        # 残差连接
        if self.use_residual:
            if self.residual_proj is not None:
                identity = self.residual_proj(identity)
            # 缩放残差的影响，避免过强
            x = x + identity * 0.1
        
        # L2归一化，用于后续计算余弦相似度
        condition = F.normalize(x, p=2, dim=-1)
        
        return condition
    
    def get_num_params(self) -> int:
        """获取参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class MultiScaleImageConditionedAdapter(nn.Module):
    """多尺度图像条件适配器（可选的增强版）
    
    融合P3/P4/P5多尺度特征，提供更丰富的图像条件信息。
    
    Args:
        channels_list (list): 各尺度特征维度，例如[256, 512, 512]
        text_channels (int): 文本特征维度
        hidden_dim (int): MLP隐藏层维度
        fusion_method (str): 融合方法 ('concat', 'add', 'attention')
        dropout (float): Dropout比例
    """
    
    def __init__(
        self,
        channels_list: list = [256, 512, 512],
        text_channels: int = 512,
        hidden_dim: int = 256,
        fusion_method: str = 'concat',
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.channels_list = channels_list
        self.text_channels = text_channels
        self.fusion_method = fusion_method
        
        # 为每个尺度创建GAP
        self.gap_layers = nn.ModuleList([
            nn.AdaptiveAvgPool2d(1) for _ in channels_list
        ])
        
        # 根据融合方法确定输入维度
        if fusion_method == 'concat':
            input_dim = sum(channels_list)
        elif fusion_method == 'add':
            # 需要先投影到相同维度
            input_dim = channels_list[-1]  # 使用最大的维度
            self.proj_layers = nn.ModuleList([
                nn.Linear(c, input_dim) if c != input_dim else nn.Identity()
                for c in channels_list
            ])
        elif fusion_method == 'attention':
            # 注意力融合
            input_dim = channels_list[-1]
            self.attn_proj = nn.Linear(sum(channels_list), len(channels_list))
            self.value_proj = nn.ModuleList([
                nn.Linear(c, input_dim) for c in channels_list
            ])
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")
        
        # MLP adapter
        self.adapter = ImageConditionedTextAdapter(
            img_channels=input_dim,
            text_channels=text_channels,
            hidden_dim=hidden_dim,
            dropout=dropout
        )
    
    def forward(self, img_feats: tuple) -> torch.Tensor:
        """前向传播
        
        Args:
            img_feats: (P3, P4, P5) 多尺度特征
        
        Returns:
            condition: [B, text_channels] 条件向量
        """
        # 对每个尺度做全局平均池化
        global_feats = []
        for feat, gap in zip(img_feats, self.gap_layers):
            global_feat = gap(feat).squeeze(-1).squeeze(-1)  # [B, C]
            global_feats.append(global_feat)
        
        # 融合多尺度特征
        if self.fusion_method == 'concat':
            fused = torch.cat(global_feats, dim=1)  # [B, sum(channels)]
        elif self.fusion_method == 'add':
            # 投影到相同维度后相加
            projected = [proj(feat) for proj, feat in zip(self.proj_layers, global_feats)]
            fused = torch.stack(projected, dim=0).sum(dim=0)  # [B, input_dim]
        elif self.fusion_method == 'attention':
            # 注意力加权融合
            concat_feats = torch.cat(global_feats, dim=1)  # [B, sum(channels)]
            attn_weights = F.softmax(self.attn_proj(concat_feats), dim=1)  # [B, num_scales]
            # 投影并加权
            projected = [proj(feat) for proj, feat in zip(self.value_proj, global_feats)]
            weighted = [w.unsqueeze(-1) * p for w, p in zip(attn_weights.unbind(1), projected)]
            fused = torch.stack(weighted, dim=0).sum(dim=0)  # [B, input_dim]
        
        # 通过adapter生成条件向量
        condition = self.adapter(fused)
        
        return condition
