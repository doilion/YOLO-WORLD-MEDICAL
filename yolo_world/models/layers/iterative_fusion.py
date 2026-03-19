# Copyright (c) 2026. All rights reserved.
"""
Iterative Cross-Modal Fusion (ICMF) 模块

解决 YOLO-World 图像→文本融合不足的问题，通过轻量级迭代双向融合
提升零样本检测能力，同时保持速度优势。

核心创新:
1. 迭代双向融合：多次图像↔文本交互，加深跨模态对齐
2. 轻量设计：参数共享 + 特征采样，控制计算开销
3. 可扩展：支持融入医学先验知识（如严重程度约束）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from mmyolo.registry import MODELS


class LightweightCrossAttention(nn.Module):
    """轻量级交叉注意力模块"""

    def __init__(self,
                 q_dim: int,
                 kv_dim: int,
                 embed_dim: int = 256,
                 num_heads: int = 8,
                 dropout: float = 0.0):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f'embed_dim ({embed_dim}) must be divisible '
                f'by num_heads ({num_heads})')
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Q, K, V 投影
        self.q_proj = nn.Linear(q_dim, embed_dim)
        self.k_proj = nn.Linear(kv_dim, embed_dim)
        self.v_proj = nn.Linear(kv_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, q_dim)

        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.q_proj.bias)
        nn.init.zeros_(self.k_proj.bias)
        nn.init.zeros_(self.v_proj.bias)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, query, key_value, attn_mask=None):
        """
        Args:
            query: [B, N_q, C_q]
            key_value: [B, N_kv, C_kv]
            attn_mask: [B, N_q, N_kv] 可选的注意力掩码
        Returns:
            output: [B, N_q, C_q]
        """
        B, N_q, _ = query.shape
        N_kv = key_value.shape[1]

        # 投影
        q = self.q_proj(query).reshape(B, N_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_value).reshape(B, N_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_value).reshape(B, N_kv, self.num_heads, self.head_dim).transpose(1, 2)

        # 注意力计算
        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, heads, N_q, N_kv]

        if attn_mask is not None:
            attn = attn + attn_mask.unsqueeze(1)

        attn = F.softmax(attn, dim=-1, dtype=torch.float32)
        attn = self.dropout(attn)
        attn = attn.to(v.dtype)

        # 输出
        out = (attn @ v).transpose(1, 2).reshape(B, N_q, self.embed_dim)
        out = self.out_proj(out)

        return out


@MODELS.register_module()
class IterativeCrossModalFusion(BaseModule):
    """
    迭代跨模态融合模块 (ICMF)

    通过多次迭代的双向注意力，加深图像和文本特征的交互，
    解决现有轻量模型图像→文本融合不足的问题。

    Args:
        img_channels (int or List[int]): 图像特征通道数。
            int 时所有尺度共享同一投影层；
            List[int] 时为每个尺度分别创建投影层（解决多尺度通道不一致）。
        txt_channels (int): 文本特征通道数
        embed_dim (int): 注意力嵌入维度
        num_heads (int): 注意力头数
        num_iters (int): 迭代次数
        sample_size (int): 图像特征采样大小 (sample_size x sample_size)
        dropout (float): Dropout 比率
        use_layer_scale (bool): 是否使用 LayerScale
        init_scale (float): LayerScale 初始值
    """

    def __init__(self,
                 img_channels=256,
                 txt_channels: int = 512,
                 embed_dim: int = 256,
                 num_heads: int = 8,
                 num_iters: int = 3,
                 sample_size: int = 7,
                 dropout: float = 0.0,
                 use_layer_scale: bool = True,
                 init_scale: float = 0.1,
                 init_cfg=None):
        super().__init__(init_cfg)

        self.num_iters = num_iters
        self.sample_size = sample_size
        self.use_layer_scale = use_layer_scale

        # 图像特征采样器
        self.img_sampler = nn.AdaptiveAvgPool2d((sample_size, sample_size))

        # 逐尺度图像特征投影（解决 P3/P4/P5 通道不一致问题）
        if isinstance(img_channels, (list, tuple)):
            self.img_projs = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(c, embed_dim),
                    nn.LayerNorm(embed_dim)
                ) if c != embed_dim else nn.Identity()
                for c in img_channels
            ])
        else:
            self.img_projs = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(img_channels, embed_dim),
                    nn.LayerNorm(embed_dim)
                ) if img_channels != embed_dim else nn.Identity()
            ])

        # 文本特征投影
        self.txt_proj = nn.Sequential(
            nn.Linear(txt_channels, embed_dim),
            nn.LayerNorm(embed_dim)
        ) if txt_channels != embed_dim else nn.Identity()

        # 双向注意力（参数共享，用于所有迭代）
        self.img_to_txt = LightweightCrossAttention(
            q_dim=embed_dim, kv_dim=embed_dim,
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout
        )
        self.txt_to_img = LightweightCrossAttention(
            q_dim=embed_dim, kv_dim=embed_dim,
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout
        )

        # 输出投影（恢复文本特征维度）
        self.txt_out_proj = nn.Linear(embed_dim, txt_channels) if txt_channels != embed_dim else nn.Identity()

        # LayerScale 参数（用于稳定训练）
        if use_layer_scale:
            self.gamma_img = nn.Parameter(init_scale * torch.ones(embed_dim))
            self.gamma_txt = nn.Parameter(init_scale * torch.ones(embed_dim))

        # 层归一化
        self.norm_img = nn.LayerNorm(embed_dim)
        self.norm_txt = nn.LayerNorm(embed_dim)

    def _sample_and_project_img_feats(self, img_feats_list):
        """Sample multi-scale image features and project them to embed_dim."""
        if len(img_feats_list) == 0:
            raise ValueError('img_feats_list must not be empty.')

        num_projs = len(self.img_projs)
        if num_projs not in (1, len(img_feats_list)):
            raise ValueError(
                'img_projs must either contain one shared projector or '
                'match the number of feature scales, but got '
                f'{num_projs} projectors for {len(img_feats_list)} scales.')

        img_sampled_list = []
        for i, img_feat in enumerate(img_feats_list):
            sampled = self.img_sampler(img_feat)
            sampled = sampled.flatten(2).transpose(1, 2)
            proj_idx = i if num_projs > 1 else 0
            sampled = self.img_projs[proj_idx](sampled)
            img_sampled_list.append(sampled)

        return torch.cat(img_sampled_list, dim=1)

    def _fuse_tokens(self, img_tokens, txt_tokens):
        """Run iterative bidirectional fusion loop.

        Subclasses can override this to inject extra logic (e.g. prior
        biases) into the fusion iterations.

        Args:
            img_tokens: [B, N_img, embed_dim]
            txt_tokens: [B, N_txt, embed_dim]

        Returns:
            (img_tokens, txt_tokens) after fusion.
        """
        for _ in range(self.num_iters):
            # 图像 → 文本：让文本特征看到图像内容
            txt_delta = self.img_to_txt(
                self.norm_txt(txt_tokens),
                self.norm_img(img_tokens)
            )
            if self.use_layer_scale:
                txt_delta = self.gamma_txt * txt_delta
            txt_tokens = txt_tokens + txt_delta

            # 文本 → 图像：让图像特征感知文本语义
            img_delta = self.txt_to_img(
                self.norm_img(img_tokens),
                self.norm_txt(txt_tokens)
            )
            if self.use_layer_scale:
                img_delta = self.gamma_img * img_delta
            img_tokens = img_tokens + img_delta

        return img_tokens, txt_tokens

    def forward(self, img_feats_list, txt_feats):
        """
        Args:
            img_feats_list: List[Tensor]，多尺度图像特征
                - 每个 Tensor: [B, C_i, H_i, W_i]
            txt_feats: Tensor [B, num_classes, txt_channels]

        Returns:
            txt_feats_updated: Tensor [B, num_classes, txt_channels]
        """
        # [B, num_scales * sample_size^2, embed_dim]
        img_tokens = self._sample_and_project_img_feats(img_feats_list)
        txt_tokens = self.txt_proj(txt_feats)  # [B, N_txt, embed_dim]

        _, txt_tokens = self._fuse_tokens(img_tokens, txt_tokens)

        # 输出投影（恢复文本特征维度）
        txt_feats_updated = self.txt_out_proj(txt_tokens)

        return txt_feats_updated


@MODELS.register_module()
class ICMFWithSeverity(IterativeCrossModalFusion):
    """
    带医学严重程度先验的迭代跨模态融合模块

    在 ICMF 基础上，引入医学严重程度矩阵作为注意力偏置，
    让语义相似（严重程度接近）的类别在融合时更容易交互。

    Args:
        severity_path (str): 严重程度配置文件路径
        severity_weight (float): 严重程度约束的权重
        其他参数同 IterativeCrossModalFusion
    """

    def __init__(self,
                 severity_path: str = None,
                 severity_weight: float = 0.1,
                 **kwargs):
        import warnings
        warnings.warn(
            'ICMFWithSeverity: severity_bias 尚未注入注意力'
            '计算，当前行为等同于 IterativeCrossModalFusion',
            stacklevel=2)
        super().__init__(**kwargs)

        self.severity_weight = severity_weight
        self.severity_map = None

        if severity_path is not None:
            self._load_severity(severity_path)

    def _load_severity(self, path):
        """加载严重程度配置并构建相似度矩阵"""
        import json

        with open(path, 'r') as f:
            severity_data = json.load(f)

        # 展平为 {class_name: (domain, severity)}
        self.severity_map = {}
        for domain, classes in severity_data.items():
            for cls_name, sev in classes.items():
                self.severity_map[cls_name] = (domain, sev)

    def _build_severity_bias(self, class_names, device):
        """
        构建严重程度相似度偏置矩阵

        同域且严重程度接近的类别获得正偏置，促进信息交换
        """
        num_classes = len(class_names)
        bias = torch.zeros(num_classes, num_classes, device=device)

        for i, cls_i in enumerate(class_names):
            info_i = self.severity_map.get(cls_i)
            if info_i is None or info_i[1] < 0:
                continue

            domain_i, sev_i = info_i

            for j, cls_j in enumerate(class_names):
                if i == j:
                    continue

                info_j = self.severity_map.get(cls_j)
                if info_j is None or info_j[1] < 0:
                    continue

                domain_j, sev_j = info_j

                # 同域才有偏置
                if domain_i == domain_j:
                    # 严重程度越接近，偏置越大
                    diff = abs(sev_i - sev_j)
                    bias[i, j] = self.severity_weight / (1 + diff)

        return bias

    def forward(self, img_feats_list, txt_feats, class_names=None):
        """
        Args:
            img_feats_list: List[Tensor]，多尺度图像特征
            txt_feats: Tensor [B, num_classes, txt_channels]
            class_names: List[str]，类别名称列表（用于构建严重程度偏置）

        Returns:
            txt_feats_updated: Tensor [B, num_classes, txt_channels]
        """
        # TODO: implement severity prior injection in _fuse_tokens.
        # _build_severity_bias() is ready but has no consumer yet.
        # class_names is kept for future API compatibility.

        img_tokens = self._sample_and_project_img_feats(img_feats_list)
        txt_tokens = self.txt_proj(txt_feats)

        _, txt_tokens = self._fuse_tokens(img_tokens, txt_tokens)

        txt_feats_updated = self.txt_out_proj(txt_tokens)

        return txt_feats_updated
