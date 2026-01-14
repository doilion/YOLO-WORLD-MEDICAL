# Copyright (c) Tencent Inc. All rights reserved.
"""
医学语义排序损失模块

通过严重程度等级约束文本嵌入空间的结构，提升零样本泛化能力。
基于医学知识 (如 TBS 分级) 强制类别间的相对位置关系。
"""
import json
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmyolo.registry import MODELS


@MODELS.register_module()
class MedicalRankingLoss(nn.Module):
    """医学语义排序损失

    通过严重程度等级约束文本嵌入空间的结构。
    核心思想: 严重程度接近的类别在特征空间中应该更近。

    Args:
        severity_path (str): 严重程度配置文件路径
        base_margin (float): 基础 margin 值，默认 0.1
        margin_scale (float): 严重程度差异的 margin 缩放因子，默认 0.05
        loss_weight (float): 损失权重，默认 0.1
        max_triplets (int): 每次前向传播最大三元组数量，-1 表示不限制，默认 -1
    """

    def __init__(self,
                 severity_path: str,
                 base_margin: float = 0.1,
                 margin_scale: float = 0.05,
                 loss_weight: float = 0.1,
                 max_triplets: int = -1):
        super().__init__()

        # 加载严重程度配置
        self.severity_map = self._load_severity(severity_path)

        self.base_margin = base_margin
        self.margin_scale = margin_scale
        self.loss_weight = loss_weight
        self.max_triplets = max_triplets

        # 预计算有效三元组信息 (延迟初始化)
        self._triplet_cache = None
        self._cached_class_names = None

    def _load_severity(self, path: str) -> Dict[str, Tuple[str, int]]:
        """加载并展平严重程度映射

        Args:
            path: 配置文件路径

        Returns:
            展平的映射 {class_name: (domain, severity)}
        """
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 展平: {class_name: (domain, severity)}
        flat_map = {}
        for domain, classes in data.items():
            for cls_name, severity in classes.items():
                flat_map[cls_name] = (domain, severity)
        return flat_map

    def _build_triplets(self, class_names: List[str]) -> List[Tuple[int, int, int, float]]:
        """预计算有效的三元组及其 margin

        Args:
            class_names: 类别名称列表

        Returns:
            三元组列表 [(anchor_idx, pos_idx, neg_idx, margin), ...]
        """
        triplets = []
        num_classes = len(class_names)

        for i in range(num_classes):
            cls_i = class_names[i]
            info_i = self.severity_map.get(cls_i)

            if info_i is None or info_i[1] < 0:
                continue

            domain_i, sev_i = info_i

            for j in range(num_classes):
                if i == j:
                    continue

                cls_j = class_names[j]
                info_j = self.severity_map.get(cls_j)

                if info_j is None or info_j[1] < 0:
                    continue

                domain_j, sev_j = info_j

                # 只处理同域类别
                if domain_i != domain_j:
                    continue

                for k in range(num_classes):
                    if k == i or k == j:
                        continue

                    cls_k = class_names[k]
                    info_k = self.severity_map.get(cls_k)

                    if info_k is None or info_k[1] < 0:
                        continue

                    domain_k, sev_k = info_k

                    if domain_i != domain_k:
                        continue

                    # 三元组条件: |sev_i - sev_j| < |sev_i - sev_k|
                    # 即 j 比 k 更接近 i
                    diff_ij = abs(sev_i - sev_j)
                    diff_ik = abs(sev_i - sev_k)

                    if diff_ij < diff_ik:
                        # j 应该比 k 更相似于 i
                        margin = self.base_margin + self.margin_scale * (diff_ik - diff_ij)
                        triplets.append((i, j, k, margin))

        return triplets

    def forward(self, txt_feats: torch.Tensor, class_names: List[str]) -> torch.Tensor:
        """计算排序损失

        Args:
            txt_feats: [B, num_classes, embed_dim] 文本嵌入
            class_names: 类别名称列表

        Returns:
            ranking_loss: 排序损失标量
        """
        B, num_classes, D = txt_feats.shape
        device = txt_feats.device

        # 检查是否需要重新构建三元组缓存
        if self._triplet_cache is None or self._cached_class_names != class_names:
            self._triplet_cache = self._build_triplets(class_names)
            self._cached_class_names = class_names.copy() if isinstance(class_names, list) else list(class_names)

        triplets = self._triplet_cache

        if len(triplets) == 0:
            # 无有效三元组时返回0
            return txt_feats.sum() * 0

        # 取第一个 batch 的嵌入 (所有 batch 的文本嵌入相同)
        embeds = txt_feats[0]  # [num_classes, D]
        embeds = F.normalize(embeds, dim=-1)

        # 计算类别间相似度矩阵
        sim_matrix = torch.mm(embeds, embeds.t())  # [C, C]

        # 限制三元组数量 (可选的随机采样)
        if self.max_triplets > 0 and len(triplets) > self.max_triplets:
            indices = torch.randperm(len(triplets))[:self.max_triplets]
            selected_triplets = [triplets[i] for i in indices.tolist()]
        else:
            selected_triplets = triplets

        # 向量化计算三元组损失
        total_loss = torch.tensor(0.0, device=device)

        for anchor, pos, neg, margin in selected_triplets:
            # Triplet margin loss: sim(anchor, pos) > sim(anchor, neg) + margin
            # 等价于: max(0, sim(anchor, neg) - sim(anchor, pos) + margin)
            loss = F.relu(sim_matrix[anchor, neg] - sim_matrix[anchor, pos] + margin)
            total_loss = total_loss + loss

        # 平均损失并乘以权重
        return self.loss_weight * total_loss / len(selected_triplets)


@MODELS.register_module()
class MedicalOrdinalRankingLoss(nn.Module):
    """医学序数排序损失 (简化版)

    直接约束同域类别按严重程度排序。
    适用于类别数较少、排序关系明确的场景。

    Args:
        severity_path (str): 严重程度配置文件路径
        margin (float): 相邻等级之间的最小间隔，默认 0.1
        loss_weight (float): 损失权重，默认 0.1
    """

    def __init__(self,
                 severity_path: str,
                 margin: float = 0.1,
                 loss_weight: float = 0.1):
        super().__init__()

        with open(severity_path, 'r', encoding='utf-8') as f:
            self.severity_data = json.load(f)

        self.margin = margin
        self.loss_weight = loss_weight

    def forward(self, txt_feats: torch.Tensor, class_names: List[str]) -> torch.Tensor:
        """计算序数排序损失

        对每个域，强制 severity(i) < severity(j) 时 sim(reference, i) < sim(reference, j)
        """
        B, num_classes, D = txt_feats.shape
        device = txt_feats.device

        embeds = txt_feats[0]
        embeds = F.normalize(embeds, dim=-1)

        total_loss = torch.tensor(0.0, device=device)
        num_pairs = 0

        # 按域处理
        for domain, classes in self.severity_data.items():
            # 获取该域中有效的类别及其索引
            valid_classes = []
            for cls_name, sev in classes.items():
                if sev >= 0 and cls_name in class_names:
                    idx = class_names.index(cls_name)
                    valid_classes.append((cls_name, idx, sev))

            if len(valid_classes) < 2:
                continue

            # 按严重程度排序
            valid_classes.sort(key=lambda x: x[2])

            # 取该域的参考点 (严重程度最高的类别)
            ref_idx = valid_classes[-1][1]
            ref_embed = embeds[ref_idx]

            # 强制按严重程度排序
            for i in range(len(valid_classes) - 1):
                for j in range(i + 1, len(valid_classes)):
                    idx_i = valid_classes[i][1]
                    idx_j = valid_classes[j][1]

                    # j 的严重程度更高，应该与 ref 更相似
                    sim_i = torch.dot(ref_embed, embeds[idx_i])
                    sim_j = torch.dot(ref_embed, embeds[idx_j])

                    # 损失: max(0, sim_i - sim_j + margin)
                    loss = F.relu(sim_i - sim_j + self.margin)
                    total_loss = total_loss + loss
                    num_pairs += 1

        if num_pairs > 0:
            return self.loss_weight * total_loss / num_pairs
        else:
            return txt_feats.sum() * 0
