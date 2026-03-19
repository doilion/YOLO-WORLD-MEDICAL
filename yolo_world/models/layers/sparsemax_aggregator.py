"""
Sparsemax Text Aggregation

稀疏文本聚合模块，用于选择性激活文本描述。

核心思想:
- 每个类别有多个文本描述 (如6个)
- 使用Sparsemax产生稀疏权重 (大部分为0)
- 基于visual_condition计算文本-视觉相似度
- 端到端可微分，无需额外监督

Reference:
    Martins & Astudillo, "From Softmax to Sparsemax", ICML 2016
    https://arxiv.org/abs/1602.02068
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from mmdet.utils import OptMultiConfig

try:
    from entmax import sparsemax, entmax15
    ENTMAX_AVAILABLE = True
except ImportError:
    ENTMAX_AVAILABLE = False
    import warnings
    warnings.warn(
        'entmax库未安装，Sparsemax聚合器将不可用。'
        '请运行: pip install entmax')


class SparsemaxTextAggregation(BaseModule):
    """
    Sparsemax稀疏文本聚合

    处理维度变化: [B, num_classes, num_descs, D] → [B, num_classes, D]

    关键特性:
    1. 逐类别计算权重 (避免跨类别竞争)
    2. 自动稀疏化 (大部分权重归零)
    3. 端到端可微分
    4. 返回权重用于可视化和分析

    Args:
        embed_dim (int): 嵌入维度，默认 512
        temperature (float): Softmax温度系数，默认 0.07
        use_projection (bool): 是否使用投影层，默认 True
        init_cfg (OptMultiConfig): 初始化配置

    Input:
        text_embeds: [B, num_classes, num_descs, embed_dim]
                    例如 [2, 24, 6, 512]
        visual_condition: [B, embed_dim]
                         例如 [2, 512]

    Output:
        aggregated: [B, num_classes, embed_dim]
                   例如 [2, 24, 512]
        weights: [B, num_classes, num_descs]
                例如 [2, 24, 6] - 用于可视化

    Example:
        >>> aggregator = SparsemaxTextAggregation(embed_dim=512, temperature=0.07)
        >>> text_embeds = torch.randn(2, 24, 6, 512)  # 2张图, 24类, 每类6个描述
        >>> visual_condition = torch.randn(2, 512)    # 视觉条件向量
        >>> aggregated, weights = aggregator(text_embeds, visual_condition)
        >>> print(aggregated.shape)  # [2, 24, 512]
        >>> print(weights.shape)     # [2, 24, 6]
        >>> print(weights[0, 0])     # 可能输出: [0.65, 0.35, 0, 0, 0, 0]
    """

    def __init__(
        self,
        embed_dim=512,
        temperature=0.07,
        use_projection=True,
        init_cfg: OptMultiConfig = None
    ):
        super().__init__(init_cfg)

        if not ENTMAX_AVAILABLE:
            raise ImportError(
                "SparsemaxTextAggregation 需要 entmax 库。\n"
                "请运行: pip install entmax"
            )

        self.embed_dim = embed_dim
        self.temperature = temperature
        self.use_projection = use_projection

        if use_projection:
            # 可学习的投影层，提升文本-视觉对齐能力
            self.text_proj = nn.Linear(embed_dim, embed_dim)
            self.visual_proj = nn.Linear(embed_dim, embed_dim)

            # 初始化为接近单位矩阵 (保持预训练特征)
            nn.init.xavier_uniform_(self.text_proj.weight, gain=0.1)
            nn.init.zeros_(self.text_proj.bias)
            nn.init.xavier_uniform_(self.visual_proj.weight, gain=0.1)
            nn.init.zeros_(self.visual_proj.bias)

    def forward(self, text_embeds, visual_condition, mask=None):
        """
        前向传播

        Args:
            text_embeds (Tensor): [B, num_classes, num_descs, D] 文本描述嵌入
            visual_condition (Tensor): [B, D] 视觉条件向量
            mask (Tensor, optional): [B, num_classes, num_descs] 有效描述掩码
                                    1表示有效描述，0表示padding，默认None（全部有效）

        Returns:
            aggregated (Tensor): [B, num_classes, D] 聚合后的文本特征
            weights (Tensor): [B, num_classes, num_descs] 稀疏权重
        """
        # 验证输入维度
        assert text_embeds.dim() == 4, (
            f"text_embeds 应该是4D张量 [B, num_classes, num_descs, D]，"
            f"但得到形状 {text_embeds.shape}"
        )
        assert visual_condition.dim() == 2, (
            f"visual_condition 应该是2D张量 [B, D]，"
            f"但得到形状 {visual_condition.shape}"
        )

        B, num_classes, num_descs, D = text_embeds.shape
        assert D == self.embed_dim, (
            f"特征维度不匹配: 期望 {self.embed_dim}，得到 {D}"
        )
        assert visual_condition.shape == (B, D), (
            f"visual_condition维度不匹配: 期望 [{B}, {D}]，"
            f"得到 {visual_condition.shape}"
        )

        # ========== Step 1: 可选投影 ==========
        if self.use_projection:
            # 投影文本和视觉到对齐空间
            text_proj = self.text_proj(text_embeds)  # [B, num_classes, num_descs, D]
            visual_proj = self.visual_proj(visual_condition)  # [B, D]

            # L2归一化 (用于余弦相似度)
            text_proj = F.normalize(text_proj, p=2, dim=-1)
            visual_proj = F.normalize(visual_proj, p=2, dim=-1)
        else:
            # 直接使用原始特征 (假设已经归一化)
            text_proj = text_embeds
            visual_proj = visual_condition

        # ========== Step 2: 扩展visual到每个类别 ==========
        # [B, D] → [B, num_classes, D]
        visual_expanded = visual_proj.unsqueeze(1).expand(B, num_classes, D)

        # ========== Step 3: 计算相似度 (逐类别) ==========
        # 使用einsum高效计算: [B,num_classes,num_descs,D] @ [B,num_classes,D]
        # → [B, num_classes, num_descs]
        similarities = torch.einsum('bnkd,bnd->bnk', text_proj, visual_expanded)

        # 温度缩放 (控制分布锐利度)
        similarities = similarities / max(self.temperature, 1e-6)

        # ========== Step 3.5: 应用掩码 (如果提供) ==========
        if mask is not None:
            # 验证mask维度
            assert mask.shape == (B, num_classes, num_descs), (
                f"mask维度不匹配: 期望 [{B}, {num_classes}, {num_descs}]，"
                f"得到 {mask.shape}"
            )
            # 将padding位置的相似度设为-inf，使其在Sparsemax后权重为0
            similarities = similarities.masked_fill(mask == 0, float('-inf'))

        # ========== Step 4: Sparsemax产生稀疏权重 ==========
        # 在num_descs维度上应用sparsemax (每个类别独立)
        # 输入: [B, num_classes, num_descs]
        # 输出: [B, num_classes, num_descs], 稀疏化的权重

        # Reshape为2D以应用sparsemax
        similarities_flat = similarities.reshape(B * num_classes, num_descs)
        weights_flat = sparsemax(similarities_flat, dim=-1)
        weights = weights_flat.reshape(B, num_classes, num_descs)

        # 显式归一化以消除浮点数精度误差
        # Sparsemax理论上返回和为1的权重，但实际可能有1e-4级别的误差
        weights_sum = weights.sum(dim=-1, keepdim=True)
        weights = weights / (weights_sum + 1e-10)  # 避免除零

        # 验证权重有效性
        # 每个类别的权重应该在[0,1]且和为1
        assert torch.all(weights >= 0) and torch.all(weights <= 1), \
            "Sparsemax权重应该在[0,1]范围内"

        # ========== Step 5: 加权聚合 ==========
        # [B, num_classes, num_descs, D] * [B, num_classes, num_descs, 1]
        # → sum(dim=2) → [B, num_classes, D]
        aggregated = (text_embeds * weights.unsqueeze(-1)).sum(dim=2)

        # ========== Step 6: 归一化 ==========
        aggregated = F.normalize(aggregated, p=2, dim=-1)

        return aggregated, weights

    def get_sparsity_stats(self, weights):
        """
        统计权重稀疏度

        Args:
            weights (Tensor): [B, num_classes, num_descs] Sparsemax权重

        Returns:
            dict: 稀疏度统计信息
        """
        # 计算零权重比例
        zero_ratio = (weights < 1e-6).float().mean().item()

        # 计算每个样本激活的描述数量
        active_descs = (weights > 1e-6).sum(dim=-1).float().mean().item()

        # 计算权重熵 (衡量分布均匀性)
        # 熵越低，分布越集中
        entropy = -(weights * torch.log(weights + 1e-10)).sum(dim=-1).mean().item()

        return {
            'zero_ratio': zero_ratio,  # 零权重比例 (期望70-80%)
            'active_descs_avg': active_descs,  # 平均激活的描述数 (期望1-2)
            'entropy_avg': entropy  # 平均熵 (期望<1.0)
        }

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(\n"
            f"  embed_dim={self.embed_dim},\n"
            f"  temperature={self.temperature},\n"
            f"  use_projection={self.use_projection}\n"
            f")"
        )


class Entmax15TextAggregation(BaseModule):
    """
    Entmax-1.5稀疏文本聚合

    Entmax-1.5介于Softmax和Sparsemax之间:
    - Softmax: 无稀疏性 (所有权重>0)
    - Entmax-1.5: 适度稀疏 (部分权重=0)
    - Sparsemax: 高度稀疏 (大部分权重=0)

    适用场景:
    - Sparsemax过于稀疏时的折中方案
    - 需要保留更多描述信息时

    接口与SparsemaxTextAggregation完全一致。
    """

    def __init__(
        self,
        embed_dim=512,
        temperature=0.07,
        use_projection=True,
        init_cfg: OptMultiConfig = None
    ):
        super().__init__(init_cfg)

        if not ENTMAX_AVAILABLE:
            raise ImportError(
                "Entmax15TextAggregation 需要 entmax 库。\n"
                "请运行: pip install entmax"
            )

        self.embed_dim = embed_dim
        self.temperature = temperature
        self.use_projection = use_projection

        if use_projection:
            self.text_proj = nn.Linear(embed_dim, embed_dim)
            self.visual_proj = nn.Linear(embed_dim, embed_dim)

            nn.init.xavier_uniform_(self.text_proj.weight, gain=0.1)
            nn.init.zeros_(self.text_proj.bias)
            nn.init.xavier_uniform_(self.visual_proj.weight, gain=0.1)
            nn.init.zeros_(self.visual_proj.bias)

    def forward(self, text_embeds, visual_condition, mask=None):
        """前向传播 (逻辑与Sparsemax版本相同，仅激活函数不同)

        Args:
            text_embeds (Tensor): [B, num_classes, num_descs, D]
            visual_condition (Tensor): [B, D]
            mask (Tensor, optional): [B, num_classes, num_descs] 有效描述掩码
        """
        assert text_embeds.dim() == 4
        assert visual_condition.dim() == 2

        B, num_classes, num_descs, D = text_embeds.shape
        assert D == self.embed_dim
        assert visual_condition.shape == (B, D)

        # 投影
        if self.use_projection:
            text_proj = F.normalize(self.text_proj(text_embeds), p=2, dim=-1)
            visual_proj = F.normalize(self.visual_proj(visual_condition), p=2, dim=-1)
        else:
            text_proj = text_embeds
            visual_proj = visual_condition

        # 扩展visual
        visual_expanded = visual_proj.unsqueeze(1).expand(B, num_classes, D)

        # 计算相似度
        similarities = torch.einsum('bnkd,bnd->bnk', text_proj, visual_expanded)
        similarities = similarities / max(self.temperature, 1e-6)

        # 应用掩码
        if mask is not None:
            assert mask.shape == (B, num_classes, num_descs)
            similarities = similarities.masked_fill(mask == 0, float('-inf'))

        # 🔥 使用entmax15替代sparsemax
        similarities_flat = similarities.reshape(B * num_classes, num_descs)
        weights_flat = entmax15(similarities_flat, dim=-1)
        weights = weights_flat.reshape(B, num_classes, num_descs)

        # 显式归一化以消除浮点数精度误差
        weights_sum = weights.sum(dim=-1, keepdim=True)
        weights = weights / (weights_sum + 1e-10)  # 避免除零

        # 加权聚合
        aggregated = (text_embeds * weights.unsqueeze(-1)).sum(dim=2)
        aggregated = F.normalize(aggregated, p=2, dim=-1)

        return aggregated, weights

    def get_sparsity_stats(self, weights):
        """统计稀疏度 (与Sparsemax版本相同)"""
        zero_ratio = (weights < 1e-6).float().mean().item()
        active_descs = (weights > 1e-6).sum(dim=-1).float().mean().item()
        entropy = -(weights * torch.log(weights + 1e-10)).sum(dim=-1).mean().item()

        return {
            'zero_ratio': zero_ratio,
            'active_descs_avg': active_descs,
            'entropy_avg': entropy
        }

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(\n"
            f"  embed_dim={self.embed_dim},\n"
            f"  temperature={self.temperature},\n"
            f"  use_projection={self.use_projection}\n"
            f")"
        )


# 为了兼容性，提供一个简单的Softmax版本作为Baseline
class SoftmaxTextAggregation(BaseModule):
    """
    Softmax文本聚合 (Baseline)

    用于对比实验，保持接口一致。
    不产生稀疏权重，所有描述都有非零贡献。
    """

    def __init__(
        self,
        embed_dim=512,
        temperature=0.07,
        use_projection=True,
        init_cfg: OptMultiConfig = None
    ):
        super().__init__(init_cfg)

        self.embed_dim = embed_dim
        self.temperature = temperature
        self.use_projection = use_projection

        if use_projection:
            self.text_proj = nn.Linear(embed_dim, embed_dim)
            self.visual_proj = nn.Linear(embed_dim, embed_dim)

            nn.init.xavier_uniform_(self.text_proj.weight, gain=0.1)
            nn.init.zeros_(self.text_proj.bias)
            nn.init.xavier_uniform_(self.visual_proj.weight, gain=0.1)
            nn.init.zeros_(self.visual_proj.bias)

    def forward(self, text_embeds, visual_condition, mask=None):
        """前向传播 (使用标准Softmax)

        Args:
            text_embeds (Tensor): [B, num_classes, num_descs, D]
            visual_condition (Tensor): [B, D]
            mask (Tensor, optional): [B, num_classes, num_descs] 有效描述掩码
        """
        assert text_embeds.dim() == 4
        assert visual_condition.dim() == 2

        B, num_classes, num_descs, D = text_embeds.shape

        # 投影
        if self.use_projection:
            text_proj = F.normalize(self.text_proj(text_embeds), p=2, dim=-1)
            visual_proj = F.normalize(self.visual_proj(visual_condition), p=2, dim=-1)
        else:
            text_proj = text_embeds
            visual_proj = visual_condition

        # 扩展visual
        visual_expanded = visual_proj.unsqueeze(1).expand(B, num_classes, D)

        # 计算相似度
        similarities = torch.einsum('bnkd,bnd->bnk', text_proj, visual_expanded)
        similarities = similarities / max(self.temperature, 1e-6)

        # 应用掩码
        if mask is not None:
            assert mask.shape == (B, num_classes, num_descs)
            similarities = similarities.masked_fill(mask == 0, float('-inf'))

        # 🔥 使用标准Softmax (无稀疏性)
        weights = F.softmax(similarities, dim=-1)

        # 加权聚合
        aggregated = (text_embeds * weights.unsqueeze(-1)).sum(dim=2)
        aggregated = F.normalize(aggregated, p=2, dim=-1)

        return aggregated, weights

    def get_sparsity_stats(self, weights):
        """统计稀疏度 (Softmax不会产生零权重)"""
        zero_ratio = (weights < 1e-6).float().mean().item()
        active_descs = (weights > 1e-6).sum(dim=-1).float().mean().item()
        entropy = -(weights * torch.log(weights + 1e-10)).sum(dim=-1).mean().item()

        return {
            'zero_ratio': zero_ratio,  # 应该接近0
            'active_descs_avg': active_descs,  # 应该等于num_descs
            'entropy_avg': entropy  # 应该较高 (接近log(num_descs))
        }

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(\n"
            f"  embed_dim={self.embed_dim},\n"
            f"  temperature={self.temperature},\n"
            f"  use_projection={self.use_projection}\n"
            f")"
        )
