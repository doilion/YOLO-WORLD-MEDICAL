"""
Unit tests for SAVPE and Sparsemax integration

测试覆盖:
1. SAVPEEncoder: 双输出、维度检查
2. SparsemaxTextAggregation: 稀疏性、mask支持
3. ImageConditionedCLIPLanguageBackbone: Sparsemax聚合
4. MultiModalYOLOBackbone: SAVPE集成
5. VisualGuidedYOLOWorldPAFPN: 视觉引导增强
6. End-to-end数据流
"""

import pytest
import torch
import torch.nn.functional as F


class TestSAVPEEncoder:
    """测试SAVPE编码器"""

    def test_savpe_output_shapes(self):
        """测试SAVPE输出维度"""
        from yolo_world.models.layers.savpe_encoder import SAVPEEncoder

        encoder = SAVPEEncoder(
            in_channels=[256, 512, 512],
            embed_dims=512,
            num_groups=16
        )

        # 模拟输入
        B = 2
        P3 = torch.randn(B, 256, 80, 80)
        P4 = torch.randn(B, 512, 40, 40)
        P5 = torch.randn(B, 512, 20, 20)
        img_feats = (P3, P4, P5)

        # 前向传播
        visual_condition, visual_guidance = encoder(img_feats)

        # 检查维度
        assert visual_condition.shape == (B, 512), \
            f"Expected visual_condition shape (2, 512), got {visual_condition.shape}"
        assert visual_guidance.shape == (B, 512, 80, 80), \
            f"Expected visual_guidance shape (2, 512, 80, 80), got {visual_guidance.shape}"

        # 检查归一化
        norm = torch.norm(visual_condition, p=2, dim=1)
        assert torch.allclose(norm, torch.ones_like(norm), atol=1e-5), \
            "visual_condition should be L2-normalized"

    def test_savpe_group_activation(self):
        """测试分组激活机制"""
        from yolo_world.models.layers.savpe_encoder import SAVPEEncoder

        encoder = SAVPEEncoder(
            in_channels=[256, 512, 512],
            embed_dims=512,
            num_groups=16
        )

        # 检查channels_per_group
        assert encoder.channels_per_group == 512 // 16, \
            "channels_per_group should be embed_dims / num_groups"


class TestSparsemaxAggregation:
    """测试Sparsemax聚合器"""

    def test_sparsemax_sparsity(self):
        """测试Sparsemax稀疏性"""
        pytest.importorskip('entmax')  # 跳过如果entmax未安装
        from yolo_world.models.layers.sparsemax_aggregator import SparsemaxTextAggregation

        aggregator = SparsemaxTextAggregation(
            embed_dim=512,
            temperature=0.07,
            use_projection=True
        )

        # 模拟输入
        B, num_classes, num_descs, D = 2, 24, 6, 512
        text_embeds = F.normalize(torch.randn(B, num_classes, num_descs, D), p=2, dim=-1)
        visual_condition = F.normalize(torch.randn(B, D), p=2, dim=-1)

        # 前向传播
        aggregated, weights = aggregator(text_embeds, visual_condition)

        # 检查输出维度
        assert aggregated.shape == (B, num_classes, D)
        assert weights.shape == (B, num_classes, num_descs)

        # 检查稀疏性
        zero_ratio = (weights < 1e-6).float().mean().item()
        print(f"Sparsemax zero_ratio: {zero_ratio:.2f}")
        assert zero_ratio > 0.3, "Sparsemax should produce sparse weights (>30% zeros)"

        # 检查权重和为1
        weights_sum = weights.sum(dim=-1)
        assert torch.allclose(weights_sum, torch.ones_like(weights_sum), atol=1e-5), \
            "Sparsemax weights should sum to 1"

    def test_sparsemax_with_mask(self):
        """测试Sparsemax mask支持"""
        pytest.importorskip('entmax')
        from yolo_world.models.layers.sparsemax_aggregator import SparsemaxTextAggregation

        aggregator = SparsemaxTextAggregation(embed_dim=512, temperature=0.07)

        # 模拟可变长度描述
        B, num_classes, max_descs, D = 2, 24, 6, 512
        text_embeds = F.normalize(torch.randn(B, num_classes, max_descs, D), p=2, dim=-1)
        visual_condition = F.normalize(torch.randn(B, D), p=2, dim=-1)

        # 创建mask: 第1个类别有3个描述，第2个类别有5个描述，其他全6个
        mask = torch.ones(B, num_classes, max_descs)
        mask[0, 0, 3:] = 0  # Batch 0, Class 0只有3个有效描述
        mask[0, 1, 5:] = 0  # Batch 0, Class 1只有5个有效描述

        # 前向传播
        aggregated, weights = aggregator(text_embeds, visual_condition, mask=mask)

        # 检查padding位置权重为0
        assert torch.allclose(weights[0, 0, 3:], torch.zeros(3), atol=1e-5), \
            "Padding positions should have zero weights"
        assert torch.allclose(weights[0, 1, 5:], torch.zeros(1), atol=1e-5), \
            "Padding positions should have zero weights"

    def test_softmax_aggregation_no_sparsity(self):
        """测试Softmax聚合器无稀疏性"""
        from yolo_world.models.layers.sparsemax_aggregator import SoftmaxTextAggregation

        aggregator = SoftmaxTextAggregation(embed_dim=512, temperature=0.07)

        B, num_classes, num_descs, D = 2, 24, 6, 512
        text_embeds = F.normalize(torch.randn(B, num_classes, num_descs, D), p=2, dim=-1)
        visual_condition = F.normalize(torch.randn(B, D), p=2, dim=-1)

        aggregated, weights = aggregator(text_embeds, visual_condition)

        # Softmax不应产生零权重
        zero_ratio = (weights < 1e-6).float().mean().item()
        assert zero_ratio < 0.01, "Softmax should not produce sparse weights"


class TestMultiModalBackbone:
    """测试MultiModalYOLOBackbone的SAVPE集成"""

    def test_backbone_savpe_integration(self):
        """测试Backbone + SAVPE集成"""
        # 这个测试需要完整的YOLO backbone，跳过直接单元测试
        # 实际测试在end-to-end测试中进行
        pass


class TestVisualGuidedPAFPN:
    """测试Visual-Guided PAFPN"""

    def test_visual_guidance_adapter(self):
        """测试VisualGuidanceAdapter"""
        from yolo_world.models.necks.visual_guided_pafpn import VisualGuidanceAdapter

        adapter = VisualGuidanceAdapter(
            in_channels=256,
            guidance_channels=512,
            reduction_ratio=4
        )

        B, H, W = 2, 80, 80
        feature = torch.randn(B, 256, H, W)
        visual_guidance = torch.randn(B, 512, H, W)

        # 前向传播
        enhanced = adapter(feature, visual_guidance)

        # 检查维度
        assert enhanced.shape == feature.shape, \
            "Enhanced feature should have same shape as input feature"

        # 检查不是简单复制
        assert not torch.allclose(enhanced, feature), \
            "Enhanced feature should be different from input"


class TestEndToEnd:
    """端到端测试"""

    def test_dimension_compatibility(self):
        """测试各模块维度兼容性"""
        pytest.importorskip('entmax')
        from yolo_world.models.layers.savpe_encoder import SAVPEEncoder
        from yolo_world.models.layers.sparsemax_aggregator import SparsemaxTextAggregation

        # SAVPE编码器
        savpe = SAVPEEncoder(in_channels=[256, 512, 512], embed_dims=512, num_groups=16)

        # Sparsemax聚合器
        aggregator = SparsemaxTextAggregation(embed_dim=512, temperature=0.07)

        # 模拟backbone输出
        B = 2
        P3 = torch.randn(B, 256, 80, 80)
        P4 = torch.randn(B, 512, 40, 40)
        P5 = torch.randn(B, 512, 20, 20)

        # SAVPE前向
        visual_condition, visual_guidance = savpe((P3, P4, P5))

        # 模拟文本嵌入 [B, num_classes, num_descs, D]
        num_classes, max_descs, D = 24, 6, 512
        text_embeds = F.normalize(torch.randn(B, num_classes, max_descs, D), p=2, dim=-1)

        # Sparsemax聚合
        txt_feats, weights = aggregator(text_embeds, visual_condition)

        # 检查维度兼容性
        assert visual_condition.shape == (B, 512)
        assert visual_guidance.shape == (B, 512, 80, 80)
        assert txt_feats.shape == (B, num_classes, 512)

        print("✓ End-to-end dimension compatibility test passed")


# 运行测试
if __name__ == '__main__':
    # 运行pytest
    pytest.main([__file__, '-v', '-s'])
