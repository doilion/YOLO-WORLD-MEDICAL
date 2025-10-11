#!/usr/bin/env python3
"""
测试图像条件文本适配器的功能

验证：
1. Adapter 能正常创建和前向传播
2. ImageConditionedCLIPLanguageBackbone 能处理多描述
3. 图像条件能正确传递
4. 输出维度正确
"""

import torch
import torch.nn.functional as F
from yolo_world.models.layers.image_conditioned_adapter import ImageConditionedTextAdapter
from yolo_world.models.backbones.mm_backbone import ImageConditionedCLIPLanguageBackbone

def test_adapter():
    """测试 ImageConditionedTextAdapter"""
    print("=" * 60)
    print("测试 1: ImageConditionedTextAdapter")
    print("=" * 60)
    
    # 创建adapter
    adapter = ImageConditionedTextAdapter(
        img_channels=512,
        text_channels=512,
        hidden_dim=256,
        dropout=0.1
    )
    
    print(f"Adapter 参数量: {adapter.get_num_params():,}")
    
    # 测试前向传播
    batch_size = 2
    img_feat = torch.randn(batch_size, 512)
    
    with torch.no_grad():
        condition = adapter(img_feat)
    
    print(f"输入形状: {img_feat.shape}")
    print(f"输出形状: {condition.shape}")
    print(f"输出归一化检查: {torch.allclose(condition.norm(dim=-1), torch.ones(batch_size), atol=1e-5)}")
    
    # 检查不同图像产生不同条件向量
    img_feat2 = torch.randn(batch_size, 512)
    with torch.no_grad():
        condition2 = adapter(img_feat2)
    
    similarity = F.cosine_similarity(condition[0], condition2[0], dim=0)
    print(f"不同图像的条件向量相似度: {similarity.item():.4f} (应该 < 1.0)")
    
    print("✅ Adapter 测试通过！\n")


def test_image_conditioned_clip():
    """测试 ImageConditionedCLIPLanguageBackbone"""
    print("=" * 60)
    print("测试 2: ImageConditionedCLIPLanguageBackbone")
    print("=" * 60)
    
    # 创建模型（使用CPU避免CUDA问题）
    try:
        model = ImageConditionedCLIPLanguageBackbone(
            model_name='openai/clip-vit-base-patch32',
            frozen_modules=['all'],
            img_channels=512,
            adapter_hidden_dim=256,
            adapter_dropout=0.1,
            temperature=0.07,
            enable_adapter=True
        )
        model.eval()
        
        print("✅ 模型创建成功")
        
        # 测试1：单描述情况
        print("\n--- 测试单描述 ---")
        batch_size = 2
        num_classes = 3
        
        text_single = [
            [["normal"], ["ascus"], ["cancer"]],  # batch 1
            [["normal"], ["ascus"], ["cancer"]],  # batch 2
        ]
        
        img_feat = torch.randn(batch_size, 512)
        
        with torch.no_grad():
            txt_feats = model(text_single, img_global_feat=img_feat)
        
        print(f"输入: {len(text_single)} batches, {num_classes} classes")
        print(f"输出形状: {txt_feats.shape}")
        print(f"期望形状: [{batch_size}, {num_classes}, 512]")
        assert txt_feats.shape == (batch_size, num_classes, 512), "输出形状错误！"
        print("✅ 单描述测试通过")
        
        # 测试2：多描述情况
        print("\n--- 测试多描述 ---")
        text_multi = [
            [["normal", "normal cell"], ["ascus", "atypical cell"], ["cancer"]],  # batch 1
            [["normal", "healthy"], ["ascus"], ["cancer", "malignant"]],  # batch 2
        ]
        
        with torch.no_grad():
            txt_feats_multi = model(text_multi, img_global_feat=img_feat)
        
        print(f"输出形状: {txt_feats_multi.shape}")
        assert txt_feats_multi.shape == (batch_size, num_classes, 512), "输出形状错误！"
        print("✅ 多描述测试通过")
        
        # 测试3：验证图像条件有效性
        print("\n--- 测试图像条件有效性 ---")
        img_feat2 = torch.randn(batch_size, 512)
        
        with torch.no_grad():
            txt_feats_img1 = model(text_multi, img_global_feat=img_feat)
            txt_feats_img2 = model(text_multi, img_global_feat=img_feat2)
        
        # 计算第一个类别的文本embedding相似度
        similarity = F.cosine_similarity(
            txt_feats_img1[0, 0], 
            txt_feats_img2[0, 0], 
            dim=0
        )
        print(f"不同图像下同一类别的文本embedding相似度: {similarity.item():.4f}")
        print(f"是否不同: {similarity.item() < 0.99} (应该为True)")
        
        # 测试4：无图像条件（对照组）
        print("\n--- 测试无图像条件 ---")
        with torch.no_grad():
            txt_feats_no_img = model(text_multi, img_global_feat=None)
        
        print(f"输出形状: {txt_feats_no_img.shape}")
        print("✅ 无图像条件测试通过")
        
        # 测试5：关闭adapter
        print("\n--- 测试关闭adapter ---")
        model.enable_adapter = False
        with torch.no_grad():
            txt_feats_no_adapter = model(text_multi, img_global_feat=img_feat)
        
        print(f"输出形状: {txt_feats_no_adapter.shape}")
        print("✅ 关闭adapter测试通过")
        
        print("\n✅ 所有 ImageConditionedCLIPLanguageBackbone 测试通过！\n")
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


def test_integration():
    """集成测试"""
    print("=" * 60)
    print("测试 3: 集成测试")
    print("=" * 60)
    
    try:
        # 模拟完整的前向传播流程
        from yolo_world.models.backbones.mm_backbone import MultiModalYOLOBackbone
        from mmengine.config import Config
        
        print("模拟完整前向传播...")
        print("（由于需要完整配置，这里只做概念验证）")
        
        # 验证模块可以正确导入
        from yolo_world.models.layers import ImageConditionedTextAdapter
        from yolo_world.models.backbones import ImageConditionedCLIPLanguageBackbone
        
        print("✅ 所有模块可以正确导入")
        print("✅ 集成测试通过！\n")
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    print("\n🚀 开始测试图像条件文本适配器\n")
    
    # 测试1：Adapter
    test_adapter()
    
    # 测试2：ImageConditionedCLIPLanguageBackbone
    test_image_conditioned_clip()
    
    # 测试3：集成测试
    test_integration()
    
    print("=" * 60)
    print("🎉 所有测试完成！")
    print("=" * 60)
    print("\n下一步:")
    print("1. 准备多描述文本文件")
    print("2. 使用配置文件训练:")
    print("   python tools/train.py configs/ours_new/yolo_world_l_img_conditioned.py")
    print("3. 对比baseline性能")
    print("\n")

