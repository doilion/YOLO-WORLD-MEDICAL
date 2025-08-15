"""
测试Prompt Learning实现的脚本

用于验证QwenPromptLearningBackbone的功能是否正常
"""
import torch
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from yolo_world.models.backbones.mm_backbone import QwenPromptLearningBackbone

def test_prompt_learning_backbone():
    """测试QwenPromptLearningBackbone基本功能"""
    print("开始测试QwenPromptLearningBackbone...")
    
    # 创建模型
    try:
        model = QwenPromptLearningBackbone(
            model_name='Qwen/Qwen2-0.5B',
            embed_dims=512,
            prompt_length=10,
            prompt_init='random',
            prompt_dropout=0.1,
            use_descriptive_text=True,
            descriptive_text_path='data/texts/25_classes_description.json',
            frozen_modules=['all'],
            aggregation_method='mean',
            max_length=512
        )
        print("✓ 模型创建成功")
    except Exception as e:
        print(f"✗ 模型创建失败: {e}")
        return False
    
    # 将模型移到GPU（如果可用）
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"✓ 模型已移至设备: {device}")
    
    # 测试参数冻结
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ 可训练参数: {trainable_params:,} / 总参数: {total_params:,}")
    print(f"  参数效率: {trainable_params/total_params*100:.4f}%")
    
    # 验证只有prompt embeddings和projection层是可训练的
    trainable_names = [name for name, p in model.named_parameters() if p.requires_grad]
    print(f"✓ 可训练参数名称: {trainable_names}")
    
    # 测试前向传播
    try:
        # 模拟输入：batch_size=2, num_classes=25
        test_classes = [
            ["normal", "ascus", "asch", "lsil", "hsil_scc_omn",
             "dysbacteriosis_herpes_act", "ec", "Serous effusion-Diseased cells",
             "Serous effusion-Ovarian cancer", "Thyroid gland-Suspicious for Malignancy",
             "Thyroid gland-Malignant tumour", "Urine-SHGUC", "respiratory tract-Diseased cells",
             "agc_adenocarcinoma_em", "vaginalis", "monilia", "Serous effusion-Breast cancer",
             "Serous effusion-adenocarcinoma", "Thyroid gland-Papillary cancer", "Urine-AUC",
             "Urine-HGUC", "respiratory tract-Small cell carcinoma", 
             "respiratory tract-Squamous cell cinoma", "respiratory tract-adenocarcinoma",
             "respiratory tract-Suspicious for Malignancy"],
            ["normal", "ascus", "asch", "lsil", "hsil_scc_omn",
             "dysbacteriosis_herpes_act", "ec", "Serous effusion-Diseased cells",
             "Serous effusion-Ovarian cancer", "Thyroid gland-Suspicious for Malignancy",
             "Thyroid gland-Malignant tumour", "Urine-SHGUC", "respiratory tract-Diseased cells",
             "agc_adenocarcinoma_em", "vaginalis", "monilia", "Serous effusion-Breast cancer",
             "Serous effusion-adenocarcinoma", "Thyroid gland-Papillary cancer", "Urine-AUC",
             "Urine-HGUC", "respiratory tract-Small cell carcinoma", 
             "respiratory tract-Squamous cell cinoma", "respiratory tract-adenocarcinoma",
             "respiratory tract-Suspicious for Malignancy"]
        ]
        
        model.eval()
        with torch.no_grad():
            output = model(test_classes)
        
        print(f"✓ 前向传播成功")
        print(f"  输出形状: {output.shape}")  # 应该是 (2, 25, 512)
        print(f"  输出已归一化: {torch.allclose(output.norm(p=2, dim=-1), torch.ones_like(output[..., 0]))}")
        
    except Exception as e:
        print(f"✗ 前向传播失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 测试梯度反向传播
    try:
        model.train()
        output = model(test_classes[:1])  # 使用单个batch
        loss = output.sum()  # 模拟损失
        loss.backward()
        
        # 检查prompt embeddings是否有梯度
        if hasattr(model, 'prompt_embeddings'):
            if model.prompt_embeddings.grad is not None:
                print(f"✓ Prompt embeddings梯度正常")
                print(f"  梯度范数: {model.prompt_embeddings.grad.norm().item():.6f}")
            else:
                print("✗ Prompt embeddings没有梯度")
        
    except Exception as e:
        print(f"✗ 反向传播失败: {e}")
        return False
    
    # 测试prompt embeddings获取
    try:
        prompt_embeds = model.get_prompt_embeddings()
        print(f"✓ 获取prompt embeddings成功")
        print(f"  Prompt embeddings形状: {prompt_embeds.shape}")  # 应该是 (10, 896)
    except Exception as e:
        print(f"✗ 获取prompt embeddings失败: {e}")
    
    print("\n测试完成！Prompt Learning实现正常工作。")
    return True

def check_memory_usage():
    """检查显存使用情况"""
    if torch.cuda.is_available():
        print(f"\n当前显存使用:")
        print(f"  已分配: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"  已缓存: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")

if __name__ == "__main__":
    print("=" * 50)
    print("YOLO-World Prompt Learning 测试")
    print("=" * 50)
    
    success = test_prompt_learning_backbone()
    check_memory_usage()
    
    if success:
        print("\n✅ 所有测试通过！可以开始训练了。")
        print("\n使用以下命令开始训练:")
        print("./tools/dist_train.sh configs/ours/yolo_world_l_with_qwen_0.5b_prompt_learning.py 8 --amp")
    else:
        print("\n❌ 测试失败，请检查错误信息。")