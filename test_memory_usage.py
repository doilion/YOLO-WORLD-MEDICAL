"""
测试Prompt Learning的显存使用情况
"""
import torch
import sys
import os
import gc

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from yolo_world.models.backbones.mm_backbone import QwenPromptLearningBackbone, QwenLanguageBackbone

def get_gpu_memory():
    """获取当前GPU显存使用情况"""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**3  # GB
    return 0

def test_memory_comparison():
    """比较原始Qwen和Prompt Learning的显存使用"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 测试参数
    batch_sizes = [1, 2, 4, 8, 16, 20]
    num_classes = 25
    
    # 生成测试类名
    test_classes_template = [
        "normal", "ascus", "asch", "lsil", "hsil_scc_omn",
        "dysbacteriosis_herpes_act", "ec", "Serous effusion-Diseased cells",
        "Serous effusion-Ovarian cancer", "Thyroid gland-Suspicious for Malignancy",
        "Thyroid gland-Malignant tumour", "Urine-SHGUC", "respiratory tract-Diseased cells",
        "agc_adenocarcinoma_em", "vaginalis", "monilia", "Serous effusion-Breast cancer",
        "Serous effusion-adenocarcinoma", "Thyroid gland-Papillary cancer", "Urine-AUC",
        "Urine-HGUC", "respiratory tract-Small cell carcinoma", 
        "respiratory tract-Squamous cell cinoma", "respiratory tract-adenocarcinoma",
        "respiratory tract-Suspicious for Malignancy"
    ][:num_classes]
    
    print("=" * 60)
    print("显存使用对比测试")
    print("=" * 60)
    
    # 测试原始QwenLanguageBackbone
    print("\n1. 测试原始QwenLanguageBackbone:")
    print("-" * 40)
    
    model_orig = QwenLanguageBackbone(
        model_name='Qwen/Qwen2-0.5B',
        embed_dims=512,
        frozen_modules=['all'],
        aggregation_method='mean',
        max_length=512
    ).to(device)
    model_orig.eval()
    
    for batch_size in batch_sizes:
        torch.cuda.empty_cache()
        gc.collect()
        
        mem_before = get_gpu_memory()
        
        try:
            test_input = [test_classes_template for _ in range(batch_size)]
            with torch.no_grad():
                output = model_orig(test_input)
            
            mem_after = get_gpu_memory()
            mem_used = mem_after - mem_before
            
            print(f"Batch size {batch_size:2d}: {mem_used:.2f} GB (Total: {mem_after:.2f} GB)")
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"Batch size {batch_size:2d}: OOM")
                torch.cuda.empty_cache()
                break
            else:
                raise e
    
    del model_orig
    torch.cuda.empty_cache()
    gc.collect()
    
    # 测试QwenPromptLearningBackbone
    print("\n2. 测试QwenPromptLearningBackbone (优化后):")
    print("-" * 40)
    
    model_prompt = QwenPromptLearningBackbone(
        model_name='Qwen/Qwen2-0.5B',
        embed_dims=512,
        prompt_length=10,
        prompt_init='random',
        prompt_dropout=0.1,
        use_descriptive_text=False,  # 使用类名，与原始版本一致
        frozen_modules=['all'],
        aggregation_method='mean',
        max_length=512
    ).to(device)
    model_prompt.eval()
    
    for batch_size in batch_sizes:
        torch.cuda.empty_cache()
        gc.collect()
        
        mem_before = get_gpu_memory()
        
        try:
            test_input = [test_classes_template for _ in range(batch_size)]
            with torch.no_grad():
                output = model_prompt(test_input)
            
            mem_after = get_gpu_memory()
            mem_used = mem_after - mem_before
            
            print(f"Batch size {batch_size:2d}: {mem_used:.2f} GB (Total: {mem_after:.2f} GB)")
            
            # 验证输出形状
            assert output.shape == (batch_size, num_classes, 512), f"输出形状错误: {output.shape}"
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"Batch size {batch_size:2d}: OOM")
                torch.cuda.empty_cache()
                break
            else:
                raise e
    
    # 统计可训练参数
    print("\n3. 参数统计:")
    print("-" * 40)
    trainable_params = sum(p.numel() for p in model_prompt.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model_prompt.parameters())
    print(f"可训练参数: {trainable_params:,}")
    print(f"总参数: {total_params:,}")
    print(f"参数效率: {trainable_params/total_params*100:.4f}%")
    
    print("\n测试完成！")

if __name__ == "__main__":
    test_memory_comparison()