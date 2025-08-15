#!/usr/bin/env python
"""
Quick batch size test for Prompt Learning
Tests maximum batch size without full training
"""

import torch
import os
import sys
import gc
import time

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_model_batch_size():
    """Test batch sizes directly with the model"""
    print("=" * 70)
    print("Quick Batch Size Test for Prompt Learning")
    print("=" * 70)
    
    # Import model
    from yolo_world.models.backbones.mm_backbone import QwenPromptLearningBackbone
    
    # Test configurations
    batch_sizes_to_test = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40]
    num_classes = 24  # Medical cell classes
    
    # Set device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # Create model
    print("\n创建模型...")
    model = QwenPromptLearningBackbone(
        model_name='Qwen/Qwen2-0.5B',
        embed_dims=512,
        prompt_length=10,
        prompt_init='random',
        prompt_dropout=0.1
    )
    model = model.to(device)
    model.train()
    
    # Count parameters
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\n模型参数:")
    print(f"  可训练: {trainable:,}")
    print(f"  总参数: {total:,}")
    print(f"  参数效率: {trainable/total*100:.4f}%")
    
    # Test batch sizes
    max_successful = 0
    print("\n测试不同batch size:")
    print("-" * 50)
    
    for batch_size in batch_sizes_to_test:
        try:
            # Clear cache
            torch.cuda.empty_cache()
            gc.collect()
            
            # Create dummy input
            # Simulate text input for batch_size samples, each with num_classes
            dummy_text = [[f"class_{i}" for i in range(num_classes)] for _ in range(batch_size)]
            
            print(f"\nBatch size {batch_size}:")
            print(f"  输入形状: {batch_size} samples × {num_classes} classes")
            
            # Forward pass
            start_time = time.time()
            with torch.cuda.amp.autocast():  # Use mixed precision
                output = model(dummy_text)
            
            # Check output shape
            assert output.shape == (batch_size, num_classes, 512), f"Unexpected output shape: {output.shape}"
            
            # Backward pass (simulate training)
            loss = output.mean()
            loss.backward()
            
            elapsed = time.time() - start_time
            
            # Get memory usage
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated(device) / (1024**3)  # GB
                reserved = torch.cuda.memory_reserved(device) / (1024**3)  # GB
                print(f"  ✓ 成功!")
                print(f"  时间: {elapsed:.3f}s")
                print(f"  显存分配: {allocated:.2f} GB")
                print(f"  显存预留: {reserved:.2f} GB")
            else:
                print(f"  ✓ 成功! (CPU模式)")
            
            max_successful = batch_size
            
            # Clear gradients
            model.zero_grad()
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"  ✗ OOM错误")
                print(f"  最大可用batch size: {max_successful}")
                break
            else:
                print(f"  ✗ 错误: {e}")
                break
        except Exception as e:
            print(f"  ✗ 错误: {e}")
            break
    
    print("\n" + "=" * 70)
    print(f"测试结果:")
    print(f"  最大batch size: {max_successful}")
    print(f"  推荐batch size: {int(max_successful * 0.8)}")
    print("=" * 70)
    
    return max_successful


def compare_with_base_qwen():
    """Compare memory usage with base Qwen model"""
    print("\n" + "=" * 70)
    print("对比测试: Prompt Learning vs 基础Qwen")
    print("=" * 70)
    
    from yolo_world.models.backbones.mm_backbone import QwenPromptLearningBackbone, QwenLanguageBackbone
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    batch_size = 8
    num_classes = 24
    
    # Test Prompt Learning
    print("\n1. Prompt Learning模型:")
    torch.cuda.empty_cache()
    gc.collect()
    
    model_prompt = QwenPromptLearningBackbone(
        model_name='Qwen/Qwen2-0.5B',
        embed_dims=512,
        prompt_length=10
    ).to(device)
    
    dummy_text = [[f"class_{i}" for i in range(num_classes)] for _ in range(batch_size)]
    
    # Measure memory before
    mem_before = torch.cuda.memory_allocated(device) / (1024**3) if torch.cuda.is_available() else 0
    
    # Forward pass
    with torch.cuda.amp.autocast():
        output = model_prompt(dummy_text)
    
    # Measure memory after
    mem_after = torch.cuda.memory_allocated(device) / (1024**3) if torch.cuda.is_available() else 0
    
    print(f"  可训练参数: {sum(p.numel() for p in model_prompt.parameters() if p.requires_grad):,}")
    print(f"  显存使用: {mem_after:.2f} GB")
    print(f"  前向传播增加: {(mem_after - mem_before):.2f} GB")
    
    del model_prompt
    torch.cuda.empty_cache()
    gc.collect()
    
    # Test base Qwen
    print("\n2. 基础Qwen模型:")
    
    model_base = QwenLanguageBackbone(
        model_name='Qwen/Qwen2-0.5B',
        embed_dims=512,
        frozen_modules=[]  # Train all
    ).to(device)
    
    # Measure memory before
    mem_before = torch.cuda.memory_allocated(device) / (1024**3) if torch.cuda.is_available() else 0
    
    # Forward pass
    with torch.cuda.amp.autocast():
        output = model_base(dummy_text)
    
    # Measure memory after
    mem_after = torch.cuda.memory_allocated(device) / (1024**3) if torch.cuda.is_available() else 0
    
    print(f"  可训练参数: {sum(p.numel() for p in model_base.parameters() if p.requires_grad):,}")
    print(f"  显存使用: {mem_after:.2f} GB")
    print(f"  前向传播增加: {(mem_after - mem_before):.2f} GB")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    # 设置环境变量
    os.environ["CUDA_VISIBLE_DEVICES"] = "2"
    
    # Run tests
    max_batch_size = test_model_batch_size()
    compare_with_base_qwen()
    
    print("\n快速测试完成！")