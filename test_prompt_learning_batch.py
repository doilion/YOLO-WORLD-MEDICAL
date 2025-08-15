#!/usr/bin/env python
"""
Comprehensive testing script for Prompt Learning implementation
Tests maximum batch size and training effectiveness
"""

import torch
import os
import sys
import subprocess
import time
import json
from pathlib import Path

def test_batch_size_single_gpu():
    """Test maximum batch size on single GPU"""
    print("=" * 70)
    print("测试1: 单GPU最大Batch Size测试")
    print("=" * 70)
    
    batch_sizes = [1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32]
    config_path = "configs/ours/yolo_world_l_with_qwen_0.5b_prompt_learning.py"
    
    max_successful = 0
    results = []
    
    for batch_size in batch_sizes:
        print(f"\n测试 batch_size={batch_size}...")
        
        # 构建命令
        cmd = [
            "python", "tools/train.py",
            "--config", config_path,
            "--work-dir", f"work_dir/test_batch_{batch_size}",
            "--cfg-options",
            f"train_dataloader.batch_size={batch_size}",
            "train_cfg.max_epochs=1",
            "train_cfg.val_interval=100",
            "default_hooks.logger.interval=10",
            "--amp"
        ]
        
        # 设置环境变量
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "2"
        
        try:
            # 运行训练（限时2分钟）
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                text=True
            )
            
            # 等待进程或超时
            stdout, stderr = process.communicate(timeout=120)
            
            # 检查是否OOM
            if "CUDA out of memory" in stderr or "CUDA out of memory" in stdout:
                print(f"✗ Batch size {batch_size} - OOM错误")
                results.append((batch_size, "OOM"))
                break
            else:
                print(f"✓ Batch size {batch_size} - 成功")
                max_successful = batch_size
                results.append((batch_size, "Success"))
                
                # 提取显存使用信息
                if "memory" in stdout.lower():
                    memory_lines = [line for line in stdout.split('\n') if 'memory' in line.lower()]
                    if memory_lines:
                        print(f"  显存信息: {memory_lines[-1]}")
                
        except subprocess.TimeoutExpired:
            process.kill()
            print(f"✓ Batch size {batch_size} - 运行正常（超时停止）")
            max_successful = batch_size
            results.append((batch_size, "Success"))
        except Exception as e:
            print(f"✗ Batch size {batch_size} - 错误: {e}")
            results.append((batch_size, f"Error: {e}"))
            break
    
    print(f"\n单GPU最大可用batch size: {max_successful}")
    return max_successful, results


def test_batch_size_multi_gpu():
    """Test maximum batch size on multiple GPUs"""
    print("\n" + "=" * 70)
    print("测试2: 双GPU最大Batch Size测试")
    print("=" * 70)
    
    batch_sizes = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40]
    config_path = "configs/ours/yolo_world_l_with_qwen_0.5b_prompt_learning.py"
    
    max_successful = 0
    results = []
    
    for batch_size in batch_sizes:
        print(f"\n测试 batch_size={batch_size} (总计，每GPU={batch_size//2})...")
        
        # 构建命令
        cmd = [
            "./tools/dist_train.sh",
            config_path,
            "2",
            "--work-dir", f"work_dir/test_batch_multi_{batch_size}",
            "--cfg-options",
            f"train_dataloader.batch_size={batch_size//2}",  # Per GPU batch size
            "train_cfg.max_epochs=1",
            "train_cfg.val_interval=100",
            "default_hooks.logger.interval=10",
            "--amp"
        ]
        
        # 设置环境变量
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "2,3"
        
        try:
            # 运行训练（限时3分钟）
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                text=True
            )
            
            # 等待进程或超时
            stdout, stderr = process.communicate(timeout=180)
            
            # 检查是否OOM
            if "CUDA out of memory" in stderr or "CUDA out of memory" in stdout:
                print(f"✗ Batch size {batch_size} - OOM错误")
                results.append((batch_size, "OOM"))
                break
            else:
                print(f"✓ Batch size {batch_size} - 成功")
                max_successful = batch_size
                results.append((batch_size, "Success"))
                
        except subprocess.TimeoutExpired:
            process.kill()
            print(f"✓ Batch size {batch_size} - 运行正常（超时停止）")
            max_successful = batch_size
            results.append((batch_size, "Success"))
        except Exception as e:
            print(f"✗ Batch size {batch_size} - 错误: {e}")
            results.append((batch_size, f"Error: {e}"))
            break
    
    print(f"\n双GPU最大可用batch size: {max_successful}")
    return max_successful, results


def analyze_prompt_parameters():
    """Analyze trainable parameters in Prompt Learning"""
    print("\n" + "=" * 70)
    print("测试3: 参数效率分析")
    print("=" * 70)
    
    # Add the project to path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    
    try:
        from yolo_world.models.backbones.mm_backbone import QwenPromptLearningBackbone
        
        # Create model
        model = QwenPromptLearningBackbone(
            model_name='Qwen/Qwen2-0.5B',
            embed_dims=512,
            prompt_length=10,
            prompt_init='random',
            prompt_dropout=0.1
        )
        
        # Count parameters
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        
        print(f"可训练参数: {trainable:,}")
        print(f"总参数: {total:,}")
        print(f"参数效率: {trainable/total*100:.4f}%")
        print(f"内存占用估算: ~{total * 4 / (1024**3):.2f} GB (FP32)")
        print(f"可训练参数内存: ~{trainable * 4 / (1024**2):.2f} MB (FP32)")
        
        # List trainable parameters
        print("\n可训练参数详情:")
        for name, param in model.named_parameters():
            if param.requires_grad:
                print(f"  {name}: {param.shape} -> {param.numel():,} params")
        
        return trainable, total
        
    except Exception as e:
        print(f"分析失败: {e}")
        return None, None


def run_training_test(batch_size, epochs=3):
    """Run actual training test with recommended batch size"""
    print("\n" + "=" * 70)
    print(f"测试4: 运行{epochs}轮训练测试 (batch_size={batch_size})")
    print("=" * 70)
    
    config_path = "configs/ours/yolo_world_l_with_qwen_0.5b_prompt_learning.py"
    work_dir = f"work_dir/prompt_learning_test_{batch_size}bs_{epochs}ep"
    
    # 构建命令
    cmd = [
        "./tools/dist_train.sh",
        config_path,
        "2",
        "--work-dir", work_dir,
        "--cfg-options",
        f"train_dataloader.batch_size={batch_size//2}",  # Per GPU
        f"train_cfg.max_epochs={epochs}",
        "train_cfg.val_interval=1",
        "default_hooks.logger.interval=50",
        "default_hooks.checkpoint.interval=1",
        "--amp"
    ]
    
    # 设置环境变量
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "2,3"
    
    print(f"开始训练...")
    print(f"工作目录: {work_dir}")
    print(f"命令: {' '.join(cmd)}")
    
    try:
        # 运行训练
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
            bufsize=1
        )
        
        # 实时输出并收集关键信息
        loss_values = []
        lr_values = []
        grad_norm_values = []
        
        for line in process.stdout:
            print(line, end='')
            
            # 提取loss
            if "loss:" in line:
                try:
                    loss = float(line.split("loss:")[1].split()[0])
                    loss_values.append(loss)
                except:
                    pass
            
            # 提取学习率
            if "lr:" in line:
                try:
                    lr = float(line.split("lr:")[1].split()[0])
                    lr_values.append(lr)
                except:
                    pass
            
            # 提取梯度范数
            if "grad_norm:" in line:
                try:
                    grad = line.split("grad_norm:")[1].split()[0]
                    if grad != "nan":
                        grad_norm_values.append(float(grad))
                except:
                    pass
        
        process.wait()
        
        # 分析结果
        print("\n" + "=" * 50)
        print("训练结果分析:")
        print("=" * 50)
        
        if loss_values:
            print(f"Loss趋势:")
            print(f"  初始: {loss_values[0]:.4f}")
            print(f"  最终: {loss_values[-1]:.4f}")
            print(f"  下降: {loss_values[0] - loss_values[-1]:.4f}")
            print(f"  下降比例: {(1 - loss_values[-1]/loss_values[0])*100:.2f}%")
        
        if lr_values:
            print(f"\n学习率:")
            print(f"  初始: {lr_values[0]:.6f}")
            print(f"  最终: {lr_values[-1]:.6f}")
        
        if grad_norm_values:
            print(f"\n梯度范数:")
            print(f"  平均: {sum(grad_norm_values)/len(grad_norm_values):.4f}")
            print(f"  最大: {max(grad_norm_values):.4f}")
            print(f"  最小: {min(grad_norm_values):.4f}")
        
        return loss_values, lr_values, grad_norm_values
        
    except Exception as e:
        print(f"训练失败: {e}")
        return None, None, None


def check_gpu_memory():
    """Check current GPU memory usage"""
    print("\n" + "=" * 70)
    print("GPU显存状态")
    print("=" * 70)
    
    cmd = ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", 
           "--format=csv,noheader,nounits"]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        lines = result.stdout.strip().split('\n')
        
        for line in lines:
            parts = line.split(', ')
            if len(parts) >= 5:
                idx, name, mem_used, mem_total, util = parts[:5]
                if idx in ['2', '3']:  # Only show GPUs 2 and 3
                    mem_percent = float(mem_used) / float(mem_total) * 100
                    print(f"GPU {idx} ({name}):")
                    print(f"  显存: {mem_used} MB / {mem_total} MB ({mem_percent:.1f}%)")
                    print(f"  使用率: {util}%")
    except Exception as e:
        print(f"无法获取GPU信息: {e}")


def main():
    """Main test function"""
    print("=" * 70)
    print("YOLO-World Prompt Learning 全面测试")
    print("=" * 70)
    print(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 0. 检查GPU状态
    check_gpu_memory()
    
    # 1. 参数效率分析
    trainable_params, total_params = analyze_prompt_parameters()
    
    # 2. 单GPU批量大小测试
    max_single_bs, single_results = test_batch_size_single_gpu()
    
    # 3. 双GPU批量大小测试
    max_multi_bs, multi_results = test_batch_size_multi_gpu()
    
    # 4. 选择合适的batch size进行训练测试
    # 使用双GPU最大batch size的80%作为安全值
    safe_batch_size = int(max_multi_bs * 0.8) if max_multi_bs > 0 else 16
    safe_batch_size = max(8, min(safe_batch_size, 24))  # 限制在8-24之间
    
    print(f"\n推荐使用batch size: {safe_batch_size}")
    
    # 5. 运行训练测试
    loss_values, lr_values, grad_norm_values = run_training_test(safe_batch_size, epochs=3)
    
    # 6. 最终报告
    print("\n" + "=" * 70)
    print("测试总结报告")
    print("=" * 70)
    print(f"1. 参数效率:")
    print(f"   - 可训练参数: {trainable_params:,}")
    print(f"   - 参数效率: {trainable_params/total_params*100:.4f}%")
    print(f"\n2. 批量大小:")
    print(f"   - 单GPU最大: {max_single_bs}")
    print(f"   - 双GPU最大: {max_multi_bs}")
    print(f"   - 推荐使用: {safe_batch_size}")
    print(f"\n3. 训练效果:")
    if loss_values:
        print(f"   - Loss下降: {(1 - loss_values[-1]/loss_values[0])*100:.2f}%")
        print(f"   - 收敛趋势: {'正常' if loss_values[-1] < loss_values[0] else '异常'}")
    
    # 保存测试结果
    results = {
        "test_time": time.strftime('%Y-%m-%d %H:%M:%S'),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "param_efficiency": f"{trainable_params/total_params*100:.4f}%",
        "max_single_gpu_bs": max_single_bs,
        "max_multi_gpu_bs": max_multi_bs,
        "recommended_bs": safe_batch_size,
        "single_gpu_results": single_results,
        "multi_gpu_results": multi_results,
        "training_test": {
            "batch_size": safe_batch_size,
            "epochs": 3,
            "initial_loss": loss_values[0] if loss_values else None,
            "final_loss": loss_values[-1] if loss_values else None,
            "loss_reduction": f"{(1 - loss_values[-1]/loss_values[0])*100:.2f}%" if loss_values else None
        }
    }
    
    with open("prompt_learning_test_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n测试结果已保存到: prompt_learning_test_results.json")
    print("=" * 70)
    print("测试完成！")


if __name__ == "__main__":
    main()