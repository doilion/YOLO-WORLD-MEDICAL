"""
测试Prompt Learning的最大batch size
"""
import torch
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_max_batch_size():
    """测试最大可用的batch size"""
    
    # 设置环境变量
    os.environ['CUDA_VISIBLE_DEVICES'] = '2,3'
    
    print("=" * 60)
    print("测试Prompt Learning最大Batch Size")
    print("=" * 60)
    
    # 测试不同的batch size
    batch_sizes_to_test = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32]
    
    for batch_size in batch_sizes_to_test:
        print(f"\n测试 batch_size={batch_size}...")
        
        # 修改配置文件
        config_path = "configs/ours/yolo_world_l_with_qwen_0.5b_prompt_learning.py"
        
        # 读取配置文件
        with open(config_path, 'r') as f:
            content = f.read()
        
        # 替换batch_size
        import re
        new_content = re.sub(
            r'train_batch_size_per_gpu = \d+',
            f'train_batch_size_per_gpu = {batch_size}',
            content
        )
        
        # 写回配置文件
        with open(config_path, 'w') as f:
            f.write(new_content)
        
        # 运行测试命令（只跑10个iteration）
        cmd = f"""
        source /home/25_liwenjie/anaconda3/bin/activate yolo-world && \
        CUDA_VISIBLE_DEVICES=2 python tools/train.py \
        --config {config_path} \
        --work-dir work_dir/test_batch_size_{batch_size} \
        --cfg-options train_cfg.max_iters=10 \
        --amp 2>&1 | grep -E "(memory:|OOM|loss:)" | head -20
        """
        
        result = os.system(cmd)
        
        if result != 0:
            print(f"✗ Batch size {batch_size} 失败（可能OOM）")
            print(f"最大可用batch size: {batch_size - (4 if batch_size > 4 else 1)}")
            break
        else:
            print(f"✓ Batch size {batch_size} 成功")
            
            # 检查显存使用
            os.system("nvidia-smi --id=2 --query-gpu=memory.used --format=csv,noheader,nounits | tail -1")
    
    print("\n测试完成！")

if __name__ == "__main__":
    test_max_batch_size()