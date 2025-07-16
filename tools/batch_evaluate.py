#!/usr/bin/env python3
"""
批量评估脚本
支持多个数据集类别和两种评估模式的批量评估
    脚本还没完善好 目前还是存在着运行的时候的bug
"""

import os
import subprocess
import json
import time
from datetime import datetime
import argparse
import sys

# 数据集类别定义
DATASET_TYPES = ['urine', 'thyroid', 'serousy', 'respiratory'] # ['all', 'urine', 'thyroid', 'serous', 'respiratory', 'tct']

# 每个数据集的负样本类别映射
NEGATIVE_CLASSES = {
    # 'all': 'normal',
    'urine': 'Urine-NILM',
    'thyroid': 'Thyroid gland-Negative samples',
    'serous': 'Serous effusion-Negative samples',
    'serousy': 'Serous effusion-Negative samples',
    'respiratory': 'respiratory tract-Negative samples',
    # 'tct': 'normal'
}

# 配置文件映射
CONFIG_FILES = {
    'yolo_world_l': '/root/code/YOLO-World/configs/ours_test/yolo_world_l.py',
    'yolo_world_l_with_text': '/root/code/YOLO-World/configs/ours_test/yolo_world_l_with_text.py',
    'yolo_world_l_with_text_tbs': '/root/code/YOLO-World/configs/ours_test/yolo_world_l_with_text_tbs.py',
    'yolo_world_l_with_tbs': '/root/code/YOLO-World/configs/ours_test/yolo_world_l_with_tbs.py'
}

# 检查点文件路径
CHECKPOINT_PATH = '/root/code/YOLO-World/work_dir/yolo_world_l_tbs/epoch_35.pth'

def modify_config_for_dataset(config_path, dataset_type, use_exclude_evaluator=False):
    """修改配置文件以适应指定的数据集类型和评估器"""
    
    # 读取配置文件
    with open(config_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 修改数据集类型
    content = content.replace(f"name = 'all'", f"name = '{dataset_type}'")
    content = content.replace(f"name = 'urine'", f"name = '{dataset_type}'")
    content = content.replace(f"name = 'thyroid'", f"name = '{dataset_type}'")
    content = content.replace(f"name = 'serous'", f"name = '{dataset_type}'")
    content = content.replace(f"name = 'serousy'", f"name = '{dataset_type}'")
    content = content.replace(f"name = 'respiratory'", f"name = '{dataset_type}'")
    content = content.replace(f"name = 'tct'", f"name = '{dataset_type}'")
    
    # 根据数据集类型设置数据路径
    dataset_path_map = {
        # 'all': '/root/datasets/all_5',
        'urine': '/root/datasets/Urine',
        'thyroid': '/root/datasets/Thyroid',
        'serous': '/root/datasets/Serous',
        'serousy': '/root/datasets/Serous',
        'respiratory': '/root/datasets/respiratory',
        # 'tct': '/root/datasets/TCT'
    }
    
    # 修改数据集路径
    target_path = dataset_path_map[dataset_type]
    for ds_type, ds_path in dataset_path_map.items():
        content = content.replace(f"data_root = '{ds_path}'", f"data_root = '{target_path}'")
    
    # 修改评估器类型
    if use_exclude_evaluator:
        # 启用排除类别评估器，并设置对应的负样本类别
        negative_class = NEGATIVE_CLASSES.get(dataset_type, 'normal')
        
        # 注释掉标准评估器
        content = content.replace(
            "val_evaluator = dict(\n    _delete_=True,\n    type='mmdet.CocoMetric',",
            "# val_evaluator = dict(\n#     _delete_=True,\n#     type='mmdet.CocoMetric',"
        )
        
        # 启用排除类别评估器
        content = content.replace(
            "# val_evaluator = dict(\n#     _delete_=True,\n#     type='yolo_world.evaluation.ExcludeClassCocoMetric',",
            "val_evaluator = dict(\n    _delete_=True,\n    type='yolo_world.evaluation.ExcludeClassCocoMetric',"
        )
        
        # 更新排除的类别ID
        import re
        exclude_pattern = r"exclude_class_id='[^']*'"
        content = re.sub(exclude_pattern, f"exclude_class_id='{negative_class}'", content)
        
    else:
        # 使用标准评估器
        content = content.replace(
            "val_evaluator = dict(\n    _delete_=True,\n    type='yolo_world.evaluation.ExcludeClassCocoMetric',",
            "# val_evaluator = dict(\n#     _delete_=True,\n#     type='yolo_world.evaluation.ExcludeClassCocoMetric',"
        )
        content = content.replace(
            "# val_evaluator = dict(\n#     _delete_=True,\n#     type='mmdet.CocoMetric',",
            "val_evaluator = dict(\n    _delete_=True,\n    type='mmdet.CocoMetric',"
        )
    
    # 保存修改后的配置文件
    with open(config_path, 'w', encoding='utf-8') as f:
        f.write(content)

def run_evaluation(config_path, checkpoint_path, gpu_count=1):
    """运行评估"""
    
    if gpu_count > 1:
        cmd = f"./tools/dist_test.sh {config_path} {checkpoint_path} {gpu_count}"
    else:
        cmd = f"python tools/test.py {config_path} {checkpoint_path}"
    
    print(f"Running: {cmd}")
    
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=3600)
        return result.returncode == 0, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        print("Evaluation timed out (1 hour)")
        return False, "", "Timeout"

def extract_ap_from_output(output):
    """从输出中提取AP值"""
    ap_values = {}
    
    lines = output.split('\n')
    for line in lines:
        if 'Average Precision' in line and 'IoU=0.50:0.95' in line and 'area=   all' in line:
            parts = line.split('=')
            if len(parts) >= 2:
                try:
                    ap_value = float(parts[-1].strip())
                    ap_values['AP_0.5:0.95'] = ap_value
                except:
                    pass
        elif 'Average Precision' in line and 'IoU=0.50' in line and 'area=   all' in line:
            parts = line.split('=')
            if len(parts) >= 2:
                try:
                    ap_value = float(parts[-1].strip())
                    ap_values['AP_0.5'] = ap_value
                except:
                    pass
    
    return ap_values

def main():
    parser = argparse.ArgumentParser(description='批量评估脚本')
    parser.add_argument('--config', type=str, default='yolo_world_l', 
                       choices=CONFIG_FILES.keys(), help='配置文件类型')
    parser.add_argument('--datasets', type=str, nargs='+', default=DATASET_TYPES,
                       choices=DATASET_TYPES, help='要评估的数据集类型')
    parser.add_argument('--checkpoint', type=str, default=CHECKPOINT_PATH,
                       help='检查点文件路径')
    parser.add_argument('--gpu-count', type=int, default=1,
                       help='GPU数量')
    parser.add_argument('--output-log', type=str, default='evaluation_results.json',
                       help='结果保存文件')
    
    args = parser.parse_args()
    
    # 检查配置文件和检查点文件是否存在
    config_path = CONFIG_FILES[args.config]
    if not os.path.exists(config_path):
        print(f"配置文件不存在: {config_path}")
        sys.exit(1)
    
    if not os.path.exists(args.checkpoint):
        print(f"检查点文件不存在: {args.checkpoint}")
        sys.exit(1)
    
    # 结果存储
    results = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'config': args.config,
        'checkpoint': args.checkpoint,
        'evaluations': {}
    }
    
    # 备份原始配置文件
    backup_path = config_path + '.backup'
    subprocess.run(f"cp {config_path} {backup_path}", shell=True)
    
    try:
        # 对每个数据集类型进行评估
        for dataset_type in args.datasets:
            print(f"\n{'='*60}")
            print(f"开始评估数据集: {dataset_type}")
            print(f"{'='*60}")
            
            results['evaluations'][dataset_type] = {}
            
            # 两种评估模式
            for use_exclude in [False, True]:
                eval_mode = 'exclude' if use_exclude else 'standard'
                negative_class = NEGATIVE_CLASSES.get(dataset_type, 'normal')
                print(f"\n--- 评估模式: {eval_mode} ---")
                if use_exclude:
                    print(f"排除类别: {negative_class}")
                
                # 修改配置文件
                modify_config_for_dataset(config_path, dataset_type, use_exclude)
                
                # 运行评估
                success, stdout, stderr = run_evaluation(config_path, args.checkpoint, args.gpu_count)
                
                if success:
                    # 提取AP值
                    ap_values = extract_ap_from_output(stdout)
                    results['evaluations'][dataset_type][eval_mode] = {
                        'success': True,
                        'ap_values': ap_values,
                        'negative_class': negative_class if use_exclude else None,
                        'stdout': stdout[-2000:],  # 保存最后2000个字符
                        'stderr': stderr[-1000:] if stderr else ""
                    }
                    
                    print(f"✓ 评估成功")
                    for metric, value in ap_values.items():
                        print(f"  {metric}: {value:.3f}")
                else:
                    results['evaluations'][dataset_type][eval_mode] = {
                        'success': False,
                        'error': stderr,
                        'stdout': stdout[-2000:] if stdout else ""
                    }
                    print(f"✗ 评估失败: {stderr}")
                
                # 等待一下避免资源冲突
                time.sleep(2)
        
        # 保存结果
        with open(args.output_log, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # 打印总结
        print(f"\n{'='*60}")
        print("评估总结")
        print(f"{'='*60}")
        
        for dataset_type in args.datasets:
            print(f"\n数据集: {dataset_type}")
            negative_class = NEGATIVE_CLASSES.get(dataset_type, 'normal')
            for eval_mode in ['standard', 'exclude']:
                if eval_mode in results['evaluations'][dataset_type]:
                    eval_result = results['evaluations'][dataset_type][eval_mode]
                    if eval_result['success']:
                        ap_values = eval_result['ap_values']
                        ap_str = ', '.join([f"{k}: {v:.3f}" for k, v in ap_values.items()])
                        if eval_mode == 'exclude':
                            print(f"  {eval_mode} (排除 {negative_class}): {ap_str}")
                        else:
                            print(f"  {eval_mode}: {ap_str}")
                    else:
                        print(f"  {eval_mode}: 失败")
        
        print(f"\n结果已保存到: {args.output_log}")
        
    finally:
        # 恢复原始配置文件
        subprocess.run(f"cp {backup_path} {config_path}", shell=True)
        subprocess.run(f"rm {backup_path}", shell=True)

if __name__ == '__main__':
    main()