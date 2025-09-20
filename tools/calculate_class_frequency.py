#!/usr/bin/env python3
"""
计算数据集的真实类别频率统计

用于生成准确的类别分布数据，供长尾损失函数使用
"""

import json
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

def calculate_class_frequency(ann_file: str, output_file: str = None):
    """计算COCO格式数据集的类别频率
    
    Args:
        ann_file: COCO格式标注文件路径
        output_file: 输出JSON文件路径
    
    Returns:
        类别频率字典
    """
    print(f"📊 Loading annotation file: {ann_file}")
    
    with open(ann_file, 'r') as f:
        data = json.load(f)
    
    # 获取类别信息
    categories = {cat['id']: cat['name'] for cat in data['categories']}
    
    # 统计每个类别的实例数量
    class_freq = defaultdict(int)
    
    for ann in data['annotations']:
        cat_id = ann['category_id']
        cat_name = categories[cat_id]
        class_freq[cat_name] += 1
    
    # 转换为普通字典并排序
    class_freq = dict(sorted(class_freq.items(), key=lambda x: x[1], reverse=True))
    
    # 计算统计信息
    total_instances = sum(class_freq.values())
    num_classes = len(class_freq)
    max_freq = max(class_freq.values())
    min_freq = min(class_freq.values())
    
    print("\n📈 数据集统计:")
    print(f"  总实例数: {total_instances}")
    print(f"  类别数: {num_classes}")
    print(f"  最大频率: {max_freq}")
    print(f"  最小频率: {min_freq}")
    print(f"  不平衡比例: {max_freq/min_freq:.1f}:1")
    
    # 分组统计
    head_classes = []
    medium_classes = []
    tail_classes = []
    
    for class_name, freq in class_freq.items():
        ratio = freq / max_freq
        if ratio > 0.1:  # >10%
            head_classes.append(class_name)
        elif ratio > 0.01:  # 1%-10%
            medium_classes.append(class_name)
        else:  # <1%
            tail_classes.append(class_name)
    
    print(f"\n📊 类别分布:")
    print(f"  头部类别 (>10%): {len(head_classes)} 个")
    print(f"  中等类别 (1%-10%): {len(medium_classes)} 个")
    print(f"  长尾类别 (<1%): {len(tail_classes)} 个")
    
    # 打印详细分布
    print(f"\n📋 详细频率分布:")
    print("-" * 60)
    print(f"{'类别名称':<40} {'频率':<10} {'比例':<10}")
    print("-" * 60)
    
    for class_name, freq in class_freq.items():
        ratio = freq / max_freq * 100
        print(f"{class_name:<40} {freq:<10} {ratio:>6.2f}%")
    
    # 识别医学关键类别
    print(f"\n⚠️  恶性肿瘤类别统计:")
    malignant_keywords = ['malignant', 'cancer', 'carcinoma', 'scc', 'adenocarcinoma', 'hguc', 'hsil']
    for class_name, freq in class_freq.items():
        if any(keyword in class_name.lower() for keyword in malignant_keywords):
            ratio = freq / max_freq * 100
            print(f"  {class_name}: {freq} ({ratio:.2f}%)")
    
    # 保存到文件
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(class_freq, f, ensure_ascii=False, indent=2)
        print(f"\n✅ 频率统计已保存到: {output_file}")
    
    return class_freq

def generate_loss_config(class_freq: dict, output_file: str = None):
    """基于真实频率生成损失函数配置建议
    
    Args:
        class_freq: 类别频率字典
        output_file: 输出配置文件路径
    """
    max_freq = max(class_freq.values())
    min_freq = min(class_freq.values())
    imbalance_ratio = max_freq / min_freq
    
    # 根据不平衡程度推荐参数
    if imbalance_ratio > 100:
        beta = 0.9999
        cb_weight = 1.0
        eql_weight = 0.7
        medical_weight = 0.3
        recommendation = "严重不平衡，推荐使用完整的长尾损失"
    elif imbalance_ratio > 10:
        beta = 0.999
        cb_weight = 1.0
        eql_weight = 0.5
        medical_weight = 0.2
        recommendation = "中等不平衡，推荐使用CB-Focal Loss为主"
    else:
        beta = 0.99
        cb_weight = 1.0
        eql_weight = 0.3
        medical_weight = 0.1
        recommendation = "轻微不平衡，可以使用标准Focal Loss"
    
    config = {
        "loss_type": "MedicalLongTailLoss",
        "parameters": {
            "alpha": 0.25,
            "gamma": 2.0,
            "beta": beta,
            "cb_focal_weight": cb_weight,
            "eql_weight": eql_weight,
            "medical_priority_weight": medical_weight,
            "use_sigmoid": True,
            "reduction": "none",
            "loss_weight": 0.5,
            "use_class_freq": True,
            "freq_file": str(Path(output_file).parent / "class_frequency.json") if output_file else None
        },
        "analysis": {
            "imbalance_ratio": f"{imbalance_ratio:.1f}:1",
            "recommendation": recommendation,
            "num_tail_classes": sum(1 for freq in class_freq.values() if freq / max_freq < 0.01)
        }
    }
    
    if output_file:
        config_file = Path(output_file).parent / "loss_config_recommendation.json"
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        print(f"\n💡 损失函数配置建议已保存到: {config_file}")
    
    print(f"\n🔧 推荐的损失函数配置:")
    print(f"  Beta: {beta}")
    print(f"  CB-Focal权重: {cb_weight}")
    print(f"  EQL权重: {eql_weight}")
    print(f"  医学权重: {medical_weight}")
    print(f"  建议: {recommendation}")
    
    return config

def main():
    parser = argparse.ArgumentParser(description='计算数据集类别频率')
    parser.add_argument('--ann-file', type=str, required=True,
                       help='COCO格式标注文件路径')
    parser.add_argument('--output', type=str, default='class_frequency.json',
                       help='输出频率统计文件路径')
    parser.add_argument('--generate-config', action='store_true',
                       help='生成损失函数配置建议')
    
    args = parser.parse_args()
    
    # 计算频率
    class_freq = calculate_class_frequency(args.ann_file, args.output)
    
    # 生成配置建议
    if args.generate_config:
        generate_loss_config(class_freq, args.output)
    
    print("\n✅ 分析完成！")
    print("\n使用方法:")
    print("1. 在配置文件中添加频率文件路径:")
    print(f"   freq_file='{args.output}'")
    print("2. 或在损失函数中直接指定:")
    print("   loss_cls=dict(")
    print("       type='MedicalLongTailLoss',")
    print(f"       freq_file='{args.output}',")
    print("       ...)")

if __name__ == '__main__':
    main()