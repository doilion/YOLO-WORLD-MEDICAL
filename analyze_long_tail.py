#!/usr/bin/env python3
"""
分析医学细胞数据集的长尾分布情况
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def analyze_long_tail_distribution():
    """分析长尾分布的详细情况"""

    # 读取类别频率数据
    with open('data/class_frequency_train.json', 'r') as f:
        class_freq = json.load(f)

    # 按频率排序
    sorted_classes = sorted(class_freq.items(), key=lambda x: x[1], reverse=True)
    class_names = [item[0] for item in sorted_classes]
    frequencies = [item[1] for item in sorted_classes]

    print("=" * 80)
    print("医学细胞数据集长尾分布分析报告")
    print("=" * 80)

    # 1. 基本统计信息
    total_samples = sum(frequencies)
    num_classes = len(frequencies)
    mean_freq = np.mean(frequencies)
    median_freq = np.median(frequencies)
    std_freq = np.std(frequencies)

    print(f"\n📊 基本统计信息:")
    print(f"总样本数: {total_samples:,}")
    print(f"类别数量: {num_classes}")
    print(f"平均频率: {mean_freq:.1f}")
    print(f"中位频率: {median_freq:.1f}")
    print(f"标准差: {std_freq:.1f}")

    # 2. 不平衡程度指标
    max_freq = max(frequencies)
    min_freq = min(frequencies)
    imbalance_ratio = max_freq / min_freq

    print(f"\n⚖️ 不平衡程度:")
    print(f"最高频率: {max_freq:,} (normal)")
    print(f"最低频率: {min_freq:,} (Thyroid gland-Papillary cancer)")
    print(f"不平衡比例: {imbalance_ratio:.1f}:1")

    # 3. 长尾分类
    # 根据Pareto原则和医学数据特点进行分类
    head_threshold = mean_freq  # 高于平均值的为头部
    medium_threshold = mean_freq * 0.1  # 平均值10%以上为中部
    tail_threshold = mean_freq * 0.01   # 平均值1%以下为尾部

    head_classes = []
    medium_classes = []
    tail_classes = []
    extreme_tail_classes = []

    for name, freq in sorted_classes:
        if freq >= head_threshold:
            head_classes.append((name, freq))
        elif freq >= medium_threshold:
            medium_classes.append((name, freq))
        elif freq >= tail_threshold:
            tail_classes.append((name, freq))
        else:
            extreme_tail_classes.append((name, freq))

    print(f"\n🏷️ 类别分层情况:")
    print(f"头部类别 (≥{head_threshold:.0f}): {len(head_classes)}个")
    print(f"中部类别 ({medium_threshold:.0f}-{head_threshold:.0f}): {len(medium_classes)}个")
    print(f"尾部类别 ({tail_threshold:.0f}-{medium_threshold:.0f}): {len(tail_classes)}个")
    print(f"极端尾部 (<{tail_threshold:.0f}): {len(extreme_tail_classes)}个")

    # 4. 详细分类列表
    print(f"\n🔥 头部类别 ({len(head_classes)}个):")
    for name, freq in head_classes:
        percentage = freq / total_samples * 100
        print(f"  {name:<40} {freq:>6,} ({percentage:5.1f}%)")

    print(f"\n📊 中部类别 ({len(medium_classes)}个):")
    for name, freq in medium_classes:
        percentage = freq / total_samples * 100
        print(f"  {name:<40} {freq:>6,} ({percentage:5.1f}%)")

    print(f"\n📉 尾部类别 ({len(tail_classes)}个):")
    for name, freq in tail_classes:
        percentage = freq / total_samples * 100
        print(f"  {name:<40} {freq:>6,} ({percentage:5.1f}%)")

    print(f"\n🔻 极端尾部类别 ({len(extreme_tail_classes)}个):")
    for name, freq in extreme_tail_classes:
        percentage = freq / total_samples * 100
        print(f"  {name:<40} {freq:>6,} ({percentage:5.1f}%)")

    # 5. 医学重要性分析
    print(f"\n🏥 医学重要性分析:")

    malignant_classes = [item for item in sorted_classes if any(keyword in item[0].lower()
                        for keyword in ['malignant', 'cancer', 'carcinoma', 'scc'])]
    suspicious_classes = [item for item in sorted_classes if any(keyword in item[0].lower()
                         for keyword in ['suspicious', 'lsil', 'hsil'])]

    print(f"\n🚨 恶性肿瘤相关类别:")
    for name, freq in malignant_classes:
        percentage = freq / total_samples * 100
        category = "极端尾部" if freq < tail_threshold else "尾部" if freq < medium_threshold else "中部"
        print(f"  {name:<40} {freq:>6,} ({percentage:5.1f}%) [{category}]")

    print(f"\n⚠️ 可疑病变类别:")
    for name, freq in suspicious_classes:
        percentage = freq / total_samples * 100
        category = "头部" if freq >= head_threshold else "中部" if freq >= medium_threshold else "尾部"
        print(f"  {name:<40} {freq:>6,} ({percentage:5.1f}%) [{category}]")

    # 6. 关键发现和建议
    print(f"\n🔍 关键发现:")
    print(f"1. 数据极度不平衡: normal类占{frequencies[0]/total_samples*100:.1f}%")
    print(f"2. 长尾现象严重: 底部5个类别仅占{sum(frequencies[-5:])/total_samples*100:.2f}%")
    print(f"3. 医学关键类别集中在尾部: 恶性肿瘤类别样本稀少")
    print(f"4. 头部类别主导: 前3个类别占{sum(frequencies[:3])/total_samples*100:.1f}%")

    # 7. 权重计算建议
    print(f"\n⚖️ 权重计算建议:")

    # 方法1: 反比例权重
    print(f"\n方法1 - 反比例权重 (1/freq):")
    inv_weights = [1.0 / freq for freq in frequencies]
    inv_weights_norm = [w / max(inv_weights) for w in inv_weights]  # 归一化到[0,1]
    for i, (name, freq) in enumerate(sorted_classes[:5]):
        print(f"  {name:<40} 权重: {inv_weights_norm[i]:.3f}")
    print(f"  ...")
    for i, (name, freq) in enumerate(sorted_classes[-5:], start=len(sorted_classes)-5):
        print(f"  {name:<40} 权重: {inv_weights_norm[i]:.3f}")

    # 方法2: 平方根反比例权重
    print(f"\n方法2 - 平方根反比例权重 (1/sqrt(freq)):")
    sqrt_inv_weights = [1.0 / np.sqrt(freq) for freq in frequencies]
    sqrt_inv_weights_norm = [w / max(sqrt_inv_weights) for w in sqrt_inv_weights]
    for i, (name, freq) in enumerate(sorted_classes[:5]):
        print(f"  {name:<40} 权重: {sqrt_inv_weights_norm[i]:.3f}")
    print(f"  ...")
    for i, (name, freq) in enumerate(sorted_classes[-5:], start=len(sorted_classes)-5):
        print(f"  {name:<40} 权重: {sqrt_inv_weights_norm[i]:.3f}")

    # 方法3: 医学优先级权重
    print(f"\n方法3 - 医学优先级权重:")
    medical_weights = []
    for name, freq in sorted_classes:
        if any(keyword in name.lower() for keyword in ['malignant', 'cancer', 'carcinoma']):
            weight = 5.0  # 恶性肿瘤最高权重
        elif any(keyword in name.lower() for keyword in ['suspicious', 'hsil']):
            weight = 3.0  # 可疑病变高权重
        elif any(keyword in name.lower() for keyword in ['diseased', 'lsil']):
            weight = 2.0  # 异常细胞中权重
        elif name.lower() == 'normal':
            weight = 0.1  # 正常细胞低权重
        else:
            weight = 1.0  # 其他标准权重
        medical_weights.append(weight)

    for i, (name, freq) in enumerate(sorted_classes):
        if medical_weights[i] >= 3.0:  # 只显示高权重类别
            print(f"  {name:<40} 权重: {medical_weights[i]:.1f}")

    return {
        'class_freq': class_freq,
        'sorted_classes': sorted_classes,
        'head_classes': head_classes,
        'medium_classes': medium_classes,
        'tail_classes': tail_classes,
        'extreme_tail_classes': extreme_tail_classes,
        'imbalance_ratio': imbalance_ratio,
        'sqrt_inv_weights_norm': sqrt_inv_weights_norm,
        'medical_weights': medical_weights
    }

if __name__ == "__main__":
    result = analyze_long_tail_distribution()