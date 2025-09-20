#!/usr/bin/env python3
import torch
import numpy as np
import json

def analyze_features():
    # 加载特征文件
    features_path = "embeddings/text/24_classes_name.pth"
    features = torch.load(features_path, map_location='cpu')
    
    print("=== 特征文件分析 ===")
    print(f"特征类型: {type(features)}")
    
    if isinstance(features, dict):
        print(f"字典键数量: {len(features)}")
        
        # 找出urine相关的类别
        urine_classes = ["Urine-SHGUC", "Urine-AUC", "Urine-HGUC"]
        
        print(f"\n=== Urine相关类别特征分析 ===")
        urine_features = {}
        
        for class_name in urine_classes:
            if class_name in features:
                feat = features[class_name]
                urine_features[class_name] = feat
                print(f"\n{class_name}:")
                print(f"  形状: {feat.shape}")
                print(f"  均值: {feat.mean():.6f}")
                print(f"  标准差: {feat.std():.6f}")
                print(f"  最小值: {feat.min():.6f}")
                print(f"  最大值: {feat.max():.6f}")
                print(f"  L2范数: {feat.norm().item():.6f}")
                
                # 检查异常值
                has_nan = torch.isnan(feat).any()
                has_inf = torch.isinf(feat).any()
                is_constant = (feat == feat[0]).all()
                zero_ratio = (feat == 0).float().mean()
                
                print(f"  异常检查:")
                print(f"    NaN: {has_nan}")
                print(f"    Inf: {has_inf}")
                print(f"    常数: {is_constant}")
                print(f"    零值比例: {zero_ratio:.3f}")
                
                # 显示前5个和后5个值
                print(f"  前5个值: {feat[:5].tolist()}")
                print(f"  后5个值: {feat[-5:].tolist()}")
            else:
                print(f"\n{class_name}: 未找到!")
        
        # 计算urine类别之间的相似性
        print(f"\n=== Urine类别间相似性分析 ===")
        class_list = list(urine_features.keys())
        
        for i in range(len(class_list)):
            for j in range(i+1, len(class_list)):
                class1, class2 = class_list[i], class_list[j]
                feat1, feat2 = urine_features[class1], urine_features[class2]
                
                # 余弦相似性
                cos_sim = torch.cosine_similarity(feat1.unsqueeze(0), feat2.unsqueeze(0))
                
                # 欧氏距离
                euclidean_dist = torch.norm(feat1 - feat2)
                
                # 曼哈顿距离
                manhattan_dist = torch.norm(feat1 - feat2, p=1)
                
                print(f"\n{class1} vs {class2}:")
                print(f"  余弦相似性: {cos_sim.item():.6f}")
                print(f"  欧氏距离: {euclidean_dist.item():.6f}")
                print(f"  曼哈顿距离: {manhattan_dist.item():.6f}")
        
        # 对比其他类别作为参考
        print(f"\n=== 与其他类别的相似性对比 ===")
        other_classes = ["normal", "ascus", "respiratory tract-Diseased cells"]
        
        for urine_class in urine_classes:
            if urine_class in features:
                print(f"\n{urine_class} 与其他类别的相似性:")
                urine_feat = features[urine_class]
                
                for other_class in other_classes:
                    if other_class in features:
                        other_feat = features[other_class]
                        cos_sim = torch.cosine_similarity(urine_feat.unsqueeze(0), other_feat.unsqueeze(0))
                        print(f"  vs {other_class}: {cos_sim.item():.6f}")
        
        # 保存urine特征到单独文件供进一步分析
        torch.save(urine_features, "urine_features_analysis.pth")
        print(f"\n=== Urine特征已保存到 urine_features_analysis.pth ===")
        
    elif torch.is_tensor(features):
        print(f"特征形状: {features.shape}")
        # 原有的tensor分析逻辑...

if __name__ == "__main__":
    analyze_features()