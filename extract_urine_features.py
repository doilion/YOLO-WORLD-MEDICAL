#!/usr/bin/env python3
import torch

def extract_urine_features():
    """从24_classes_name.pth中提取urine相关特征到单独文件"""
    
    # 加载原始特征文件
    features_path = "embeddings/text/24_classes_name.pth"
    all_features = torch.load(features_path, map_location='cpu')
    
    # 定义urine相关的类别
    urine_classes = ["Urine-SHGUC", "Urine-AUC", "Urine-HGUC"]
    
    # 提取urine特征
    urine_features = {}
    for class_name in urine_classes:
        if class_name in all_features:
            urine_features[class_name] = all_features[class_name].clone()
            print(f"提取 {class_name}: 形状 {all_features[class_name].shape}")
        else:
            print(f"警告: 未找到 {class_name}")
    
    # 保存到单独文件
    output_path = "embeddings/text/urine_features_clip.pth"
    torch.save(urine_features, output_path)
    
    print(f"\n已保存urine特征到: {output_path}")
    print(f"包含类别: {list(urine_features.keys())}")
    
    # 验证保存的文件
    loaded_features = torch.load(output_path, map_location='cpu')
    print(f"\n验证: 加载的特征包含 {len(loaded_features)} 个类别")
    
    # 验证特征一致性
    for class_name in urine_classes:
        if class_name in urine_features and class_name in all_features:
            original = all_features[class_name]
            extracted = loaded_features[class_name]
            is_same = torch.allclose(original, extracted, atol=1e-8)
            print(f"{class_name}: 特征一致性检查 {is_same}")

if __name__ == "__main__":
    extract_urine_features()