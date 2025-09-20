#!/usr/bin/env python3
import torch

def generate_urine_features():
    """从24_classes_name.pth中生成只包含urine类别的特征文件"""
    
    # 加载完整的24类别特征
    full_features_path = "embeddings/text/24_classes_name.pth"
    full_features = torch.load(full_features_path, map_location='cpu')
    
    print(f"加载完整特征文件: {full_features_path}")
    print(f"包含类别数: {len(full_features)}")
    
    # 根据配置文件定义的urine类别
    urine_classes = ["Urine-AUC", "Urine-HGUC", "Urine-SHGUC"]
    
    # 创建urine专用特征字典
    urine_features = {}
    
    print(f"\n从完整特征中提取urine类别:")
    for i, class_name in enumerate(urine_classes):
        if class_name in full_features:
            feature = full_features[class_name].clone()
            urine_features[class_name] = feature
            print(f"  {i}: {class_name} -> 形状 {feature.shape}, L2范数 {feature.norm():.6f}")
        else:
            print(f"  警告: 未找到类别 {class_name}")
    
    # 输出路径
    output_dir = "embeddings/tbs"
    output_path = f"{output_dir}/urine_features_clip.pth"
    
    # 确保目录存在
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存urine专用特征
    torch.save(urine_features, output_path)
    
    print(f"\n已保存urine特征到: {output_path}")
    print(f"包含类别: {list(urine_features.keys())}")
    
    # 验证保存的文件
    print(f"\n验证保存的特征文件:")
    loaded_features = torch.load(output_path, map_location='cpu')
    print(f"加载的特征包含 {len(loaded_features)} 个类别")
    
    for class_name in urine_classes:
        if class_name in loaded_features:
            orig_feat = full_features[class_name]
            loaded_feat = loaded_features[class_name]
            is_identical = torch.equal(orig_feat, loaded_feat)
            print(f"  {class_name}: 特征一致性 {is_identical}")
        else:
            print(f"  警告: {class_name} 未在保存的文件中找到")
    
    # 生成对应的类别文本文件
    urine_text_path = "data/texts/urine.json"
    urine_text_data = [[class_name] for class_name in urine_classes]
    
    import json
    with open(urine_text_path, 'w', encoding='utf-8') as f:
        json.dump(urine_text_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n已生成对应的文本文件: {urine_text_path}")
    print(f"内容: {urine_text_data}")
    
    return output_path, urine_text_path

if __name__ == "__main__":
    generate_urine_features()