#!/usr/bin/env python3

import os
import re

# 24个类别的正确定义
TARGET_CLASSES = [
    "normal",
    "ascus", 
    "asch",
    "lsil",
    "hsil_scc_omn",
    "dysbacteriosis_herpes_act",
    "ec",
    "Serous effusion-Diseased cells",
    "Serous effusion-Ovarian cancer",
    "Thyroid gland-Suspicious for Malignancy", 
    "Thyroid gland-Malignant tumour",
    "Urine-SHGUC",
    "respiratory tract-Diseased cells",
    "agc_adenocarcinoma_em",
    "vaginalis",
    "monilia",
    "Serous effusion-Breast cancer",
    "Serous effusion-adenocarcinoma", 
    "Thyroid gland-Papillary cancer",
    "Urine-AUC",
    "Urine-HGUC",
    "respiratory tract-Small cell carcinoma",
    "respiratory tract-Squamous cell cinoma",
    "respiratory tract-adenocarcinoma"
]

def format_classes_list():
    """生成格式化的类别列表字符串"""
    lines = ["classes = ["]
    for cls in TARGET_CLASSES:
        lines.append(f'    "{cls}",')
    lines[-1] = lines[-1].rstrip(',')  # 移除最后一个逗号
    lines.append("]")
    return '\n'.join(lines)

def update_config_file(filepath):
    """更新单个配置文件"""
    print(f"正在更新: {filepath}")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 更新 num_classes
    content = re.sub(r'num_classes = 25', 'num_classes = 24', content)
    content = re.sub(r'num_training_classes = 25', 'num_training_classes = 24', content)
    
    # 更新类别列表 - 使用多行正则表达式
    classes_pattern = r'classes = \[(.*?)\]'
    new_classes = format_classes_list()
    
    content = re.sub(classes_pattern, new_classes, content, flags=re.DOTALL)
    
    # 写回文件
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"✅ 完成更新: {filepath}")

def main():
    """主函数"""
    configs_dir = "/home/25_liwenjie/code/YOLO-World-Medical/configs/ours"
    
    # 需要更新的文件（排除README和一些特殊文件）
    files_to_update = [
        "yolo_world_l_with_llama2_7b.py",
        "yolo_world_l_with_llama2_7b_tbs.py", 
        "yolo_world_l_with_llama32_1b.py",
        "yolo_world_l_with_llama32_3b.py",
        "yolo_world_l_with_llama_tbs.py",
        "yolo_world_l_with_text_tbs.py",
    ]
    
    for filename in files_to_update:
        filepath = os.path.join(configs_dir, filename)
        if os.path.exists(filepath):
            update_config_file(filepath)
        else:
            print(f"❌ 文件不存在: {filepath}")
    
    print("\n🎉 所有配置文件更新完成！")

if __name__ == "__main__":
    main()