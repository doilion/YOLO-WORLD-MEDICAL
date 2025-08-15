#!/usr/bin/env python3

import os
import re

def update_class_text_paths():
    """更新所有配置文件中的 class_text_path"""
    configs_dir = "/home/25_liwenjie/code/YOLO-World-Medical/configs/ours"
    
    # 定义路径映射规则
    path_rules = {
        # TBS 相关文件使用 tbs 路径，使用 all_24.json（24个类别）
        'tbs': {
            'train': '/home/25_liwenjie/code/YOLO-World-Medical/data/tbs/all_24.json',
            'val': '/home/25_liwenjie/code/YOLO-World-Medical/data/tbs/all_24.json'
        },
        # 非TBS文件使用 texts 路径，使用 24_classes_name.json
        'non_tbs': {
            'train': '/home/25_liwenjie/code/YOLO-World-Medical/data/texts/24_classes_name.json', 
            'val': '/home/25_liwenjie/code/YOLO-World-Medical/data/texts/24_classes_name.json'
        }
    }
    
    for filename in os.listdir(configs_dir):
        if filename.endswith('.py') and filename != 'README.md':
            filepath = os.path.join(configs_dir, filename)
            
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 判断是否是TBS文件
            is_tbs_file = 'tbs' in filename.lower()
            target_paths = path_rules['tbs'] if is_tbs_file else path_rules['non_tbs']
            
            # 更新 class_text_path
            # 匹配各种可能的路径格式
            patterns_to_replace = [
                (r"class_text_path='[^']*'", f"class_text_path='{target_paths['train']}'"),
                (r'class_text_path="[^"]*"', f'class_text_path="{target_paths["train"]}"'),
                # 处理多行的情况
                (r"class_text_path='/[^']*25_classes[^']*'", f"class_text_path='{target_paths['train']}'"),
                (r"class_text_path='/[^']*all\.json'", f"class_text_path='{target_paths['train']}'"),
            ]
            
            modified = False
            for pattern, replacement in patterns_to_replace:
                if re.search(pattern, content):
                    content = re.sub(pattern, replacement, content)
                    modified = True
            
            # 保存文件（只有修改过才保存）
            if modified:
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(content)
                print(f"✅ 更新路径: {filename} {'(TBS)' if is_tbs_file else '(非TBS)'}")

if __name__ == "__main__":
    update_class_text_paths()
    print("\n🎉 所有 class_text_path 更新完成！")