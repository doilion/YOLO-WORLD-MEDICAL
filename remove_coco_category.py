#!/usr/bin/env python
"""
从COCO格式的JSON文件中移除指定的类别
"""
import json
import argparse
from pathlib import Path
from typing import Union, List


def remove_category_from_coco(
    json_path: str,
    category_to_remove: Union[str, int, List[Union[str, int]]],
    output_path: str = None,
    remap_ids: bool = True
):
    """
    从COCO格式的JSON文件中移除指定类别
    
    Args:
        json_path: 输入的COCO格式JSON文件路径
        category_to_remove: 要移除的类别，可以是：
            - 类别名称 (str)
            - 类别ID (int)
            - 类别名称或ID的列表 (list)
        output_path: 输出文件路径，如果为None则覆盖原文件
        remap_ids: 是否重新映射类别ID使其连续
    """
    # 加载JSON文件
    print(f"Loading COCO JSON from: {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        coco_data = json.load(f)
    
    # 将category_to_remove转换为列表
    if not isinstance(category_to_remove, list):
        category_to_remove = [category_to_remove]
    
    # 找到要移除的类别ID
    categories_to_remove_ids = []
    categories_to_remove_names = []
    
    for cat in coco_data.get('categories', []):
        cat_id = cat['id']
        cat_name = cat['name']
        
        for item in category_to_remove:
            if isinstance(item, str) and cat_name == item:
                categories_to_remove_ids.append(cat_id)
                categories_to_remove_names.append(cat_name)
            elif isinstance(item, int) and cat_id == item:
                categories_to_remove_ids.append(cat_id)
                categories_to_remove_names.append(cat_name)
    
    if not categories_to_remove_ids:
        print(f"Warning: No categories found matching: {category_to_remove}")
        return
    
    print(f"Found categories to remove: {categories_to_remove_names} (IDs: {categories_to_remove_ids})")
    
    # 移除类别
    original_categories = coco_data.get('categories', [])
    new_categories = [cat for cat in original_categories if cat['id'] not in categories_to_remove_ids]
    
    # 移除对应的标注
    original_annotations = coco_data.get('annotations', [])
    new_annotations = [ann for ann in original_annotations if ann['category_id'] not in categories_to_remove_ids]
    
    print(f"Removed {len(original_categories) - len(new_categories)} categories")
    print(f"Removed {len(original_annotations) - len(new_annotations)} annotations")
    
    # 如果需要重新映射ID
    if remap_ids and len(new_categories) > 0:
        # 创建ID映射
        old_to_new_id = {}
        for i, cat in enumerate(sorted(new_categories, key=lambda x: x['id'])):
            old_id = cat['id']
            new_id = i + 1  # COCO通常从1开始
            old_to_new_id[old_id] = new_id
            cat['id'] = new_id
        
        # 更新标注中的category_id
        for ann in new_annotations:
            if ann['category_id'] in old_to_new_id:
                ann['category_id'] = old_to_new_id[ann['category_id']]
        
        print(f"Remapped category IDs: {old_to_new_id}")
    
    # 更新数据
    coco_data['categories'] = new_categories
    coco_data['annotations'] = new_annotations
    
    # 统计剩余类别
    print(f"\nRemaining categories ({len(new_categories)}):")
    for cat in sorted(new_categories, key=lambda x: x['id']):
        ann_count = sum(1 for ann in new_annotations if ann['category_id'] == cat['id'])
        print(f"  - {cat['name']} (ID: {cat['id']}): {ann_count} annotations")
    
    # 保存结果
    if output_path is None:
        output_path = json_path
    
    print(f"\nSaving to: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(coco_data, f, ensure_ascii=False, indent=2)
    
    print("Done!")


def main():
    parser = argparse.ArgumentParser(description='从COCO格式JSON文件中移除指定类别')
    parser.add_argument('json_path', help='输入的COCO格式JSON文件路径')
    parser.add_argument('--category', '-c', required=True, action='append',
                        help='要移除的类别名称或ID（可多次指定）')
    parser.add_argument('--output', '-o', help='输出文件路径（默认覆盖原文件）')
    parser.add_argument('--no-remap', action='store_true',
                        help='不重新映射类别ID')
    parser.add_argument('--dry-run', action='store_true',
                        help='仅显示将要执行的操作，不实际修改文件')
    
    args = parser.parse_args()
    
    # 处理类别参数（尝试转换为整数）
    categories = []
    for cat in args.category:
        try:
            categories.append(int(cat))
        except ValueError:
            categories.append(cat)
    
    if args.dry_run:
        # 执行dry run
        print("DRY RUN MODE - 不会实际修改文件\n")
        with open(args.json_path, 'r', encoding='utf-8') as f:
            coco_data = json.load(f)
        
        # 显示将要移除的类别
        found_categories = []
        for cat in coco_data.get('categories', []):
            for item in categories:
                if (isinstance(item, str) and cat['name'] == item) or \
                   (isinstance(item, int) and cat['id'] == item):
                    found_categories.append(cat)
        
        if found_categories:
            print("将要移除的类别:")
            for cat in found_categories:
                ann_count = sum(1 for ann in coco_data.get('annotations', []) 
                              if ann['category_id'] == cat['id'])
                print(f"  - {cat['name']} (ID: {cat['id']}): {ann_count} annotations")
        else:
            print(f"未找到匹配的类别: {categories}")
    else:
        # 执行实际操作
        remove_category_from_coco(
            args.json_path,
            categories,
            args.output,
            remap_ids=not args.no_remap
        )


if __name__ == '__main__':
    main()