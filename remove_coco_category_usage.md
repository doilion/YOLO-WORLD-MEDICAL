# COCO类别移除工具使用说明

## 功能
从COCO格式的JSON文件中移除指定的类别及其所有标注。

## 使用方法

### 基本用法
```bash
# 移除单个类别（按名称）
python remove_coco_category.py data/annotations.json --category "Urine-NILM"

# 移除单个类别（按ID）
python remove_coco_category.py data/annotations.json --category 5

# 移除多个类别
python remove_coco_category.py data/annotations.json --category "Urine-NILM" --category "Negative"
```

### 高级选项
```bash
# 指定输出文件（不覆盖原文件）
python remove_coco_category.py data/annotations.json --category "Urine-NILM" --output data/annotations_cleaned.json

# 不重新映射类别ID（保持原有ID）
python remove_coco_category.py data/annotations.json --category "Urine-NILM" --no-remap

# 预览模式（查看将要执行的操作，不实际修改）
python remove_coco_category.py data/annotations.json --category "Urine-NILM" --dry-run
```

## 示例

### 1. 移除Urine-NILM类别
```bash
python remove_coco_category.py data/urine.json --category "Urine-NILM" --output data/urine_cleaned.json
```

### 2. 移除所有Negative类别
```bash
# 先查看有哪些Negative类别
python remove_coco_category.py data/all_data.json --category "Negative" --dry-run

# 移除多个Negative类别
python remove_coco_category.py data/all_data.json \
    --category "respiratory tract-Negative" \
    --category "Thyroid gland-Negative" \
    --category "Serous effusion-Negative" \
    --output data/all_data_no_negative.json
```

### 3. 批量处理多个文件
```bash
# 创建批处理脚本
for file in data/*.json; do
    echo "Processing $file..."
    python remove_coco_category.py "$file" --category "Urine-NILM" --output "${file%.json}_cleaned.json"
done
```

## 功能特点

1. **灵活的类别指定**: 支持按名称或ID指定要移除的类别
2. **批量移除**: 可以一次移除多个类别
3. **ID重映射**: 自动将剩余类别的ID重新映射为连续值
4. **安全模式**: 支持dry-run预览操作
5. **详细统计**: 显示移除的类别和标注数量

## 注意事项

1. 默认会覆盖原文件，建议使用 `--output` 指定新文件
2. 移除类别后，相关的所有标注也会被删除
3. 使用 `--no-remap` 可以保持原有的类别ID
4. 类别名称匹配是精确匹配，区分大小写