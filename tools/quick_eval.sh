#!/bin/bash
"""
快速评估脚本示例
"""

# 使用示例：
# ./tools/quick_eval.sh

# 激活环境
source /root/anaconda3/etc/profile.d/conda.sh
conda activate openmmlab

# 设置工作目录
cd /root/code/YOLO-World

# 示例1: 评估单个配置文件的所有数据集
echo "=== 评估 yolo_world_l 配置的所有数据集 ==="
python tools/batch_evaluate.py --config yolo_world_l --datasets all urine thyroid serous respiratory tct --gpu-count 1 --output-log results_yolo_world_l.json

# 示例2: 评估特定数据集
echo "=== 评估 yolo_world_l_with_text 配置的特定数据集 ==="
python tools/batch_evaluate.py --config yolo_world_l_with_text --datasets urine thyroid --gpu-count 1 --output-log results_with_text.json

# 示例3: 使用多GPU评估
echo "=== 使用多GPU评估 ==="
python tools/batch_evaluate.py --config yolo_world_l_with_tbs --datasets all --gpu-count 2 --output-log results_multi_gpu.json

echo "评估完成！查看结果文件："
ls -la *.json