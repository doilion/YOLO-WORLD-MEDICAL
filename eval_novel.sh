#!/bin/bash

# Novel类别评估脚本
# 激活conda环境并设置PYTHONPATH

source /root/anaconda3/bin/activate openmmlab

export PYTHONPATH="/root/code/YOLO-World:$PYTHONPATH"

cd /root/code/YOLO-World

python -m torch.distributed.launch \
    --nproc_per_node=8 \
    --master_port=29503 \
    tools/test.py \
    configs/eval/yolo_world_l_eval_novel.py \
    work_dir/yolo_world_l_with_tbs_20251029/best_coco_bbox_mAP_epoch_84.pth \
    --launcher pytorch
