# ========== CLIP 层次化 V2 - Base 评估配置 ==========
"""
TCT_NGC V3 Base 类别评估配置 (CLIP + V2层次化文本编码)
- 评估 15 个 Base 病变类别 (排除 5 个 negative)
"""
_base_ = '../ours/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2.py'

# 加载训练好的模型
load_from = 'work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2/best_coco_bbox_mAP_epoch_37.pth'

# 使用 Base 类别文本
coco_val_dataset = dict(
    class_text_path='data/text/tct_ngc_v3_hierarchical_v2_base_classes.json',
    dataset=dict(
        ann_file='annotations/test_base_v2.json',
    ))

val_dataloader = dict(dataset=coco_val_dataset)
test_dataloader = val_dataloader

# 评估配置 - 排除 negative 类别
val_evaluator = dict(
    ann_file='/root/datasets/TCT_NGC/annotations/test_base_v2.json',
    classwise=True,  # 显示每类详细结果
)

test_evaluator = val_evaluator
