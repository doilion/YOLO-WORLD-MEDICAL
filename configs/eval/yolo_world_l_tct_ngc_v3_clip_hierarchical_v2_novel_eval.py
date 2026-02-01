# ========== CLIP 层次化 V2 - Novel 评估配置 ==========
"""
TCT_NGC V3 Novel 类别评估配置 (CLIP + V2层次化文本编码)
- 零样本评估 11 个 Novel 类别
"""
_base_ = '../ours/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2.py'

# 加载训练好的模型
load_from = 'work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2/best_coco_bbox_mAP_epoch_37.pth'

# Novel 类别 (11类)
novel_classes = [
    "hsil_scc_omn",
    "monilia",
    "Serous effusion-Ovarian cancer",
    "Serous effusion-adenocarcinoma",
    "Thyroid gland-Suspicious papillary cancer",
    "Thyroid gland-AUC",
    "Thyroid gland-Malignant tumour",
    "Thyroid gland-NS",
    "Urine-HGUC",
    "respiratory tract-Squamous cell cinoma",
    "respiratory tract-Small cell carcinoma",
]

num_classes = 11

# 模型配置 - 使用 Novel 类别数
model = dict(
    num_test_classes=num_classes,
)

# 使用 Novel 类别文本
coco_val_dataset = dict(
    class_text_path='data/text/tct_ngc_v3_hierarchical_v2_novel_classes.json',
    dataset=dict(
        metainfo=dict(classes=novel_classes),
        ann_file='annotations/test_novel_v2.json',
    ))

val_dataloader = dict(dataset=coco_val_dataset)
test_dataloader = val_dataloader

# 评估配置 - Novel 没有 negative 类别，使用标准 CocoMetric
val_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    proposal_nums=(100, 300, 1000),
    ann_file='/root/datasets/TCT_NGC/annotations/test_novel_v2.json',
    classwise=True,
    metric='bbox'
)

test_evaluator = val_evaluator
