# ========== 31-Class Oracle Novel 评估 ==========
"""
评估 31 类 oracle 模型在 11 个 novel 类上的检测能力。
Oracle Gap = Oracle novel mAP - CLIP baseline novel mAP
用于 ROADMAP 第 3 组诊断。
"""
_base_ = '../ours/yolo_world_l_tct_ngc_v3_31class_oracle.py'

from ywm_paths import get_data_path, get_data_root

DATA_ROOT = get_data_root()

# 11 个 novel 类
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

classes = novel_classes
num_classes = 11

# ========== 模型配置 ==========
model = dict(
    num_test_classes=num_classes,
    bbox_head=dict(
        head_module=dict(
            num_classes=num_classes)))

# ========== 测试数据集 ==========
test_pipeline = [
    *_base_.test_pipeline[:-1],
    dict(type='LoadText'),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape',
                   'img_shape', 'scale_factor',
                   'pad_param', 'texts'))
]

coco_val_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5CocoDataset',
        metainfo=dict(classes=classes),
        data_root=DATA_ROOT,
        ann_file='annotations/test_novel_v2.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False,
                        min_size=32)),
    class_text_path=(
        'data/text/'
        'tct_ngc_v3_expanded_novel_classes.json'),
    pipeline=test_pipeline)

val_dataloader = dict(
    batch_size=8,
    num_workers=2,
    persistent_workers=False,
    pin_memory=False,
    dataset=coco_val_dataset)

test_dataloader = val_dataloader

# Novel 类全部是病变类，不排除任何类
val_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    proposal_nums=(100, 300, 1000),
    ann_file=get_data_path(
        'annotations', 'test_novel_v2.json'),
    classwise=True,
    metric='bbox'
)

test_evaluator = val_evaluator
