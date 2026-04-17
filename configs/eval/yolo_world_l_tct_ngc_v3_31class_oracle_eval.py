# ========== TCT_NGC V3 31-Class Oracle 评估配置 ==========
"""
用于评估 Oracle 模型在全部 31 类上的性能
排除 5 个 negative 类别后计算 mAP
"""
_base_ = '../ours/yolo_world_l_tct_ngc_v3_31class_oracle.py'

# ========== 类别定义 ==========
# 与训练配置完全一致
classes = [
    # Base 类别 (20)
    "normal",
    "ascus",
    "asch",
    "lsil",
    "agc_adenocarcinoma_em",
    "vaginalis",
    "dysbacteriosis_herpes_act",
    "ec",
    "Serous effusion-Negative samples",
    "Serous effusion-Diseased cells",
    "Serous effusion-Breast cancer",
    "Thyroid gland-Papillary cancer",
    "Thyroid gland-Negative samples",
    "Thyroid gland-Suspicious for Malignancy",
    "Urine-Negative",
    "Urine-SHGUC",
    "Urine-AUC",
    "respiratory tract-Negative samples",
    "respiratory tract-Diseased cells",
    "respiratory tract-adenocarcinoma",
    # Novel 类别 (11)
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

num_classes = 31

# ========== 模型配置 ==========
model = dict(
    num_test_classes=num_classes,
    bbox_head=dict(
        head_module=dict(
            num_classes=num_classes)))

# ========== 测试数据集配置 ==========
test_pipeline = [
    *_base_.test_pipeline[:-1],
    dict(type='LoadText'),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'texts'))
]

coco_val_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5CocoDataset',
        metainfo=dict(classes=classes),
        data_root='/home1/liwenjie/TCT_NGC',
        ann_file='annotations/test.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)),
    class_text_path='data/text/tct_ngc_v3_expanded_all_classes.json',
    pipeline=test_pipeline)

val_dataloader = dict(
    batch_size=8,
    num_workers=2,
    persistent_workers=False,
    pin_memory=False,
    dataset=coco_val_dataset)

test_dataloader = val_dataloader

# ========== 评估配置 ==========
# 排除 5 个 negative 类别
negative_classes = [
    'normal',
    'Serous effusion-Negative samples',
    'Thyroid gland-Negative samples',
    'Urine-Negative',
    'respiratory tract-Negative samples',
]

val_evaluator = dict(
    _delete_=True,
    type='yolo_world.evaluation.ExcludeClassCocoMetric',
    proposal_nums=(100, 300, 1000),
    ann_file='/home1/liwenjie/TCT_NGC/annotations/test.json',
    exclude_class_id=negative_classes,
    classwise=True,
    metric='bbox'
)

test_evaluator = val_evaluator
