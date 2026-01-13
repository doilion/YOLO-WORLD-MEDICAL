# ========== TCT_NGC V3 BiomedCLIP Hierarchical Train Text Base 评估配置 ==========
"""
用于评估 V3 BiomedCLIP 层次化模型 (训练文本编码器版本) 在 Base 类别 (20类) 上的性能
使用 HierarchicalLoadText 加载4属性文本
排除 5 个 negative 类别
"""
_base_ = '../ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text.py'

# ========== 类别定义 ==========
base_classes = [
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
]

classes = base_classes

# ========== 测试数据集配置 ==========
# 使用层次化文本加载器
test_pipeline = [
    *_base_.test_pipeline[:-1],
    dict(type='HierarchicalLoadText', num_attr_types=4),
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
        data_root='/root/datasets/TCT_NGC',
        ann_file='annotations/test_base_v2.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)),
    class_text_path='data/text/tct_ngc_v3_hierarchical_base_classes.json',
    pipeline=test_pipeline)

val_dataloader = dict(
    batch_size=3,
    num_workers=0,
    persistent_workers=False,
    pin_memory=False,
    dataset=coco_val_dataset)

test_dataloader = val_dataloader

# ========== 评估配置 ==========
# 排除 5 个 negative 类别
negative_classes = [
    'normal',                              # ID: 0
    'Serous effusion-Negative samples',    # ID: 8
    'Thyroid gland-Negative samples',      # ID: 12
    'Urine-Negative',                      # ID: 14
    'respiratory tract-Negative samples',  # ID: 17
]

val_evaluator = dict(
    _delete_=True,
    type='yolo_world.evaluation.ExcludeClassCocoMetric',
    proposal_nums=(100, 300, 1000),
    ann_file='/root/datasets/TCT_NGC/annotations/test_base_v2.json',
    exclude_class_id=negative_classes,
    classwise=True,
    replace_with_second_best=False,
    metric='bbox'
)

test_evaluator = val_evaluator
