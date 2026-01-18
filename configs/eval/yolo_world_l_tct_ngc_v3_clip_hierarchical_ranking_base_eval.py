# ========== TCT_NGC V3 CLIP Hierarchical Ranking Base 评估配置 ==========
"""
用于评估 V3 CLIP 层次化 + 排序损失模型在 Base 类别 (20类) 上的检测性能
使用 HierarchicalLoadText 加载4属性文本
评估时排除5个 negative 类别
"""
_base_ = '../ours/yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking.py'

# ========== 类别定义 ==========
base_classes = [
    # 宫颈细胞 (8类)
    "normal",
    "ascus",
    "asch",
    "lsil",
    "agc_adenocarcinoma_em",
    "vaginalis",
    "dysbacteriosis_herpes_act",
    "ec",
    # 浆膜腔积液 (3类)
    "Serous effusion-Negative samples",
    "Serous effusion-Diseased cells",
    "Serous effusion-Breast cancer",
    # 甲状腺 (3类)
    "Thyroid gland-Papillary cancer",
    "Thyroid gland-Negative samples",
    "Thyroid gland-Suspicious for Malignancy",
    # 尿液 (3类)
    "Urine-Negative",
    "Urine-SHGUC",
    "Urine-AUC",
    # 呼吸道 (3类)
    "respiratory tract-Negative samples",
    "respiratory tract-Diseased cells",
    "respiratory tract-adenocarcinoma",
]

classes = base_classes
num_classes = 20

# ========== 模型配置 ==========
model = dict(
    num_test_classes=num_classes,
    bbox_head=dict(
        _delete_=True,
        type='YOLOWorldHead',  # 评估时使用标准 head，不需要 ranking loss
        head_module=dict(
            type='YOLOWorldHeadModule',
            embed_dims=512,
            num_classes=num_classes,
            use_bn_head=True,
            freeze_all=False,
            widen_factor=1.0,
            featmap_strides=[8, 16, 32],
            in_channels=[256, 512, 512],
            num_base_priors=1,
            reg_max=16),
        prior_generator=dict(
            type='mmdet.MlvlPointGenerator', offset=0.5, strides=[8, 16, 32]),
        bbox_coder=dict(type='DistancePointBBoxCoder'),
        loss_cls=dict(
            type='mmdet.CrossEntropyLoss',
            use_sigmoid=True,
            reduction='none',
            loss_weight=1.0),
        loss_bbox=dict(
            type='IoULoss',
            iou_mode='ciou',
            bbox_format='xyxy',
            reduction='sum',
            loss_weight=7.5,
            return_iou=False),
        loss_dfl=dict(
            type='mmdet.DistributionFocalLoss',
            reduction='mean',
            loss_weight=1.5 / 4)))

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
# 排除5个 negative 类别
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
    ann_file='/root/datasets/TCT_NGC/annotations/test_base_v2.json',
    exclude_class_id=negative_classes,
    classwise=True,
    replace_with_second_best=False,
    metric='bbox'
)

test_evaluator = val_evaluator
