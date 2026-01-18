# ========== TCT_NGC V3 CLIP Hierarchical Ranking Novel 评估配置 ==========
"""
用于评估 V3 CLIP 层次化 + 排序损失模型在 Novel 类别 (11类) 上的零样本检测性能
使用 HierarchicalLoadText 加载4属性文本
Novel 类别全部是病变类，不需要排除任何类别
"""
_base_ = '../ours/yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking.py'

# ========== 类别定义 ==========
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
        ann_file='annotations/test_novel_v2.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)),
    class_text_path='data/text/tct_ngc_v3_hierarchical_novel_classes.json',
    pipeline=test_pipeline)

val_dataloader = dict(
    batch_size=3,
    num_workers=0,
    persistent_workers=False,
    pin_memory=False,
    dataset=coco_val_dataset)

test_dataloader = val_dataloader

# ========== 评估配置 ==========
# Novel 类别全部是病变类，不需要排除任何类
val_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    proposal_nums=(100, 300, 1000),
    ann_file='/root/datasets/TCT_NGC/annotations/test_novel_v2.json',
    classwise=True,
    metric='bbox'
)

test_evaluator = val_evaluator
