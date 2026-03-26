# ========== TCT_NGC V3 BiomedCLIP V2 Pseudo-Novel 评估配置 ==========
"""
评估 BiomedCLIP 层次化 V2 在 4 个 Pseudo-Novel 类上的零样本检测性能
"""
_base_ = '../ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2_pseudo.py'

# ========== 类别定义 ==========
pseudo_novel_classes = [
    "asch",
    "Serous effusion-Breast cancer",
    "Urine-SHGUC",
    "respiratory tract-Diseased cells",
]

classes = pseudo_novel_classes
num_classes = 4

# ========== 模型配置 ==========
model = dict(
    num_test_classes=num_classes,
    bbox_head=dict(
        head_module=dict(
            num_classes=num_classes)))

# ========== 测试数据集配置 (层次化文本) ==========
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
        data_root='/home1/liwenjie/TCT_NGC',
        ann_file='annotations/test_pseudo_novel.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)),
    class_text_path='data/text/tct_ngc_v3_hierarchical_v2_pseudo_novel_classes.json',
    pipeline=test_pipeline)

val_dataloader = dict(
    batch_size=3,
    num_workers=0,
    persistent_workers=False,
    pin_memory=False,
    dataset=coco_val_dataset)

test_dataloader = val_dataloader

# ========== 评估配置 ==========
val_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    proposal_nums=(100, 300, 1000),
    ann_file='/home1/liwenjie/TCT_NGC/annotations/test_pseudo_novel.json',
    classwise=True,
    metric='bbox'
)

test_evaluator = val_evaluator
