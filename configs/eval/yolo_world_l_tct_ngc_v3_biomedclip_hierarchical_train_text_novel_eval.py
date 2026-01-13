# ========== TCT_NGC V3 BiomedCLIP Hierarchical Train Text Novel 评估配置 ==========
"""
用于评估 V3 BiomedCLIP 层次化模型 (训练文本编码器版本) 在 Novel 类别 (11类) 上的零样本检测性能
使用 HierarchicalLoadText 加载4属性文本
Novel 类别全部是病变类，不需要排除任何类别
"""
_base_ = '../ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text.py'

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
        head_module=dict(
            num_classes=num_classes)))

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
