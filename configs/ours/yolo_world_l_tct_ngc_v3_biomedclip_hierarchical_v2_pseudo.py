# ========== 基础配置 ==========
"""
TCT_NGC V3 Pseudo-Base 训练配置 (BiomedCLIP + V2层次化)
- 类别数: 16 个 pseudo-base 类别
- 文本编码器: HierarchicalBiomedCLIP (4属性)
- 文本格式: V2版本 - domain_class前缀 + 全称缩写 + TBS描述
"""
_base_ = 'yolo_world_l_tct_ngc_v3_pseudo_base.py'

from ywm_paths import get_workdir_path

WORK_DIR = get_workdir_path(
    'yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2_pseudo')
WORK_DIR_4GPU_BRIDGE = get_workdir_path(
    'yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2_pseudo_4gpu_bridge')

# ========== 模型参数覆盖 ==========
train_batch_size_per_gpu = 4

# ========== 模型配置 ==========
model = dict(
    backbone=dict(
        text_model=dict(
            _delete_=True,
            type='HierarchicalBiomedCLIPLanguageBackbone',
            model_name='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
            frozen_modules=['all'],
            num_attr_types=4,
            embed_dim=512,
            num_heads=8,
            dropout=0.1,
            residual_alpha=0.3,
            freeze_fusion=False,
        )))

# ========== 训练参数 ==========
max_epochs = 70

train_cfg = dict(max_epochs=max_epochs)

default_hooks = dict(
    param_scheduler=dict(max_epochs=max_epochs))

# ========== 数据管道 (层次化文本) ==========
text_transform = [
    dict(type='HierarchicalRandomLoadText',
         num_attr_types=4,
         num_neg_samples=(_base_.num_classes, _base_.num_classes),
         max_num_samples=_base_.num_training_classes,
         padding_to_max=True,
         padding_value=''),
    dict(type='mmdet.PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'flip',
                    'flip_direction', 'texts'))
]

mosaic_affine_transform = [
    dict(
        type='MultiModalMosaic',
        img_scale=_base_.img_scale,
        pad_val=114.0,
        pre_transform=_base_.pre_transform),
    dict(
        type='YOLOv5RandomAffine',
        max_rotate_degree=0.0,
        max_shear_degree=0.0,
        max_aspect_ratio=100.,
        scaling_ratio_range=(1 - _base_.affine_scale,
                             1 + _base_.affine_scale),
        border=(-_base_.img_scale[0] // 2, -_base_.img_scale[1] // 2),
        border_val=(114, 114, 114))
]

train_pipeline = [
    *_base_.pre_transform,
    *mosaic_affine_transform,
    dict(
        type='YOLOv5MultiModalMixUp',
        prob=_base_.mixup_prob,
        pre_transform=[*_base_.pre_transform,
                       *mosaic_affine_transform]),
    *_base_.last_transform[:-1],
    *text_transform
]

train_pipeline_stage2 = [
    *_base_.train_pipeline_stage2[:-1],
    *text_transform
]

test_pipeline = [
    *_base_.test_pipeline[:-1],
    dict(type='HierarchicalLoadText', num_attr_types=4),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'texts'))
]

# ========== 数据集配置 (层次化文本) ==========
coco_train_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        metainfo=dict(classes=_base_.classes),
        type='YOLOv5CocoDataset',
        data_root=_base_.DATA_ROOT,
        ann_file='annotations/train_pseudo_base.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)),
    class_text_path='data/text/tct_ngc_v3_hierarchical_v2_pseudo_base_classes.json',
    pipeline=train_pipeline)

train_dataloader = dict(
    persistent_workers=_base_.persistent_workers,
    batch_size=train_batch_size_per_gpu,
    num_workers=8,
    collate_fn=dict(type='yolow_collate'),
    dataset=coco_train_dataset)

coco_val_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5CocoDataset',
        metainfo=dict(classes=_base_.classes),
        data_root=_base_.DATA_ROOT,
        ann_file='annotations/test_pseudo_base.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)),
    class_text_path='data/text/tct_ngc_v3_hierarchical_v2_pseudo_base_classes.json',
    pipeline=test_pipeline)

val_dataloader = dict(
    batch_size=3,
    num_workers=0,
    persistent_workers=False,
    pin_memory=False,
    dataset=coco_val_dataset)

test_dataloader = val_dataloader

# ========== 优化器 (BiomedCLIP 冻结 + 融合层高学习率) ==========
optim_wrapper = dict(
    accumulative_counts=4,
    clip_grad=dict(max_norm=10.0),
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=_base_.base_lr,
        weight_decay=_base_.weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        custom_keys={
            'backbone.text_model.model': dict(lr_mult=0),
            'backbone.text_model.attr_type_embed': dict(lr_mult=10.0),
            'backbone.text_model.cross_attn': dict(lr_mult=10.0),
            'backbone.text_model.fusion_query': dict(
                lr_mult=10.0, weight_decay=0.0),
            'backbone.text_model.output_proj': dict(lr_mult=10.0),
            'backbone.text_model.norm1': dict(lr_mult=10.0),
            'backbone.text_model.norm2': dict(lr_mult=10.0),
            'backbone.text_model.alpha': dict(
                lr_mult=10.0, weight_decay=0.0),
            'logit_scale': dict(weight_decay=0.0)
        }),
    constructor='YOLOWv5OptimizerConstructor')

work_dir = WORK_DIR
