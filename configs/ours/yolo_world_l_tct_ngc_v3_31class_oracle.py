# ========== 基础配置 ==========
"""
TCT_NGC V3 31-Class Closed-Set Oracle
- ROADMAP 第 3 组: 用全部 31 类（20 base + 11 novel）训练
- 目的: 测量 oracle 上界，计算 Oracle Gap
- 标注: train.json (74123图/377685标注, 31类)
- 文本编码器: CLIP (冻结)
- batch_size=24, max_epochs=50
"""
_base_ = (
    '../../third_party/mmyolo/configs/yolov8/'
    'yolov8_l_syncbn_fast_8xb16-500e_coco.py')

from ywm_paths import (get_data_path, get_data_root,
                        get_pretrained_path)

DATA_ROOT = get_data_root()
PRETRAINED_MODEL = get_pretrained_path(
    'yolo_world_l_clip_base_dual_vlpan_2e-3adamw_32xb16_100e_'
    'o365_goldg_train_pretrained-0e566235.pth')

# ========== 导入配置 ==========
custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

# ========== 模型参数 ==========
num_classes = 31
num_training_classes = 31
max_epochs = 50
close_mosaic_epochs = 0
save_epoch_intervals = 1
text_channels = 512
neck_embed_channels = [128, 256,
                       _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8,
                  _base_.last_stage_out_channels // 2 // 32]
base_lr = 5e-5
weight_decay = 0.05
train_batch_size_per_gpu = 24

# ========== 预训练权重 ==========
load_from = PRETRAINED_MODEL
persistent_workers = True

# 可视化配置
visualizer = dict(
    type='mmdet.DetLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend')
    ],
    name='visualizer')

# ========== 类别定义 ==========
# 全部 31 类 (20 base + 11 novel)
# 顺序必须和 data/text/tct_ngc_v3_expanded_all_classes.json 一致
classes = [
    # Base 类别 (20)
    "normal",                                    # 0
    "ascus",                                     # 1
    "asch",                                      # 2
    "lsil",                                      # 3
    "agc_adenocarcinoma_em",                     # 4
    "vaginalis",                                 # 5
    "dysbacteriosis_herpes_act",                 # 6
    "ec",                                        # 7
    "Serous effusion-Negative samples",          # 8
    "Serous effusion-Diseased cells",            # 9
    "Serous effusion-Breast cancer",             # 10
    "Thyroid gland-Papillary cancer",            # 11
    "Thyroid gland-Negative samples",            # 12
    "Thyroid gland-Suspicious for Malignancy",   # 13
    "Urine-Negative",                            # 14
    "Urine-SHGUC",                               # 15
    "Urine-AUC",                                 # 16
    "respiratory tract-Negative samples",        # 17
    "respiratory tract-Diseased cells",          # 18
    "respiratory tract-adenocarcinoma",          # 19
    # Novel 类别 (11)
    "hsil_scc_omn",                              # 20
    "monilia",                                   # 21
    "Serous effusion-Ovarian cancer",            # 22
    "Serous effusion-adenocarcinoma",            # 23
    "Thyroid gland-Suspicious papillary cancer", # 24
    "Thyroid gland-AUC",                         # 25
    "Thyroid gland-Malignant tumour",            # 26
    "Thyroid gland-NS",                          # 27
    "Urine-HGUC",                                # 28
    "respiratory tract-Squamous cell cinoma",    # 29
    "respiratory tract-Small cell carcinoma",    # 30
]

# ========== 模型配置 ==========
model = dict(
    type='YOLOWorldDetector',
    mm_neck=True,
    num_train_classes=num_training_classes,
    num_test_classes=num_classes,
    data_preprocessor=dict(type='YOLOWDetDataPreprocessor'),
    backbone=dict(
        _delete_=True,
        type='MultiModalYOLOBackbone',
        image_model={{_base_.model.backbone}},
        text_model=dict(
            type='HuggingCLIPLanguageBackbone',
            model_name='openai/clip-vit-base-patch32',
            frozen_modules=['all'],
        )),
    neck=dict(type='YOLOWorldDualPAFPN',
              guide_channels=text_channels,
              embed_channels=neck_embed_channels,
              num_heads=neck_num_heads,
              block_cfg=dict(
                  type='MaxSigmoidCSPLayerWithTwoConv'),
              text_enhancder=dict(
                  type='ImagePoolingAttentionModule',
                  embed_channels=256,
                  num_heads=8)),
    bbox_head=dict(
        type='YOLOWorldHead',
        head_module=dict(type='YOLOWorldHeadModule',
                         embed_dims=text_channels,
                         num_classes=num_training_classes)),
    train_cfg=dict(
        assigner=dict(num_classes=num_training_classes)),
    test_cfg=dict(
        score_thr=0.001,
        nms_pre=2000,
        nms=dict(type='nms', iou_threshold=0.7),
        max_per_img=300,
        multi_label=True
    ))

# ========== 数据管道配置 ==========
text_transform = [
    dict(type='RandomLoadText',
         num_neg_samples=(num_classes, num_classes),
         max_num_samples=num_training_classes,
         padding_to_max=True,
         padding_value=''),
    dict(type='mmdet.PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape',
                    'img_shape', 'flip',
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
        border=(-_base_.img_scale[0] // 2,
                -_base_.img_scale[1] // 2),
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

# ========== 数据集配置 ==========
coco_train_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        metainfo=dict(classes=classes),
        type='YOLOv5CocoDataset',
        data_root=DATA_ROOT,
        ann_file='annotations/train.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False,
                        min_size=32)),
    class_text_path=(
        'data/text/tct_ngc_v3_expanded_all_classes.json'),
    pipeline=train_pipeline)

train_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=train_batch_size_per_gpu,
    num_workers=4,
    pin_memory=False,
    collate_fn=dict(type='yolow_collate'),
    dataset=coco_train_dataset)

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
        ann_file='annotations/test.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=False,
                        min_size=32)),
    class_text_path=(
        'data/text/tct_ngc_v3_expanded_all_classes.json'),
    pipeline=test_pipeline)

val_dataloader = dict(
    batch_size=8,
    num_workers=2,
    persistent_workers=False,
    pin_memory=False,
    dataset=coco_val_dataset)

test_dataloader = val_dataloader

# ========== 训练策略配置 ==========
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(
        type='LoggerHook',
        interval=50,
        log_metric_by_epoch=True,
        out_dir=None),
    param_scheduler=dict(
        scheduler_type='cosine',
        lr_factor=0.01,
        max_epochs=max_epochs),
    checkpoint=dict(
        max_keep_ckpts=3,
        save_best='coco/bbox_mAP',
        interval=save_epoch_intervals,
        save_optimizer=True,
        save_param_scheduler=True),
    visualization=dict(type='mmdet.DetVisualizationHook'))

custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.9999,
        update_buffers=True,
        strict_load=False,
        priority=49)
]

# ========== 训练参数 ==========
train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=1)

# ========== 优化器配置 ==========
optim_wrapper = dict(
    accumulative_counts=2,
    clip_grad=dict(max_norm=10.0),
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        custom_keys={
            'backbone.text_model': dict(lr_mult=0),
            'logit_scale': dict(weight_decay=0.0)
        }),
    constructor='YOLOWv5OptimizerConstructor')

# ========== 评估配置 ==========
# 排除 negative 类 (5个)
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
    ann_file=get_data_path('annotations', 'test.json'),
    exclude_class_id=negative_classes,
    classwise=True,
    metric='bbox'
)

test_evaluator = val_evaluator

# ========== 运行时配置 ==========
log_level = 'INFO'
log_processor = dict(
    type='LogProcessor',
    window_size=50,
    by_epoch=True)

default_scope = 'mmyolo'
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='spawn',
                opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))

find_unused_parameters = True

work_dir = 'work_dirs/yolo_world_l_tct_ngc_v3_31class_oracle'

resume = False
