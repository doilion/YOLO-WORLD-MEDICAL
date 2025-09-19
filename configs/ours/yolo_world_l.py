"""
YOLO-World基础配置 - 冻结文本编码器
专门用于医学细胞检测，支持24种细胞类型
冻结CLIP文本编码器参数，适用于快速微调
"""

# ========== 基础配置 ==========
_base_ = (
    '../../third_party/mmyolo/configs/yolov8/'
    'yolov8_l_syncbn_fast_8xb16-500e_coco.py')

# ========== 导入配置 ==========
custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

# ========== 模型参数 ==========
num_classes = 24
num_training_classes = 24  # 与检测类别数保持一致
max_epochs = 50
close_mosaic_epochs = 10
save_epoch_intervals = 1
text_channels = 512
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]

# ========== 训练参数 ==========
base_lr = 5e-5  # 按batch_size比例调整: 5e-5 * (4/3)
weight_decay = 0.05
train_batch_size_per_gpu = 3  # 微调以避免显存碎片化
persistent_workers = True

# ========== 预训练权重 ==========
load_from='/root/code/YOLO-World/pretrained_models/yolo_world_l_clip_base_dual_vlpan_2e-3adamw_32xb16_100e_o365_goldg_train_pretrained-0e566235.pth'

# ========== 可视化配置 ==========
visualizer = dict(
    type='mmdet.DetLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),  # 本地保存
        dict(type='TensorboardVisBackend')  # 同时支持Tensorboard
    ],
    name='visualizer')

# ========== 类别定义 ==========
classes = [
    "normal",
    "ascus",
    "asch",
    "lsil", 
    "hsil_scc_omn",
    "dysbacteriosis_herpes_act",
    "ec",
    "Serous effusion-Diseased cells",
    "Serous effusion-Ovarian cancer",
    "Thyroid gland-Suspicious for Malignancy",
    "Thyroid gland-Malignant tumour",
    "Urine-SHGUC",
    "respiratory tract-Diseased cells",
    "agc_adenocarcinoma_em",
    "vaginalis",
    "monilia",
    "Serous effusion-Breast cancer",
    "Serous effusion-adenocarcinoma",
    "Thyroid gland-Papillary cancer",
    "Urine-AUC",
    "Urine-HGUC",
    "respiratory tract-Small cell carcinoma",
    "respiratory tract-Squamous cell cinoma",
    "respiratory tract-adenocarcinoma"
]

# ========== 模型配置 ==========
model = dict(
    type='YOLOWorldDetector',
    mm_neck=True,
    num_train_classes=num_training_classes,
    num_test_classes=num_classes,
    data_preprocessor=dict(
        type='YOLOWDetDataPreprocessor',
        pad_mask=False),    backbone=dict(
        _delete_=True,
        type='MultiModalYOLOBackbone',
        image_model={{_base_.model.backbone}},
        text_model=dict(
            type='HuggingCLIPLanguageBackbone',
            model_name='openai/clip-vit-base-patch32',
            frozen_modules=['all'])),  # 冻结文本编码器
    neck=dict(
        type='YOLOWorldDualPAFPN',
        guide_channels=text_channels,
        embed_channels=neck_embed_channels,
        num_heads=neck_num_heads,
        block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv'),
        text_enhancder=dict(
            type='ImagePoolingAttentionModule',
            embed_channels=256,
            num_heads=8),
        use_checkpoint=False),  # 避免引入Qwen
    bbox_head=dict(
        type='YOLOWorldHead',
        head_module=dict(
            type='YOLOWorldHeadModule',
            embed_dims=text_channels,
            num_classes=num_training_classes)),
    train_cfg=dict(
        assigner=dict(
            type='BatchTaskAlignedAssigner',
            num_classes=num_training_classes)),
    test_cfg=dict(
        multi_label=True,
        nms_pre=30000,
        score_thr=0.001,
        nms=dict(type='nms',
                 iou_threshold=0.7),
        max_per_img=300))

# ========== 数据管道配置 ==========
# 文本转换
text_transform = [
    dict(
        type='RandomLoadText',
        num_neg_samples=(num_classes, num_classes),
        max_num_samples=num_training_classes,
        padding_to_max=True,
        padding_value=''),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'flip',
                   'flip_direction', 'texts'))
]

# Mosaic和仿射变换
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
        scaling_ratio_range=(1 - _base_.affine_scale, 1 + _base_.affine_scale),
        border=(-_base_.img_scale[0] // 2, -_base_.img_scale[1] // 2),
        border_val=(114, 114, 114))
]

# 训练管道
train_pipeline = [
    *_base_.pre_transform,
    *mosaic_affine_transform,
    dict(
        type='YOLOv5MultiModalMixUp',
        prob=_base_.mixup_prob,
        pre_transform=[
            *_base_.pre_transform,
            *mosaic_affine_transform
        ]),
    *_base_.last_transform[:-1],
    *text_transform
]

train_pipeline_stage2 = [
    *_base_.train_pipeline_stage2[:-1],
    *text_transform
]

# ========== 数据集配置 ==========
# 训练数据集
coco_train_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5CocoDataset',
        metainfo=dict(classes=classes),
        data_root='/root/datasets/all_5',
        ann_file='train.json',
        data_prefix=dict(img='images/train'),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)),
    class_text_path='/root/code/YOLO-World/data/texts/24_classes_name.json',
    pipeline=train_pipeline)

# 训练数据加载器
train_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=train_batch_size_per_gpu,
    num_workers=_base_.train_num_workers,
    collate_fn=dict(type='yolow_collate'),
    dataset=coco_train_dataset)

# 验证管道
test_pipeline = [
    *_base_.test_pipeline[:-1],
    dict(type='LoadText'),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'texts'))
]

# 验证数据集
coco_val_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5CocoDataset',
        metainfo=dict(classes=classes),
        data_root='/root/datasets/all_5',
        ann_file='test.json',
        data_prefix=dict(img='images/test'),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)),
    class_text_path='/root/code/YOLO-World/data/texts/24_classes_name.json',
    pipeline=test_pipeline)

# 验证数据加载器
val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=persistent_workers,
    dataset=coco_val_dataset)

test_dataloader = val_dataloader

# ========== 训练策略配置 ==========
# 默认钩子
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=save_epoch_intervals,
        max_keep_ckpts=3,
        save_best='auto',
        save_optimizer=True,  # 添加保存优化器参数
        by_epoch=True),
    logger=dict(
        type='LoggerHook',
        interval=50,
        log_metric_by_epoch=True))

# 自定义钩子
custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.9999,
        update_buffers=True,
        strict_load=False,
        priority=49),
    dict(
        type='mmdet.PipelineSwitchHook',
        switch_epoch=max_epochs - close_mosaic_epochs,
        switch_pipeline=train_pipeline_stage2)
]

# 训练配置
train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=1,
    dynamic_intervals=[
        ((max_epochs - close_mosaic_epochs),
         _base_.val_interval_stage2)])

# ========== 优化器配置 ==========
optim_wrapper = dict(
    optimizer=dict(
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        custom_keys={
            'backbone.text_model': dict(lr_mult=0.01),
            'logit_scale': dict(weight_decay=0.0)
        }),
    constructor='YOLOWv5OptimizerConstructor')

# ========== 评估配置 ==========
val_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file='/root/datasets/all_5/test.json',
    metric='bbox')

# ========== 运行时配置 ==========
default_scope = 'mmyolo'

# 工作目录
work_dir = 'work_dirs/yolo_world_l_medical'

# 日志配置
log_level = 'INFO'