"""
YOLO-World配置 - Qwen2-0.5B预计算特征 + 长尾损失函数
使用Qwen2-0.5B预计算的文本特征，结合长尾分布损失函数
专门用于医学细胞检测，解决1608:1的极度不平衡问题

优势：
- Qwen2-0.5B: 更好的中文理解能力
- 预计算特征: 显存节省2-4GB，训练速度提升30%
- 长尾损失: 基于286,941个样本的真实统计
"""

# ========== 基础配置 ==========
_base_ = ('../../third_party/mmyolo/configs/yolov8/'
          'yolov8_l_syncbn_fast_8xb16-500e_coco.py')

# ========== 导入配置 ==========
custom_imports = dict(
    imports=[
        'yolo_world', 
        'yolo_world.models.backbones.precomputed_backbone',
        'yolo_world.models.losses.long_tail_losses'  # 导入长尾损失
    ],
    allow_failed_imports=False)

# ========== 模型参数 ==========
num_classes = 24
num_training_classes = 24
max_epochs = 100
close_mosaic_epochs = 10
save_epoch_intervals = 1
text_channels = 512
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]

# ========== 训练参数 ==========
base_lr = 8e-4  # 保守设置: 1.5e-4 * 8 * 0.67 = 8e-4
weight_decay = 0.05
train_batch_size_per_gpu = 12  # 预计算特征节省显存，可以增大batch
val_batch_size_per_gpu = 12
persistent_workers = True

# ========== 预训练权重 ==========
load_from = '/root/code/YOLO-World/pretrained_models/yolo_world_l_clip_base_dual_vlpan_2e-3adamw_32xb16_100e_o365_goldg_train_pretrained-0e566235.pth'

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
            type='PrecomputedLanguageBackbone',
            # 使用Qwen2-0.5B预计算特征
            text_embed_path='embeddings/text/24_classes_qwen2_0.5b_features.pth',  # Qwen2-0.5B特征
            test_embed_path=None,
            default_class_index=0
        )),
    neck=dict(
        type='YOLOWorldDualPAFPN',
        guide_channels=text_channels,
        embed_channels=neck_embed_channels,
        num_heads=neck_num_heads,
        block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv'),
        text_enhancder=dict(
            type='ImagePoolingAttentionModule',
            embed_channels=256,
            num_heads=8)),
    bbox_head=dict(
        type='YOLOWorldHead',
        head_module=dict(
            type='YOLOWorldHeadModule',
            embed_dims=text_channels,
            num_classes=num_training_classes),
        prior_generator=dict(
            type='mmdet.MlvlPointGenerator', offset=0.5, strides=[8, 16, 32]),
        bbox_coder=dict(type='DistancePointBBoxCoder'),
        
        # ========== 长尾损失函数配置 (优化版) ==========
        loss_cls=dict(
            type='MedicalLongTailLoss',
            # CB-Focal Loss参数 - 调优后
            alpha=0.5,        # 从0.25→0.5，增强正样本权重
            gamma=1.5,        # 从2.0→1.5，减少难易样本差异
            beta=0.999,       # 从0.9999→0.999，让effective_num更有效
            cb_focal_weight=1.0,
            # EQL参数 - 调优后
            lambda_eq=0.5,    # 从1.0→0.5，减少负样本抑制
            tail_threshold=0.02,  # 从0.01→0.02，扩大长尾类别范围
            eql_weight=0.3,       # 从0.7→0.3，减少EQL干扰
            # 医学优先级权重
            medical_priority_weight=0.5,  # 从0.3→0.5，增强医学重要性
            # 基础参数 - 关键修复
            use_sigmoid=True,
            reduction='none',
            loss_weight=1.0,      # 从0.5→1.0，恢复正常权重（最关键！）
            # 使用真实频率统计
            use_class_freq=True,
            freq_file='data/class_frequency_train.json'),
        
        # 保持原始的bbox和dfl损失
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
            loss_weight=1.5 / 4)),
    
    train_cfg=dict(
        assigner=dict(
            type='BatchTaskAlignedAssigner',
            num_classes=num_training_classes,
            use_ciou=True,
            topk=10,
            alpha=1.0,
            beta=6.0)),
    test_cfg=dict(
        score_thr=0.001,
        nms_pre=30000,
        nms=dict(type='nms', iou_threshold=0.7),
        max_per_img=300,
        multi_label=True))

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

# ========== 数据管道配置 ==========
text_transform = [
    dict(type='RandomLoadText',
         num_neg_samples=(num_classes, num_classes),
         max_num_samples=num_training_classes,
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
        scaling_ratio_range=(1 - _base_.affine_scale, 1 + _base_.affine_scale),
        border=(-_base_.img_scale[0] // 2, -_base_.img_scale[1] // 2),
        border_val=(114, 114, 114))
]

# 增强的数据管道 - 应对长尾分布
train_pipeline = [
    *_base_.pre_transform,
    *mosaic_affine_transform,
    dict(
        type='YOLOv5MultiModalMixUp',
        prob=0.15,  # 稍微增加MixUp概率
        pre_transform=[*_base_.pre_transform, *mosaic_affine_transform]),
    *_base_.last_transform[:-1],
    *text_transform
]

train_pipeline_stage2 = [*_base_.train_pipeline_stage2[:-1], *text_transform]

# ========== 数据集配置 ==========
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

train_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=train_batch_size_per_gpu,
    num_workers=4,
    pin_memory=True,
    collate_fn=dict(type='yolow_collate'),
    dataset=coco_train_dataset)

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
        data_root='/root/datasets/all_5',
        ann_file='test.json',
        data_prefix=dict(img='images/test'),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)),
    class_text_path='/root/code/YOLO-World/data/texts/24_classes_name.json',
    pipeline=test_pipeline)

val_dataloader = dict(
    batch_size=val_batch_size_per_gpu,
    num_workers=4,
    persistent_workers=persistent_workers,
    pin_memory=True,
    dataset=coco_val_dataset)

test_dataloader = val_dataloader

# ========== 训练策略配置 ==========
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(
        type='YOLOv5ParamSchedulerHook',
        scheduler_type='cosine',
        lr_factor=0.01,
        max_epochs=max_epochs),
    checkpoint=dict(
        type='CheckpointHook',
        interval=save_epoch_intervals,
        save_best='coco/bbox_mAP',
        rule='greater',
        max_keep_ckpts=5),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='mmdet.DetVisualizationHook', draw=False))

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

train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=1,
    dynamic_intervals=[((max_epochs - close_mosaic_epochs),
                        _base_.val_interval_stage2)])

# ========== 优化器配置 ==========
# 使用AdamW优化器，结合余弦退火
optim_wrapper = dict(
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    constructor='YOLOWv5OptimizerConstructor')

# ========== 评估配置 ==========
val_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file='/root/datasets/all_5/test.json',
    metric='bbox',
    classwise=True)  # 显示每个类别的详细指标

test_evaluator = val_evaluator

# ========== 可视化配置 ==========
visualizer = dict(
    type='mmdet.DetLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend',
             save_dir='./tb_logs/precomputed_long_tail')
    ],
    name='visualizer')

# ========== 其他配置 ==========
find_unused_parameters = False
work_dir = './work_dirs/yolo_world_l_long_tail_fixed_v1'
resume = False