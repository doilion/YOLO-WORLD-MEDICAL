"""
使用Qwen2-0.5B + Prompt Learning的YOLO-World配置

这个配置实现了类似CoOp的Prompt Learning策略：
1. 使用可学习的soft prompt tokens（10个token）
2. 冻结Qwen2-0.5B模型参数，仅训练prompt embeddings
3. 支持完整的训练状态保存和恢复
4. 显著降低显存需求和训练时间
"""

# 继承基础的YOLOv8配置（所有配置文件都使用相同的base）
_base_ = (
    '../../third_party/mmyolo/configs/yolov8/'
    'yolov8_l_syncbn_fast_8xb16-500e_coco.py')

# 导入自定义的模块
custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

# ========== 基础参数配置 ==========
num_classes = 24
num_training_classes = 24  
max_epochs = 100
close_mosaic_epochs = 10
save_epoch_intervals = 1
text_channels = 512  # Qwen输出维度
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]

# Prompt Learning特定参数
prompt_length = 10
prompt_init = 'random'
prompt_dropout = 0.1

# 训练参数
base_lr = 3.32e-5  # 为prompt learning优化的学习率
weight_decay = 0.01
train_batch_size_per_gpu = 4
persistent_workers = True

# 预训练权重路径
load_from = '/home/25_liwenjie/code/YOLO-World-Medical/pretrained_models/yolo_world_l_clip_base_dual_vlpan_2e-3adamw_32xb16_100e_o365_goldg_train_pretrained-0e566235.pth'

# ========== 24类医疗细胞类别定义 ==========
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
    data_preprocessor=dict(type='YOLOWDetDataPreprocessor'),
    
    backbone=dict(
        _delete_=True,  # 删除基础配置的backbone
        type='MultiModalYOLOBackbone',
        image_model={{_base_.model.backbone}},  # 使用基础配置的图像backbone
        text_model=dict(
            type='QwenPromptLearningBackbone',
            model_name='Qwen/Qwen2-0.5B',
            embed_dims=512,
            prompt_length=prompt_length,
            prompt_init=prompt_init,
            prompt_dropout=prompt_dropout,
            frozen_modules=['all'],  # 冻结Qwen所有参数
            aggregation_method='mean',
            max_length=512,
        )
    ),
    
    neck=dict(
        type='YOLOWorldDualPAFPN',
        in_channels=[256, 512, _base_.last_stage_out_channels],
        out_channels=[256, 512, _base_.last_stage_out_channels],
        guide_channels=text_channels,
        embed_channels=neck_embed_channels,
        num_heads=neck_num_heads,
        block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv'),
        text_enhancder=dict(
            type='ImagePoolingAttentionModule',
            embed_channels=256,
            num_heads=8
        )
    ),
    
    bbox_head=dict(
        type='YOLOWorldHead',
        head_module=dict(
            type='YOLOWorldHeadModule',
            embed_dims=text_channels,
            num_classes=num_training_classes
        )
    ),
    
    train_cfg=dict(
        assigner=dict(
            num_classes=num_training_classes
        )
    ),
    
    test_cfg=dict(
        score_thr=0.001,
        nms_pre=30000,
        nms=dict(type='nms', iou_threshold=0.7),
        max_per_img=300,
        multi_label=True
    )
)

# ========== 数据处理流水线 ==========
text_transform = [
    dict(
        type='RandomLoadText',
        num_neg_samples=(num_classes, num_classes),
        max_num_samples=num_training_classes,
        padding_to_max=True,
        padding_value=''
    ),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'flip',
                   'flip_direction', 'texts')
    )
]

mosaic_affine_transform = [
    dict(
        type='MultiModalMosaic',
        img_scale=_base_.img_scale,
        pad_val=114.0,
        pre_transform=_base_.pre_transform
    ),
    dict(
        type='YOLOv5RandomAffine',
        max_rotate_degree=0.0,
        max_shear_degree=0.0,
        max_aspect_ratio=100.,
        scaling_ratio_range=(1 - _base_.affine_scale, 1 + _base_.affine_scale),
        border=(-_base_.img_scale[0] // 2, -_base_.img_scale[1] // 2),
        border_val=(114, 114, 114)
    )
]

train_pipeline = [
    *_base_.pre_transform,
    *mosaic_affine_transform,
    dict(
        type='YOLOv5MultiModalMixUp',
        prob=_base_.mixup_prob,
        pre_transform=[*_base_.pre_transform, *mosaic_affine_transform]
    ),
    *_base_.last_transform[:-1],
    *text_transform
]

train_pipeline_stage2 = [
    *_base_.train_pipeline_stage2[:-1],
    *text_transform
]

test_pipeline = [
    *_base_.test_pipeline[:-1],
    dict(type='LoadText'),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'texts')
    )
]

# ========== 数据集配置 ==========
coco_train_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5CocoDataset',
        metainfo=dict(classes=classes),
        data_root='/home/25_liwenjie/datasets/all_5',
        ann_file='train.json',
        data_prefix=dict(img='images/train'),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)
    ),
    class_text_path='/home/25_liwenjie/code/YOLO-World-Medical/data/texts/24_classes_name.json',
    pipeline=train_pipeline
)

coco_val_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5CocoDataset',
        metainfo=dict(classes=classes),
        data_root='/home/25_liwenjie/datasets/all_5',
        ann_file='test.json',
        data_prefix=dict(img='images/test'),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)
    ),
    class_text_path='/home/25_liwenjie/code/YOLO-World-Medical/data/texts/24_classes_name.json',
    pipeline=test_pipeline
)

# ========== 数据加载器配置 ==========
train_dataloader = dict(
    batch_size=train_batch_size_per_gpu,
    num_workers=4,
    persistent_workers=persistent_workers,
    collate_fn=dict(type='yolow_collate'),
    dataset=coco_train_dataset
)

val_dataloader = dict(
    batch_size=4,
    num_workers=2,
    persistent_workers=False,
    dataset=coco_val_dataset
)

test_dataloader = val_dataloader

# ========== 优化器配置（为prompt learning优化）==========
optim_wrapper = dict(
    accumulative_counts=3,  # 梯度累积
    clip_grad=dict(max_norm=1.0),  # 梯度裁剪
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        eps=1e-8,
        betas=(0.9, 0.999),
        batch_size_per_gpu=train_batch_size_per_gpu
    ),
    paramwise_cfg=dict(
        base_total_batch_size=64,
        custom_keys={
            'backbone.text_model.prompt_embeddings': dict(lr_mult=1.0),
            'backbone.text_model': dict(lr_mult=0.01),
            'logit_scale': dict(weight_decay=0.0)
        }
    ),
    constructor='YOLOWv5OptimizerConstructor'
)

# ========== 训练配置 ==========
train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=1,
    dynamic_intervals=[((max_epochs - close_mosaic_epochs), _base_.val_interval_stage2)]
)

# ========== 钩子配置 ==========
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(
        type='LoggerHook',
        interval=50,
        log_metric_by_epoch=True
    ),
    param_scheduler=dict(
        type='YOLOv5ParamSchedulerHook',
        scheduler_type='cosine',
        lr_factor=0.01,
        max_epochs=max_epochs,
        warmup_epochs=5.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1
    ),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,              # 每轮都保存
        save_last=True,          # 保存最新的检查点为 latest.pth
        max_keep_ckpts=-1,       # 保留所有检查点
        save_best='coco/bbox_mAP',  # 同时保存最佳模型
        rule='greater',          # mAP越大越好
        save_optimizer=True,     # 保存优化器状态
        save_param_scheduler=True,  # 保存调度器状态
        by_epoch=True,
        published_keys=['meta', 'state_dict']
    ),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='mmdet.DetVisualizationHook')
)

custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.9999,
        update_buffers=True,
        strict_load=False,
        priority=49
    ),
    dict(
        type='mmdet.PipelineSwitchHook',
        switch_epoch=max_epochs - close_mosaic_epochs,
        switch_pipeline=train_pipeline_stage2
    )
]

# ========== 评估配置 ==========
val_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file='/home/25_liwenjie/datasets/all_5/test.json',
    metric='bbox'
)

test_evaluator = val_evaluator

# ========== 运行环境配置 ==========
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(type='TensorboardVisBackend')
]

visualizer = dict(
    type='mmdet.DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer'
)

log_processor = dict(
    type='LogProcessor',
    window_size=50,
    by_epoch=True
)

log_level = 'INFO'
work_dir = './work_dir/yolo_world_l_qwen_0.5b_prompt_learning'

# ========== 恢复训练配置 ==========
resume = False  # 设为True或具体路径可恢复训练
# resume = 'auto'  # 自动查找最新检查点
# resume = './work_dir/yolo_world_l_qwen_0.5b_prompt_learning/latest.pth'