# ========== 基础配置 ==========
"""
使用Qwen2-0.5B文本编码器的YOLO-World优化配置

这个配置基于诊断报告的建议进行了优化：
1. 大幅提升学习率到1.5e-3以解决欠拟合问题
2. 增加训练轮数到120轮
3. 添加warmup调度器以稳定训练
4. 简化优化器配置

优化时间：2025-08-05
"""
_base_ = (
    '../../third_party/mmyolo/configs/yolov8/'
    'yolov8_l_syncbn_fast_8xb16-500e_coco.py')

# ========== 导入配置 ==========
# 导入自定义的模块
custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

# ========== 模型参数 ==========
num_classes = 24
num_training_classes = 24  # 与检测类别数保持一致
max_epochs = 100  # 增加训练轮数以充分学习
close_mosaic_epochs = 10  # 最后10轮关闭Mosaic增强
save_epoch_intervals = 1
text_channels = 512  # Qwen输出维度
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]

# ========== 训练参数 ==========
# 关键改进：大幅提升学习率
base_lr = 8.3e-5
weight_decay = 0.05
train_batch_size_per_gpu = 20  # Qwen-0.5B显存需求较小

# ========== 预训练权重 ==========
# 预训练权重路径
load_from='/home/25_liwenjie/code/YOLO-World-Medical/pretrained_models/yolo_world_l_clip_base_dual_vlpan_2e-3adamw_32xb16_100e_o365_goldg_train_pretrained-0e566235.pth'
persistent_workers = True

# 可视化配置
visualizer = dict(
    type='mmdet.DetLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),  # 本地保存
        dict(type='TensorboardVisBackend')  # 同时支持Tensorboard
    ],
    name='visualizer')

# ========== 类别定义 ==========
# 24类医疗细胞类别定义（已移除 respiratory tract-Suspicious for Malignancy）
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
        _delete_=True,
        type='MultiModalYOLOBackbone',
        image_model={{_base_.model.backbone}},
        text_model=dict(
            type='QwenLanguageBackbone',  # 使用新的Qwen编码器
            model_name='Qwen/Qwen2-0.5B',  # Qwen2-0.5B模型
            embed_dims=512,  # 输出特征维度
            aggregation_method='mean',  # 文本特征聚合方法
            max_length=512,  # 最大文本长度
            frozen_modules=['all'],  # 冻结所有模块，类似CLIP-base
            use_lora=False,  # 不使用LoRA
        )),
    neck=dict(type='YOLOWorldDualPAFPN',
              guide_channels=text_channels,
              embed_channels=neck_embed_channels,
              num_heads=neck_num_heads,
              block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv'),
              text_enhancder=dict(type='ImagePoolingAttentionModule',
                                  embed_channels=256,
                                  num_heads=8)),
    bbox_head=dict(type='YOLOWorldHead',
                   head_module=dict(type='YOLOWorldHeadModule',
                                    embed_dims=text_channels,
                                    num_classes=num_training_classes)),
    train_cfg=dict(assigner=dict(num_classes=num_training_classes)),
    test_cfg=dict(
        score_thr=0.001,
        nms_pre=30000,
        nms=dict(type='nms', iou_threshold=0.7),
        max_per_img=300,
        multi_label=True
    ))

# ========== 数据管道配置 ==========
# 数据处理配置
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

# ========== 数据集配置 ==========
coco_train_dataset = dict(_delete_=True,
                          type='MultiModalDataset',
                          dataset=dict(
                              metainfo=dict(classes=classes),
                              type='YOLOv5CocoDataset',
                              data_root='/home/25_liwenjie/datasets/all_5',
                              ann_file='train.json',
                              data_prefix=dict(img='images/train'),
                              filter_cfg=dict(filter_empty_gt=False,
                                              min_size=32)),  # 保持原有设置
                          class_text_path='/home/25_liwenjie/code/YOLO-World-Medical/data/texts/24_classes_name.json',
                          pipeline=train_pipeline)

train_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=train_batch_size_per_gpu,
    num_workers=8,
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

coco_val_dataset = dict(_delete_=True,
                        type='MultiModalDataset',
                        dataset=dict(
                            type='YOLOv5CocoDataset',
                            metainfo=dict(classes=classes),
                            data_root='/home/25_liwenjie/datasets/all_5',
                            ann_file='test.json',
                            data_prefix=dict(img='images/test'),
                            filter_cfg=dict(filter_empty_gt=False, 
                                            min_size=32)),  # 保持原有设置
                        class_text_path='/home/25_liwenjie/code/YOLO-World-Medical/data/texts/24_classes_name.json',
                        pipeline=test_pipeline)

val_dataloader = dict(
    batch_size=12,  # 增大验证batch_size，从默认的1增加到32
    num_workers=8,  # 增加数据加载线程
    persistent_workers=True,
    dataset=coco_val_dataset)

test_dataloader = val_dataloader

# ========== 训练策略配置 ==========
# 训练钩子配置 - 优化的学习率调度器
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(
        type='LoggerHook',
        interval=50,
        log_metric_by_epoch=True,
        out_dir=None),
    param_scheduler=dict(
        type='YOLOv5ParamSchedulerHook',
        scheduler_type='cosine',
        lr_factor=0.01,
        max_epochs=max_epochs,
        warmup_epochs=5.0,  # 添加5轮warmup以稳定训练
        warmup_momentum=0.8,
        warmup_bias_lr=0.1),
    # 方案2: Polynomial衰减（备选）
    # param_scheduler=dict(
    #     type='PolyLR',
    #     eta_min=base_lr * 0.01,
    #     power=0.9,
    #     max_epochs=max_epochs,
    #     warmup='linear',
    #     warmup_epochs=5,
    #     warmup_ratio=0.001),
    
    # 方案3: MultiStep（备选）
    # param_scheduler=dict(
    #     type='MultiStepLR',
    #     milestones=[80, 100],
    #     gamma=0.1,
    #     warmup='linear',
    #     warmup_epochs=5,
    #     warmup_ratio=0.001),
    checkpoint=dict(
        max_keep_ckpts=-1,
        save_best='auto',  # 自动保存最佳模型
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
    dynamic_intervals=[((max_epochs - close_mosaic_epochs),
                        _base_.val_interval_stage2)])

# ========== 优化器配置 ==========
# 优化器配置 - 添加YOLOWv5OptimizerConstructor防止梯度NaN
optim_wrapper = dict(
    accumulative_counts=3,  # Qwen-0.5B显存需求较小
    clip_grad=dict(max_norm=1.0, norm_type=2),
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        eps=1e-8,
        betas=(0.9, 0.999),
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        # 为文本编码器设置较小的学习率防止梯度爆炸
        custom_keys={
            'backbone.text_model': dict(lr_mult=0.01),
            'logit_scale': dict(weight_decay=0.0)
        }),
    constructor='YOLOWv5OptimizerConstructor')

# ========== 评估配置 ==========
# 评估器配置
val_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file='/home/25_liwenjie/datasets/all_5/test.json',
    metric='bbox')

test_evaluator = val_evaluator

# ========== 运行时配置 ==========
# 工作目录和环境配置
work_dir = './work_dirs/yolo_world_l_qwen_0.5b_optimized'
log_level = 'INFO'
log_processor = dict(
    type='LogProcessor',
    window_size=50,
    by_epoch=True)

default_scope = 'mmyolo'
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))

# 是否恢复训练
resume = False

# 优化说明
"""
主要优化点：
1. 学习率从8.3e-5提升到1.5e-3（提升18倍）
2. 训练轮数从50增加到120轮
3. 添加3轮warmup以稳定早期训练
4. 简化优化器配置，移除可能导致学习率过低的paramwise设置
5. 添加save_best='auto'自动保存最佳检查点
"""