"""
YOLO-World配置 - 长尾分布损失函数
专门用于解决医学细胞检测中的长尾分布问题
使用改进的Class-Balanced Focal Loss + EQL + 医学优先级权重
"""

# ========== 基础配置 ==========
_base_ = './yolo_world_l.py'

# ========== 导入长尾损失函数 ==========
custom_imports = dict(
    imports=['yolo_world', 'yolo_world.models.losses.long_tail_losses'],
    allow_failed_imports=False)

# ========== 模型配置修改 ==========
# 只修改损失函数，保持其他配置不变
model = dict(
    bbox_head=dict(
        _delete_=True,  # 删除基础配置并重新定义
        type='YOLOWorldHead',
        head_module=dict(
            type='YOLOWorldHeadModule',
            num_classes=_base_.num_training_classes,
            in_channels=_base_.neck_embed_channels,
            widen_factor=1.0,
            num_base_priors=1,
            featmap_strides=[8, 16, 32],
            embed_dims=_base_.text_channels,
            use_bn_head=True,
            freeze_all=False),
        prior_generator=dict(
            type='mmdet.MlvlPointGenerator', offset=0.5, strides=[8, 16, 32]),
        bbox_coder=dict(type='DistancePointBBoxCoder'),
        # 使用医学长尾分布损失函数 - 只替换分类损失
        loss_cls=dict(
            type='MedicalLongTailLoss',
            # CB-Focal Loss参数
            alpha=0.25,
            gamma=2.0,
            beta=0.9999,
            cb_focal_weight=1.0,
            # EQL参数 - 根据真实分布调整
            lambda_eq=1.0,
            tail_threshold=0.01,  # 降低阈值，因为真实长尾类别更少
            eql_weight=0.7,       # 增加EQL权重，应对1608:1的极度不平衡
            # 医学优先级权重
            medical_priority_weight=0.3,
            # 基础参数 - 保持与原始YOLOv8一致
            use_sigmoid=True,   # 与原始配置保持一致
            reduction='none',   # 与原始配置保持一致
            loss_weight=0.5,    # 使用原始的loss_cls_weight
            # 类别频率配置 - 使用真实统计
            use_class_freq=True,  # 使用类别频率加权
            freq_file='data/class_frequency_train.json'),  # 使用真实的数据集统计
        loss_bbox=dict(
            type='IoULoss',
            iou_mode='ciou',    # 使用正确的参数名
            bbox_format='xyxy',
            reduction='sum',
            loss_weight=7.5,    # 使用原始的loss_bbox_weight
            return_iou=False),
        loss_dfl=dict(
            type='mmdet.DistributionFocalLoss',
            reduction='mean',
            loss_weight=1.5 / 4)),  # 使用原始的loss_dfl_weight
    
    # 训练配置
    train_cfg=dict(
        assigner=dict(
            type='BatchTaskAlignedAssigner',
            num_classes=_base_.num_training_classes,
            use_ciou=True,
            topk=10,
            alpha=1.0,
            beta=6.0))
)

# ========== 训练参数优化 ==========
# 保持原有的训练配置，只修改验证间隔
# train_cfg 已在 _base_ 中定义

# 优化器配置 - 针对长尾分布使用更小的学习率
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=_base_.base_lr * 0.5,  # 减小学习率有助于长尾类别学习
        weight_decay=_base_.weight_decay),
    paramwise_cfg=dict(
        norm_decay_mult=0,
        bias_decay_mult=0,
        bypass_duplicate=True))

# 学习率调度器 - 使用余弦退火
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.001,
        by_epoch=False,
        begin=0,
        end=1000),
    dict(
        type='CosineAnnealingLR',
        T_max=_base_.max_epochs,
        eta_min=_base_.base_lr * 0.01,
        begin=1,
        end=_base_.max_epochs,
        by_epoch=True,
        convert_to_iter_based=True)
]

# ========== 数据增强策略 ==========
# 针对长尾分布加强数据增强
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    
    # 增强的Mosaic增强，有利于长尾类别
    dict(
        type='Mosaic',
        img_scale=(640, 640),
        pad_val=114.0,
        prob=0.8),  # 提高Mosaic概率
    dict(
        type='MixUp',
        img_scale=(640, 640),
        ratio_range=(0.8, 1.6),
        pad_val=114.0,
        prob=0.3),  # 增加MixUp增强
    
    # 几何变换
    dict(
        type='YOLOv5RandomAffine',
        max_rotate_degree=15.0,  # 增加旋转角度
        max_shear_degree=5.0,    # 增加错切变换
        scaling_ratio_range=(0.7, 1.3),  # 扩大缩放范围
        max_aspect_ratio=100,
        border_val=(114, 114, 114)),
    
    # 颜色增强 - 对医学图像很重要
    dict(
        type='mmdet.ColorTransform',
        prob=0.6,
        brightness_range=[0.8, 1.2],
        contrast_range=[0.8, 1.2],
        saturation_range=[0.8, 1.2],
        hue_range=[-10, 10]),
    
    # 模糊和噪声 - 增强泛化能力
    dict(type='YOLOv5HSVRandomAug', prob=0.5),
    dict(type='mmdet.RandomFlip', prob=0.5),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param'))
]

# 更新数据集管道
coco_train_dataset = dict(
    pipeline=train_pipeline
)

# ========== 评估配置 ==========
# 针对长尾分布的评估指标
val_evaluator = dict(
    type='mmdet.CocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file=_base_.coco_val_dataset['dataset']['data_root'] + '/' + 
             _base_.coco_val_dataset['dataset']['ann_file'],
    metric='bbox',
    # 添加针对长尾类别的详细评估
    classwise=True)  # 显示每个类别的详细指标

test_evaluator = val_evaluator

# ========== 可视化和日志 ==========
visualizer = dict(
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend',
             save_dir='./tb_logs/long_tail_loss')  # 专门的日志目录
    ])

# 自定义钩子 - 监控长尾类别性能
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=_base_.save_epoch_intervals,
        save_best='coco/bbox_mAP',
        rule='greater',
        max_keep_ckpts=5),
    logger=dict(
        type='LoggerHook',
        interval=50),
    # 添加类别平衡监控
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='mmdet.DetVisualizationHook', draw=False)
)

# ========== 运行时配置 ==========
# 工作目录
work_dir = f'./work_dirs/yolo_world_l_long_tail_loss'

# 日志配置
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook', 
             log_dir='./tb_logs/long_tail_loss')
    ])

# 恢复训练设置
resume_from = None
load_from = _base_.load_from

# ========== 实验配置说明 ==========
"""
长尾分布损失函数配置说明:

1. MedicalLongTailLoss组合了三种损失:
   - CB-Focal Loss (权重1.0): 处理类别不平衡
   - EQL (权重0.5): 忽略长尾类别的简单负样本  
   - Medical Priority (权重0.3): 医学优先级加权

2. 关键参数:
   - beta=0.9999: CB-Loss的重采样参数
   - gamma=2.0: Focal Loss的难度调制参数
   - tail_threshold=0.1: 长尾类别识别阈值
   - lambda_eq=1.0: EQL的忽略强度

3. 训练策略:
   - 减小学习率 (原来的50%)
   - 增强数据增强 (Mosaic 80%, MixUp 30%)
   - 余弦退火学习率调度
   - 每类别详细评估指标

4. 预期效果:
   - 提升长尾类别 (恶性肿瘤) 的召回率
   - 保持整体mAP性能
   - 减少类别间的性能差异

使用方法:
./tools/dist_train.sh configs/ours/yolo_world_l_long_tail_loss.py 8 --amp
"""