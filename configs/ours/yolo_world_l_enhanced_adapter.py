# ========== 基础配置 ==========
"""
增强版医学Adapter配置
使用医学术语专用Adapter和器官特异性Adapter
"""

_base_ = './yolo_world_l.py'

# ========== 导入配置 ==========

# 导入增强的医学Adapter和评估模块
custom_imports = dict(
    imports=['yolo_world', 'yolo_world.evaluation.custom_coco_metric'],
    allow_failed_imports=False
)

# ========== 模型配置 ==========
# 使用增强版医学CLIP Adapter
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
            type='EnhancedMedicalCLIPAdapter',
            model_name='openai/clip-vit-base-patch32',
            frozen_modules=['all'],  # 冻结CLIP主干网络
            dropout=0.1,
            use_medical_adapter=True,
            use_organ_adapter=True,
            medical_adapter_config=dict(
                bottleneck_size=128,      # 医学术语Adapter瓶颈维度
                num_medical_layers=3,     # 医学层数
                use_medical_vocab=True,   # 启用医学词汇增强
                init_scale=1e-3          # 初始化缩放
            ),
            organ_adapter_config=dict(
                organ_types=[
                    'cervical',     # 宫颈
                    'thyroid',      # 甲状腺
                    'respiratory',  # 呼吸道
                    'urinary',      # 泌尿
                    'serous',       # 浆膜腔
                    'tct'          # 液基细胞学
                ],
                bottleneck_size=64,      # 器官特异性Adapter瓶颈维度
                init_scale=1e-3         # 初始化缩放
            ),
            target_layers=[-4, -3, -2, -1],  # 在更多层使用Adapter
            aggregation_strategy='weighted_avg',
            temp_factor=0.07
        )
    ),
    neck=dict(
        type='YOLOWorldDualPAFPN',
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
    train_cfg=dict(assigner=dict(num_classes=num_training_classes)),
    test_cfg=dict(
        conf_thr=0.005,
        nms_thr=0.7,
        max_per_img=300,
        multi_label=True
    )
)

# ========== 优化器配置 ==========
# 调整优化器配置以适应增强的Adapter
optim_wrapper = dict(
    accumulative_counts=3,
    type='OptimWrapper',
    clip_grad=dict(max_norm=35, norm_type=2),
    optimizer=dict(
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu
    ),
    paramwise_cfg=dict(
        custom_keys={
            # 为不同的Adapter设置不同的学习率
            'backbone.text_model.medical_adapters': dict(lr_mult=1.0),
            'backbone.text_model.organ_adapters': dict(lr_mult=0.5),
            'backbone.text_model.text_model': dict(lr_mult=0.01),  # CLIP主干网络
            'logit_scale': dict(weight_decay=0.0)
        }
    ),
    constructor='YOLOWv5OptimizerConstructor'
)

# ========== 训练参数 ==========
# 增加训练轮数以充分训练Adapter
max_epochs = 80
close_mosaic_epochs = 20

# ========== 训练策略配置 ==========
# 更新训练配置
train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=1,
    dynamic_intervals=[((max_epochs - close_mosaic_epochs), _base_.val_interval_stage2)]
)

# 更新默认钩子
default_hooks = dict(
    logger=dict(
        type='LoggerHook',
        interval=50,
        log_metric_by_epoch=True,
        out_dir=None
    ),
    param_scheduler=dict(
        scheduler_type='cosine',
        lr_factor=0.01,
        max_epochs=max_epochs
    ),
    checkpoint=dict(
        max_keep_ckpts=5,  # 保留更多检查点
        save_best='auto',
        interval=save_epoch_intervals,
        save_optimizer=True,
        save_param_scheduler=True
    ),
    visualization=dict(type='mmdet.DetVisualizationHook')
)

# 自定义钩子配置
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

# ========== 运行时配置 ==========
# 工作目录
work_dir = './work_dirs/yolo_world_l_enhanced_adapter'

# 是否恢复训练
resume = False