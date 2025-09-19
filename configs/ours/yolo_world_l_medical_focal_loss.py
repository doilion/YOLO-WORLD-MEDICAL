# ========== 基础配置 ==========
"""
使用医学Focal Loss的配置文件
针对医学数据的类别不平衡问题
"""

_base_ = './yolo_world_l_enhanced_adapter.py'

# ========== 导入配置 ==========

# 导入医学损失函数和评估模块
custom_imports = dict(
    imports=['yolo_world', 'yolo_world.evaluation.custom_coco_metric'],
    allow_failed_imports=False
)

# ========== 模型配置 ==========
# 使用医学Focal Loss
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
            frozen_modules=['all'],
            dropout=0.1,
            use_medical_adapter=True,
            use_organ_adapter=True,
            medical_adapter_config=dict(
                bottleneck_size=128,
                num_medical_layers=3,
                use_medical_vocab=True,
                init_scale=1e-3
            ),
            organ_adapter_config=dict(
                organ_types=['cervical', 'thyroid', 'respiratory', 'urinary', 'serous', 'tct'],
                bottleneck_size=64,
                init_scale=1e-3
            ),
            target_layers=[-4, -3, -2, -1],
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
            num_classes=num_training_classes,
            # 使用医学Focal Loss
            loss_cls=dict(
                type='MedicalFocalLoss',
                alpha=0.25,
                gamma=2.0,
                loss_weight=1.0,
                use_dynamic_alpha=True,
                use_hard_mining=True,
                hard_mining_ratio=0.7,
                # 医学类别权重（针对25类医学细胞）
                class_weights={
                    # 恶性肿瘤 - 最高权重
                    'hsil_scc_omn': 3.0,
                    'agc_adenocarcinoma_em': 3.0,
                    'Thyroid gland-Malignant tumour': 3.0,
                    'Thyroid gland-Papillary cancer': 3.0,
                    'Serous effusion-Ovarian cancer': 3.0,
                    'Serous effusion-Breast cancer': 3.0,
                    'respiratory tract-Small cell carcinoma': 3.0,
                    'respiratory tract-Squamous cell cinoma': 3.0,
                    'respiratory tract-adenocarcinoma': 3.0,
                    'Urine-HGUC': 2.5,
                    
                    # 可疑恶性 - 高权重
                    'Thyroid gland-Suspicious for Malignancy': 2.0,
                    'lsil': 1.8,
                    'Urine-AUC': 1.8,
                    
                    # 异常细胞 - 中等权重
                    'ascus': 1.5,
                    'asch': 1.5,
                    'Serous effusion-Diseased cells': 1.5,
                    'respiratory tract-Diseased cells': 1.5,
                    'Urine-SHGUC': 1.5,
                    
                    # 炎症感染 - 中低权重
                    'dysbacteriosis_herpes_act': 1.2,
                    'vaginalis': 1.2,
                    'monilia': 1.2,
                    'Serous effusion-adenocarcinoma': 1.3,
                    'ec': 1.1,
                    
                    # 正常/阴性 - 最低权重
                    'normal': 0.5,
                    'Urine-NILM': 0.5,
                    'Thyroid gland-Negative samples': 0.5,
                    'Serous effusion-Negative samples': 0.5,
                    'respiratory tract-Negative samples': 0.5
                }
            ),
            # 添加层次化损失
            loss_cls_auxiliary=dict(
                type='MedicalHierarchicalLoss',
                loss_weight=0.5,  # 辅助损失权重
                level_weights=[1.0, 2.0, 3.0]  # 各层级权重
            )
        )
    ),
    train_cfg=dict(
        assigner=dict(num_classes=num_training_classes),
        # 使用医学平衡采样器
        sampler=dict(
            type='MedicalBalancedSampler',
            oversample_ratio=2.0,
            undersample_ratio=0.5,
            priority_classes=[
                'hsil_scc_omn', 'agc_adenocarcinoma_em',
                'Thyroid gland-Malignant tumour', 'Thyroid gland-Papillary cancer',
                'Serous effusion-Ovarian cancer', 'Serous effusion-Breast cancer'
            ]
        )
    ),
    test_cfg=dict(
        conf_thr=0.01,  # 降低阈值以提高召回率
        nms_thr=0.7,
        max_per_img=300,
        multi_label=True
    )
)

# ========== 优化器配置 ==========
# 调整优化器 - 为医学损失函数优化
optim_wrapper = dict(
    accumulative_counts=3,
    type='OptimWrapper',
    clip_grad=dict(max_norm=35, norm_type=2),
    optimizer=dict(
        type='AdamW',
        lr=base_lr * 0.7,  # 降低学习率以适应Focal Loss
        weight_decay=weight_decay * 1.2,  # 增加正则化
        batch_size_per_gpu=train_batch_size_per_gpu
    ),
    paramwise_cfg=dict(
        custom_keys={
            'backbone.text_model.medical_adapters': dict(lr_mult=1.0),
            'backbone.text_model.organ_adapters': dict(lr_mult=0.5),
            'backbone.text_model.text_model': dict(lr_mult=0.01),
            'logit_scale': dict(weight_decay=0.0),
            # 为损失函数参数设置特殊学习率
            'bbox_head.head_module.loss_cls': dict(lr_mult=0.1),
            'bbox_head.head_module.loss_cls_auxiliary': dict(lr_mult=0.1)
        }
    ),
    constructor='YOLOWv5OptimizerConstructor'
)

# ========== 训练参数 ==========
# 增加训练轮数 - Focal Loss通常需要更多训练
max_epochs = 100
close_mosaic_epochs = 25

# ========== 训练策略配置 ==========
# 更新训练配置
train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=2,  # 每2个epoch验证一次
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
        max_epochs=max_epochs,
        # 为Focal Loss添加warmup
        warmup_type='linear',
        warmup_iters=1000,
        warmup_ratio=0.1
    ),
    checkpoint=dict(
        max_keep_ckpts=3,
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
    ),
    # 添加类别平衡监控钩子
    dict(
        type='ClassBalanceMonitorHook',
        log_interval=100,
        priority=50
    )
]

# ========== 运行时配置 ==========
# 工作目录
work_dir = './work_dirs/yolo_world_l_medical_focal_loss'

# 是否恢复训练
resume = False

# ========== 评估配置 ==========
# 评估配置 - 针对医学数据调整
val_evaluator = dict(
    _delete_=True,
    type='yolo_world.evaluation.ExcludeClassCocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file=os.path.join(data_root, test_ann_file),
    exclude_class_id='respiratory tract-Negative samples',
    replace_with_second_best=False,
    metric='bbox',
    # 添加医学特定的评估指标
    medical_metrics=dict(
        compute_sensitivity=True,
        compute_specificity=True,
        compute_f1_score=True,
        priority_classes=[
            'hsil_scc_omn', 'agc_adenocarcinoma_em',
            'Thyroid gland-Malignant tumour', 'Thyroid gland-Papillary cancer'
        ]
    )
)

test_evaluator = val_evaluator