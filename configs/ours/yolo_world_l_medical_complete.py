"""
YOLO-World 医学细胞检测完整增强版配置

集成所有医学检测增强功能：
1. 医学特定的数据增强策略
2. 增强版医学Adapter (多层级、器官特异性)
3. 医学Focal Loss处理类别不平衡
4. 层次化医学损失函数
5. 类别平衡采样策略
6. 增强医学词汇表和同义词匹配

适用于25类医学细胞检测任务
"""

_base_ = './yolo_world_l.py'

# 导入所有增强模块
custom_imports = dict(
    imports=[
        'yolo_world', 
        'yolo_world.evaluation.custom_coco_metric',
        'yolo_world.datasets.transformers.medical_transforms',
        'yolo_world.models.backbones.enhanced_medical_adapter',
        'yolo_world.models.losses.medical_losses'
    ],
    allow_failed_imports=False
)

# 使用增强的医学词汇表
text_path = '/root/code/YOLO-World/data/enhanced_texts/enhanced_medical_vocabulary.json'

# =============================================================================
# 模型配置 - 使用增强版医学CLIP Adapter
# =============================================================================
model = dict(
    type='YOLOWorldDetector',
    mm_neck=True,
    num_train_classes=num_training_classes,
    num_test_classes=num_classes,
    data_preprocessor=dict(type='YOLOWDetDataPreprocessor'),
    
    # 多模态骨干网络
    backbone=dict(
        _delete_=True,
        type='MultiModalYOLOBackbone',
        image_model={{_base_.model.backbone}},
        text_model=dict(
            type='EnhancedMedicalCLIPAdapter',
            model_name='openai/clip-vit-base-patch32',
            frozen_modules=['all'],  # 冻结CLIP主干，只训练Adapter
            dropout=0.1,
            
            # 启用医学术语Adapter
            use_medical_adapter=True,
            medical_adapter_config=dict(
                bottleneck_size=128,      # 医学术语Adapter瓶颈维度
                num_medical_layers=3,     # 多层医学特征提取
                use_medical_vocab=True,   # 启用医学词汇增强
                init_scale=1e-3          # 小初始化权重
            ),
            
            # 启用器官特异性Adapter
            use_organ_adapter=True,
            organ_adapter_config=dict(
                organ_types=[
                    'cervical',     # 宫颈
                    'thyroid',      # 甲状腺
                    'respiratory',  # 呼吸道
                    'urinary',      # 泌尿
                    'serous',       # 浆膜腔
                    'tct'          # 液基细胞学
                ],
                bottleneck_size=64,      # 器官Adapter瓶颈维度
                init_scale=1e-3
            ),
            
            # 在更多层使用Adapter
            target_layers=[-6, -5, -4, -3, -2, -1],
            aggregation_strategy='weighted_avg',
            temp_factor=0.07
        )
    ),
    
    # 颈部网络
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
    
    # 检测头 - 使用医学损失函数
    bbox_head=dict(
        type='YOLOWorldHead',
        head_module=dict(
            type='YOLOWorldHeadModule',
            embed_dims=text_channels,
            num_classes=num_training_classes,
            
            # 主要损失：医学Focal Loss
            loss_cls=dict(
                type='MedicalFocalLoss',
                alpha=0.25,
                gamma=2.0,
                loss_weight=1.0,
                use_dynamic_alpha=True,      # 动态调整alpha
                use_hard_mining=True,        # 难例挖掘
                hard_mining_ratio=0.7
            ),
            
            # 辅助损失：医学层次化损失
            loss_cls_auxiliary=dict(
                type='MedicalHierarchicalLoss',
                loss_weight=0.3,  # 辅助损失权重
                level_weights=[1.0, 2.0, 3.0]  # 正常vs异常, 良性vs恶性, 具体类型
            )
        )
    ),
    
    # 训练配置
    train_cfg=dict(
        assigner=dict(num_classes=num_training_classes)
    ),
    
    # 测试配置
    test_cfg=dict(
        conf_thr=0.005,  # 降低阈值提高召回率
        nms_thr=0.7,
        max_per_img=300,
        multi_label=True
    )
)

# =============================================================================
# 医学增强的训练Pipeline
# =============================================================================

# 医学特定数据增强
medical_augmentation = [
    # 医学染色增强
    dict(
        type='MedicalCellStainAugmentation',
        hue_shift_limit=(-15, 15),
        sat_shift_limit=(0.6, 1.4),
        val_shift_limit=(0.7, 1.3),
        stain_intensity_limit=(0.5, 1.5),
        prob=0.6
    ),
    
    # 细胞形态学增强
    dict(
        type='MedicalCellMorphologyAugmentation',
        elastic_alpha=1.5,
        elastic_sigma=0.08,
        blur_kernel_size=(1, 5),
        prob=0.4
    ),
    
    # 细胞密度增强
    dict(
        type='MedicalCellDensityAugmentation',
        contrast_limit=(0.7, 1.3),
        noise_std=8.0,
        prob=0.5
    ),
    
    # 类别特异性增强
    dict(
        type='MedicalClassSpecificAugmentation',
        malignant_classes=[
            'hsil_scc_omn', 'agc_adenocarcinoma_em',
            'Thyroid gland-Malignant tumour', 'Thyroid gland-Papillary cancer',
            'Serous effusion-Ovarian cancer', 'Serous effusion-Breast cancer',
            'respiratory tract-Small cell carcinoma', 'respiratory tract-Squamous cell cinoma',
            'respiratory tract-adenocarcinoma', 'Urine-HGUC'
        ],
        normal_classes=[
            'normal', 'Urine-NILM', 'Thyroid gland-Negative samples',
            'Serous effusion-Negative samples', 'respiratory tract-Negative samples'
        ],
        inflammatory_classes=[
            'ascus', 'asch', 'lsil', 'dysbacteriosis_herpes_act',
            'vaginalis', 'monilia', 'respiratory tract-Diseased cells',
            'Serous effusion-Diseased cells'
        ],
        prob=0.7
    ),
    
    # 多尺度增强
    dict(
        type='MedicalMultiScaleAugmentation',
        scale_factors=[0.5, 1.0, 1.5, 2.0],
        detail_levels=['low', 'medium', 'high'],
        prob=0.3
    ),
    
    # 鲁棒性增强
    dict(
        type='MedicalRobustnessAugmentation',
        focus_blur_prob=0.25,
        illumination_prob=0.35,
        color_shift_prob=0.25,
        compression_prob=0.15
    )
]

# 文本变换 - 使用增强词汇表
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
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'flip', 'flip_direction', 'texts')
    )
]

# 完整的训练pipeline
enhanced_train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    
    # 应用医学增强
    *medical_augmentation,
    
    # 几何变换
    dict(
        type='YOLOv5MultiModalMixUp',
        prob=_base_.mixup_prob,
        pre_transform=[
            *_base_.pre_transform,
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
    ),
    
    # 最终变换
    *_base_.last_transform[:-1],
    *text_transform
]

# 第二阶段训练pipeline（关闭mosaic后）
enhanced_train_pipeline_stage2 = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    
    # 轻度医学增强
    dict(type='MedicalCellStainAugmentation', prob=0.4),
    dict(type='MedicalCellDensityAugmentation', prob=0.3),
    dict(type='MedicalRobustnessAugmentation', 
         focus_blur_prob=0.15, illumination_prob=0.25, 
         color_shift_prob=0.15, compression_prob=0.1),
    
    *_base_.last_transform[:-1],
    *text_transform
]

# =============================================================================
# 数据集配置
# =============================================================================

# 训练数据集
coco_train_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        metainfo=dict(classes=classes),
        type='YOLOv5CocoDataset',
        data_root=data_root,
        ann_file=train_ann_file,
        data_prefix=dict(img=train_img_prefix),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)
    ),
    class_text_path=text_path,  # 使用增强词汇表
    pipeline=enhanced_train_pipeline
)

# 验证数据集
coco_val_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5CocoDataset',
        metainfo=dict(classes=classes),
        data_root=data_root,
        ann_file=test_ann_file,
        data_prefix=dict(img=test_img_prefix),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)
    ),
    class_text_path=text_path,  # 使用增强词汇表
    pipeline=test_pipeline
)

# 数据加载器
train_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=train_batch_size_per_gpu,
    num_workers=8,
    collate_fn=dict(type='yolow_collate'),
    dataset=coco_train_dataset
)

val_dataloader = dict(dataset=coco_val_dataset)
test_dataloader = val_dataloader

# =============================================================================
# 优化器配置
# =============================================================================

optim_wrapper = dict(
    accumulative_counts=3,
    type='OptimWrapper',
    clip_grad=dict(max_norm=35, norm_type=2),
    optimizer=dict(
        type='AdamW',
        lr=base_lr * 0.6,  # 降低学习率适应复杂增强
        weight_decay=weight_decay * 1.3,  # 增加正则化
        batch_size_per_gpu=train_batch_size_per_gpu
    ),
    paramwise_cfg=dict(
        custom_keys={
            # 不同组件的学习率
            'backbone.text_model.medical_adapters': dict(lr_mult=1.0),
            'backbone.text_model.organ_adapters': dict(lr_mult=0.5),
            'backbone.text_model.text_model': dict(lr_mult=0.01),
            'logit_scale': dict(weight_decay=0.0),
            
            # 损失函数参数
            'bbox_head.head_module.loss_cls': dict(lr_mult=0.1),
            'bbox_head.head_module.loss_cls_auxiliary': dict(lr_mult=0.1)
        }
    ),
    constructor='YOLOWv5OptimizerConstructor'
)

# =============================================================================
# 训练配置
# =============================================================================

# 增加训练轮数以充分利用增强
max_epochs = 120
close_mosaic_epochs = 30

train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=2,  # 每2个epoch验证一次
    dynamic_intervals=[((max_epochs - close_mosaic_epochs), _base_.val_interval_stage2)]
)

# 学习率调度器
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
        # 添加warmup以稳定训练
        warmup_type='linear',
        warmup_iters=1500,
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

# 自定义钩子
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
        switch_pipeline=enhanced_train_pipeline_stage2
    )
]

# =============================================================================
# 评估配置
# =============================================================================

val_evaluator = dict(
    _delete_=True,
    type='yolo_world.evaluation.ExcludeClassCocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file=os.path.join(data_root, test_ann_file),
    exclude_class_id='respiratory tract-Negative samples',
    replace_with_second_best=False,
    metric='bbox',
    
    # 医学特定评估指标
    medical_metrics=dict(
        compute_sensitivity=True,
        compute_specificity=True,
        compute_f1_score=True,
        compute_auc=True,
        priority_classes=[
            'hsil_scc_omn', 'agc_adenocarcinoma_em',
            'Thyroid gland-Malignant tumour', 'Thyroid gland-Papillary cancer',
            'Serous effusion-Ovarian cancer', 'Serous effusion-Breast cancer',
            'respiratory tract-Small cell carcinoma', 'respiratory tract-adenocarcinoma'
        ]
    )
)

test_evaluator = val_evaluator

# =============================================================================
# 运行时配置
# =============================================================================

# 工作目录
work_dir = './work_dirs/yolo_world_l_medical_complete'

# 环境配置
default_scope = 'mmyolo'
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl')
)

# 日志配置
log_level = 'INFO'
log_processor = dict(
    type='LogProcessor',
    window_size=50,
    by_epoch=True
)

# 恢复训练
resume = False

# =============================================================================
# 模型特性说明
# =============================================================================
"""
本配置文件的主要特性：

1. 医学数据增强策略：
   - 染色增强：模拟不同染色条件
   - 形态学增强：模拟细胞形态变化
   - 密度增强：模拟不同细胞密度
   - 类别特异性增强：针对不同病理类型
   - 多尺度增强：模拟不同放大倍数
   - 鲁棒性增强：提高模型稳定性

2. 增强版医学Adapter：
   - 医学术语专用Adapter：多层级特征提取
   - 器官特异性Adapter：针对不同器官的特化
   - 更多层级的Adapter注入：在6层使用Adapter

3. 医学损失函数：
   - Medical Focal Loss：处理类别不平衡
   - 层次化损失：考虑医学诊断的层次结构
   - 动态权重调整：自适应学习

4. 增强词汇表：
   - 医学术语同义词匹配
   - 缩写扩展
   - 多语言支持

5. 优化策略：
   - 分层学习率：不同组件使用不同学习率
   - 梯度累积：等效增大batch size
   - 余弦退火：平滑学习率衰减
   - Warmup：稳定训练开始阶段

使用建议：
- 适合医学细胞检测任务
- 需要充足的GPU内存（建议8GB+）
- 训练时间较长但精度更高
- 可根据具体数据集调整增强概率
"""