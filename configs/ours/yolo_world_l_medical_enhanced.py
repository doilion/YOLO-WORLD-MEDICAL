# ========== 基础配置 ==========
"""
医学细胞检测增强版配置
集成了专门的医学图像增强策略
"""
_base_ = './yolo_world_l.py'

# ========== 导入配置 ==========

# 导入医学增强模块和评估模块
custom_imports = dict(
    imports=['yolo_world', 'yolo_world.evaluation.custom_coco_metric'],
    allow_failed_imports=False
)

# ========== 数据增强配置 ==========
# 医学增强的训练pipeline
medical_augmentation = [
    # 医学染色增强 - 模拟不同染色条件
    dict(
        type='MedicalCellStainAugmentation',
        hue_shift_limit=(-15, 15),
        sat_shift_limit=(0.6, 1.4),
        val_shift_limit=(0.7, 1.3),
        stain_intensity_limit=(0.5, 1.5),
        prob=0.6
    ),
    # 医学形态学增强 - 模拟细胞形态变化
    dict(
        type='MedicalCellMorphologyAugmentation',
        elastic_alpha=1.5,
        elastic_sigma=0.08,
        blur_kernel_size=(1, 5),
        prob=0.4
    ),
    # 细胞密度增强 - 模拟不同密度条件
    dict(
        type='MedicalCellDensityAugmentation',
        contrast_limit=(0.7, 1.3),
        noise_std=8.0,
        prob=0.5
    ),
    # 多尺度增强 - 模拟不同放大倍数
    dict(
        type='MedicalMultiScaleAugmentation',
        scale_factors=[0.5, 1.0, 1.5, 2.0],
        detail_levels=['low', 'medium', 'high'],
        prob=0.3
    ),
    # 鲁棒性增强 - 提高对常见问题的鲁棒性
    dict(
        type='MedicalRobustnessAugmentation',
        focus_blur_prob=0.25,
        illumination_prob=0.35,
        color_shift_prob=0.25,
        compression_prob=0.15
    )
]

# 类别特定增强配置
class_specific_augmentation = [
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
    )
]

# ========== 文本处理配置 ==========
# 基础的文本变换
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

# ========== 数据管道配置 ==========
# 增强的训练pipeline
enhanced_train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    
    # 应用医学增强
    *medical_augmentation,
    *class_specific_augmentation,
    
    # 原有的几何变换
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
    
    # 应用医学增强（概率降低）
    dict(
        type='MedicalCellStainAugmentation',
        prob=0.4  # 降低概率
    ),
    dict(
        type='MedicalCellDensityAugmentation',
        prob=0.3
    ),
    dict(
        type='MedicalRobustnessAugmentation',
        focus_blur_prob=0.15,
        illumination_prob=0.25,
        color_shift_prob=0.15,
        compression_prob=0.1
    ),
    
    *_base_.last_transform[:-1],
    *text_transform
]

# ========== 数据集配置 ==========
# 更新数据集配置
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
    class_text_path=text_path,
    pipeline=enhanced_train_pipeline
)

# 训练数据加载器配置
train_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=train_batch_size_per_gpu,
    num_workers=8,
    collate_fn=dict(type='yolow_collate'),
    dataset=coco_train_dataset
)

# ========== 训练策略配置 ==========
# 更新自定义hook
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
        switch_pipeline=enhanced_train_pipeline_stage2  # 使用增强的第二阶段pipeline
    )
]

# ========== 优化器配置 ==========
# 更新优化器配置 - 为医学增强调整学习率
optim_wrapper = dict(
    accumulative_counts=3,
    type='OptimWrapper',
    clip_grad=dict(max_norm=35, norm_type=2),
    optimizer=dict(
        type='AdamW',
        lr=base_lr * 0.8,  # 降低学习率以适应更强的增强
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu
    ),
    paramwise_cfg=dict(
        custom_keys={
            'backbone.text_model': dict(lr_mult=0.01),
            'logit_scale': dict(weight_decay=0.0)
        }
    ),
    constructor='YOLOWv5OptimizerConstructor'
)

# ========== 训练参数 ==========
# 增加训练轮数以适应更复杂的增强
max_epochs = 60
close_mosaic_epochs = 15

# 训练配置
train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=1,
    dynamic_intervals=[((max_epochs - close_mosaic_epochs), _base_.val_interval_stage2)]
)

# 默认钩子配置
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
        max_keep_ckpts=-1,
        save_best=None,
        interval=save_epoch_intervals,
        save_optimizer=True,
        save_param_scheduler=True
    ),
    visualization=dict(type='mmdet.DetVisualizationHook')
)

# ========== 运行时配置 ==========
# 工作目录
work_dir = './work_dirs/yolo_world_l_medical_enhanced'

# 是否恢复训练
resume = False