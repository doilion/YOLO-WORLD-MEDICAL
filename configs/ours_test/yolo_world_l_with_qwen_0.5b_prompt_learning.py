"""
使用Qwen2-0.5B + Prompt Learning的YOLO-World配置

这个配置实现了类似CoOp的Prompt Learning策略：
1. 使用可学习的soft prompt tokens（10个token）
2. 冻结Qwen2-0.5B模型参数，仅训练prompt embeddings
3. 支持完整的训练状态保存和恢复
4. 显著降低显存需求和训练时间
5. 支持多数据集自动切换测试

使用方法 - 只需修改第93行的name变量：
- name = 'all'         # 全部24类医学细胞数据集
- name = 'tct'         # TCT宫颈细胞数据集
- name = 'urine'       # 尿液细胞数据集
- name = 'thyroid'     # 甲状腺细胞数据集
- name = 'serous'      # 浆膜腔积液数据集
- name = 'respiratory' # 呼吸道细胞数据集
- name = 'mix_medical' # 混合医学数据集
- name = 'external_test' # 外部测试数据集

配置会自动切换：
- 数据集根路径 (data_root)
- 类别定义 (classes)
- 文本定义文件 (class_text_path)
- 标注文件名 (train/test_ann_file)
- 工作目录名 (work_dir)
"""

# 这里下面正常是3090来进行一个运行以及配置

# 继承基础的YOLOv8配置（所有配置文件都使用相同的base）
_base_ = (
    '../../third_party/mmyolo/configs/yolov8/'
    'yolov8_l_syncbn_fast_8xb16-500e_coco.py')

# 导入自定义的模块
custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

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

# ========== 类别定义字典 - 支持可切换的类别集合 ==========
classes_dict = {
    "all": [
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
    ],
    "tct": [
        "normal",
        "ascus",
        "asch",
        "lsil",
        "hsil_scc_omn",
        "agc_adenocarcinoma_em",
        "vaginalis",
        "monilia",
        "dysbacteriosis_herpes_act",
        "ec"
    ],
    "urine": [
        "Urine-AUC",
        "Urine-HGUC",
        "Urine-NILM",
        "Urine-SHGUC"
    ],
    "thyroid": [
        "Thyroid gland-Malignant tumour",
        "Thyroid gland-Negative samples",
        "Thyroid gland-Papillary cancer",
        "Thyroid gland-Suspicious for Malignancy"
    ],
    "serous": [
        "Serous effusion-Breast cancer",
        "Serous effusion-Diseased cells",
        "Serous effusion-Negative samples",
        "Serous effusion-Ovarian cancer",
        "Serous effusion-adenocarcinoma"
    ],
    "respiratory": [
        "respiratory tract-Diseased cells",
        "respiratory tract-Negative samples",
        "respiratory tract-Small cell carcinoma",
        "respiratory tract-Squamous cell cinoma",
        "respiratory tract-Suspicious for Malignancy",
        "respiratory tract-adenocarcinoma"
    ]
}

# ========== 类别集选择 - 只需修改这里切换不同的评估集合 ==========
name = 'respiratory'  # 可选: 'all', 'tct', 'urine', 'thyroid', 'serous', 'respiratory'
classes = classes_dict[name]

# ========== 基础参数配置 ==========
num_classes = len(classes)  # 动态计算类别数
num_training_classes = 24   # 训练时的类别数，固定为24  
max_epochs = 100
close_mosaic_epochs = 10
save_epoch_intervals = 1
text_channels = 512  # Qwen输出维度
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]

# ========== 数据集路径配置字典 - 支持多个数据集自动切换 ==========
data_root_dict = {
    "all": "/home/25_liwenjie/datasets/all_5",
    "tct": "/home/25_liwenjie/datasets/tct",
    "urine": "/home/25_liwenjie/datasets/urine",
    "thyroid": "/home/25_liwenjie/datasets/Thyroid",
    "serous": "/home/25_liwenjie/datasets/Serousy",
    "respiratory": "/home/25_liwenjie/datasets/respiratory",
    # 可以添加更多数据集
    "mix_medical": "/home/25_liwenjie/datasets/mix_medical",
    "external_test": "/home/25_liwenjie/datasets/external_test"
}

# 对应的文本路径配置（使用普通text而非tbs）
text_path_dict = {
    "all": "/home/25_liwenjie/code/YOLO-World-Medical/data/texts/24_classes_name.json",
    "tct": "/home/25_liwenjie/code/YOLO-World-Medical/data/texts/tct.json",
    "urine": "/home/25_liwenjie/code/YOLO-World-Medical/data/texts/urine.json",
    "thyroid": "/home/25_liwenjie/code/YOLO-World-Medical/data/texts/thyroid.json",
    "serous": "/home/25_liwenjie/code/YOLO-World-Medical/data/texts/serousy.json",
    "respiratory": "/home/25_liwenjie/code/YOLO-World-Medical/data/texts/respiratory.json",
    # 对应新增数据集的文本路径
    "mix_medical": "/home/25_liwenjie/code/YOLO-World-Medical/data/texts/mix_medical_classes.json",
    "external_test": "/home/25_liwenjie/code/YOLO-World-Medical/data/texts/external_test_classes.json"
}

# 标注文件配置字典 - 支持不同的标注文件名
ann_file_dict = {
    "all": "train.json",
    "tct": "annotations.json",
    "urine": "train.json",
    "thyroid": "train.json",
    "serous": "train.json",
    "respiratory": "train.json",
    "mix_medical": "train.json",
    "external_test": "test.json"
}

# 测试标注文件配置字典
test_ann_file_dict = {
    "all": "test.json",
    "tct": "test.json",
    "urine": "test.json",
    "thyroid": "test.json",
    "serous": "test.json",
    "respiratory": "test.json",
    "mix_medical": "test.json",
    "external_test": "test.json"
}

# 阴性样本类别配置字典 - 用于评估时排除
exclude_class_dict = {
    "all": "normal",  # 全类别数据集排除normal
    "tct": "normal",  # TCT数据集排除normal
    "urine": "Urine-NILM",  # 尿液数据集排除阴性样本
    "thyroid": "Thyroid gland-Negative samples",  # 甲状腺排除阴性
    "serous": "Serous effusion-Negative samples",  # 浆膜腔积液排除阴性
    "respiratory": "respiratory tract-Negative samples",  # 呼吸道排除阴性
    "mix_medical": "normal",  # 混合数据集排除normal
    "external_test": "normal"  # 外部测试排除normal
}

# 自动获取对应路径
data_root = data_root_dict[name]
text_path = text_path_dict[name]
train_ann_file = ann_file_dict[name]
test_ann_file = test_ann_file_dict[name]
exclude_class_id = exclude_class_dict[name]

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
        data_root=data_root,  # 使用动态数据根路径
        ann_file=train_ann_file,  # 使用动态标注文件名
        data_prefix=dict(img='images/train'),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)
    ),
    class_text_path=text_path,  # 使用动态文本路径
    pipeline=train_pipeline
)

coco_val_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5CocoDataset',
        metainfo=dict(classes=classes),
        data_root=data_root,  # 使用动态数据根路径
        ann_file=test_ann_file,  # 使用动态测试标注文件名
        data_prefix=dict(img='images/test'),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)
    ),
    class_text_path=text_path,  # 使用动态文本路径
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
    batch_size=8,
    num_workers=4,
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
    type='yolo_world.evaluation.ExcludeClassCocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file=f'{data_root}/{test_ann_file}',  # 使用动态路径
    exclude_class_id=exclude_class_id,  # 使用对应数据集的阴性样本类别
    replace_with_second_best=False,  # 不替换为次优类别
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
work_dir = f'./work_dir/yolo_world_l_qwen_0.5b_prompt_learning_{name}'  # 基于数据集名称的工作目录

# ========== 恢复训练配置 ==========
resume = False  # 设为True或具体路径可恢复训练
# resume = 'auto'  # 自动查找最新检查点
# resume = './work_dir/yolo_world_l_qwen_0.5b_prompt_learning/latest.pth'