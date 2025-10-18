"""
使用预计算Conch特征的YOLO-World配置 - 统一测试版

支持多数据集自动切换测试，使用Conch病理学专用文本特征。

使用方法 - 只需修改第39行的name变量：
- name = 'tct'         # TCT宫颈细胞数据集
- name = 'all_5'  # 默认使用全部24类数据集       # 尿液细胞数据集  
- name = 'thyroid'     # 甲状腺细胞数据集
- name = 'serousy'     # 浆膜腔积液数据集
- name = 'respiratory' # 呼吸道细胞数据集

配置会自动切换：
- 数据集根路径 (data_root)
- 类别定义 (classes)
- 文本特征文件 (text_embed_path)
- 文本定义文件 (class_text_path)
- 标注文件 (test.json/val.json)
- 工作目录名 (work_dir)
"""

# ========== 基础配置 ==========
_base_ = ('../../third_party/mmyolo/configs/yolov8/'
          'yolov8_l_syncbn_fast_8xb16-500e_coco.py')

custom_imports = dict(
    imports=['yolo_world', 'yolo_world.models.backbones.precomputed_backbone'],
    allow_failed_imports=False)

# ========== 类别定义字典 - 支持可切换的类别集合 ==========
classes_dict = {
    "all_5": [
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
    "serousy": [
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

# ========== 数据集选择 - 只需修改这里切换不同的评估集合 ==========
name = 'urine'  # 默认使用全部24类数据集  # 可选: 'all_5', 'tct', 'urine', 'thyroid', 'serousy', 'respiratory'
classes = classes_dict[name]

# ========== 数据集路径配置字典 ==========
data_root_dict = {
    "tct": "/root/datasets/tct",
    "urine": "/root/datasets/urine",
    "thyroid": "/root/datasets/Thyroid",
    "serousy": "/root/datasets/Serousy",
    "respiratory": "/root/datasets/respiratory"
}

# 预计算特征文件路径配置 embeddings/conch_24_classes.pth test.json
text_embed_path_dict = {
    "all_5": "embeddings/conch_24_classes_base.pth",  # 24类通用Conch特征
    "tct": "embeddings/tct_conch_base.pth",
    "urine": "embeddings/urine_conch_base.pth",  
    "thyroid": "embeddings/thyroid_conch_base.pth",
    "serousy": "embeddings/serousy_conch_base.pth",
    "respiratory": "embeddings/respiratory_conch_base.pth"
}

# 文本定义文件路径配置
class_text_path_dict = {
    "all_5": "data/texts/24_classes_name.json",
    "tct": "data/texts/tct.json",
    "urine": "data/texts/urine.json",
    "thyroid": "data/texts/thyroid.json",
    "serousy": "data/texts/serousy.json",
    "respiratory": "data/texts/respiratory.json"
}

# 排除类别配置字典
exclude_class_dict = {
    "all_5": "normal",
    "tct": "normal",
    "urine": "Urine-NILM",
    "thyroid": "Thyroid gland-Negative samples",
    "serousy": "Serous effusion-Negative samples",
    "respiratory": "respiratory tract-Negative samples"
}

# 自动获取对应路径
data_root = data_root_dict[name]
text_embed_path = text_embed_path_dict[name]
class_text_path = class_text_path_dict[name]
exclude_class_id = exclude_class_dict[name]

# ========== 模型参数 ==========
num_classes = len(classes)
num_training_classes = 24  # 训练时使用24类
num_test_classes = num_classes

max_epochs = 100
close_mosaic_epochs = 10
save_epoch_intervals = 1  # 每个epoch保存
text_channels = 512
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]

# ========== 训练参数 ==========
base_lr = 5e-5
weight_decay = 0.05
train_batch_size_per_gpu = 12  # 每GPU 12张，8卡总共96张
val_batch_size_per_gpu = 12   # 验证时保持和训练一致
persistent_workers = True

# ========== 预训练权重 ==========
load_from = '/root/code/YOLO-World/pretrained_models/yolo_world_l_clip_base_dual_vlpan_2e-3adamw_32xb16_100e_o365_goldg_train_pretrained-0e566235.pth'

# ========== 模型配置 ==========
model = dict(
    type='YOLOWorldDetector',
    mm_neck=True,
    num_train_classes=num_training_classes,
    num_test_classes=num_test_classes,  # 使用实际测试类别数
    data_preprocessor=dict(type='YOLOWDetDataPreprocessor'),
    backbone=dict(
        _delete_=True,
        type='MultiModalYOLOBackbone',
        image_model={{_base_.model.backbone}},
        text_model=dict(
            type='PrecomputedLanguageBackbone',
            text_embed_path=text_embed_path,  # 使用动态特征路径
            test_embed_path=None,
            default_class_index=0
        )),
    neck=dict(type='YOLOWorldDualPAFPN',
              guide_channels=text_channels,
              embed_channels=neck_embed_channels,
              num_heads=neck_num_heads,
              block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv'),
              text_enhancder=dict(type='ImagePoolingAttentionModule',
                                  embed_channels=256,
                                  num_heads=8,
                                  pool_size=3)),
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
# 文本转换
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
        pre_transform=[*_base_.pre_transform, *mosaic_affine_transform]),
    *_base_.last_transform[:-1],
    *text_transform
]

train_pipeline_stage2 = [*_base_.train_pipeline_stage2[:-1], *text_transform]

# ========== 数据集配置 ==========
# 训练数据集
coco_train_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5CocoDataset',
        metainfo=dict(classes=classes),  # 使用动态类别
        data_root=data_root,
        ann_file='train.json',
        data_prefix=dict(img='images/train'),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)),
    class_text_path=class_text_path,  # 使用动态文本路径
    pipeline=train_pipeline)

# 训练数据加载器 - 多机优化
train_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=train_batch_size_per_gpu,
    num_workers=4,  # 减少worker避免跨节点通信问题
    pin_memory=True,
    prefetch_factor=2,
    collate_fn=dict(type='yolow_collate'),
    dataset=coco_train_dataset,
    sampler=dict(
        type='DefaultSampler',
        shuffle=True,
        seed=0))  # 固定种子确保多机一致性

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
        data_root=data_root,
        ann_file='test.json',
        data_prefix=dict(img='images/test'),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)),
    class_text_path=class_text_path,
    pipeline=test_pipeline)

# 验证数据加载器
val_dataloader = dict(
    batch_size=1, # val_batch_size_per_gpu
    num_workers=4,  # 验证时也减少worker
    persistent_workers=True,
    pin_memory=True,
    dataset=coco_val_dataset,
    sampler=dict(
        type='DefaultSampler',
        shuffle=False))

test_dataloader = val_dataloader

# ========== 训练策略配置 ==========
# 默认钩子 - 多机优化
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(
        type='LoggerHook',
        interval=100,  # 减少日志频率
        log_metric_by_epoch=True),
    param_scheduler=dict(
        type='YOLOv5ParamSchedulerHook',
        scheduler_type='cosine',
        lr_factor=0.01,
        max_epochs=max_epochs),
    checkpoint=dict(
        max_keep_ckpts=5,
        save_best='auto',  # 需要进行替换 'auto' 
        interval=save_epoch_intervals,
        save_optimizer=True,
        save_param_scheduler=False,  # 关闭param_scheduler保存，避免警告
        by_epoch=True),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='mmdet.DetVisualizationHook', draw=False))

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
    val_interval=1,  # 每个epoch验证一次
    dynamic_intervals=[((max_epochs - close_mosaic_epochs),
                        _base_.val_interval_stage2)])

# ========== 优化器配置 ==========
optim_wrapper = dict(
    accumulative_counts=3,
    clip_grad=dict(max_norm=10.0, norm_type=2),
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=base_lr * 0.8,  # 多机训练略微降低学习率
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    constructor='YOLOWv5OptimizerConstructor')

# ========== 评估配置 ==========
# val_evaluator = dict(
#     _delete_=True,
#     type='yolo_world.evaluation.ExcludeClassCocoMetric',
#     proposal_nums=(100, 1, 10),
#     ann_file=f'{data_root}/{"test.json"}',
#     exclude_class_id=exclude_class_id,  # 排除对应数据集的阴性样本
#     replace_with_second_best=False,  # 不替换为次优类别
#     metric='bbox'
# )

val_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file=f'{data_root}/{"test.json"}',
    metric='bbox',
    classwise=True,
    format_only=False,
    backend_args=None)

test_evaluator = val_evaluator

# ========== 运行时配置 ==========
# 默认作用域
default_scope = 'mmyolo'

# 环境配置 - 多机优化
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(
        mp_start_method='spawn',  # 多机使用spawn
        opencv_num_threads=0),
    dist_cfg=dict(
        backend='nccl',
        timeout=7200,  # 2小时超时（单位：秒）
        init_method='env://'))  # 使用环境变量初始化

# 分布式训练优化
find_unused_parameters = False

# ========== 输出配置 ==========
# 工作目录
work_dir = f'./work_dirs/yolo_world_l_precomputed_conch_{name}'

# 日志配置
log_level = 'INFO'
log_processor = dict(
    type='LogProcessor',
    window_size=50,
    by_epoch=True,
    custom_cfg=[
        dict(data_src='loss',
             method_name='mean',
             window_size=50)])

# 可视化配置
visualizer = dict(
    type='mmdet.DetLocalVisualizer',
    vis_backends=[dict(type='LocalVisBackend')],
    name='visualizer')

# ========== 恢复训练配置 ==========
resume = False