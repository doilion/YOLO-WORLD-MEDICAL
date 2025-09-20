"""
使用预计算特征的YOLO-World配置 - 多机训练优化版
专门针对多节点分布式训练优化，解决SyncBN稳定性问题
"""

# ========== 基础配置 ==========
_base_ = ('../../third_party/mmyolo/configs/yolov8/'
          'yolov8_l_syncbn_fast_8xb16-500e_coco.py')

custom_imports = dict(
    imports=['yolo_world', 'yolo_world.models.backbones.precomputed_backbone'],
    allow_failed_imports=False)

# ========== 模型参数 ==========
num_classes = 24  # 保持与训练时一致
num_training_classes = 24  # 保持与训练时一致
num_test_classes = num_training_classes  # 实际测试的类别数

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
            text_embed_path='embeddings/text/24_classes_name_consistent.pth',  # 使用新提取的一致特征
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

# ========== 类别定义 ==========

## ALL_DATASET
# classes = [
#     "normal", "ascus", "asch", "lsil", "hsil_scc_omn",
#     "dysbacteriosis_herpes_act", "ec", "Serous effusion-Diseased cells",
#     "Serous effusion-Ovarian cancer", "Thyroid gland-Suspicious for Malignancy",
#     "Thyroid gland-Malignant tumour", "Urine-SHGUC", "respiratory tract-Diseased cells",
#     "agc_adenocarcinoma_em", "vaginalis", "monilia", "Serous effusion-Breast cancer",
#     "Serous effusion-adenocarcinoma", "Thyroid gland-Papillary cancer", "Urine-AUC",
#     "Urine-HGUC", "respiratory tract-Small cell carcinoma",
#     "respiratory tract-Squamous cell cinoma", "respiratory tract-adenocarcinoma"
# ]

# ========== 分类类别定义 ==========
# 根据data/texts/目录下的文件定义各类别组合

# Urine 尿液类型 (4个) - 基于urine.json
urine_classes = [
    "Urine-AUC",
    "Urine-HGUC", 
    "Urine-NILM",
    "Urine-SHGUC"
]

# TCT 宫颈细胞类型 (10个) - 基于tct.json
tct_classes = [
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
]

# Thyroid 甲状腺类型 (4个) - 基于thyroid.json
thyroid_classes = [
    "Thyroid gland-Malignant tumour",
    "Thyroid gland-Negative samples",
    "Thyroid gland-Papillary cancer",
    "Thyroid gland-Suspicious for Malignancy"
]

# Respiratory tract 呼吸道类型 (6个) - 基于respiratory.json
respiratory_classes = [
    "respiratory tract-Diseased cells",
    "respiratory tract-Negative samples",
    "respiratory tract-Small cell carcinoma",
    "respiratory tract-Squamous cell cinoma",
    "respiratory tract-adenocarcinoma"
]

# Serous effusion 浆膜腔积液类型 (5个) - 基于serousy.json
serous_classes = [
    "Serous effusion-Breast cancer",
    "Serous effusion-Diseased cells",
    "Serous effusion-Negative samples",
    "Serous effusion-Ovarian cancer",
    "Serous effusion-adenocarcinoma"
]

# 当前使用的类别 - 修改这里来切换数据集类型
test_classes = urine_classes  # 测试时使用的类别

# classes = test_classes

classes = [  # 保持训练时的24个类别顺序
    "normal", "ascus", "asch", "lsil", "hsil_scc_omn",
    "dysbacteriosis_herpes_act", "ec", "Serous effusion-Diseased cells",
    "Serous effusion-Ovarian cancer", "Thyroid gland-Suspicious for Malignancy",
    "Thyroid gland-Malignant tumour", "Urine-SHGUC", "respiratory tract-Diseased cells",
    "agc_adenocarcinoma_em", "vaginalis", "monilia", "Serous effusion-Breast cancer",
    "Serous effusion-adenocarcinoma", "Thyroid gland-Papillary cancer", "Urine-AUC",
    "Urine-HGUC", "respiratory tract-Small cell carcinoma",
    "respiratory tract-Squamous cell cinoma", "respiratory tract-adenocarcinoma"
]

test_classes = classes  # 测试时使用的类别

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
        metainfo=dict(classes=test_classes),  # 使用测试类别
        data_root='/root/datasets/all_5',
        ann_file='train.json',
        data_prefix=dict(img='images/train'),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)),
    class_text_path='/root/code/YOLO-World/data/texts/24_classes_name.json',  # 使用新提取的一致特征对应的文本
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
        metainfo=dict(classes=test_classes),
        data_root='/root/datasets/all_5',
        ann_file='test.json',
        data_prefix=dict(img='images/test'),
        filter_cfg=dict(filter_empty_gt=False, min_size=32)),
    class_text_path='/root/code/YOLO-World/data/texts/24_classes_name.json',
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
        save_best='auto',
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
#     type='mmdet.CocoMetric',
#     proposal_nums=(100, 1, 10),
#     ann_file='/root/datasets/urine/test.json',
#     metric='bbox',
#     classwise=True,  # 关闭classwise减少通信
#     format_only=False,
#     backend_args=None)

val_evaluator = dict(
    _delete_=True,
    type='yolo_world.evaluation.ExcludeClassCocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file='/root/datasets/all_5/test.json',
    exclude_class_id='normal',  # 排除 normal 类别
    replace_with_second_best=False,  # 不替换为次优类别
    metric='bbox'
)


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
work_dir = './work_dirs/yolo_world_l_precomputed_multi_node'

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