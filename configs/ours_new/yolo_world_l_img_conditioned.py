
_base_ = (
    '../../third_party/mmyolo/configs/yolov8/yolov8_l_syncbn_fast_8xb16-500e_coco.py')

# ========== 导入配置 ==========
custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

# ========== 模型参数 ==========
num_classes = 24
num_training_classes = 24
max_epochs = 100
close_mosaic_epochs = 10
save_epoch_intervals = 1
text_channels = 512
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]
base_lr = 1e-4  # adapter用更高学习率
weight_decay = 0.01
train_batch_size_per_gpu = 3

# ========== 预训练权重 ==========
load_from='/root/code/YOLO-World/pretrained_models/yolo_world_l_clip_base_dual_vlpan_2e-3adamw_32xb16_100e_o365_goldg_train_pretrained-0e566235.pth'
persistent_workers = True

# 可视化配置
visualizer = dict(
    type='mmdet.DetLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend')
    ],
    name='visualizer')

# ========== 类别定义 ==========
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
            type='ImageConditionedCLIPLanguageBackbone',  # 新：图像条件CLIP
            model_name='openai/clip-vit-base-patch32',
            frozen_modules=['all'],  # 冻结CLIP所有参数
            img_channels=512,  # P5特征维度
            adapter_hidden_dim=256,  # MLP隐藏层维度
            adapter_dropout=0.1,  # Adapter dropout
            temperature=0.07,  # Softmax温度系数
            enable_adapter=True,  # 启用adapter
            warmup_steps=1000,  # Warmup步数（约1个epoch，假设1000个iteration）
            use_layer_norm=True,  # 使用LayerNorm提升稳定性
            use_residual=True,  # 使用残差连接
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
# 使用ALLLoadText支持多描述加载
text_transform = [
    dict(type='ALLLoadText',  # 加载所有描述（2D格式）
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
                              data_root='/root/datasets/all_5',
                              ann_file='train.json',
                              data_prefix=dict(img='images/train'),
                              filter_cfg=dict(filter_empty_gt=False,
                                              min_size=32)),
                          class_text_path='data/tbs_normal/all_24_new.json',
                          pipeline=train_pipeline)

train_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=train_batch_size_per_gpu,
    num_workers=8,
    collate_fn=dict(type='yolow_collate'),
    dataset=coco_train_dataset)

test_pipeline = [
    *_base_.test_pipeline[:-1],
    dict(type='LoadText'),  # 测试时加载所有描述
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
                              data_root='/root/datasets/all_5',
                              ann_file='test.json',
                              data_prefix=dict(img='images/test'),
                              filter_cfg=dict(filter_empty_gt=False, 
                                              min_size=32)),
                          class_text_path='data/tbs_normal/all_24_new.json',
                          pipeline=test_pipeline)

val_dataloader = dict(
    batch_size=3,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    dataset=coco_val_dataset)

test_dataloader = val_dataloader

# ========== 训练策略配置 ==========
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(
        type='LoggerHook',
        interval=50,
        log_metric_by_epoch=True,
        out_dir=None),
    param_scheduler=dict(
        scheduler_type='cosine',
        lr_factor=0.01,
        max_epochs=max_epochs),
    checkpoint=dict(
        max_keep_ckpts=-1,
        save_best='coco/bbox_mAP',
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

# ========== 训练参数 ==========
train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=1,
    dynamic_intervals=[((max_epochs - close_mosaic_epochs),
                        _base_.val_interval_stage2)])

# ========== 优化器配置 ==========
# 关键：文本编码器只训练adapter
optim_wrapper = dict(
    accumulative_counts=3,  # 梯度累积
    clip_grad=dict(max_norm=10.0),  # 梯度裁剪
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=base_lr,  # adapter用较高学习率
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        custom_keys={
            # 冻结CLIP模型（预训练文本编码器）
            'backbone.text_model.model': dict(lr_mult=0.0, decay_mult=0.0),
            'backbone.text_model.tokenizer': dict(lr_mult=0.0, decay_mult=0.0),
            # 训练adapter（图像条件文本适配器）
            'backbone.text_model.adapter': dict(lr_mult=1.0, decay_mult=1.0),
            # logit_scale不衰减
            'logit_scale': dict(weight_decay=0.0)
        }),
    constructor='YOLOWv5OptimizerConstructor')

# ========== 评估配置 ==========
# val_evaluator = dict(
#     _delete_=True,
#     type='yolo_world.evaluation.ExcludeClassCocoMetric',
#     proposal_nums=(100, 1, 10),
#     ann_file='/root/datasets/all_5/test.json',
#     exclude_class_id='normal',
#     classwise=True,
#     replace_with_second_best=False,
#     metric='bbox'
# )

val_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file='/root/datasets/all_5/test.json',
    classwise=False,
    metric='bbox')

test_evaluator = val_evaluator

# ========== 运行时配置 ==========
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

resume = False

"""
消融实验：
    # 关闭adapter（使用简单平均）
    在配置中设置: enable_adapter=False
    
    # 调整温度系数
    在配置中修改: temperature=0.05  # 更sharp的权重分布
    或: temperature=0.1  # 更smooth的权重分布
"""