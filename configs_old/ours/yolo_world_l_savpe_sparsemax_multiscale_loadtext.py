# ========== 基础配置 ==========
_base_ = (
    '../../third_party/mmyolo/configs/yolov8/'
    'yolov8_l_syncbn_fast_8xb16-500e_coco.py')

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
text_channels = 512  # CLIP/Conch输出512维特征
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]
weight_decay = 0.05

# 学习率调整 原本是 1e-4 现在调整为 3e-4 因为batch_size翻倍了
base_lr = 2.5e-4  # SAVPE + Sparsemax学习率 
train_batch_size_per_gpu = 10  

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
    mm_neck=True,  # 启用多模态Neck
    num_train_classes=num_training_classes,
    num_test_classes=num_classes,
    data_preprocessor=dict(type='YOLOWDetDataPreprocessor'),

    # ========== Backbone: 启用SAVPE ==========
    backbone=dict(
        _delete_=True,
        type='MultiModalYOLOBackbone',
        image_model={{_base_.model.backbone}},

        # ========== SAVPE配置 ==========
        use_savpe=True,  # 🔥 启用SAVPE编码器
        savpe_config=dict(
            in_channels=[256, 512, 512],  # P3, P4, P5通道数
            embed_dims=512,               # 输出维度 (与CLIP一致)
            num_groups=16,                # 分组激活数量
            output_stride=8               # 输出stride (P3)
        ),

        # ========== 文本模型: ImageConditioned + Sparsemax ==========
        text_model=dict(
            type='ImageConditionedCLIPLanguageBackbone',
            model_name='openai/clip-vit-base-patch32',
            frozen_modules=['all'],  # 冻结CLIP编码器
            img_channels=512,        # 视觉条件输入维度 (from SAVPE)

            # ========== Adapter配置 ==========
            adapter_hidden_dim=256,
            adapter_dropout=0.1,
            temperature=0.07,        # Sparsemax温度
            enable_adapter=True,     # 启用adapter
            warmup_steps=1000,       # Adapter warmup步数
            use_layer_norm=True,
            use_residual=True,

            # ========== Sparsemax聚合器配置 🔥 ==========
            aggregation_type='sparsemax',  # 'sparsemax' | 'entmax15' | 'softmax'
            aggregator_config=dict(
                embed_dim=512,
                temperature=0.07,
                use_projection=True
            )
        )
    ),

    # ========== Neck: Multi-Scale Visual-Guided PAFPN 🔥🔥 ==========
    neck=dict(
        type='MultiScaleVisualGuidedYOLOWorldPAFPN',  # 🔥 多尺度视觉引导
        guide_channels=text_channels,       # 文本特征维度
        embed_channels=neck_embed_channels,
        num_heads=neck_num_heads,

        # ========== Multi-Scale Visual Guidance配置 ==========
        use_visual_guidance=True,           # 启用视觉引导
        guidance_channels=512,              # SAVPE输出维度
        guidance_scales=[0, 1, 2],          # 🔥 P3 + P4 + P5 全尺度增强
        guidance_reduction_ratio=4,         # Gate网络降维比例

        # 其他参数
        block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv')
    ),

    # ========== Detection Head ==========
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
        score_thr=0.001,
        nms_pre=30000,
        nms=dict(type='nms', iou_threshold=0.7),
        max_per_img=300,
        multi_label=True
    )
)

# ========== 数据管道配置 ==========
# 🔥🔥 关键修改: 使用LoadText替代RandomLoadText
# LoadText会保留每个类别的所有描述（2D结构），而不是随机选一个（1D结构）
text_transform = [
    dict(type='LoadText'),  # 🔥 输出2D文本: [['desc1a','desc1b'], ['desc2a'], ...]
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
coco_train_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        metainfo=dict(classes=classes),
        type='YOLOv5CocoDataset',
        data_root='/root/datasets/all_5',
        ann_file='train.json',
        data_prefix=dict(img='images/train'),
        filter_cfg=dict(filter_empty_gt=False,
                        min_size=32)
    ),
    class_text_path='data/tbs_normal/all_24_new.json',  # 🔥 使用多描述JSON
    pipeline=train_pipeline
)

train_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=train_batch_size_per_gpu,
    num_workers=16,  # 🔥 从8增加到16 (batch_size增加，worker也要增加)
    prefetch_factor=4,  # 🔥 每个worker预取4个batch (加速数据流)
    pin_memory=True,  # 🔥 启用pin_memory (加速CPU→GPU传输)
    collate_fn=dict(type='yolow_collate'),
    dataset=coco_train_dataset
)

test_pipeline = [
    *_base_.test_pipeline[:-1],
    dict(type='LoadText'),  # 🔥 测试时也使用LoadText
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'texts'))
]

coco_val_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5CocoDataset',
        metainfo=dict(classes=classes),
        data_root='/root/datasets/all_5',
        ann_file='test.json',
        data_prefix=dict(img='images/test'),
        filter_cfg=dict(filter_empty_gt=False,
                        min_size=32)
    ),
    class_text_path='data/tbs_normal/all_24_new.json',  # 🔥 使用多描述JSON
    pipeline=test_pipeline
)

val_dataloader = dict(
    batch_size=8,  # 🔥 验证不需要梯度，可以更大batch
    num_workers=12,  # 🔥 验证也需要足够的worker
    prefetch_factor=3,  # 🔥 预取加速
    persistent_workers=True,
    pin_memory=True,
    dataset=coco_val_dataset
)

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
    visualization=dict(type='mmdet.DetVisualizationHook')
)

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
                        _base_.val_interval_stage2)]
)

# ========== 优化器配置 ==========
optim_wrapper = dict(
    accumulative_counts=4,  # 有效batch_size = 4×8×4 = 128
    clip_grad=dict(max_norm=10.0),
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu
    ),
    paramwise_cfg=dict(
        custom_keys={
            'logit_scale': dict(weight_decay=0.0),
            # SAVPE编码器使用较小学习率
            'backbone.savpe_encoder': dict(lr_mult=0.5),
            # Multi-Scale Visual Adapters使用较小学习率
            'neck.visual_adapters': dict(lr_mult=0.5)
        }
    ),
    constructor='YOLOWv5OptimizerConstructor'
)

# ========== 评估配置 ==========
val_evaluator = dict(
    _delete_=True,
    type='yolo_world.evaluation.ExcludeClassCocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file='/root/datasets/all_5/test.json',
    exclude_class_id='normal',
    classwise=True,
    replace_with_second_best=False,
    metric='bbox'
)

test_evaluator = val_evaluator

# ========== 运行时配置 ==========
log_level = 'INFO'
log_processor = dict(
    type='LogProcessor',
    window_size=50,
    by_epoch=True
)

default_scope = 'mmyolo'
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl')
)

resume = False
