# ========== 基础配置 ==========
"""
    在baseline版本上通过修改 对于文本提示而言，这里采取的方法是random load text 也就是很多示例里面随机采取一个作为文本提示，这是我们的一个baseline。
"""
_base_ = (
    '../../third_party/mmyolo/configs/yolov8/'
    'yolov8_l_syncbn_fast_8xb16-500e_coco.py')

# ========== 导入配置 ==========
# 导入自定义的模块
custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

# ========== 模型参数 ==========
num_classes = 17
num_training_classes = 17
max_epochs = 100
close_mosaic_epochs = 0
save_epoch_intervals = 1
text_channels = 512
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]
base_lr = 5e-5  # 降低学习率提高训练稳定性
weight_decay = 0.05
train_batch_size_per_gpu = 3

# ========== 预训练权重 ==========
load_from='/root/code/YOLO-World/pretrained_models/yolo_world_l_clip_base_dual_vlpan_2e-3adamw_32xb16_100e_o365_goldg_train_pretrained-0e566235.pth'
persistent_workers = True

# 可视化配置
visualizer = dict(
    type='mmdet.DetLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),  # 本地保存
        dict(type='TensorboardVisBackend')  # 同时支持Tensorboard
    ],
    name='visualizer')

# ========== 类别定义 ==========
base_classes = [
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
    "Serous effusion-Breast cancer",
    "Urine-HGUC",
    "respiratory tract-Squamous cell cinoma",
]

novel_classes = [
    "vaginalis",
    "monilia",
    "Serous effusion-adenocarcinoma",
    "Thyroid gland-Papillary cancer",
    "Urine-AUC",
    "respiratory tract-Small cell carcinoma",
    "respiratory tract-adenocarcinoma",
]

classes = base_classes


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
            type='HuggingCLIPLanguageBackbone',
            model_name='openai/clip-vit-base-patch32',
            frozen_modules=['all'],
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
        # 置信度阈值 - 低于此分数的检测框将被过滤
        score_thr=0.001,
        # NMS前保留的框数量
        nms_pre=2000,
        # NMS的IoU阈值 - 重叠度高于此值的框将被抑制
        nms=dict(type='nms', iou_threshold=0.7),
        # 每张图片的最大检测数量
        max_per_img=300,
        # 多标签预测配置
        multi_label=True
    ))

# ========== 数据管道配置 ==========
# 对于文本数据进行增强的时候的一个配置，对于这一块还需要进行一个修改对于后续
# 1. RandomLoadText
# 2. 全部加载 但是取均值的方式Mean
# 3. 尝试self-attention 然后使用 class-token 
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
                              ann_file='train_base.json',
                              data_prefix=dict(img='images/train'),
                              filter_cfg=dict(filter_empty_gt=False,
                                              min_size=32)),
                          class_text_path='data/text/base_classes.json',
                          pipeline=train_pipeline)

train_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=train_batch_size_per_gpu,
    num_workers=8,  # 优化数据加载并行度
    collate_fn=dict(type='yolow_collate'),
    dataset=coco_train_dataset)

test_pipeline = [
    *_base_.test_pipeline[:-1],
    dict(type='LoadText'),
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
                              ann_file='test_base.json',
                              data_prefix=dict(img='images/test'),
                              filter_cfg=dict(filter_empty_gt=False, 
                                              min_size=32)),
                          class_text_path='data/text/base_classes.json',
                          pipeline=test_pipeline)

# val_dataloader = dict(dataset=coco_val_dataset)

val_dataloader = dict(
    batch_size=3,
    # 为避免与HuggingFace tokenizer的fork互相影响，验证集使用单进程加载
    num_workers=0,
    persistent_workers=False,
    pin_memory=False,
    dataset=coco_val_dataset)

test_dataloader = val_dataloader

# ========== 训练策略配置 ==========
default_hooks = dict(
    # 定时器Hook
    timer=dict(type='IterTimerHook'),
    # 日志记录Hook - 记录损失、学习率等
    logger=dict(
        type='LoggerHook',
        interval=50,  # 每50个iteration记录一次
        log_metric_by_epoch=True,  # 按epoch记录指标
        out_dir=None),  # 自动使用work_dir
    param_scheduler=dict(
        scheduler_type='cosine',  # 改用cosine调度器，对resume更友好
        lr_factor=0.01,
        max_epochs=max_epochs),
    checkpoint=dict(
        max_keep_ckpts=5,
        save_best='coco/bbox_mAP',
        interval=save_epoch_intervals,
        # 确保保存完整的优化器和调度器状态
        save_optimizer=True,
        save_param_scheduler=True),
    # 可视化Hook - 训练过程中保存检测结果
    visualization=dict(type='mmdet.DetVisualizationHook'))

custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.9999,  # 最佳EMA momentum值
        update_buffers=True,  # 更新BatchNorm等，提高性能
        strict_load=False,
        priority=49)  # 确保验证使用EMA权重
]

# ========== 训练参数 ==========
train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=1)

# ========== 优化器配置 ==========
optim_wrapper = dict(
    # 启用梯度累积：累积2次梯度再更新，等效于batch_size翻倍
    accumulative_counts=3,  # 有效batch_size = 3×8×3 = 72
    # 梯度裁剪：防止梯度爆炸
    clip_grad=dict(max_norm=10.0),
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        # 由于text_model已经冻结(frozen_modules=['all'])，移除lr_mult设置
        # 'backbone.text_model': dict(lr_mult=0.01),  # 注释掉，避免冲突
        custom_keys={'logit_scale': dict(weight_decay=0.0)}),
    constructor='YOLOWv5OptimizerConstructor')

# optim_wrapper = dict(
#     optimizer=dict(
#         type='AdamW',
#         lr=base_lr,
#         weight_decay=weight_decay,
#         batch_size_per_gpu=train_batch_size_per_gpu),
#     paramwise_cfg=dict(
#         custom_keys={
#             # 'backbone.text_model': dict(lr_mult=0.01),
#             'logit_scale': dict(weight_decay=0.0)
#         }),
#     constructor='YOLOWv5OptimizerConstructor')

# ========== 评估配置 ==========
# 训练的时候设置的一个评估器
# val_evaluator = dict(
#     _delete_=True,
#     type='mmdet.CocoMetric',
#     proposal_nums=(100, 1, 10),
#     ann_file='/root/datasets/all_5/test.json',
#     classwise=True,
#     metric='bbox')

val_evaluator = dict(
    _delete_=True,
    type='yolo_world.evaluation.ExcludeClassCocoMetric',
    # 使用标准COCO的maxDets设置，避免指标索引与顺序不一致
    proposal_nums=(100, 300, 1000),
    ann_file='/root/datasets/all_5/test_base.json',
    exclude_class_id='normal',
    classwise=False,
    replace_with_second_best=False,
    metric='bbox'
)

test_evaluator = val_evaluator

# ========== 运行时配置 ==========
log_level = 'INFO'  # 日志级别
log_processor = dict(
    type='LogProcessor',
    window_size=50,  # 日志滑动窗口
    by_epoch=True)  # 按epoch记录

# 环境配置
default_scope = 'mmyolo'
env_cfg = dict(
    cudnn_benchmark=True,  # 加速训练
    # 使用spawn以规避fork与第三方库(如tokenizers)的并发问题
    mp_cfg=dict(mp_start_method='spawn', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))

work_dir = './work_dir/yolo_world_l_with_tbs_random_text'
resume = False
