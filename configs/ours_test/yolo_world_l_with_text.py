"""
   训练文本编码器
"""
import os

_base_ = (
    '../../third_party/mmyolo/configs/yolov8/'
    'yolov8_l_syncbn_fast_8xb16-500e_coco.py')
# 导入自定义的模块
custom_imports = dict(
    imports=['yolo_world', 'yolo_world.evaluation.custom_coco_metric'],
    allow_failed_imports=False)

# 类别定义字典，包含所有类别及各子集
classes_dict = {
    "all": [
        "normal", "ascus", "asch", "lsil", "hsil_scc_omn",
        "dysbacteriosis_herpes_act", "ec", "Serous effusion-Diseased cells",
        "Serous effusion-Ovarian cancer", "Thyroid gland-Suspicious for Malignancy",
        "Thyroid gland-Malignant tumour", "Urine-SHGUC", "respiratory tract-Diseased cells",
        "agc_adenocarcinoma_em", "vaginalis", "monilia", "Serous effusion-Breast cancer",
        "Serous effusion-adenocarcinoma", "Thyroid gland-Papillary cancer", "Urine-AUC",
        "Urine-HGUC", "respiratory tract-Small cell carcinoma", "respiratory tract-Squamous cell cinoma",
        "respiratory tract-adenocarcinoma", "respiratory tract-Suspicious for Malignancy"
    ],
    "urine": [
        "Urine-AUC", "Urine-HGUC", "Urine-NILM",  # 考虑这个要不要替换成normal
        "Urine-SHGUC"
    ],
    "thyroid": [
        "Thyroid gland-Malignant tumour", "Thyroid gland-Negative samples",  # 考虑这个要不要替换成normal
        "Thyroid gland-Papillary cancer", "Thyroid gland-Suspicious for Malignancy"
    ],
    "serousy": [
        "Serous effusion-Breast cancer", "Serous effusion-Diseased cells",
        "Serous effusion-Negative samples", "Serous effusion-Ovarian cancer",
        "Serous effusion-adenocarcinoma"
    ],
    "respiratory": [
        "respiratory tract-Diseased cells", "respiratory tract-Negative samples",
        "respiratory tract-Small cell carcinoma", "respiratory tract-Squamous cell cinoma",
        "respiratory tract-Suspicious for Malignancy", "respiratory tract-adenocarcinoma"
    ],
    "tct": [
        "normal", "ascus", "asch", "lsil", "hsil_scc_omn",
        "agc_adenocarcinoma_em", "vaginalis", "monilia",
        "dysbacteriosis_herpes_act", "ec"
    ]
}

name = 'respiratory'  # 这里可以选择对应的数据集类别: all, urine, thyroid, serous, respiratory, tct
text_path = os.path.join('/root/code/YOLO-World/data/texts', name + '.json')
classes = classes_dict[name]  # 这里可以选择对应的我们应该选择什么类别来进行一个实验或者测试
num_classes = len(classes)
num_training_classes = num_classes  # 与检测类别数保持一致

# 数据集路径配置
data_root = '/root/datasets/respiratory'
train_ann_file = 'train.json'
test_ann_file = 'test.json'
train_img_prefix = 'images/train'
test_img_prefix = 'images/test'

# num_classes 和 num_training_classes 已在上面动态计算
max_epochs = 50
close_mosaic_epochs = 10
save_epoch_intervals = 1
text_channels = 512
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]
base_lr = 6.67e-5  # 按batch_size比例调整: 5e-5 * (4/3)
weight_decay = 0.05
train_batch_size_per_gpu = 4  # 微调以避免显存碎片化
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
            frozen_modules=[],
            ),
    ),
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
        nms_pre=30000,
        # NMS的IoU阈值 - 重叠度高于此值的框将被抑制
        nms=dict(type='nms', iou_threshold=0.7),
        # 每张图片的最大检测数量
        max_per_img=300,
        # 多标签预测配置
        multi_label=True
    ))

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

# 数据集配置：定义了自定义数据集的配置
coco_train_dataset = dict(_delete_=True,
                          type='MultiModalDataset',
                          dataset=dict(
                              metainfo=dict(classes=classes),
                              type='YOLOv5CocoDataset',
                              data_root=data_root,
                              ann_file=train_ann_file,
                              data_prefix=dict(img=train_img_prefix),
                              filter_cfg=dict(filter_empty_gt=False,
                                              min_size=32)),
                          class_text_path=text_path,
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

# 验证数据集配置
coco_val_dataset = dict(_delete_=True,
                          type='MultiModalDataset',
                          dataset=dict(
                              type='YOLOv5CocoDataset',
                              metainfo=dict(classes=classes),
                              data_root=data_root,
                              ann_file=test_ann_file,
                              data_prefix=dict(img=test_img_prefix),
                              filter_cfg=dict(filter_empty_gt=False, 
                                              min_size=32)),
                          class_text_path=text_path,
                          pipeline=test_pipeline)

val_dataloader = dict(dataset=coco_val_dataset)
test_dataloader = val_dataloader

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
        max_keep_ckpts=-1,
        save_best=None,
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
        priority=49),  # 确保验证使用EMA权重
    dict(
        type='mmdet.PipelineSwitchHook',
        switch_epoch=max_epochs - close_mosaic_epochs,
        switch_pipeline=train_pipeline_stage2)
]

train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=1,
    dynamic_intervals=[((max_epochs - close_mosaic_epochs),
                        _base_.val_interval_stage2)])

optim_wrapper = dict(
    # 启用梯度累积：累积3次梯度再更新，等效于batch_size翻倍
    accumulative_counts=3,  # 有效batch_size = 4×8×3 = 96
    # 梯度裁剪：防止梯度爆炸
    clip_grad=dict(max_norm=10.0),
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        # 为文本编码器设置较小的学习率
        custom_keys={
            'backbone.text_model': dict(lr_mult=0.01),
            'logit_scale': dict(weight_decay=0.0)
        }),
    constructor='YOLOWv5OptimizerConstructor')

# # 训练的时候设置的一个评估器
# val_evaluator = dict(
#     _delete_=True,
#     type='mmdet.CocoMetric',
#     proposal_nums=(100, 1, 10),
#     ann_file=os.path.join(data_root, test_ann_file),
#     metric='bbox'
# )

# 训练的时候设置的一个评估器  改写为去除对应的不行的
val_evaluator = dict(
    _delete_=True,
    type='yolo_world.evaluation.ExcludeClassCocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file=os.path.join(data_root, test_ann_file),
    exclude_class_id='respiratory tract-Negative samples',  # 排除 normal 类别
    replace_with_second_best=False,  # 不替换为次优类别
    metric='bbox'
)

test_evaluator = val_evaluator

# 工作目录和日志配置
work_dir = './work_dirs/yolo_world_l_medical'  # 训练输出目录
log_level = 'INFO'  # 日志级别
log_processor = dict(
    type='LogProcessor',
    window_size=50,  # 日志滑动窗口
    by_epoch=True)  # 按epoch记录

# 环境配置
default_scope = 'mmyolo'
env_cfg = dict(
    cudnn_benchmark=True,  # 加速训练
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))

# 运行时配置
resume = False  # 如果需要resume，改为True或checkpoint路径