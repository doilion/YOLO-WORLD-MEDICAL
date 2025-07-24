"""
使用DialoGPT-small文本编码器的YOLO-World配置

这个配置使用DialoGPT-small模型作为文本编码器，
117M参数，专门针对对话理解优化，适合处理自然语言描述的检测任务。
"""
_base_ = (
    '../../third_party/mmyolo/configs/yolov8/'
    'yolov8_l_syncbn_fast_8xb16-500e_coco.py')

# 导入自定义的模块
custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

num_classes = 25
num_training_classes = 25
max_epochs = 50
close_mosaic_epochs = 10
save_epoch_intervals = 1
text_channels = 512  # DialoGPT输出维度
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]
base_lr = 2.5e-5  # DialoGPT推荐学习率
weight_decay = 0.02  # 适中的权重衰减
train_batch_size_per_gpu = 3  # DialoGPT显存需求适中

# 预训练权重路径
load_from='/home/25_liwenjie/code/YOLO-World-Medical/pretrained_models/yolo_world_l_clip_base_dual_vlpan_2e-3adamw_32xb16_100e_o365_goldg_train_pretrained-0e566235.pth'
persistent_workers = True

# 可视化配置
visualizer = dict(
    type='mmdet.DetLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend')
    ],
    name='visualizer')

# 25类医疗细胞类别定义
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
    "respiratory tract-adenocarcinoma",
    "respiratory tract-Suspicious for Malignancy"
]

# 模型配置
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
            type='DialoGPTLanguageBackbone',  # 使用DialoGPT编码器
            model_name='microsoft/DialoGPT-small',  # DialoGPT-small模型
            embed_dims=512,  # 输出特征维度
            max_length=512,  # 最大文本长度
            dropout=0.1,  # Dropout设置
            frozen_modules=['all']  # 冻结所有模块，类似CLIP-base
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

# 数据处理配置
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

# 数据集配置
coco_train_dataset = dict(_delete_=True,
                          type='MultiModalDataset',
                          dataset=dict(
                              metainfo=dict(classes=classes),
                              type='YOLOv5CocoDataset',
                              data_root='/home/25_liwenjie/datasets/all_5',
                              ann_file='train.json',
                              data_prefix=dict(img='images/train'),
                              filter_cfg=dict(filter_empty_gt=False,
                                              min_size=32)),
                          class_text_path='/home/25_liwenjie/code/YOLO-World-Medical/data/tbs/all.json',
                          pipeline=train_pipeline)

train_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=train_batch_size_per_gpu,
    num_workers=8,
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
                              data_root='/home/25_liwenjie/datasets/all_5',
                              ann_file='test.json',
                              data_prefix=dict(img='images/test'),
                              filter_cfg=dict(filter_empty_gt=False, 
                                              min_size=32)),
                          class_text_path='/home/25_liwenjie/code/YOLO-World-Medical/data/tbs/all.json',
                          pipeline=test_pipeline)

val_dataloader = dict(dataset=coco_val_dataset)
test_dataloader = val_dataloader

# 训练钩子配置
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
        save_best=None,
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

train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=1,
    dynamic_intervals=[((max_epochs - close_mosaic_epochs),
                        _base_.val_interval_stage2)])

# 优化器配置 - 针对DialoGPT优化
optim_wrapper = dict(
    accumulative_counts=3,  # DialoGPT适中的梯度累积
    clip_grad=dict(max_norm=1.0),  # 标准梯度裁剪
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    constructor='YOLOWv5OptimizerConstructor')

# 评估器配置
val_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file='/home/25_liwenjie/datasets/all_5/test.json',
    metric='bbox')

test_evaluator = val_evaluator

# 工作目录和环境配置
work_dir = './work_dirs/yolo_world_l_dialogpt_small'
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

# DialoGPT-small使用说明
"""
DialoGPT-small相比其他编码器的特点：

1. 对话优化：
   - 专门针对对话场景优化
   - 更好理解自然语言描述
   - 适合处理医生的描述性文本

2. 显存需求：
   - DialoGPT-small: ~7GB (117M参数)
   - 介于DistilBERT和Qwen之间
   - 可使用适中的batch_size (3)

3. 语言特点：
   - 基于GPT-2架构，使用最后一个token表示
   - 在Reddit对话数据上预训练
   - 对自然语言描述理解较好

4. 适用场景：
   - 医生对细胞的描述性文本
   - 症状描述到细胞类型的映射
   - 对话式医疗AI助手
   - 交互式检测系统

5. 模型特性：
   - 生成式预训练，适应性强
   - 对口语化表达理解好
   - 中等规模，平衡性能和效率

推荐硬件配置：
- RTX 3060 (12GB): batch_size=2, 梯度累积4
- RTX 3080 (16GB): batch_size=3, 梯度累积3
- RTX 4090 (24GB): batch_size=4, 梯度累积2

使用建议：
- 适合处理描述性医疗文本
- 可以理解"疑似恶性"、"高度可疑"等医生常用表达
- 对话式界面的首选编码器
- 支持更自然的人机交互
"""