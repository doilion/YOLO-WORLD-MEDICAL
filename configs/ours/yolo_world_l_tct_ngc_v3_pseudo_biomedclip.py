# ========== 基础配置 ==========
"""
TCT_NGC V3 Pseudo-Base 训练配置 (CLIP Expanded Prompt 基线)
- 数据集: 通过 TCT_NGC_ROOT / 自动探测解析
- 标注文件: annotations/train_pseudo_base.json, test_pseudo_base.json
- 类别数: 16 个 pseudo-base 类别
- 划分策略: 从 20 base 中移除 4 个 pseudo-novel 类
  - Pseudo-Base: 16 类
  - Pseudo-Novel: asch, Breast cancer, SHGUC, respiratory Diseased cells
"""
_base_ = (
    '../../third_party/mmyolo/configs/yolov8/'
    'yolov8_l_syncbn_fast_8xb16-500e_coco.py')

from ywm_paths import get_data_path, get_data_root, get_pretrained_path
from ywm_paths import get_workdir_path

DATA_ROOT = get_data_root()
PRETRAINED_MODEL = get_pretrained_path(
    'yolo_world_l_clip_base_dual_vlpan_2e-3adamw_32xb16_100e_'
    'o365_goldg_train_pretrained-0e566235.pth')
TEST_PSEUDO_BASE_ANN = get_data_path('annotations', 'test_pseudo_base.json')
TEST_PSEUDO_NOVEL_ANN = get_data_path(
    'annotations', 'test_pseudo_novel.json')
WORK_DIR = get_workdir_path('yolo_world_l_tct_ngc_v3_pseudo_biomedclip')
WORK_DIR_2GPU_BRIDGE = get_workdir_path(
    'yolo_world_l_tct_ngc_v3_pseudo_biomedclip_2gpu_bridge')
WORK_DIR_4GPU_BRIDGE = get_workdir_path(
    'yolo_world_l_tct_ngc_v3_pseudo_biomedclip_4gpu_bridge')

# ========== 导入配置 ==========
custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

# ========== 模型参数 ==========
num_classes = 16
num_training_classes = 16
max_epochs = 80
close_mosaic_epochs = 0
save_epoch_intervals = 1
text_channels = 512
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]
base_lr = 5e-5
weight_decay = 0.05
train_batch_size_per_gpu = 8
official_reference_world_size = 8
official_reference_accumulative_counts = 2
official_reference_effective_batch = (
    official_reference_world_size * train_batch_size_per_gpu *
    official_reference_accumulative_counts)

# ========== 预训练权重 ==========
load_from = PRETRAINED_MODEL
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
# Pseudo-Base 16 类 (与 train_pseudo_base.json 的 category 顺序一致)
pseudo_base_classes = [
    # 宫颈 (7)
    "normal",
    "ascus",
    "lsil",
    "agc_adenocarcinoma_em",
    "vaginalis",
    "dysbacteriosis_herpes_act",
    "ec",
    # 浆膜腔 (2)
    "Serous effusion-Negative samples",
    "Serous effusion-Diseased cells",
    # 甲状腺 (3)
    "Thyroid gland-Papillary cancer",
    "Thyroid gland-Negative samples",
    "Thyroid gland-Suspicious for Malignancy",
    # 尿液 (2)
    "Urine-Negative",
    "Urine-AUC",
    # 呼吸道 (2)
    "respiratory tract-Negative samples",
    "respiratory tract-adenocarcinoma",
]

classes = pseudo_base_classes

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
            type='BiomedCLIPLanguageBackbone',
            model_name='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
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
        score_thr=0.001,
        nms_pre=2000,
        nms=dict(type='nms', iou_threshold=0.7),
        max_per_img=300,
        multi_label=True
    ))

# ========== 数据管道配置 ==========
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
                              data_root=DATA_ROOT,
                              ann_file='annotations/train_pseudo_base.json',
                              data_prefix=dict(img=''),
                              filter_cfg=dict(filter_empty_gt=False,
                                              min_size=32)),
                          class_text_path='data/text/tct_ngc_v3_expanded_pseudo_base_classes.json',
                          pipeline=train_pipeline)

# num_workers=16 是单 job 独占 40 核场景下的最优值。
# 注意: 当与另一个 job 并行时 (例如 2 seed 同时跑在 0,1 和 2,3 卡),
# 32 个 dataloader worker 会与另一个 job 的 worker 争抢 CPU,
# 导致 data_time 飙升 + GPU 进入 P8 休眠 (2026-04-08 实测 ETA 25 天)。
# 双 job 并行时请用 --cfg-options 覆盖:
#   train_dataloader.num_workers=4 train_dataloader.pin_memory=False
#   val_dataloader.num_workers=2 val_dataloader.pin_memory=False
train_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=train_batch_size_per_gpu,
    num_workers=16,
    pin_memory=True,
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
                            data_root=DATA_ROOT,
                            ann_file='annotations/test_pseudo_base.json',
                            data_prefix=dict(img=''),
                            filter_cfg=dict(filter_empty_gt=False,
                                            min_size=32)),
                        class_text_path='data/text/tct_ngc_v3_expanded_pseudo_base_classes.json',
                        pipeline=test_pipeline)

val_dataloader = dict(
    batch_size=16,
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
        max_keep_ckpts=3,  # 保留最近3个checkpoint + best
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
        priority=49)
]

# ========== 训练参数 ==========
train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=1)

# ========== 优化器配置 ==========
optim_wrapper = dict(
    accumulative_counts=2,
    clip_grad=dict(max_norm=10.0),
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        custom_keys={
            'backbone.text_model': dict(lr_mult=0),
            'logit_scale': dict(weight_decay=0.0)
        }),
    constructor='YOLOWv5OptimizerConstructor')

# ========== 评估配置 ==========
# Pseudo-Base 中有 5 个 negative 类需要排除
negative_classes = [
    'normal',
    'Serous effusion-Negative samples',
    'Thyroid gland-Negative samples',
    'Urine-Negative',
    'respiratory tract-Negative samples',
]

val_evaluator = dict(
    _delete_=True,
    type='yolo_world.evaluation.ExcludeClassCocoMetric',
    proposal_nums=(100, 300, 1000),
    ann_file=TEST_PSEUDO_BASE_ANN,
    exclude_class_id=negative_classes,
    classwise=True,
    metric='bbox'
)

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
    mp_cfg=dict(mp_start_method='spawn', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))

find_unused_parameters = True

work_dir = WORK_DIR

resume = False
