"""
YOLO-World with Image-Conditioned Conch - 多数据集测试版

结合三大特性：
1. Conch病理学编码器 - 1.17M病理图像预训练，深度理解医学术语
2. Image-Conditioned Adapter - 根据输入图像动态调整文本理解
3. TBS知识库 - 多描述文本，提供丰富的语义信息

使用方法 - 只需修改第82行的name变量：
- name = 'all_5'      # 全部24类数据集（默认）
- name = 'tct'        # TCT宫颈细胞数据集
- name = 'urine'      # 尿液细胞数据集
- name = 'thyroid'    # 甲状腺细胞数据集
- name = 'serousy'    # 浆膜腔积液数据集
- name = 'respiratory'# 呼吸道细胞数据集

配置会自动切换：
- 数据集根路径 (data_root)
- 测试标注文件 (test.json)
- 文本定义文件 (class_text_path)
- 评估器配置 (ann_file)
- 工作目录名 (work_dir)

⚠️ 重要：保持使用24类配置进行测试
根据 problem.md 分析，模型在24类空间训练，测试时也应保持24类，
只是数据集不同，这样特征空间才能正确匹配。
"""

_base_ = (
    '../../third_party/mmyolo/configs/yolov8/'
    'yolov8_l_syncbn_fast_8xb16-500e_coco.py')

# ========== 导入配置 ==========
custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

# ========== 数据集选择 - 只需修改这里切换不同的测试集 ==========
name = 'all_5'  # 可选: 'all_5', 'tct', 'urine', 'thyroid', 'serousy', 'respiratory'

# ========== 类别定义字典 - 每个数据集的实际类别 ==========
classes_dict = {
    "all_5": [
        "normal", "ascus", "asch", "lsil", "hsil_scc_omn",
        "dysbacteriosis_herpes_act", "ec",
        "Serous effusion-Diseased cells", "Serous effusion-Ovarian cancer",
        "Thyroid gland-Suspicious for Malignancy", "Thyroid gland-Malignant tumour",
        "Urine-SHGUC", "respiratory tract-Diseased cells",
        "agc_adenocarcinoma_em", "vaginalis", "monilia",
        "Serous effusion-Breast cancer", "Serous effusion-adenocarcinoma",
        "Thyroid gland-Papillary cancer", "Urine-AUC", "Urine-HGUC",
        "respiratory tract-Small cell carcinoma", "respiratory tract-Squamous cell cinoma",
        "respiratory tract-adenocarcinoma"
    ],
    "tct": [
        "normal", "ascus", "asch", "lsil", "hsil_scc_omn",
        "agc_adenocarcinoma_em", "vaginalis", "monilia",
        "dysbacteriosis_herpes_act", "ec"
    ],
    "urine": [
        "Urine-AUC", "Urine-HGUC", "Urine-NILM", "Urine-SHGUC"
    ],
    "thyroid": [
        "Thyroid gland-Malignant tumour", "Thyroid gland-Negative samples",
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
    ]
}

# ========== 数据集路径配置字典 ==========
data_root_dict = {
    "all_5": "/root/datasets/all_5",
    "tct": "/root/datasets/tct",
    "urine": "/root/datasets/urine",
    "thyroid": "/root/datasets/Thyroid",
    "serousy": "/root/datasets/Serousy",
    "respiratory": "/root/datasets/respiratory"
}

# 文本定义文件路径配置（TBS知识库）
class_text_path_dict = {
    "all_5": "data/tbs_normal/all_24_new.json",
    "tct": "data/tbs_normal/all_24_new.json",        # 使用24类TBS（包含所有描述）
    "urine": "data/tbs_normal/all_24_new.json",      # 使用24类TBS（包含所有描述）
    "thyroid": "data/tbs_normal/all_24_new.json",    # 使用24类TBS（包含所有描述）
    "serousy": "data/tbs_normal/all_24_new.json",    # 使用24类TBS（包含所有描述）
    "respiratory": "data/tbs_normal/all_24_new.json" # 使用24类TBS（包含所有描述）
}

# 自动获取对应配置
classes = classes_dict[name]  # 使用子数据集的实际类别
data_root = data_root_dict[name]
class_text_path = class_text_path_dict[name]

# ========== 模型参数 ==========
num_classes = len(classes)  # 动态获取类别数
num_training_classes = 24  # 训练时使用24类
num_test_classes = len(classes)  # 测试时使用实际类别数
max_epochs = 100
close_mosaic_epochs = 10
save_epoch_intervals = 1
text_channels = 512  # Conch输出512维，与CLIP相同
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]
base_lr = 5e-5  # 比纯Conch更低（adapter敏感）
weight_decay = 0.05
train_batch_size_per_gpu = 3  # 降低以容纳adapter

# ========== HuggingFace Token配置 ==========
hf_auth_token = "HF_TOKEN_REMOVED"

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
        # 使用Image-Conditioned Conch文本编码器
        text_model=dict(
            type='ImageConditionedConchLanguageBackbone',  # 新模型
            model_name='conch_ViT-B-16',
            hf_auth_token=hf_auth_token,  # HuggingFace token
            frozen_modules=['all'],  # 冻结Conch所有参数
            embed_dims=512,
            max_length=77,

            # Image-Conditioned Adapter配置
            img_channels=512,  # P5特征维度
            adapter_hidden_dim=128,  # 比CLIP版本更小（Conch已有强先验）
            adapter_dropout=0.2,  # 更高dropout（防止医学数据过拟合）
            temperature=0.05,  # 更低温度（Conch更准确，用更sharp权重）
            enable_adapter=True,  # 启用adapter
            warmup_steps=2000,  # 更长warmup（Conch对医学数据敏感）
            use_layer_norm=True,  # 使用LayerNorm提升稳定性
            use_residual=True,  # 使用残差连接保留信息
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
# 关键：使用ALLLoadText支持多描述（2D格式）
text_transform = [
    dict(type='ALLLoadText',  # 加载所有描述（必须使用ALLLoadText！）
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
# 使用TBS知识库（多描述JSON文件）
coco_train_dataset = dict(_delete_=True,
                          type='MultiModalDataset',
                          dataset=dict(
                              metainfo=dict(classes=classes),
                              type='YOLOv5CocoDataset',
                              data_root=data_root,  # 使用动态路径
                              ann_file='train.json',
                              data_prefix=dict(img='images/train'),
                              filter_cfg=dict(filter_empty_gt=False,
                                              min_size=32)),
                          class_text_path=class_text_path,  # 使用动态路径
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
                              data_root=data_root,  # 使用动态路径
                              ann_file='test.json',
                              data_prefix=dict(img='images/test'),
                              filter_cfg=dict(filter_empty_gt=False,
                                              min_size=32)),
                          class_text_path=class_text_path,  # 使用动态路径
                          pipeline=test_pipeline)

val_dataloader = dict(
    batch_size=1,  # 测试时batch size=1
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
# 关键：Conch冻结，只训练Adapter
optim_wrapper = dict(
    accumulative_counts=3,  # 有效batch_size = 3×8×3 = 72
    clip_grad=dict(max_norm=10.0),  # 梯度裁剪防止爆炸
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=base_lr,  # 5e-5（比纯Conch更低）
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        custom_keys={
            # 冻结Conch模型（不参与训练）
            'backbone.text_model.model': dict(lr_mult=0.0, decay_mult=0.0),
            'backbone.text_model.tokenizer': dict(lr_mult=0.0, decay_mult=0.0),
            # Adapter使用0.5x学习率（敏感组件）
            'backbone.text_model.adapter': dict(lr_mult=0.5, decay_mult=1.0),
            # logit_scale不衰减
            'logit_scale': dict(weight_decay=0.0)
        }),
    constructor='YOLOWv5OptimizerConstructor')

# ========== 评估配置 ==========
val_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file=f'{data_root}/test.json',  # 使用动态路径
    classwise=True,
    metric='bbox')

test_evaluator = val_evaluator

# ========== 运行时配置 ==========
# 工作目录
work_dir = f'./work_dirs/yolo_world_l_img_conditioned_conch_{name}'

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
消融实验配置：

1. 关闭adapter（退化为纯Conch + TBS平均）：
   enable_adapter=False

2. 调整温度系数：
   temperature=0.03  # 更sharp的权重分布
   temperature=0.1   # 更smooth的权重分布

3. 调整adapter大小：
   adapter_hidden_dim=64   # 更小，参数效率更高
   adapter_hidden_dim=256  # 更大，性能上限更高

4. 调整warmup步数：
   warmup_steps=1000  # 更短，收敛更快
   warmup_steps=3000  # 更长，训练更稳定
"""
