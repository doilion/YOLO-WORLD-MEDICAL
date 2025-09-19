# ========== 基础配置 ==========
"""
   使用LLaMA-7B文本编码器替换CLIP的YOLO-World配置
   
   这个配置展示了如何使用LLaMA-7B作为文本编码器来替代CLIP，
   提供更强的语言理解能力，特别适合中文和复杂文本描述。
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
num_classes = 24
num_training_classes = 24  # 与检测类别数保持一致
max_epochs = 50
close_mosaic_epochs = 10
save_epoch_intervals = 1
text_channels = 512  # 与LLaMA输出维度保持一致
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]
base_lr = 1.25e-5  # 从8卡调整为2卡：5e-5 * (2/8) = 1.25e-5
weight_decay = 0.05
train_batch_size_per_gpu = 1  # 换了机器修改对应的需要的batch_size

# ========== 预训练权重 ==========
# 对应的这个需要看具体的文件
load_from='/home/25_liwenjie/code/YOLO-World-Medical/pretrained_models/yolo_world_l_clip_base_dual_vlpan_2e-3adamw_32xb16_100e_o365_goldg_train_pretrained-0e566235.pth'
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
# 类别定义 相当于   meta_info['classes']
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
# yapf: disable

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
            type='LLaMALanguageBackbone',  # 使用新的LLaMA编码器
            model_name='/home/25_liwenjie/code/YOLO-World-Medical/llama-2-7b-hf',  # 使用开放访问的LLaMA-7B模型
            embed_dims=512,  # 输出特征维度
            aggregation_method='mean',  # 文本特征聚合方法: mean/max/last
            max_length=512,  # 最大文本长度
            frozen_modules=['all'],  # 可以冻结部分模块，如 ['layers.0', 'layers.1']
            # use_lora=True,  # 启用LoRA微调
            # lora_r=8,  # LoRA rank
            # lora_alpha=16,  # LoRA alpha
            # lora_dropout=0.1,  # LoRA dropout
            # lora_target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]  # LoRA目标模块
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
        nms_pre=30000,
        # NMS的IoU阈值 - 重叠度高于此值的框将被抑制
        nms=dict(type='nms', iou_threshold=0.7),
        # 每张图片的最大检测数量
        max_per_img=300,
        # 多标签预测配置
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
# 数据集配置：定义了自定义数据集的配置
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
                          class_text_path='/home/25_liwenjie/code/YOLO-World-Medical/data/tbs/all_24.json',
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
                              data_root='/home/25_liwenjie/datasets/all_5',
                              ann_file='test.json',
                              data_prefix=dict(img='images/test'),
                              filter_cfg=dict(filter_empty_gt=False, 
                                              min_size=32)),
                          class_text_path='/home/25_liwenjie/code/YOLO-World-Medical/data/tbs/all_24.json',
                          pipeline=test_pipeline)

val_dataloader = dict(dataset=coco_val_dataset)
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

# ========== 训练参数 ==========
train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=1,
    dynamic_intervals=[((max_epochs - close_mosaic_epochs),
                        _base_.val_interval_stage2)])

# ========== 优化器配置 ==========
optim_wrapper = dict(
    # 启用梯度累积：LLaMA内存需求大，推荐使用更多梯度累积
    accumulative_counts=9,  # 有效batch_size = 1 × 9 × GPU数
    # 梯度裁剪：LLaMA对梯度更敏感
    clip_grad=dict(max_norm=5.0),  # 比CLIP更小的梯度裁剪
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    # paramwise_cfg=dict(
    #     # 为LLaMA不同层设置不同学习率
    #     custom_keys={
    #         'backbone.text_model.model.layers.0': dict(lr_mult=0.1),  # 较早层使用更小学习率
    #         'backbone.text_model.model.layers.1': dict(lr_mult=0.1),
    #         'backbone.text_model.model.layers.2': dict(lr_mult=0.2),
    #         'backbone.text_model.model.layers.3': dict(lr_mult=0.2),
    #         'backbone.text_model.projection': dict(lr_mult=2.0),  # 投影层使用更大学习率
    #         'backbone.text_model.model.lora_': dict(lr_mult=1.0),  # LoRA参数
    #     }),
    constructor='YOLOWv5OptimizerConstructor')

# ========== 评估配置 ==========
# 训练的时候设置的一个评估器
val_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file='/home/25_liwenjie/datasets/all_5/test.json',
    # class_wise=True,
    metric='bbox')

test_evaluator = val_evaluator

# ========== 运行时配置 ==========
# 工作目录和日志配置
work_dir = './work_dirs/yolo_world_l_llama'  # LLaMA训练输出目录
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

# 是否恢复训练
resume = False  # 如果需要resume，改为True或checkpoint路径




# LLaMA特定说明
"""
使用LLaMA编码器的注意事项：

1. 内存需求：LLaMA-7B比CLIP需要更多显存，建议：
   - 使用更小的batch_size_per_gpu (1)
   - 增加accumulative_counts (9)
   - 必要时可以冻结LLaMA的早期层

2. 学习率设置：
   - LLaMA对学习率更敏感，使用较小的base_lr
   - 不同层使用分层学习率策略
   - 投影层可以使用较大学习率

3. LoRA微调：
   - 推荐启用LoRA来减少训练参数
   - 可以只微调注意力层的q_proj, v_proj, k_proj, o_proj
   
4. 模型选择：
   - 优先使用 'meta-llama/Llama-2-7b-hf'
   - 备选：'huggyllama/llama-7b', 'decapoda-research/llama-7b-hf'
   
5. 性能提升：
   - 更强的多语言理解能力
   - 更好的长文本和复杂描述处理
   - 更丰富的语义表示
"""