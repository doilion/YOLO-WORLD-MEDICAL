# ========== 基础配置 ==========
"""
TCT_NGC 数据集 Novel 评估配置
- 数据集: /root/datasets/TCT_NGC/
- 类别数: 8 个 novel 类别
- 不排除任何类别，全部 8 类参与评估
- 仅用于评估，不用于训练
- 用于测试模型对未见过类别的泛化能力
"""
_base_ = (
    '../../third_party/mmyolo/configs/yolov8/'
    'yolov8_l_syncbn_fast_8xb16-500e_coco.py')

# ========== 导入配置 ==========
custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

# ========== 模型参数 ==========
num_classes = 8
num_training_classes = 8
text_channels = 512
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]

# ========== 类别定义 ==========
# TCT_NGC 数据集 8 个 novel 类别 (顺序与标注文件一致)
novel_classes = [
    "hsil_scc_omn",
    "monilia",
    "Serous effusion-adenocarcinoma",
    "Thyroid gland-Malignant tumour",
    "Thyroid gland-NS",
    "Urine-HGUC",
    "respiratory tract-Squamous cell cinoma",
    "respiratory tract-Small cell carcinoma",
]

classes = novel_classes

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
        score_thr=0.001,
        nms_pre=2000,
        nms=dict(type='nms', iou_threshold=0.7),
        max_per_img=300,
        multi_label=True
    ))

# ========== 测试数据管道配置 ==========
test_pipeline = [
    *_base_.test_pipeline[:-1],
    dict(type='LoadText'),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'texts'))
]

# ========== 数据集配置 ==========
coco_val_dataset = dict(_delete_=True,
                        type='MultiModalDataset',
                        dataset=dict(
                            type='YOLOv5CocoDataset',
                            metainfo=dict(classes=classes),
                            data_root='/root/datasets/TCT_NGC',
                            ann_file='annotations/test_novel.json',
                            data_prefix=dict(img=''),
                            filter_cfg=dict(filter_empty_gt=False,
                                            min_size=32)),
                        class_text_path='data/text/tct_ngc_novel_classes.json',
                        pipeline=test_pipeline)

val_dataloader = dict(
    batch_size=4,
    num_workers=0,
    persistent_workers=False,
    pin_memory=False,
    dataset=coco_val_dataset)

test_dataloader = val_dataloader

# ========== 评估配置 ==========
# Novel 评估：不排除任何类别，全部 8 类参与评估
val_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    proposal_nums=(100, 300, 1000),
    ann_file='/root/datasets/TCT_NGC/annotations/test_novel.json',
    classwise=True,  # 输出每个类别的详细评估结果
    metric='bbox'
)

test_evaluator = val_evaluator

# ========== 运行时配置 ==========
default_scope = 'mmyolo'
env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='spawn', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))

find_unused_parameters = True
