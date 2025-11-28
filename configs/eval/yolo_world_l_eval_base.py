# ========== Base类别评估配置 ==========
"""
评估配置：评估17个base类别（排除normal类，实际评估16个类别）
- 使用 test_base.json 数据集
- ExcludeClassCocoMetric评估器，排除'normal'类
- classwise=True，输出每个类别的详细AP
"""
_base_ = (
    '../../third_party/mmyolo/configs/yolov8/'
    'yolov8_l_syncbn_fast_8xb16-500e_coco.py')

# ========== 导入配置 ==========
custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

# ========== 模型参数 ==========
num_classes = 17
num_training_classes = 17
text_channels = 512
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]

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

# ========== 测试数据集配置 ==========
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

val_dataloader = dict(
    batch_size=3,
    num_workers=0,  # 避免tokenizer与fork冲突
    persistent_workers=False,
    pin_memory=False,
    dataset=coco_val_dataset)

test_dataloader = val_dataloader

# ========== 评估器配置 ==========
# Base类别评估：使用ExcludeClassCocoMetric排除'normal'类
val_evaluator = dict(
    _delete_=True,
    type='yolo_world.evaluation.ExcludeClassCocoMetric',
    proposal_nums=(100, 300, 1000),
    ann_file='/root/datasets/all_5/test_base.json',
    exclude_class_id='normal',  # 排除normal类
    classwise=True,  # 输出每个类别的详细AP
    replace_with_second_best=False,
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
