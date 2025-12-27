# ========== 基础配置 ==========
"""
TCT_NGC_V2 数据集 Base 评估配置 (BiomedCLIP 版本)
- 数据集: /root/datasets/TCT_NGC_v2/
- 类别数: 22 个 base 类别 (宫颈10 + 浆膜腔5 + 甲状腺7)
- 文本编码器: BiomedCLIP (PubMedBERT, 15M生物医学图文对训练)
- 排除 3 个 negative 类别进行评估
- 仅用于评估，不用于训练
"""
_base_ = (
    '../../third_party/mmyolo/configs/yolov8/'
    'yolov8_l_syncbn_fast_8xb16-500e_coco.py')

# ========== 导入配置 ==========
custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

# ========== 模型参数 ==========
num_classes = 22
num_training_classes = 22
text_channels = 512
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]

# ========== 类别定义 ==========
# TCT_NGC_V2 数据集 22 个 base 类别 (按域划分)
base_classes = [
    # 宫颈细胞 (10类)
    "normal",
    "ascus",
    "asch",
    "lsil",
    "hsil_scc_omn",
    "agc_adenocarcinoma_em",
    "vaginalis",
    "monilia",
    "dysbacteriosis_herpes_act",
    "ec",
    # 浆膜腔积液 (5类)
    "Serous effusion-Negative samples",
    "Serous effusion-Diseased cells",
    "Serous effusion-Ovarian cancer",
    "Serous effusion-Breast cancer",
    "Serous effusion-adenocarcinoma",
    # 甲状腺 (7类)
    "Thyroid gland-Papillary cancer",
    "Thyroid gland-Suspicious papillary cancer",
    "Thyroid gland-Negative samples",
    "Thyroid gland-AUC",
    "Thyroid gland-Suspicious for Malignancy",
    "Thyroid gland-Malignant tumour",
    "Thyroid gland-NS",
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
        # 使用 BiomedCLIP 文本编码器 (基于PubMedBERT, 专为生物医学领域优化)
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
                            data_root='/root/datasets/TCT_NGC_v2',
                            ann_file='annotations/test_base.json',
                            data_prefix=dict(img=''),
                            filter_cfg=dict(filter_empty_gt=False,
                                            min_size=32)),
                        class_text_path='data/text/tct_ngc_v2_base_classes.json',
                        pipeline=test_pipeline)

val_dataloader = dict(
    batch_size=4,
    num_workers=0,
    persistent_workers=False,
    pin_memory=False,
    dataset=coco_val_dataset)

test_dataloader = val_dataloader

# ========== 评估配置 ==========
# TCT_NGC_V2 数据集的 3 个 negative 类别（Base 域内需要排除）
negative_classes = [
    'normal',                              # ID: 0 (宫颈)
    'Serous effusion-Negative samples',    # ID: 10 (浆膜腔)
    'Thyroid gland-Negative samples',      # ID: 17 (甲状腺)
]

val_evaluator = dict(
    _delete_=True,
    type='yolo_world.evaluation.ExcludeClassCocoMetric',
    proposal_nums=(100, 300, 1000),
    ann_file='/root/datasets/TCT_NGC_v2/annotations/test_base.json',
    exclude_class_id=negative_classes,  # 排除 3 个 negative 类别
    classwise=True,  # 输出每个类别的详细评估结果
    replace_with_second_best=False,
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
