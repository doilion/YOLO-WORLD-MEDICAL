# 基础配置：指定了这个配置文件是基于YOLOv8的一个变体
# 这个路径指向一个基础配置文件，包含了默认的网络结构、训练参数等
_base_ = (
    '../../third_party/mmyolo/configs/yolov8/'
    'yolov8_l_syncbn_fast_8xb16-500e_coco.py')

# 自定义导入：指定需要导入的额外模块
# 这里导入了'yolo_world'模块，这是一个多模态目标检测框架，能结合图像和文本信息
custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)  # 不允许导入失败

# 超参数设置：定义了训练过程中的各种关键参数
num_classes = 25  # 需要检测的类别总数
num_training_classes = 25 # 训练时使用的类别数
max_epochs = 250

close_mosaic_epochs = 10  # 在训练末尾10个epoch关闭马赛克增强
save_epoch_intervals = 5  # 每5个epoch保存一次模型检查点
text_channels = 512  # 文本特征的通道数
# 颈部网络的嵌入通道数，是一个列表，对应不同层级的特征图
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
# 颈部网络的注意力头数量
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]
base_lr = 2e-4 #3.75e-5 #2e-4  # 这里看情况是否要修改
weight_decay = 0.05
train_batch_size_per_gpu = 3 # 每个GPU的训练批次大小
# 预训练模型路径，模型会从这个权重文件开始训练
load_from='/root/code/YOLO-World/pretrained_models/yolo_world_l_clip_base_dual_vlpan_2e-3adamw_32xb16_100e_o365_goldg_train_pretrained-0e566235.pth'
# load_from = None # 测试代码的时候就先不加载所谓的预计训练权重了

persistent_workers = False  # 是否保持数据加载的工作进程始终存活


# 类别定义：列出所有需要检测的细胞类型
# 这些类别主要分为四大类：浆液性渗出物、甲状腺组织、尿液样本和呼吸道样本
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



# 模型结构设定：定义了模型的整体架构
model = dict(
    type='YOLOWorldDetector',  # 使用YOLO World检测器作为主体架构
    mm_neck=True,  # 启用多模态颈部网络
    num_train_classes=num_training_classes,  # 训练类别数
    num_test_classes=num_classes,  # 测试类别数
    data_preprocessor=dict(type='YOLOWDetDataPreprocessor'),  # 数据预处理器
    backbone=dict(  # 主干网络配置
        _delete_=True,  # 删除基础配置中的backbone设置
        type='MultiModalYOLOBackbone',  # 使用多模态YOLO主干网络
        image_model={{_base_.model.backbone}},  # 图像模型使用基础配置中的backbone
        # text_model=dict(  # 文本模型配置
        #     type='HuggingCLIPLanguageBackbone',  # 使用CLIP作为文本编码器
        #     model_name='openai/clip-vit-base-patch32',  # CLIP模型名称
        #     frozen_modules=['all'])),  # 冻结所有文本模型参数，不进行训练
        # 修改之后的
        text_model=dict(  # 文本模型配置
            type='CLIPAdapterLanguageBackbone',  # 使用支持Adapter的CLIP文本编码器
            model_name='openai/clip-vit-base-patch32',  # CLIP模型名称
            frozen_modules=['all'],  # 冻结所有文本模型参数
            use_adapter=True,  # 启用adapter
            adapter_config=dict(
                bottleneck_dim=64,  # adapter瓶颈层维度
                dropout=0.1,  # dropout率
                init_scale=1e-3,  # 初始化缩放比例
                disable_adapters_in_inference=False,  # 推理时是否禁用adapter
                adapter_weight=0.2  # 新增：adapter输出的权重系数
            ))),
    neck=dict(type='YOLOWorldDualPAFPN',  # 颈部网络类型，用于特征融合
              guide_channels=text_channels,  # 引导通道数
              embed_channels=neck_embed_channels,  # 嵌入通道数
              num_heads=neck_num_heads,  # 注意力头数量
              block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv'),  # 块配置
              text_enhancder=dict(type='ImagePoolingAttentionModule',  # 文本增强器
                                  embed_channels=256,  # 嵌入通道数
                                  num_heads=8)),  # 注意力头数
    bbox_head=dict(type='YOLOWorldHead',  # 边界框检测头
                   head_module=dict(type='YOLOWorldHeadModule',  # 头部模块
                                    embed_dims=text_channels,  # 嵌入维度
                                    num_classes=num_training_classes)),  # 类别数
    train_cfg=dict(assigner=dict(num_classes=num_training_classes)))  # 训练配置，分配器的类别数

# 数据集设置：定义了如何处理输入数据
# 文本转换：处理文本标签的方法
text_transform = [
    dict(type='ALLLoadText',  # 随机加载文本
         num_neg_samples=(num_classes, num_classes),  # 负样本数量范围
         max_num_samples=num_training_classes,  # 最大样本数
         padding_to_max=True,  # 填充到最大长度
         padding_value=''),  # 填充值为空字符串
    dict(type='mmdet.PackDetInputs',  # 打包检测输入
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'flip',
                    'flip_direction', 'texts'))  # 元数据键列表
]

# 马赛克变换和仿射变换：用于数据增强
mosaic_affine_transform = [
    dict(
        type='MultiModalMosaic',  # 多模态马赛克增强
        img_scale=_base_.img_scale,  # 图像尺寸
        pad_val=114.0,  # 填充值
        pre_transform=_base_.pre_transform),  # 预变换
    dict(
        type='YOLOv5RandomAffine',  # YOLOv5随机仿射变换
        max_rotate_degree=0.0,  # 最大旋转角度
        max_shear_degree=0.0,  # 最大剪切角度
        max_aspect_ratio=100.,  # 最大纵横比
        scaling_ratio_range=(1 - _base_.affine_scale,  # 缩放比例范围
                             1 + _base_.affine_scale),
        # img_scale是(宽度,高度)
        border=(-_base_.img_scale[0] // 2, -_base_.img_scale[1] // 2),  # 边界参数
        border_val=(114, 114, 114))  # 边界填充值
]

# 训练数据处理流水线：定义了训练数据的处理步骤
train_pipeline = [
    *_base_.pre_transform,  # 基础预处理步骤
    *mosaic_affine_transform,  # 马赛克和仿射变换
    dict(
        type='YOLOv5MultiModalMixUp',  # YOLOv5多模态混合增强
        prob=_base_.mixup_prob,  # 混合概率
        pre_transform=[*_base_.pre_transform,  # 预处理步骤
                       *mosaic_affine_transform]),  # 马赛克和仿射变换
    *_base_.last_transform[:-1],  # 最后的变换步骤（除最后一个外）
    *text_transform  # 文本转换步骤
]

# 训练第二阶段的数据处理流水线：用于训练后期
train_pipeline_stage2 = [
    *_base_.train_pipeline_stage2[:-1],  # 基础配置中第二阶段的处理步骤（除最后一个外）
    *text_transform  # 文本转换步骤
]

# 数据集配置：定义了自定义数据集的配置
coco_train_dataset = dict(_delete_=True,  # 删除基础配置中的数据集设置
                          type='MultiModalDataset',  # 多模态数据集
                          dataset=dict(
                              metainfo=dict(classes=classes),
                              type='YOLOv5CocoDataset',  # 使用YOLOv5 COCO数据集格式
                              data_root='/root/datasets/all_5',  # 数据根目录
                              ann_file='train_base.json',  # 训练集标注文件
                              data_prefix=dict(img='images/train'),  # 图像前缀
                              filter_cfg=dict(filter_empty_gt=False,  # 不过滤空标注
                                              min_size=32)),  # 最小目标尺寸
                          class_text_path='/root/code/YOLO-World/data/new_text/25_classes.json',  # 类别文本描述文件
                          pipeline=train_pipeline)  # 数据处理流水线

# 训练数据加载器：定义了如何加载训练数据
train_dataloader = dict(
    persistent_workers=persistent_workers,  # 是否保持工作进程存活
    batch_size=train_batch_size_per_gpu,  # 每个GPU的批次大小
    collate_fn=dict(type='yolow_collate'),  # 数据收集函数
    dataset=coco_train_dataset)  # 使用的数据集

# 测试数据处理流水线：定义了测试数据的处理步骤
test_pipeline = [
    *_base_.test_pipeline[:-1],  # 基础测试流水线（除最后一个外）
    dict(type='LoadText'),  # 加载文本
    dict(
        type='mmdet.PackDetInputs',  # 打包检测输入
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'texts'))  # 元数据键列表
]

# 验证数据集配置：定义了自定义验证数据集的配置
coco_val_dataset = dict(_delete_=True,  # 删除基础配置中的数据集设置
                          type='MultiModalDataset',  # 多模态数据集
                          dataset=dict(
                              type='YOLOv5CocoDataset',  # 使用YOLOv5 COCO数据集格式
                              metainfo=dict(classes=classes),  # 元信息，包含类别列表
                              # 原始COCO数据路径（已注释）
                              # data_root='data/coco',
                              # ann_file='annotations/instances_train2017.json',
                              data_root='/root/datasets/all_5',  # 数据根目录
                              ann_file='test_base.json',  # 测试集标注文件
                              data_prefix=dict(img='images/test'),  # 图像前缀
                              filter_cfg=dict(filter_empty_gt=False,  # 不过滤空标注
                                              min_size=32)),  # 最小目标尺寸
                          class_text_path='/root/code/YOLO-World/data/new_text/25_classes.json',  # 类别文本描述文件
                          pipeline=test_pipeline)  # 数据处理流水线

# 验证和测试数据加载器配置
val_dataloader = dict(dataset=coco_val_dataset)
test_dataloader = val_dataloader

# 训练设置：定义了训练时的一些设置
default_hooks = dict(
    param_scheduler=dict(  # 参数调度器
        scheduler_type='linear',  # 线性学习率调度
        lr_factor=0.01,  # 学习率衰减因子
        max_epochs=max_epochs),  # 最大训练轮次
    checkpoint=dict(  # 检查点保存
        max_keep_ckpts=-1,  # 保存所有检查点
        save_best=None,  # 不特别保存最佳模型
        interval=save_epoch_intervals))  # 保存间隔

# 自定义钩子：定义了一些在训练过程中使用的特殊钩子
custom_hooks = [
    dict(
        type='EMAHook',  # 指数移动平均钩子
        ema_type='ExpMomentumEMA',  # EMA类型
        momentum=0.0001,  # 动量参数
        update_buffers=True,  # 更新缓冲区
        strict_load=False,  # 非严格加载
        priority=49),  # 优先级
    dict(
        type='mmdet.PipelineSwitchHook',  # 流水线切换钩子
        switch_epoch=max_epochs - close_mosaic_epochs,  # 切换的epoch
        switch_pipeline=train_pipeline_stage2)  # 切换到的流水线
]

# 训练配置：定义了训练的一些基本参数
train_cfg = dict(
    max_epochs=max_epochs,  # 最大训练轮次
    val_interval=1,  # 验证间隔
    dynamic_intervals=[((max_epochs - close_mosaic_epochs),  # 动态间隔
                        _base_.val_interval_stage2)])  # 第二阶段的验证间隔

# 优化器配置：定义了优化器和相关参数
optim_wrapper = dict(
    optimizer=dict(  # 优化器
        _delete_=True,  # 删除基础配置中的优化器设置
        type='AdamW',  # 使用AdamW优化器
        lr=base_lr,  # 学习率
        weight_decay=weight_decay,  # 权重衰减
        batch_size_per_gpu=train_batch_size_per_gpu),  # 每个GPU的批次大小
    paramwise_cfg=dict(  # 参数特定配置
        custom_keys={'backbone.text_model': dict(lr_mult=0.01),  # 文本模型的学习率倍数
                     'logit_scale': dict(weight_decay=0.0)}),  # logit_scale的权重衰减
    constructor='YOLOWv5OptimizerConstructor')  # 优化器构造器


# 评估配置：定义了如何评估模型性能
val_evaluator = dict(
    _delete_=True,
    type='yolo_world.evaluation.CustomCocoMetric',
    proposal_nums=(100, 1, 10),
    ann_file='/root/datasets/all_5/test.json',
    metric='bbox',
    print_per_class_ap=True,
    # 设置基础类别和新类别的ID
    base_class_ids=[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],  # 基础类别ID
    novel_class_ids=[14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]  # 新类别ID
)

# # 评估配置：定义了如何评估模型性能
# val_evaluator = dict(
#     _delete_=True,
#     type='mmdet.CocoMetric',
#     proposal_nums=(100, 1, 10),
#     ann_file='/root/datasets/all_5/test_base.json',
#     metric='bbox'
# )

test_evaluator = val_evaluator