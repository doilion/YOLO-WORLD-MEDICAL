# ========== 随机嵌入消融实验配置 ==========
"""
消融实验：用随机初始化的可学习 nn.Embedding 替代文本编码器 (CLIP)。
验证文本编码器是否对检测性能有实质性贡献。
- 文本编码器：RandomEmbeddingBackbone (31类，base 20 + novel 11)
- 训练类别：20 个 base 类别
- 其他超参数与 CLIP 基线 (yolo_world_l_tct_ngc_v3_base.py) 完全一致
"""
_base_ = 'yolo_world_l_tct_ngc_v3_base.py'

# ========== 模型参数 ==========
max_epochs = 70
close_mosaic_epochs = 0
save_epoch_intervals = 1

# ========== 模型配置：替换文本编码器 ==========
model = dict(
    backbone=dict(
        text_model=dict(
            _delete_=True,
            type='RandomEmbeddingBackbone',
            # 覆盖 base+novel 全部 31 类，训练时只用 base 20 类的嵌入
            class_text_path='data/text/tct_ngc_v3_all_classes.json',
            embed_dim=512,
        )
    )
)

# ========== 优化器：开放文本模型学习率 ==========
# 基线中 backbone.text_model lr_mult=0（冻结），这里改为可训练。
# accumulative_counts 继承基类的 2（8卡有效 batch=128）；
# 4 卡训练时需通过 --cfg-options optim_wrapper.accumulative_counts=4 覆盖。
optim_wrapper = dict(
    paramwise_cfg=dict(
        custom_keys={
            'backbone.text_model': dict(lr_mult=1.0),
            'logit_scale': dict(weight_decay=0.0)
        })
)

# ========== 训练参数 ==========
train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=1)

default_hooks = dict(
    param_scheduler=dict(
        scheduler_type='cosine',
        lr_factor=0.01,
        max_epochs=max_epochs),
    checkpoint=dict(
        max_keep_ckpts=3,
        save_best='coco/bbox_mAP',
        interval=save_epoch_intervals,
        save_optimizer=True,
        save_param_scheduler=True))

work_dir = 'work_dirs/yolo_world_l_tct_ngc_v3_random_embed'
