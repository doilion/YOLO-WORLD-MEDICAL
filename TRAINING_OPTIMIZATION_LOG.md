# YOLO-World 训练优化记录

## 项目概述
- **任务**: 医学细胞检测（25个类别）
- **模型**: YOLO-World-L
- **数据集**: 自定义医学细胞数据集
- **环境**: openmmlab

## 发现的问题

### 1. **"暂停-Resume"训练效果更好的现象**
**问题描述**: 每次训练到瓶颈时暂停，然后resume继续训练，效果会显著提升。

**根本原因分析**:
- **学习率调度器问题**: 使用linear调度器时，resume可能导致学习率基准值错误重置
- **优化器状态**: YOLOv5ParamSchedulerHook在`before_train`中重新设置`initial_lr`
- **梯度累积状态**: 可能在resume时被意外重置

### 2. **学习率设置不当**
**原始设置**: `base_lr = 3e-4`  
**问题**: 对于微调预训练模型，学习率过高，导致训练不稳定

### 3. **Batch Size过小**
**原始设置**: `batch_size_per_gpu = 3`，总batch_size = 24  
**问题**: BatchNorm统计不稳定，梯度估计有噪声

### 4. **配置冲突**
**问题**: text_model既设置了`frozen_modules=['all']`又设置了`lr_mult=0.01`

## 优化方案

### 1. **学习率调度器优化**
```python
# 修改前
param_scheduler=dict(
    scheduler_type='linear',  # 容易出现resume问题
    lr_factor=0.01,
    max_epochs=max_epochs)

# 修改后  
param_scheduler=dict(
    scheduler_type='cosine',  # 对resume更友好
    lr_factor=0.01,
    max_epochs=max_epochs)
```

### 2. **学习率重新计算**
```python
# 修改前
base_lr = 3e-4  # 过高

# 修改后 - 根据batch_size比例调整
# 官方: 2e-4 for batch_size=128 (8×16)
# 当前: 有效batch_size=48 (8×3×2)
# 按比例: 2e-4 × (48/128) ≈ 7.5e-5
base_lr = 7e-5
```

### 3. **梯度累积解决Batch Size问题**
```python
# 修改前
train_batch_size_per_gpu = 3  # 总batch_size = 24

# 修改后 - 使用梯度累积
train_batch_size_per_gpu = 3
optim_wrapper = dict(
    accumulative_counts=2,  # 有效batch_size = 3×8×2 = 48
    # ...
)
```

### 4. **解决配置冲突**
```python
# 修改前 - 有冲突
text_model=dict(
    frozen_modules=['all']  # 冻结
)
paramwise_cfg=dict(
    custom_keys={'backbone.text_model': dict(lr_mult=0.01)}  # 又设置学习率
)

# 修改后 - 保持一致性
text_model=dict(
    frozen_modules=['all']  # 冻结
)
paramwise_cfg=dict(
    # 移除冲突的lr_mult设置
    custom_keys={'logit_scale': dict(weight_decay=0.0)}
)
```

### 5. **增强Checkpoint保存**
```python
checkpoint=dict(
    max_keep_ckpts=-1,
    save_best=None,
    interval=save_epoch_intervals,
    # 确保保存完整状态
    save_optimizer=True,
    save_param_scheduler=True
)
```

### 6. **添加可视化和监控**
```python
# 日志记录
logger=dict(
    type='LoggerHook',
    interval=50,
    log_metric_by_epoch=True
)

# 可视化
visualizer = dict(
    type='mmdet.DetLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend')
    ]
)

# 可视化Hook
dict(
    type='mmengine.VisualizationHook',
    interval=1,
    visualizer=dict(
        type='mmengine.LocalVisualizer',
        save_dir='./vis_data'
    ),
    draw_curves=True,
    show=False
)
```

### 7. **Threshold配置说明**
```python
# 添加了test_cfg，但只影响推理阶段
test_cfg=dict(
    score_thr=0.001,      # 置信度阈值
    nms=dict(type='nms', iou_threshold=0.7),  # NMS阈值
    max_per_img=300,      # 每图最大检测数
    multi_label=True
)
# 注意：这些阈值对训练过程完全无影响
```

## 最终配置参数

### 核心参数
- **base_lr**: `7e-5` (从3e-4调整)
- **batch_size_per_gpu**: `3` (显存限制)
- **accumulative_counts**: `2` (梯度累积)
- **有效batch_size**: `48` (3×8×2)
- **scheduler_type**: `cosine` (从linear改变)
- **max_epochs**: `50`

### 模型配置
- **backbone**: YOLOv8-L + HuggingCLIP
- **text_model**: 完全冻结 (`frozen_modules=['all']`)
- **优化器**: AdamW
- **weight_decay**: `0.05`

### 数据配置
- **classes**: 25个医学细胞类别
- **数据路径**: `/root/datasets/all_5`
- **类别文本**: `/root/code/YOLO-World/data/texts/25_classes_name.json`

## 预期改善效果

1. **训练稳定性**: 更低的学习率减少震荡
2. **Resume一致性**: cosine调度器和完整状态保存解决"暂停-resume"问题
3. **收敛质量**: 梯度累积提供更稳定的梯度估计
4. **监控完整性**: 详细的损失和学习率记录

## 输出文件结构
```
work_dirs/yolo_world_l_medical/
├── 20241XXX_XXXXXX/
│   ├── 20241XXX_XXXXXX.log    # 训练日志
│   └── vis_data/              # 可视化数据
│       ├── scalars.json       # 数值数据
│       ├── config.py          # 配置备份
│       └── *.png             # 图表
├── tf_logs/                   # Tensorboard
├── epoch_*.pth               # 检查点
└── last_checkpoint           # 最新检查点
```

## 启动命令
```bash
conda activate openmmlab
./tools/dist_train.sh configs/ours/yolo_world_l.py 8 --amp
```

## 修改时间线
1. **初始问题识别**: 发现"暂停-resume"现象
2. **学习率调度器分析**: 识别linear调度器问题
3. **学习率重新计算**: 根据batch_size比例调整
4. **梯度累积引入**: 解决显存限制下的batch_size问题
5. **配置冲突解决**: 统一text_model冻结策略
6. **可视化增强**: 添加完整的监控和记录
7. **最终验证**: 确保所有配置无冲突

---
**优化完成时间**: 2024年X月X日  
**配置文件**: `/root/code/YOLO-World/configs/ours/yolo_world_l.py`  
**状态**: 已验证，可开始训练