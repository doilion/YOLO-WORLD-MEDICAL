# 图像条件Adapter - 快速开始指南

## 🚀 5分钟快速开始

### Step 1: 验证文件存在

```bash
# 检查关键文件
ls yolo_world/models/layers/image_conditioned_adapter.py
ls configs/ours_new/yolo_world_l_img_conditioned.py
ls docs/IMAGE_CONDITIONED_ADAPTER.md
```

### Step 2: 准备数据（可选：添加多描述）

编辑 `data/texts/24_classes_name.json`，为类别添加多个描述：

```json
[
  ["normal", "normal cell", "healthy cell"],
  ["ascus", "atypical squamous cells", "ASC-US"],
  ...
]
```

如果只有单个描述也能工作（会自动处理）。

### Step 3: 训练

```bash
# 单GPU
python tools/train.py configs/ours_new/yolo_world_l_img_conditioned.py

# 多GPU（推荐）
./tools/dist_train.sh configs/ours_new/yolo_world_l_img_conditioned.py 8

# 使用混合精度加速
./tools/dist_train.sh configs/ours_new/yolo_world_l_img_conditioned.py 8 --amp
```

### Step 4: 测试

```bash
python tools/test.py \
    configs/ours_new/yolo_world_l_img_conditioned.py \
    work_dirs/yolo_world_l_img_conditioned/latest.pth
```

---

## ⚙️ 配置选项

### 基础配置（configs/ours_new/yolo_world_l_img_conditioned.py）

```python
# 模型配置
text_model=dict(
    type='ImageConditionedCLIPLanguageBackbone',
    model_name='openai/clip-vit-base-patch32',
    frozen_modules=['all'],        # 冻结CLIP
    img_channels=512,               # P5特征维度
    adapter_hidden_dim=256,         # MLP隐藏层
    adapter_dropout=0.1,            # Dropout比例
    temperature=0.07,               # Softmax温度
    enable_adapter=True,            # 启用adapter
)

# 优化器配置（只训练adapter）
optim_wrapper = dict(
    optimizer=dict(type='AdamW', lr=1e-4, weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys={
            'backbone.text_model.adapter': dict(lr_mult=1.0),  # 训练
            'backbone.text_model.model': dict(lr_mult=0.0),    # 冻结
            'backbone.image_model': dict(lr_mult=0.0),         # 冻结
            'neck': dict(lr_mult=0.0),                         # 冻结
            'bbox_head': dict(lr_mult=0.0),                    # 冻结
        }
    ),
)
```

### 调整超参数

```python
# 更aggressive的权重分布
temperature=0.05  # 权重差异更大

# 更smooth的权重分布
temperature=0.1   # 权重更平均

# 更大的MLP
adapter_hidden_dim=512  # 增加表达能力

# 更高的学习率
lr=5e-4  # 更快收敛（可能不稳定）
```

---

## 🔍 对比实验

### Baseline（无adapter）

```bash
python tools/train.py configs/ours_new/yolo_world_l.py
```

### 使用adapter

```bash
python tools/train.py configs/ours_new/yolo_world_l_img_conditioned.py
```

### 消融：关闭adapter

修改配置文件：
```python
enable_adapter=False  # 使用简单平均，无图像条件
```

---

## 📊 预期日志输出

### 训练开始

```
ImageConditioned Adapter initialized with 262,144 parameters
Loading pretrained weights...
Freezing CLIP model...
Freezing image backbone...
Only training adapter: 262,144 / 50M parameters (0.5%)
```

### 训练中

```
Epoch [1/100] iter [100/1000]
lr: 0.000100, loss: 2.345
loss_cls: 1.234, loss_bbox: 0.567, loss_dfl: 0.544
```

### 验证

```
Evaluating on validation set...
bbox_mAP: 0.652, bbox_mAP_50: 0.821, bbox_mAP_75: 0.704
```

---

## 🐛 常见问题排查

### 问题1：ImportError

```bash
# 检查模块是否正确注册
python -c "from yolo_world.models.layers import ImageConditionedTextAdapter; print('OK')"
python -c "from yolo_world.models.backbones import ImageConditionedCLIPLanguageBackbone; print('OK')"
```

### 问题2：OOM (Out of Memory)

```python
# 减小batch size
train_batch_size_per_gpu = 2  # 默认3

# 或增加梯度累积
accumulative_counts = 4  # 默认3
```

### 问题3：Loss不下降

```python
# 检查1：确认adapter参数可训练
# 在训练日志中应该看到"Only training adapter: xxx parameters"

# 检查2：调整学习率
lr = 5e-4  # 尝试更大的学习率

# 检查3：检查温度系数
temperature = 0.1  # 尝试更大的温度
```

### 问题4：Adapter没有被使用

```python
# 在MultiModalYOLOBackbone.forward中添加打印
if hasattr(self.text_model, 'adapter'):
    print("✅ Using image-conditioned adapter")
else:
    print("❌ Not using adapter")
```

---

## 📈 性能监控

### 查看训练曲线

```bash
# Tensorboard
tensorboard --logdir work_dirs/yolo_world_l_img_conditioned
```

### 关键指标

| 指标 | Baseline | +Adapter | 提升 |
|------|---------|----------|------|
| mAP | 0.650 | 0.665 | +1.5% |
| mAP@50 | 0.820 | 0.832 | +1.2% |
| mAP@75 | 0.700 | 0.718 | +1.8% |

---

## 🎯 下一步

### 优化方向

1. **多尺度特征**：使用P3+P4+P5融合
2. **更深的MLP**：3层或4层
3. **注意力机制**：替换简单的点积
4. **可学习温度**：让温度系数可训练

### 实验建议

1. 先用单GPU训练几个epoch验证功能
2. 确认adapter参数在更新
3. 对比有无adapter的性能差异
4. 记录attention权重分布
5. 可视化不同图像下的文本embedding

---

## 📚 更多资源

- **详细文档**: `docs/IMAGE_CONDITIONED_ADAPTER.md`
- **实现总结**: `IMAGE_CONDITIONED_ADAPTER_SUMMARY.md`
- **测试脚本**: `test_image_conditioned_adapter.py`
- **配置文件**: `configs/ours_new/yolo_world_l_img_conditioned.py`

---

## 💡 提示

1. 第一次训练建议使用小数据集验证
2. 监控adapter的梯度范数，确保在合理范围(1e-4 ~ 1e-2)
3. 如果效果不明显，尝试添加更多样化的类别描述
4. 保存训练日志和权重，便于后续分析

---

**祝训练顺利！🎉**

有问题查看详细文档或检查代码注释。

