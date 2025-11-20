# 多尺度SAVPE+Sparsemax快速开始指南

## 核心改进

基于您的数据集特征（**91.7%大目标**），已将Visual Guidance从P3-only升级到**P3+P4+P5全尺度增强**。

---

## 两种版本对比

| 版本 | 配置文件 | 适用场景 | 参数量 | 显存 |
|------|---------|---------|--------|------|
| **P3-only** | `yolo_world_l_savpe_sparsemax.py` | 小目标为主 (>60%) | 49K | +50MB |
| **P3+P4+P5** ✅ | `yolo_world_l_savpe_sparsemax_multiscale.py` | 大目标为主 (>60%) | 179K | +150MB |

**推荐使用**: `yolo_world_l_savpe_sparsemax_multiscale.py` (多尺度版本)

---

## 快速训练

### 1. 单卡快速验证 (1 epoch)
```bash
python tools/train.py \
    configs/ours/yolo_world_l_savpe_sparsemax_multiscale.py \
    --work-dir work_dir/multiscale_quick_test \
    --cfg-options \
        train_dataloader.batch_size=1 \
        train_cfg.max_epochs=1
```

**期望输出**:
```
MultiScaleVisualGuidanceAdapter已启用: P3 256 <- guidance 512
MultiScaleVisualGuidanceAdapter已启用: P4 512 <- guidance 512
MultiScaleVisualGuidanceAdapter已启用: P5 512 <- guidance 512
SAVPE Encoder已启用: {'in_channels': [256, 512, 512], ...}
Sparsemax文本聚合器已启用 (temperature=0.07)
```

---

### 2. 完整分布式训练 (推荐)
```bash
./tools/dist_train.sh \
    configs/ours/yolo_world_l_savpe_sparsemax_multiscale.py \
    8 \
    --amp
```

**训练参数**:
- Batch size: 4 per GPU
- 有效batch size: 4×8×4 = 128 (使用梯度累积)
- Learning rate: 1e-4
- Epochs: 100
- 混合精度: --amp

---

## 性能预期

基于数据集特征（91.7%大目标）：

| 指标 | 单尺度 (P3-only) | 多尺度 (P3+P4+P5) | 提升 |
|------|------------------|-------------------|------|
| 小目标AP | baseline | baseline | 0% (数据集几乎无小目标) |
| 中目标AP | baseline | baseline+1.0~1.5% | +1.0~1.5% |
| **大目标AP** | baseline | baseline+1.5~2.5% | **+1.5~2.5%** ✅ |
| **总mAP** | baseline | baseline+1.3~2.0% | **+1.3~2.0%** |

---

## 关键特性

### 1. SAVPE双输出
```
visual_condition [B, 512]             → 引导Sparsemax文本选择
visual_guidance [B, 512, H/8, W/8]   → 增强P3+P4+P5特征
```

### 2. Sparsemax稀疏聚合
```
期望稀疏度: 70-80%零权重
激活描述数: 1-2个/类别
```

### 3. 多尺度门控融合
```
P3 [B,256,H/8,W/8]   + visual_guidance (原分辨率)
P4 [B,512,H/16,W/16] + visual_guidance (resize)
P5 [B,512,H/32,W/32] + visual_guidance (resize)
```

---

## 配置要点

### 多尺度配置 (当前推荐)
```python
neck=dict(
    type='MultiScaleVisualGuidedYOLOWorldPAFPN',  # 🔥 多尺度
    guidance_scales=[0, 1, 2],  # P3 + P4 + P5
    ...
)
```

### 如果显存不足
```python
# 选项1: P3 + P4 (中等配置)
neck=dict(
    type='MultiScaleVisualGuidedYOLOWorldPAFPN',
    guidance_scales=[0, 1],  # 只用P3+P4
    ...
)

# 选项2: P4 + P5 (大目标优化)
neck=dict(
    type='MultiScaleVisualGuidedYOLOWorldPAFPN',
    guidance_scales=[1, 2],  # 只用P4+P5
    ...
)

# 选项3: 回退到单尺度
neck=dict(
    type='VisualGuidedYOLOWorldPAFPN',  # P3 only
    ...
)
```

---

## 测试命令

### 评估检查点
```bash
./tools/dist_test.sh \
    configs/ours/yolo_world_l_savpe_sparsemax_multiscale.py \
    work_dir/multiscale/epoch_100.pth \
    8
```

### 单图演示
```bash
python demo/image_demo.py \
    --config configs/ours/yolo_world_l_savpe_sparsemax_multiscale.py \
    --checkpoint work_dir/multiscale/epoch_100.pth \
    --image /path/to/test.jpg
```

---

## 消融实验建议

验证多尺度增强的有效性：

```bash
# 1. Baseline (无SAVPE)
./tools/dist_train.sh configs/ours/yolo_world_l.py 8 --amp

# 2. +Sparsemax (无SAVPE)
# 修改配置: use_savpe=False, aggregation_type='sparsemax'

# 3. +SAVPE (P3 only)
./tools/dist_train.sh configs/ours/yolo_world_l_savpe_sparsemax.py 8 --amp

# 4. +SAVPE (P3+P4+P5) ✅
./tools/dist_train.sh configs/ours/yolo_world_l_savpe_sparsemax_multiscale.py 8 --amp
```

比较各版本在**大目标AP**上的表现。

---

## 文档索引

| 文档 | 内容 |
|------|------|
| `IMPLEMENTATION_SUMMARY.md` | 完整实现总结 |
| `VERIFICATION_GUIDE.md` | 验证清单和测试指南 |
| `MULTI_SCALE_UPGRADE.md` | 多尺度升级详细说明 |
| `docs/SAVPE_SPARSEMAX_INTEGRATION.md` | 750行集成文档 |
| `docs/MULTI_SCALE_GUIDANCE.md` | 多尺度扩展方案 |

---

## 常见问题

### Q: 为什么要用多尺度？
A: 您的数据集有91.7%的大目标。大目标在P4和P5层检测效果更好，单独增强P3不够。

### Q: 显存不够怎么办？
A: 1) 降低batch_size到2或1
   2) 只启用P3+P4: `guidance_scales=[0,1]`
   3) 使用P3-only配置

### Q: 如何确认3个adapter都启用了？
A: 训练开始时查看日志，应该看到3条"MultiScaleVisualGuidanceAdapter已启用"。

### Q: 性能会降低吗？
A: 参数增加130K，训练速度降低约5%，但大目标AP预期提升1.5-2.5个点。

---

## 下一步

1. ✅ **立即验证**: 运行单卡快速测试（1 epoch）
2. ✅ **完整训练**: 8卡分布式训练100个epoch
3. ✅ **性能对比**: 对比P3-only vs P3+P4+P5
4. ✅ **分析结果**: 重点关注大目标AP提升

---

**日期**: 2025-10-21
**版本**: v1.1 (多尺度升级)
