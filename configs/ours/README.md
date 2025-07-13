# YOLO-World 自定义配置文件说明

本目录包含了用于YOLO-World模型训练和评估的自定义配置文件，主要针对医学细胞检测任务进行了优化。

## 数据集信息

- **类别数量**: 25个医学细胞类别
- **学习率**: 5e-5 (降低学习率提高训练稳定性)
- **批次大小**: 每GPU 3个样本 (有效批次大小: 3×8×3=72)
- **训练轮数**: 50轮
- **预训练权重**: yolo_world_l_clip_base_dual_vlpan_2e-3adamw_32xb16_100e_o365_goldg_train_pretrained-0e566235.pth

## 检测类别 (25类)

### 宫颈细胞学类别
1. `normal` - 正常细胞
2. `ascus` - 鳞状上皮细胞意义不明
3. `asch` - 不能排除高级别鳞状上皮内病变的非典型鳞状上皮细胞
4. `lsil` - 低级别鳞状上皮内病变
5. `hsil_scc_omn` - 高级别鳞状上皮内病变/鳞状细胞癌
6. `dysbacteriosis_herpes_act` - 菌群失调/疱疹病毒感染
7. `ec` - 内膜细胞
8. `agc_adenocarcinoma_em` - 不典型腺细胞/腺癌
9. `vaginalis` - 阴道毛滴虫
10. `monilia` - 念珠菌

### 浆液性积液类别
11. `Serous effusion-Diseased cells` - 浆液性积液-病变细胞
12. `Serous effusion-Ovarian cancer` - 浆液性积液-卵巢癌
13. `Serous effusion-Breast cancer` - 浆液性积液-乳腺癌
14. `Serous effusion-adenocarcinoma` - 浆液性积液-腺癌

### 甲状腺类别
15. `Thyroid gland-Suspicious for Malignancy` - 甲状腺-可疑恶性
16. `Thyroid gland-Malignant tumour` - 甲状腺-恶性肿瘤
17. `Thyroid gland-Papillary cancer` - 甲状腺-乳头状癌

### 尿液类别
18. `Urine-SHGUC` - 尿液-可疑高级别尿路上皮癌
19. `Urine-AUC` - 尿液-非典型尿路上皮细胞
20. `Urine-HGUC` - 尿液-高级别尿路上皮癌

### 呼吸道类别
21. `respiratory tract-Diseased cells` - 呼吸道-病变细胞
22. `respiratory tract-Small cell carcinoma` - 呼吸道-小细胞癌
23. `respiratory tract-Squamous cell cinoma` - 呼吸道-鳞状细胞癌
24. `respiratory tract-adenocarcinoma` - 呼吸道-腺癌
25. `respiratory tract-Suspicious for Malignancy` - 呼吸道-可疑恶性

## 对比实验配置矩阵

本目录包含4个配置文件，用于2×2对比实验：

| 配置文件 | 文本编码器训练 | TBS知识库 | 文本路径 | 用途 |
|---------|---------------|----------|----------|------|
| `yolo_world_l.py` | ❌ 冻结 (`frozen_modules=['all']`) | ❌ 基础文本 | `25_classes_name.json` | **基线版本** |
| `yolo_world_l_with_text.py` | ✅ 训练 (`frozen_modules=[]`) | ❌ 基础文本 | `25_classes_name.json` | **验证文本编码器训练效果** |
| `yolo_world_l_with_tbs.py` | ❌ 冻结 (`frozen_modules=['all']`) | ✅ TBS知识库 | `25_classes_llm.json` | **验证TBS知识库效果** |
| `yolo_world_l_with_text_tbs.py` | ✅ 训练 (`frozen_modules=[]`) | ✅ TBS知识库 | `25_classes_llm.json` | **验证两者结合效果** |

### 实验设计说明

1. **文本编码器训练控制**:
   - 冻结版本: `frozen_modules=['all']` - 保持CLIP预训练权重不变
   - 训练版本: `frozen_modules=[]` + `lr_mult=0.01` - 用0.01倍学习率微调文本编码器

2. **知识库版本区分**:
   - 基础文本: 使用简单的类别名称
   - TBS知识库: 使用医学专业术语和详细描述

3. **学习率策略**:
   - 图像骨干网络: 标准学习率 `5e-5`
   - 文本编码器(训练时): 较小学习率 `5e-7` (5e-5 × 0.01)
   - 检测头等新模块: 标准学习率 `5e-5`

## 配置文件详解

### 共同特性

所有配置文件都包含以下优化设置：

- **混合精度训练**: 支持 `--amp` 标志
- **梯度累积**: `accumulative_counts=3` 有效增大批次大小
- **梯度裁剪**: `max_norm=10.0` 防止梯度爆炸
- **EMA权重**: `momentum=0.9999` 提高模型稳定性
- **Cosine学习率调度**: 对resume训练更友好
- **可视化支持**: 同时输出到本地和TensorBoard

### 训练管道优化

- **数据增强**: Mosaic + MixUp + 仿射变换
- **两阶段训练**: 后10轮关闭Mosaic增强
- **多尺度训练**: 支持不同输入分辨率
- **负样本采样**: 平衡正负样本比例

## 使用指南

### 训练命令

```bash
# 基线版本 (冻结文本编码器 + 基础文本)
./tools/dist_train.sh configs/ours/yolo_world_l.py 8 --amp

# 训练文本编码器版本 (训练文本编码器 + 基础文本)
./tools/dist_train.sh configs/ours/yolo_world_l_with_text.py 8 --amp

# TBS知识库版本 (冻结文本编码器 + TBS知识库)
./tools/dist_train.sh configs/ours/yolo_world_l_with_tbs.py 8 --amp

# 完整版本 (训练文本编码器 + TBS知识库)
./tools/dist_train.sh configs/ours/yolo_world_l_with_text_tbs.py 8 --amp
```

### 测试命令

```bash
# 测试模型
./tools/dist_test.sh configs/ours/yolo_world_l.py work_dirs/yolo_world_l_medical/epoch_50.pth 8

# 测试其他版本
./tools/dist_test.sh configs/ours/yolo_world_l_with_text_tbs.py work_dirs/yolo_world_l_medical/epoch_50.pth 8
```

### 推理演示

```bash
# 图像推理
python demo/image_demo.py \
    --config configs/ours/yolo_world_l.py \
    --checkpoint work_dirs/yolo_world_l_medical/epoch_50.pth \
    --image path/to/image.jpg \
    --texts "normal,ascus,asch,lsil,hsil_scc_omn"

# Gradio演示界面
python demo/gradio_demo.py \
    --config configs/ours/yolo_world_l.py \
    --checkpoint work_dirs/yolo_world_l_medical/epoch_50.pth
```

## 消融实验分析

通过4个配置文件的对比实验，可以分析：

### 1. 文本编码器训练的影响
- 对比 `yolo_world_l.py` vs `yolo_world_l_with_text.py`
- 控制变量: TBS知识库 (都使用基础文本)
- 分析变量: 文本编码器是否训练

### 2. TBS知识库的影响  
- 对比 `yolo_world_l.py` vs `yolo_world_l_with_tbs.py`
- 控制变量: 文本编码器训练 (都冻结)
- 分析变量: 是否使用TBS知识库

### 3. 两种改进的交互效果
- 对比 `yolo_world_l_with_text_tbs.py` vs 其他三个版本
- 分析两种改进方案的协同效应

### 4. 最佳配置组合
- 通过4个配置的性能对比确定最优方案
- 考虑精度提升与计算开销的平衡

## 性能监控

### 关键指标

- **mAP50**: COCO风格的平均精度 (IoU=0.5)
- **mAP50:95**: COCO风格的平均精度 (IoU=0.5:0.95)
- **训练损失**: loss_cls + loss_bbox + loss_dfl
- **收敛速度**: 达到最佳性能所需轮数
- **内存使用**: GPU显存占用情况

### 日志分析

训练日志保存在 `work_dirs/yolo_world_l_medical/` 下：
- **权重文件**: `epoch_*.pth`
- **配置备份**: `*.py`
- **训练日志**: `*.log.json`
- **TensorBoard**: `vis_data/`

## 注意事项

### 环境要求
- PyTorch >= 1.11.0
- MMDetection == 3.0.0  
- MMYOLO == 0.6.0
- 推荐GPU: 8×RTX 3090/4090 (至少8GB显存)

### 数据准备
- 确保数据集格式为COCO格式
- 检查标注文件路径: `/root/datasets/all_5/train.json`
- 验证文本描述文件存在且格式正确

### 训练技巧
- 使用 `--amp` 启用混合精度训练节省显存
- 监控梯度范数，如果过大需要调整学习率
- 定期检查验证集性能避免过拟合
- 可通过 `resume=True` 恢复中断的训练

## 故障排除

### 常见问题

1. **内存不足**: 减小batch_size或使用梯度累积
2. **学习率过大**: 降低base_lr或调整lr_mult
3. **收敛缓慢**: 检查数据质量和标注准确性
4. **性能下降**: 验证预训练权重路径是否正确

### 调试建议

- 先用单GPU训练验证配置文件正确性
- 检查数据加载pipeline是否正常
- 确认文本描述与类别数量匹配
- 使用较小数据集验证端到端流程

## ⚠️ 重要发现：数据增强策略异常问题

### 🔍 训练过程中的反常现象

在训练 `yolo_world_l.py` 时发现了一个重要问题：

**观察到的现象**：
```
训练轮次    mAP表现      数据增强状态
第1-30轮:   8.1% → 29.3%   ✅ Mosaic + MixUp 开启  
第33-40轮:  29.7% → 29.8%  ✅ 数据增强最后阶段
第40轮:     29.8% (峰值)   ✅ 数据增强最后一轮
第41轮:     28.0% (突降)   ❌ 关闭 Mosaic + MixUp
第42-50轮:  28.0-28.6%     ❌ 仅保留基础增强
```

### 🎯 问题根源分析

**关键配置参数**：
```python
close_mosaic_epochs = 10  # 最后10轮关闭强数据增强
# 实际影响：第41-50轮切换到train_pipeline_stage2
```

**数据增强管道对比**：

| 训练阶段 | Mosaic | MixUp | RandomAffine | 性能表现 |
|----------|--------|-------|--------------|----------|
| 第1-40轮 | ✅ | ✅ | ✅ | 稳定上升至29.8% |
| 第41-50轮 | ❌ | ❌ | ✅ | 下降至28.6% |

**医学细胞数据集特点**：
- **超高目标密度**: 67,879个标注 / 12,090张图像 = 5.6个目标/图像
- **目标大小分布**:
  - 小目标 (<32²): 11个 (0.02%) - 几乎可忽略
  - 中等目标: 4,664个 (6.9%)
  - **大目标: 63,204个 (93.1%) - 主导数据分布**
- **细胞形态相似**: 需要更强的数据增强提供变化
- **密集分布场景**: Mosaic增强模拟真实细胞密集排列

### 💡 核心洞察

**为什么医学细胞数据需要持续强增强？**

1. **Mosaic的正面作用**：
   - 模拟高密度细胞分布的真实场景
   - 增加细胞间空间关系的多样性
   - 提供更丰富的上下文信息用于判别

2. **MixUp的正面作用**：
   - 增强模型对细胞边界的鲁棒性
   - 防止过拟合到特定的细胞形态
   - 提高对细胞重叠和部分遮挡的处理能力

3. **与自然图像训练的根本差异**：
   - **自然图像**: 后期精细化训练，减少增强干扰
   - **医学图像**: 持续增强有助于泛化，防止过拟合

### 🛠️ 优化策略建议

#### **策略A: 全程保持强数据增强 (强烈推荐)**
```python
# 修改配置文件
close_mosaic_epochs = 0  # 全程保持Mosaic+MixUp

# 同时注释掉管道切换Hook
custom_hooks = [
    # ... 其他hooks ...
    # dict(
    #     type='mmdet.PipelineSwitchHook',
    #     switch_epoch=max_epochs - close_mosaic_epochs,
    #     switch_pipeline=train_pipeline_stage2)
]

# 移除动态验证间隔
train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=1)
    # 移除 dynamic_intervals
```

**预期效果**: mAP稳定在30-32%，无第40轮后的下降

#### **策略B: 延后关闭数据增强**
```python
close_mosaic_epochs = 5   # 仅最后5轮关闭
# 或
close_mosaic_epochs = 3   # 仅最后3轮关闭
```

**预期效果**: 减少下降幅度，mAP维持在29-31%

#### **策略C: 学习率调度优化**
```python
# 当前过于激进的设置
lr_factor = 0.01  # 最终学习率仅为初始值的1%

# 建议调整为
lr_factor = 0.05  # 保持更高的最终学习率，避免过早收敛
```

### 📊 建议的对比实验

| 实验组 | close_mosaic_epochs | 预期mAP | 主要优势 |
|--------|-------------------|---------|----------|
| **当前版本** | 10 | 28.6% | 基线对照 |
| **优化版本A** | 0 (全程保持) | 30-32% | 最大化增强效果 |
| **优化版本B** | 5 (延后关闭) | 29-31% | 平衡增强与精细化 |
| **优化版本C** | 3 (最小关闭) | 29-30% | 轻微精细化调整 |

### 🎯 实验验证方案

**阶段1: 验证策略A**
```bash
# 修改 yolo_world_l.py 中的 close_mosaic_epochs = 0
./tools/dist_train.sh configs/ours/yolo_world_l_optimized.py 8 --amp
```

**阶段2: 对比其他策略**
- 分别测试策略B和C
- 记录每轮详细的mAP变化曲线
- 分析收敛稳定性和最终性能

**阶段3: 应用到其他配置**
- 将最佳策略应用到 `yolo_world_l_with_text_tbs.py`
- 验证在不同配置下的一致性

### ⚡ 立即行动建议

1. **继续当前训练**: 完成50轮作为基线对照
2. **准备优化版本**: 创建 `close_mosaic_epochs = 0` 的配置
3. **对比实验**: 使用相同随机种子进行对照实验
4. **性能监控**: 重点关注第40轮前后的性能变化

这个发现对医学图像检测任务具有重要意义，可能改变传统的训练策略认知。

## 内存使用异常问题

### ⚠️ 文本编码器冻结的内存悖论

经过深入调查发现的PyTorch框架层面问题：

```python
# 冻结配置 - 反常地使用更多内存！
frozen_modules=['all']    # GPU内存使用约2倍

# 训练配置 - 使用更少内存
frozen_modules=[]         # 正常GPU内存使用
```

**技术原因**: PyTorch的 `requires_grad=False` 机制会意外创建参数副本，导致内存翻倍。

**实用建议**: 
- **内存充足**: 可选择冻结配置获得更快训练速度
- **内存有限**: 选择训练配置节省内存并获得更好效果

详细技术分析见项目根目录的 `memory_issue_analysis.md`

## 扩展说明

### 自定义修改

如需修改配置：
1. **增加类别**: 更新classes列表和num_classes
2. **调整网络**: 修改backbone和neck参数  
3. **改变数据**: 更新data_root和ann_file路径
4. **优化数据增强**: 根据数据特点调整close_mosaic_epochs
5. **优化策略**: 调整optimizer和scheduler设置

### 部署考虑

训练完成后可以：
- 使用第40轮检查点作为最佳模型(当前配置下)
- 导出ONNX模型用于部署
- 进行模型量化减少内存占用
- 使用TensorRT加速推理
- 集成到生产环境的检测系统

---

*重要更新时间: 2025-01-13*  
*发现: 医学数据增强策略反常现象*