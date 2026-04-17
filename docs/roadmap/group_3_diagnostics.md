# 第 3 组：关键诊断

## 概述

第 3 组用于判断当前主瓶颈属于哪一类：

- 视觉判别瓶颈
- 文本对齐瓶颈
- 定位/检测瓶颈

当前组别状态：`进行中`（GT-Crop 已完成，Oracle 待启动）

## 目标与成功标准

目标：

- 通过 `31 类 oracle` 与 `GT-crop classifier`
  把瓶颈类型判断清楚

成功标准：

- 输出 11 个 novel 类别的分桶诊断
- 为第 5 组提供明确方向，而不是盲目建模

## 实验矩阵

| 实验 | 输入 | 核心产出 | 推荐执行位 | 当前状态 |
|------|------|---------|-----------|---------|
| GT-crop classifier | GT crop 数据集 | confusion matrix + novel F1 | 3090 family | **已完成** |
| 31 类 closed-set oracle | 全类别标注与训练配置 | 11 novel per-class AP + Oracle Gap | 3090 family | 待启动 |

## GT-Crop Classifier 结果（2026-04-17）

### 实验配置

| 参数 | 值 |
|------|-----|
| 模型 | ResNet-50 (ImageNet pretrained) |
| 数据集 | GT crops from test_pseudo_base + test_pseudo_novel |
| 总 crops | 68,501 |
| 类别数 | 20 (16 base + 4 pseudo-novel) |
| 训练集 | 47,851 crops (70%) |
| 验证集 | 20,650 crops (30%) |
| Epochs | 30 (early stopping at 29) |
| Batch size | 64 |
| Seed | 42 |
| GPU | CUDA:2 (3090 family) |
| 训练时间 | ~2.5 hours |

### 核心指标

| 指标 | 数值 | 说明 |
|------|------|------|
| **Novel F1 (4类)** | **89.32%** | 4个pseudo-novel类的平均F1 |
| **Novel F1 (3类)** | **91.03%** | 排除Urine-SHGUC后的macro_3 |
| Base F1 (16类) | 84.72% | Base类的平均F1 |
| Overall F1 (20类) | 85.64% | 全部类别平均F1 |
| Best Epoch | 19 | 验证集 macro F1 最高 |
| Val Accuracy | 89.66% | 验证集准确率 |

### Pseudo-Novel 逐类表现

| 类别 | Precision | Recall | F1 | Support | 分析 |
|------|-----------|--------|-----|---------|------|
| **asch** | 72.7% | 81.8% | **77.0%** | 708 | 最难的novel类，但仍>65% |
| **SE-Breast cancer** | 99.2% | 99.8% | **99.5%** | 470 | 几乎完美分类 |
| **RT-Diseased cells** | 95.8% | 97.4% | **96.6%** | 1175 | 非常好的判别能力 |
| **Urine-SHGUC** | 83.3% | 85.1% | **84.2%** | 47 | 样本少但F1仍高 |

### Base 类表现（选取代表性）

| 类别 | Precision | Recall | F1 | Support | 备注 |
|------|-----------|--------|-----|---------|------|
| Thyroid-Papillary cancer | 99.96% | 99.83% | 99.89% | 2290 | 最好的base类 |
| SE-Diseased cells | 99.18% | 98.63% | 98.90% | 3430 | 浆膜腔病变细胞 |
| dysbacteriosis_herpes_act | 95.33% | 98.62% | 96.95% | 435 | 感染类 |
| vaginalis | 90.96% | 99.80% | 95.17% | 494 | 滴虫 |
| normal | 90.21% | 78.43% | 83.91% | 1785 | 正常细胞 |
| lsil | 43.84% | 52.11% | 47.62% | 451 | 最难的base类 |
| ascus | 67.51% | 67.20% | 67.35% | 1317 | 意义不明鳞状细胞 |

### CLIP Linear Probe 补充实验（2026-04-17）

用户指出 ResNet-50 与 YOLO-World 特征空间不同，补充了 CLIP ViT-B/32 线性探针实验，更直接测试 CLIP 视觉特征空间的判别能力。

**配置**：冻结 CLIP ViT-B/32，训练单层线性分类器，LBFGS 优化，4×3090，batch=1024

| 指标 | ResNet-50 | CLIP Linear Probe |
|------|-----------|-------------------|
| **Novel F1 (4类)** | **89.32%** | **80.48%** |
| **Novel F1 (3类)** | **91.03%** | **85.33%** |
| Base F1 | 84.72% | 75.51% |

**逐类对比**：

| 类别 | ResNet-50 F1 | CLIP F1 |
|------|-------------|---------|
| asch | 77.0% | **65.2%** |
| SE-Breast cancer | 99.5% | **98.7%** |
| RT-Diseased cells | 96.6% | **92.1%** |
| Urine-SHGUC | 84.2% | **65.9%** |

结果保存在 `work_dirs/clip_linear_probe_seed42/`

### 决策门槛判断

| 实验 | Novel F1 | 门槛 | 结论 |
|------|---------|------|------|
| ResNet-50 | 89.32% | ≥65% ✅ | 非视觉判别瓶颈 |
| **CLIP Linear Probe** | **80.48%** | **≥65% ✅** | **非视觉判别瓶颈（更可信）** |

**关键发现**：

1. **两个实验一致**：即使在 CLIP 视觉特征空间，Novel F1 = 80.48% >> 65% 门槛
   - 说明 CLIP 视觉特征本身能区分这些 novel 类别
   - 视觉判别不是瓶颈，结论更可信

2. **asch 和 Urine-SHGUC 在 CLIP 空间更难**：
   - asch: 77.0% → 65.2%（-11.8%），刚好过门槛
   - Urine-SHGUC: 84.2% → 65.9%（-18.3%），刚好过门槛
   - 说明这两类的 CLIP 视觉特征相对模糊，但仍可区分

3. **不是视觉判别瓶颈**：排除了"CLIP 看不清"的问题

4. **需要 Oracle Gap 进一步诊断**：
   - 如果 **Oracle Gap ≥ 15** → **文本对齐瓶颈** → 5-slot多描述、domain calibration
   - 如果 **Oracle Gap 小** → **定位/检测瓶颈** → tiling、P2、ICMF

5. **Base 类中 lsil 也较难**：
   - lsil CLIP F1 = 41.3%（ResNet 47.6%），两个模型都难
   - 说明这些类别本身视觉上就有挑战性

### 混淆分析

主要混淆对（从 confusion matrix 观察）：

- **lsil** 容易与 ascus、asch 混淆（都是鳞状细胞相关）
- **ascus** 与 asch、lsil 有一定混淆
- **asch** 与其他鳞状细胞类有混淆，但召回率高（81.8%）

### 文件清单

结果保存在 `work_dirs/gt_crop_classifier_seed42/`：

- `best_model.pth` - 最佳模型权重（91MB）
- `confusion_matrix.png` - 混淆矩阵（绝对值）
- `confusion_matrix_normalized.png` - 归一化混淆矩阵
- `per_class_metrics.csv` - 逐类 precision/recall/F1
- `summary.json` - 汇总结果 JSON
- `training_log.csv` - 训练日志

GT crops 数据集：`/home1/liwenjie/TCT_NGC/gt_crops/`
- `metadata.csv` - 68,501 crops 的元数据
- `stats.json` - 数据集统计
- `<class_name>/<crop_id>.jpg` - 按类别组织的 crop 图像

## 31-Class Oracle 实验

### 状态

**待启动**（用户暂时不需要训练）

### 配置

- 训练配置：`configs/ours/yolo_world_l_tct_ngc_v3_31class_oracle.py`
- 评估配置：`configs/eval/yolo_world_l_tct_ngc_v3_31class_oracle_eval.py`
- 数据：`annotations/train.json`（31 类，74,123 图）
- 文本：`data/text/tct_ngc_v3_expanded_all_classes.json`
- max_epochs: 50
- batch_size: 24 (2×3090)

### 预期产出

- 4 个 pseudo-novel 类的 per-class AP
- **Oracle Gap** = Oracle macro_3 - CLIP baseline macro_3 (7.23%)
- 用于判断是文本对齐瓶颈还是定位/检测瓶颈

## 当前结论

- **GT-Crop 实验已完成**：Novel F1 = 89.32%，排除视觉判别瓶颈
- **Oracle 实验待启动**：需要计算 Oracle Gap 来进一步区分瓶颈类型
- **初步方向**：瓶颈在文本对齐或定位/检测，不在视觉判别

## 下一步

1. **等待用户决定是否启动 Oracle 训练**（2-3 天）
2. **Oracle 完成后**：
   - 提取 4 个 pseudo-novel 类的 per-class AP
   - 计算 Oracle Gap
   - 根据决策门槛判断具体瓶颈类型
3. **进入第 5 组**：根据诊断结果选择对应的建模方向

---

*GT-Crop 完成日期: 2026-04-17*
*实验在 3090 family 上运行*
