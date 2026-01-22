# TCT_NGC_V3 CLIP层次化 (实验7) Base/Novel 评估总结

## 概述

- **模型**: YOLO-World-L + HierarchicalCLIPLanguageBackbone
- **数据集**: TCT_NGC V3 (可检测性驱动划分)
- **文本编码器**: OpenAI CLIP (冻结) + 4属性层次化融合层 (可学习)
- **Checkpoint**: `best_coco_bbox_mAP_epoch_31.pth`
- **评估日期**: 2025-01-17
- **GPU配置**: 8x NVIDIA GeForce RTX 2080 Ti
- **划分策略**: 可检测性驱动划分 (低AP类移至Novel)

---

## 评估结果总览

| 评估类型 | 类别数 | mAP | mAP_50 | mAP_75 |
|---------|-------|-----|--------|--------|
| **Base** (排除5个negative) | 15 | **26.9%** | 39.8% | 30.9% |
| **Novel** (零样本) | 11 | **3.3%** | 4.3% | 3.7% |

---

## Base 评估详情

### 配置
- **测试集**: `/root/datasets/TCT_NGC/annotations/test_base_v2.json`
- **总实例数**: 25,000
- **排除实例数**: 6,777 (5个negative类别)
- **参与评估实例数**: 18,223 (15个类别)

### 排除的 Negative 类别
1. normal (宫颈)
2. Serous effusion-Negative samples (浆膜腔)
3. Thyroid gland-Negative samples (甲状腺)
4. Urine-Negative (尿液)
5. respiratory tract-Negative samples (呼吸道)

### 按类别详细结果

| 类别 | mAP | mAP_50 | mAP_75 |
|------|-----|--------|--------|
| **Thyroid gland-Suspicious for Malignancy** | 60.9% | 86.8% | 72.2% |
| **Serous effusion-Breast cancer** | 60.6% | 80.4% | 71.2% |
| **dysbacteriosis_herpes_act** | 51.7% | 73.2% | 62.7% |
| **Thyroid gland-Papillary cancer** | 42.3% | 55.8% | 49.1% |
| **agc_adenocarcinoma_em** | 41.8% | 64.3% | 47.0% |
| lsil | 29.2% | 47.8% | 33.0% |
| Serous effusion-Diseased cells | 25.9% | 36.0% | 31.2% |
| vaginalis | 22.3% | 44.5% | 18.2% |
| respiratory tract-Diseased cells | 20.4% | 28.4% | 24.1% |
| ascus | 19.5% | 32.8% | 21.5% |
| ec | 11.8% | 19.3% | 13.3% |
| asch | 7.0% | 12.8% | 7.0% |
| Urine-AUC | 6.5% | 8.7% | 7.8% |
| Urine-SHGUC | 2.9% | 4.0% | 3.4% |
| respiratory tract-adenocarcinoma | 1.3% | 1.8% | 1.7% |

### 按目标大小

| 大小 | mAP |
|------|-----|
| Small | 0.0% |
| Medium | 8.1% |
| Large | 27.5% |

---

## Novel 评估详情 (零样本检测)

### 配置
- **测试集**: `/root/datasets/TCT_NGC/annotations/test_novel_v2.json`
- **总实例数**: 全部参与评估 (无排除)
- **参与评估实例数**: 11个类别
- **评估方式**: 标准 CocoMetric (Novel全为病变类，无需排除)

### 按类别详细结果

| 类别 | mAP | mAP_50 | mAP_75 |
|------|-----|--------|--------|
| **Serous effusion-Ovarian cancer** | 19.4% | 22.9% | 22.9% |
| hsil_scc_omn | 5.5% | 9.9% | 5.2% |
| Urine-HGUC | 5.4% | 6.8% | 5.4% |
| Thyroid gland-Malignant tumour | 2.6% | 3.0% | 3.0% |
| Thyroid gland-Suspicious papillary cancer | 1.5% | 2.3% | 1.8% |
| Serous effusion-adenocarcinoma | 1.0% | 1.1% | 1.1% |
| respiratory tract-Small cell carcinoma | 0.8% | 0.9% | 0.9% |
| monilia | 0.0% | 0.0% | 0.0% |
| Thyroid gland-AUC | 0.0% | 0.0% | 0.0% |
| Thyroid gland-NS | 0.0% | 0.0% | 0.0% |
| respiratory tract-Squamous cell cinoma | 0.0% | 0.0% | 0.0% |

### 按目标大小

| 大小 | mAP |
|------|-----|
| Small | 0.0% |
| Medium | 0.3% |
| Large | 3.3% |

---

## 分析与观察

### Base 评估
1. **高性能类别** (mAP > 40%):
   - Thyroid gland-Suspicious for Malignancy (60.9%)
   - Serous effusion-Breast cancer (60.6%)
   - dysbacteriosis_herpes_act (51.7%)
   - Thyroid gland-Papillary cancer (42.3%)
   - agc_adenocarcinoma_em (41.8%)

2. **低性能类别** (mAP < 10%):
   - asch (7.0%)
   - Urine-AUC (6.5%)
   - Urine-SHGUC (2.9%)
   - respiratory tract-adenocarcinoma (1.3%)

3. **特点**:
   - 模型对大目标检测效果较好 (mAP_l = 27.5%)
   - 对小目标检测效果差 (mAP_s = 0.0%)
   - 甲状腺和浆膜腔类别表现最好

### Novel 评估 (零样本)
1. **表现较好的类别**:
   - Serous effusion-Ovarian cancer (19.4%) - 与 Serous effusion-Breast cancer 有语义相似性
   - hsil_scc_omn (5.5%) - 宫颈高级别病变
   - Urine-HGUC (5.4%) - 高级别尿路上皮癌

2. **表现差的类别** (mAP = 0%):
   - monilia - 真菌感染，与其他类别差异大
   - Thyroid gland-AUC, NS - 甲状腺不确定类别
   - respiratory tract-Squamous cell cinoma - 呼吸道鳞癌

3. **V3 可检测性划分效果**:
   - Novel mAP 为 3.3%，略高于 V2 的 1.7%
   - 这是因为 V3 按可检测性划分，Novel 类与 Base 类有更多语义重叠
   - Serous effusion-Ovarian cancer 表现意外较好 (19.4%)

### V2 vs V3 对比

| 指标 | V2 (域划分) | V3 (可检测性划分) |
|------|-------------|-------------------|
| Base mAP | 31.4% | **26.9%** (-4.5%) |
| Novel mAP | 1.7% | **3.3%** (+1.6%) |
| Base 类别数 | 19 | 15 |
| Novel 类别数 | 7 | 11 |
| 划分策略 | 域隔离 | AP驱动 |

**分析**:
- V3 Base mAP 较低是因为移除了部分高AP类别到 Novel
- V3 Novel mAP 较高是因为保留了语义相似性
- V3 更适合评估模型对困难类别的泛化能力

---

## 层次化文本编码特点

### 4属性层次化描述
1. **morphology**: 形态学特征
2. **nuclear**: 细胞核特征
3. **cytoplasm**: 细胞质特征
4. **key_features**: 关键诊断特征

### 融合机制
- CLIP 完全冻结，仅训练融合层
- 使用交叉注意力融合4个属性嵌入
- 残差连接 (alpha=0.3) 保留原始CLIP语义
- 可学习参数: attr_type_embed, cross_attn, fusion_query, output_proj

---

## 评估命令

```bash
# Base 评估
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_clip_hierarchical_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical/best_coco_bbox_mAP_epoch_31.pth 8

# Novel 评估
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_clip_hierarchical_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical/best_coco_bbox_mAP_epoch_31.pth 8
```

---

## 文件位置

- **训练配置**: `configs/ours/yolo_world_l_tct_ngc_v3_clip_hierarchical.py`
- **评估配置**:
  - Base: `configs/eval/yolo_world_l_tct_ngc_v3_clip_hierarchical_base_eval.py`
  - Novel: `configs/eval/yolo_world_l_tct_ngc_v3_clip_hierarchical_novel_eval.py`
- **文本定义**:
  - Base: `data/text/tct_ngc_v3_hierarchical_base_classes.json`
  - Novel: `data/text/tct_ngc_v3_hierarchical_novel_classes.json`
- **Checkpoint**: `work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical/best_coco_bbox_mAP_epoch_31.pth`

---

## 总结

| 维度 | V3 CLIP层次化 | 评价 |
|------|---------------|------|
| Base 性能 | mAP 26.9% | 基准性能，作为排序损失实验的对照 |
| Novel 性能 | mAP 3.3% | 零样本检测能力 |
| 文本编码 | 4属性层次化 | 保留医学语义结构 |
| 训练策略 | CLIP冻结+融合层训练 | 参数高效 |

**核心结论**:
1. CLIP层次化文本编码在V3数据集上达到 Base 26.9%，Novel 3.3% 的性能
2. 此结果作为后续 CLIP + 排序损失实验的 baseline
3. 层次化4属性融合能够保留医学文本的语义结构
