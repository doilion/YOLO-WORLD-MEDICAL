# V3 CLIP 展开类名实验文档

## 实验概述

| 项目 | 值 |
|------|-----|
| 实验名称 | YOLO-World V3 CLIP 展开类名 (Expanded Class Names) |
| 实验日期 | 2026年1月19日 - 1月21日 |
| 服务器 | 当前服务器 (8× RTX 2080 Ti) |
| 目的 | 验证展开医学缩写对零样本泛化能力的影响 |

## 实验动机

### 问题分析

通过 CLIP 文本嵌入相似度热力图分析发现：

1. **纯缩写类名CLIP无法理解**
   - `hsil_scc_omn` 与展开描述的对角线相似度仅 0.68
   - `monilia` 与 `cervical candida infection` 相似度 0.77

2. **已有器官前缀的类名匹配度高**
   - `Thyroid gland-Malignant tumour` 对角线相似度 0.99
   - `respiratory tract-Small cell carcinoma` 相似度 0.99

3. **BiomedCLIP 对缩写更敏感**
   - BiomedCLIP 对角线平均相似度 0.78，低于 CLIP 的 0.88

### 假设

展开医学缩写为完整描述，可以让 CLIP 更好地理解类别语义，从而提升零样本泛化能力。

## 实验配置

### 类名映射

#### Base 类别 (20类)

| 原缩写 | 展开描述 |
|--------|----------|
| normal | cervical normal cells |
| ascus | cervical atypical squamous cells of undetermined significance |
| asch | cervical atypical squamous cells cannot exclude high-grade lesion |
| lsil | cervical low-grade squamous intraepithelial lesion |
| agc_adenocarcinoma_em | cervical atypical glandular cells and adenocarcinoma with endometrial origin |
| vaginalis | cervical trichomonas vaginalis infection |
| dysbacteriosis_herpes_act | cervical dysbacteriosis with herpes and actinomyces |
| ec | cervical endocervical cells |
| Serous effusion-Negative samples | serous effusion negative samples |
| Serous effusion-Diseased cells | serous effusion diseased cells |
| Serous effusion-Breast cancer | serous effusion breast cancer cells |
| Thyroid gland-Papillary cancer | thyroid gland papillary cancer |
| Thyroid gland-Negative samples | thyroid gland negative samples |
| Thyroid gland-Suspicious for Malignancy | thyroid gland suspicious for malignancy |
| Urine-Negative | urine cytology negative samples |
| Urine-SHGUC | urine suspicious for high-grade urothelial carcinoma |
| Urine-AUC | urine atypical urothelial cells |
| respiratory tract-Negative samples | respiratory tract negative samples |
| respiratory tract-Diseased cells | respiratory tract diseased cells |
| respiratory tract-adenocarcinoma | respiratory tract adenocarcinoma |

#### Novel 类别 (11类)

| 原缩写 | 展开描述 |
|--------|----------|
| hsil_scc_omn | cervical high-grade squamous intraepithelial lesion and squamous cell carcinoma |
| monilia | cervical candida infection |
| Serous effusion-Ovarian cancer | serous effusion ovarian cancer cells |
| Serous effusion-adenocarcinoma | serous effusion adenocarcinoma cells |
| Thyroid gland-Suspicious papillary cancer | thyroid gland suspicious for papillary cancer |
| Thyroid gland-AUC | thyroid gland atypia of undetermined significance |
| Thyroid gland-Malignant tumour | thyroid gland malignant tumour |
| Thyroid gland-NS | thyroid gland non-diagnostic specimen |
| Urine-HGUC | urine high-grade urothelial carcinoma |
| respiratory tract-Squamous cell cinoma | respiratory tract squamous cell carcinoma |
| respiratory tract-Small cell carcinoma | respiratory tract small cell carcinoma |

### 训练配置

| 参数 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_expanded.py` |
| 文本编码器 | OpenAI CLIP (clip-vit-base-patch32) |
| 冻结状态 | 完全冻结 (lr_mult=0) |
| Base LR | 5e-5 |
| Batch Size | 8 × 8 × 2 = 128 (有效) |
| Max Epochs | 100 |
| 预训练权重 | yolo_world_l_clip_base_dual_vlpan pretrained |

### 文件路径

| 文件 | 路径 |
|------|------|
| 训练配置 | `configs/ours/yolo_world_l_tct_ngc_v3_expanded.py` |
| Base 评估配置 | `configs/eval/yolo_world_l_tct_ngc_v3_expanded_base_eval.py` |
| Novel 评估配置 | `configs/eval/yolo_world_l_tct_ngc_v3_expanded_novel_eval.py` |
| Base 类名文件 | `data/text/tct_ngc_v3_expanded_base_classes.json` |
| Novel 类名文件 | `data/text/tct_ngc_v3_expanded_novel_classes.json` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_expanded/` |
| 最佳 Checkpoint | `best_coco_bbox_mAP_epoch_47.pth` |

## 实验结果

### 总体性能对比

| 指标 | 展开类名 | 原缩写版 | 变化 | 变化率 |
|------|---------|---------|------|--------|
| **Base mAP** | 33.4% | 34.2% | -0.8% | -2.3% |
| **Novel mAP** | **6.9%** | 3.7% | **+3.2%** | **+86.5%** |
| 最佳 Epoch | 47 | 56 | -9 | - |

### Base 类别详细结果 (15类，排除5个Negative)

| 类别 | 展开类名 | 原缩写版 | 变化 |
|------|---------|---------|------|
| Serous effusion-Breast cancer | 66.2% | 67.2% | -1.0% |
| dysbacteriosis_herpes_act | 57.5% | 57.7% | -0.2% |
| Thyroid gland-Papillary cancer | 56.6% | 54.5% | +2.1% |
| Thyroid gland-Suspicious for Malignancy | 53.7% | 56.4% | -2.7% |
| agc_adenocarcinoma_em | 46.5% | 46.5% | 0.0% |
| Serous effusion-Diseased cells | 38.2% | 29.6% | **+8.6%** |
| ascus | 34.9% | 30.7% | +4.2% |
| lsil | 34.1% | 32.9% | +1.2% |
| vaginalis | 25.1% | 25.2% | -0.1% |
| asch | 24.2% | 23.2% | +1.0% |
| ec | 21.6% | 20.4% | +1.2% |
| Urine-SHGUC | 18.5% | 28.6% | -10.1% |
| respiratory tract-Diseased cells | 11.3% | 20.1% | -8.8% |
| respiratory tract-adenocarcinoma | 7.3% | 12.3% | -5.0% |
| Urine-AUC | 4.8% | 7.5% | -2.7% |

### Novel 类别详细结果 (11类，零样本)

| 类别 | 展开类名 | 原缩写版 | 变化 | 变化率 |
|------|---------|---------|------|--------|
| **Urine-HGUC** | **49.1%** | 26.4% | **+22.7%** | **+86%** |
| **hsil_scc_omn** | **10.8%** | 3.4% | **+7.4%** | **+218%** |
| **Serous effusion-adenocarcinoma** | **5.6%** | 0.0% | **+5.6%** | **∞** |
| Thyroid gland-Suspicious papillary cancer | 4.5% | 7.3% | -2.8% | -38% |
| Serous effusion-Ovarian cancer | 3.0% | 1.0% | +2.0% | +200% |
| respiratory tract-Small cell carcinoma | 1.6% | 0.7% | +0.9% | +129% |
| Thyroid gland-Malignant tumour | 1.4% | 0.5% | +0.9% | +180% |
| Thyroid gland-AUC | 0.0% | 0.0% | 0.0% | - |
| Thyroid gland-NS | 0.0% | 0.0% | 0.0% | - |
| monilia | 0.0% | 0.0% | 0.0% | - |
| respiratory tract-Squamous cell cinoma | 0.0% | 1.4% | -1.4% | - |

## 分析与讨论

### 1. 零样本泛化显著提升

展开类名使 Novel mAP 从 3.7% 提升到 6.9%，提升幅度达 **86.5%**。

**最显著提升的类别：**

1. **Urine-HGUC (+22.7%)**
   - 原缩写 `HGUC` 是 "High-Grade Urothelial Carcinoma" 的缩写
   - 展开后 `urine high-grade urothelial carcinoma` 语义清晰
   - Base 中有相似类 `Urine-SHGUC` (Suspicious for HGUC)，语义迁移更有效

2. **hsil_scc_omn (+7.4%)**
   - 原缩写 `hsil_scc_omn` CLIP 完全无法理解（热力图对角线仅0.68）
   - 展开后 `cervical high-grade squamous intraepithelial lesion and squamous cell carcinoma`
   - 与 Base 中的 `lsil` (low-grade) 形成语义对比，便于迁移

3. **Serous effusion-adenocarcinoma (+5.6%)**
   - 从 0% 提升到 5.6%
   - 展开后与 Base 中的 `Serous effusion-Diseased cells` 语义关联更强

### 2. Base 性能轻微下降

Base mAP 从 34.2% 下降到 33.4%，下降 0.8%。

**可能原因：**
- 展开后同器官类别语义更相似，增加类内混淆
- 部分呼吸道和尿液类别下降明显（respiratory tract-Diseased cells -8.8%）

### 3. 仍有失败案例

以下类别未能提升：
- `monilia`: 0% → 0%，可能因为 "candida infection" 与细胞形态学描述关联弱
- `Thyroid gland-AUC/NS`: 语义本身模糊（非诊断性标本）

### 4. 与热力图预测的对比

| 热力图预测 | 实际结果 | 验证 |
|------------|----------|------|
| hsil_scc_omn 对角线低(0.68)，需展开 | 提升最显著(+7.4%) | ✓ 验证 |
| monilia 对角线较低(0.77) | 未提升(0%) | ✗ 未改善 |
| 同器官类别可能混淆 | 部分Base下降 | ✓ 验证 |

## 结论

1. **展开医学缩写有效提升零样本泛化能力**
   - Novel mAP 提升 86.5%（3.7% → 6.9%）
   - 关键改善来自纯缩写类别（hsil_scc_omn, HGUC）

2. **权衡关系**
   - Base 性能轻微下降 0.8%
   - 零样本能力大幅提升，总体收益为正

3. **适用场景**
   - 对于包含大量医学缩写的数据集，展开类名是简单有效的改进方法
   - 无需修改模型架构，仅修改文本输入

4. **局限性**
   - 部分类别（monilia）即使展开也无法检测
   - 同器官类别可能因语义相似而混淆

## 后续建议

1. **结合层次化描述**：对于仍失败的类别，可尝试添加更多区分性特征
2. **BiomedCLIP + 展开类名**：测试医学领域编码器是否有额外提升
3. **选择性展开**：仅对纯缩写类别展开，保持已清晰类别不变

## 复现命令

```bash
# 训练
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_expanded.py 8 --amp

# Base 评估
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_expanded_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_expanded/best_coco_bbox_mAP_epoch_47.pth 8 \
    --work-dir work_dirs/yolo_world_l_tct_ngc_v3_expanded/eval_base

# Novel 评估
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_expanded_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_expanded/best_coco_bbox_mAP_epoch_47.pth 8 \
    --work-dir work_dirs/yolo_world_l_tct_ngc_v3_expanded/eval_novel
```

## 相关文件

- 热力图分析脚本：`visual/generate_clip_similarity_heatmap.py`
- CLIP 热力图：`visual/clip/`
- BiomedCLIP 热力图：`visual/biomedclip/`
- 评估日志：
  - `work_dirs/yolo_world_l_tct_ngc_v3_expanded/eval_base.log`
  - `work_dirs/yolo_world_l_tct_ngc_v3_expanded/eval_novel.log`
