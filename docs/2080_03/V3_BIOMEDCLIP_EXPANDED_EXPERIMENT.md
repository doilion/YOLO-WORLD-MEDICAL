# TCT_NGC V3 BiomedCLIP Expanded 实验总结

> **运行环境**: 2080_03 (8× RTX 2080 Ti 11GB)
>
> **实验时间**: 2026-01-19 ~ 2026-01-22
>
> **相关文档**:
> - `docs/TCT_NGC_Experiments_Summary.md` - 全部实验的综合对比
> - `docs/V3_BIOMEDCLIP_EXPERIMENTS.md` - BiomedCLIP 系列实验

## 概述

本实验使用 **BiomedCLIP 文本编码器** 配合 **Expanded 英文描述**（扩展的医学术语描述，非层次化）进行训练。相比简单类名，Expanded 描述提供了更丰富的语义信息，但比层次化描述更简洁。

## 实验动机

| 文本格式 | 示例 (ascus) | 特点 |
|----------|--------------|------|
| 简单类名 | `ascus` | 信息量少 |
| **Expanded 描述** | `cervical atypical squamous cells of undetermined significance` | 医学术语展开，信息适中 |
| 层次化描述 | 4属性 JSON (morphology, nuclear, cytoplasm, key_features) | 信息最丰富但复杂 |

本实验测试 Expanded 描述是否能在简单类名和复杂层次化描述之间取得平衡。

---

## 配置信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_expanded.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_expanded/` |
| 最佳权重 | `best_coco_bbox_mAP_epoch_37.pth` |
| 最终权重 | `epoch_100.pth` |

### 文本编码器设置

```python
text_model=dict(
    type='BiomedCLIPLanguageBackbone',
    model_name='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
    frozen_modules=['all'],  # 完全冻结 BiomedCLIP
)
```

### 文本输入格式

**类型**: Expanded 英文描述 (医学术语全称)

**文件**: `data/text/tct_ngc_v3_expanded_base_classes.json`

**Base 类别示例**:
```json
[
    ["cervical normal cells"],
    ["cervical atypical squamous cells of undetermined significance"],
    ["cervical atypical squamous cells cannot exclude high-grade lesion"],
    ["cervical low-grade squamous intraepithelial lesion"],
    ["cervical atypical glandular cells and adenocarcinoma with endometrial origin"],
    ["cervical trichomonas vaginalis infection"],
    ["cervical dysbacteriosis with herpes and actinomyces"],
    ["cervical endocervical cells"],
    ["serous effusion negative samples"],
    ["serous effusion diseased cells"],
    ["serous effusion breast cancer cells"],
    ["thyroid gland papillary cancer"],
    ["thyroid gland negative samples"],
    ["thyroid gland suspicious for malignancy"],
    ["urine cytology negative samples"],
    ["urine suspicious for high-grade urothelial carcinoma"],
    ["urine atypical urothelial cells"],
    ["respiratory tract negative samples"],
    ["respiratory tract diseased cells"],
    ["respiratory tract adenocarcinoma"]
]
```

**Novel 类别示例** (`data/text/tct_ngc_v3_expanded_novel_classes.json`):
```json
[
    ["cervical high-grade squamous intraepithelial lesion and squamous cell carcinoma"],
    ["cervical candida infection"],
    ["serous effusion ovarian cancer cells"],
    ["serous effusion adenocarcinoma cells"],
    ["thyroid gland suspicious for papillary cancer"],
    ["thyroid gland atypia of undetermined significance"],
    ["thyroid gland malignant tumour"],
    ["thyroid gland non-diagnostic specimen"],
    ["urine high-grade urothelial carcinoma"],
    ["respiratory tract squamous cell carcinoma"],
    ["respiratory tract small cell carcinoma"]
]
```

### 训练参数

| 参数 | 值 |
|------|-----|
| 总 Epochs | 100 |
| 最佳 Epoch | 37 |
| Base LR | 5e-5 |
| Batch Size | 8 × 8 GPU = 64 |
| 梯度累积 | 2 (有效 batch = 128) |
| 优化器 | AdamW |
| Weight Decay | 0.05 |
| 混合精度 | 是 (--amp) |

### 冻结/训练状态

| 模块 | 状态 | 学习率 |
|------|------|--------|
| YOLOv8 Backbone (图像) | 训练 | 1x |
| BiomedCLIP (文本) | **冻结** | 0 |
| YOLOWorldDualPAFPN (Neck) | 训练 | 1x |
| YOLOWorldHead | 训练 | 1x |

---

## 结果

### 总体性能

| 评估集 | mAP | mAP_50 | mAP_75 | mAP_s | mAP_m | mAP_l |
|--------|-----|--------|--------|-------|-------|-------|
| **Base** (排除 negative) | **31.1%** | 45.6% | 35.8% | 0.0% | 13.1% | 31.7% |
| **Novel** (零样本) | **6.0%** | 7.8% | 7.3% | 0.0% | 0.4% | 6.0% |

### Base 各类别详细表现 (15类，排除5个negative)

| 类别 | mAP | mAP_50 | 域 |
|------|-----|--------|-----|
| Serous effusion-Breast cancer | **64.8%** | 83.1% | 浆膜腔 |
| dysbacteriosis_herpes_act | **58.0%** | 78.3% | 宫颈 |
| Thyroid gland-Papillary cancer | **54.9%** | 74.7% | 甲状腺 |
| agc_adenocarcinoma_em | 46.7% | 70.4% | 宫颈 |
| ascus | 34.7% | 53.9% | 宫颈 |
| lsil | 33.8% | 54.1% | 宫颈 |
| Thyroid gland-Suspicious for Malignancy | 29.2% | 42.1% | 甲状腺 |
| vaginalis | 26.6% | 52.2% | 宫颈 |
| asch | 25.4% | 44.7% | 宫颈 |
| ec | 22.0% | 36.1% | 宫颈 |
| respiratory tract-adenocarcinoma | 19.8% | 26.0% | 呼吸道 |
| Urine-SHGUC | 16.5% | 22.2% | 尿液 |
| Serous effusion-Diseased cells | 16.1% | 22.8% | 浆膜腔 |
| respiratory tract-Diseased cells | 11.1% | 14.4% | 呼吸道 |
| Urine-AUC | 6.3% | 8.1% | 尿液 |

### Novel 各类别详细表现 (11类，零样本)

| 类别 | mAP | mAP_50 | 域 | 备注 |
|------|-----|--------|-----|------|
| **Urine-HGUC** | **58.8%** | 74.4% | 尿液 | 与 Base 中 Urine-SHGUC 语义相近 |
| Thyroid gland-Malignant tumour | 2.8% | 3.4% | 甲状腺 | |
| hsil_scc_omn | 2.5% | 5.0% | 宫颈 | |
| Thyroid gland-Suspicious papillary cancer | 1.3% | 2.0% | 甲状腺 | |
| Serous effusion-Ovarian cancer | 0.4% | 0.4% | 浆膜腔 | |
| Serous effusion-adenocarcinoma | 0.3% | 0.3% | 浆膜腔 | |
| respiratory tract-Small cell carcinoma | 0.1% | 0.1% | 呼吸道 | |
| monilia | 0.0% | 0.0% | 宫颈 | |
| Thyroid gland-AUC | 0.0% | 0.0% | 甲状腺 | |
| Thyroid gland-NS | 0.0% | 0.0% | 甲状腺 | |
| respiratory tract-Squamous cell cinoma | 0.0% | 0.0% | 呼吸道 | |

---

## 与其他实验对比

| 实验 | 文本编码器 | 文本格式 | Best Epoch | Base mAP | Novel mAP | 服务器 |
|------|-----------|----------|------------|----------|-----------|--------|
| V3 CLIP 基线 | OpenAI CLIP (冻结) | 类名 | 56/100 | **34.2%** | 3.7% | 2080_02 |
| V3 BiomedCLIP | BiomedCLIP (冻结) | 类名 | 65/100 | 33.0% | 2.2% | 2080_05 |
| V3 BiomedCLIP 层次化 | BiomedCLIP (冻结) | 4属性 | 48/100 | 28.3% | **7.2%** | 2080_02 |
| **V3 BiomedCLIP Expanded** | BiomedCLIP (冻结) | Expanded | 37/100 | 31.1% | 6.0% | **2080_03** |

### 关键发现

1. **Base 性能**: Expanded 描述 (31.1%) 略低于简单类名 (33.0%)
   - 可能原因: Expanded 描述较长，BiomedCLIP 对长文本的编码效果可能不如短文本

2. **Novel 性能**: Expanded 描述 (6.0%) 显著优于类名 (2.2%)，接近层次化 (7.2%)
   - Expanded 描述提供了足够的语义信息用于零样本泛化

3. **Urine-HGUC 表现突出**: 58.8% mAP
   - 所有实验中该类别都表现最好
   - 原因: 与 Base 类别 Urine-SHGUC 语义高度相似

4. **训练稳定性**: 最佳 epoch 在 37，比层次化 (48) 更早收敛
   - Expanded 描述比层次化更简单，模型更快学到有效表示

5. **Base vs Novel 权衡**:
   - 简单类名: Base 最佳，Novel 最差
   - 层次化: Novel 最佳，Base 最差
   - **Expanded: 两者之间的折中方案**

---

## 训练曲线观察

- **Epoch 1-37**: mAP 稳步上升至 31.3%
- **Epoch 37**: 达到最佳 Base mAP
- **Epoch 38-100**: mAP 在 30-31% 之间波动，未能突破

---

## 训练命令

```bash
# 训练
./tools/dist_train.sh \
    configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_expanded.py \
    8 --amp

# Base 评估
./tools/dist_test.sh \
    configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_expanded_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_expanded/best_coco_bbox_mAP_epoch_37.pth \
    8

# Novel 评估
./tools/dist_test.sh \
    configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_expanded_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_expanded/best_coco_bbox_mAP_epoch_37.pth \
    8
```

---

## 文件结构

```
configs/
├── ours/
│   └── yolo_world_l_tct_ngc_v3_biomedclip_expanded.py          # 训练配置
├── eval/
│   ├── yolo_world_l_tct_ngc_v3_biomedclip_expanded_base_eval.py   # Base 评估
│   └── yolo_world_l_tct_ngc_v3_biomedclip_expanded_novel_eval.py  # Novel 评估

data/text/
├── tct_ngc_v3_expanded_base_classes.json    # Expanded Base 类别描述
└── tct_ngc_v3_expanded_novel_classes.json   # Expanded Novel 类别描述

work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_expanded/
├── best_coco_bbox_mAP_epoch_37.pth          # 最佳权重
├── epoch_100.pth                             # 最终权重
└── 20260119_234910/
    └── 20260119_234910.log                   # 训练日志
```

---

## 结论

BiomedCLIP + Expanded 描述是一个**折中方案**:
- **优点**: Novel 泛化能力 (6.0%) 接近层次化 (7.2%)，训练更简单稳定
- **缺点**: Base 性能 (31.1%) 低于简单类名 (33.0%)

**推荐场景**:
- 如果同时需要 Base 和 Novel 的平衡性能，Expanded 是不错的选择
- 如果只关注 Base 性能，建议使用 OpenAI CLIP + 简单类名
- 如果只关注 Novel 零样本泛化，建议使用层次化描述

---

*文档创建时间: 2026-01-22*
*运行环境: 2080_03*
