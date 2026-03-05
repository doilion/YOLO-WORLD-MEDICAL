# 2080_03 服务器实验记录

> **服务器**: 2080_03 (8× RTX 2080 Ti 11GB)
>
> **数据集**: TCT_NGC V3 (可检测性驱动划分)
>
> **更新时间**: 2026-02-02

---

## 实验概览

| # | 实验名称 | 文本编码器 | 文本格式 | 训练时间 | Best Epoch | Base mAP | Novel mAP |
|---|---------|-----------|----------|----------|------------|----------|-----------|
| 1 | BiomedCLIP Expanded | BiomedCLIP (冻结) | Expanded | 01-19 ~ 01-22 | 37/100 | 31.1% | 6.0% |
| 2 | CLIP 层次化 V2 | CLIP (冻结) | 4属性 V2 | 01-22 ~ 01-25 | 35/70 | 28.5% | 6.1% |
| 3 | BiomedCLIP 层次化 V4 | BiomedCLIP (冻结) | 4属性 V4 | 01-29 ~ 01-31 | 18/68 | 27.5% | 7.9% |

---

## 实验 1: BiomedCLIP Expanded

### 基本信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_expanded.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_expanded/` |
| 最佳权重 | `best_coco_bbox_mAP_epoch_37.pth` |
| 最终权重 | `epoch_100.pth` |
| 训练时间 | 2026-01-19 23:49 ~ 2026-01-22 11:47 |

### 实验设置

```python
text_model=dict(
    type='BiomedCLIPLanguageBackbone',
    model_name='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
    frozen_modules=['all'],  # 完全冻结
)
```

**文本格式**: Expanded 英文描述 (医学术语全称)
- 示例: `cervical atypical squamous cells of undetermined significance`

### 训练参数

| 参数 | 值 |
|------|-----|
| 总 Epochs | 100 |
| 最佳 Epoch | 37 |
| Base LR | 5e-5 |
| Batch Size | 8 × 8 GPU = 64 |
| 梯度累积 | 2 |

### 结果

| 评估集 | mAP |
|--------|-----|
| Base (排除 negative) | **31.1%** |
| Novel (零样本) | **6.0%** |

### 详细文档

→ `docs/2080_03/V3_BIOMEDCLIP_EXPANDED_EXPERIMENT.md`

---

## 实验 2: CLIP 层次化 V2

### 基本信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2/` |
| 最佳权重 | `best_coco_bbox_mAP_epoch_35.pth` |
| 最终权重 | `epoch_70.pth` |
| 训练时间 | 2026-01-22 19:28 ~ 2026-01-25 00:17 |

### 实验设置

```python
text_model=dict(
    type='HierarchicalCLIPLanguageBackbone',
    model_name='openai/clip-vit-base-patch32',
    frozen_modules=['all'],  # CLIP 完全冻结
    num_attr_types=4,        # morphology, nuclear, cytoplasm, key_features
    embed_dim=512,
    num_heads=8,
    dropout=0.1,
    residual_alpha=0.3,
    freeze_fusion=False,     # 融合层可学习
)
```

**文本格式**: V2 层次化医学描述 (4属性 + TBS标准)
- morphology: 细胞形态学
- nuclear: 细胞核特征
- cytoplasm: 细胞质特征
- key_features: 诊断关键特征

### 训练参数

| 参数 | 值 |
|------|-----|
| 总 Epochs | 70 |
| 最佳 Epoch | 35 |
| Base LR | 5e-5 |
| Batch Size | 8 × 8 GPU = 64 |
| 梯度累积 | 2 |

### 结果

| 评估集 | mAP |
|--------|-----|
| Base (排除 negative) | **28.5%** |
| Novel (零样本) | **6.1%** |

### 详细文档

→ `docs/2080_03/V3_CLIP_HIERARCHICAL_V2_EXPERIMENT.md`

---

## 实验 3: BiomedCLIP 层次化 V4

### 基本信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4/` |
| 最佳权重 | `best_coco_bbox_mAP_epoch_18.pth` |
| 最终权重 | `epoch_68.pth` (训练中断) |
| 训练时间 | 2026-01-29 01:31 ~ 2026-01-31 23:44 |

### 实验设置

```python
text_model=dict(
    type='HierarchicalBiomedCLIPLanguageBackbone',
    model_name='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
    frozen_modules=['all'],  # BiomedCLIP 完全冻结
    num_attr_types=4,        # morphology, nuclear, cytoplasm, key_features
    embed_dim=512,
    num_heads=8,
    dropout=0.1,
    residual_alpha=0.3,
    freeze_fusion=False,     # 融合层可学习
)
```

**文本格式**: V4 层次化医学描述 (自然语言优化版)
- 用自然语言程度词替代具体数值 (如 `High N/C ratio` 替代 `N/C ratio >1:2`)
- 删除 CLIP 无法理解的具体尺寸数值

### 训练参数

| 参数 | 值 |
|------|-----|
| 总 Epochs | 70 (实际 68，中断) |
| 最佳 Epoch | 18 |
| Base LR | 5e-5 |
| Batch Size | 8 × 8 GPU = 64 |
| 梯度累积 | 2 |

### 结果

| 评估集 | mAP | mAP@50 |
|--------|-----|--------|
| Base (排除 negative) | **27.5%** | 40.6% |
| Novel (零样本) | **7.9%** | 9.7% |

### Novel 类别详情

| 类别 | mAP |
|------|-----|
| Urine-HGUC | 43.5% |
| Serous effusion-Ovarian cancer | 20.8% |
| Serous effusion-adenocarcinoma | 15.9% |
| hsil_scc_omn | 3.8% |
| Thyroid gland-Malignant tumour | 1.6% |
| respiratory tract-Small cell carcinoma | 1.0% |
| 其他 5 类 | 0.0% |

### 分析

- V4 自然语言优化对 Novel (7.9%) 有改善，但不及 V2 TBS 格式 (9.8%)
- Base 性能 (27.5%) 略低于 V2 (28.5%)
- 训练在 epoch 68 中断，但最佳在 epoch 18，影响不大

### 详细文档

→ `docs/2080_03/V3_BIOMEDCLIP_HIERARCHICAL_V4_EXPERIMENT.md`

---

## 运行命令参考

### 训练

```bash
# 实验 1: BiomedCLIP Expanded
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_expanded.py 8 --amp

# 实验 2: CLIP 层次化 V2
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2.py 8 --amp

# 实验 3: BiomedCLIP 层次化 V4
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4.py 8 --amp
```

### 评估

```bash
# BiomedCLIP Expanded - Base
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_expanded_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_expanded/best_coco_bbox_mAP_epoch_37.pth 8

# BiomedCLIP Expanded - Novel
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_expanded_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_expanded/best_coco_bbox_mAP_epoch_37.pth 8

# CLIP 层次化 V2 - Base
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2/best_coco_bbox_mAP_epoch_35.pth 8

# CLIP 层次化 V2 - Novel
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2/best_coco_bbox_mAP_epoch_35.pth 8

# BiomedCLIP 层次化 V4 - Base
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4/best_coco_bbox_mAP_epoch_18.pth 8

# BiomedCLIP 层次化 V4 - Novel
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4/best_coco_bbox_mAP_epoch_18.pth 8
```

---

## 磁盘占用

```
work_dirs/
├── yolo_world_l_tct_ngc_v3_biomedclip_expanded/          # ~220GB (100 epochs)
├── yolo_world_l_tct_ngc_v3_clip_hierarchical_v2/         # ~88GB (70 epochs)
└── yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4/   # ~2GB (仅 best)
```

---

## 结论

1. **BiomedCLIP Expanded** (31.1% / 6.0%)
   - Expanded 描述是 Base/Novel 的折中方案
   - 比简单类名 Novel 泛化更好，但 Base 略低

2. **CLIP 层次化 V2** (28.5% / 6.1%)
   - CLIP 配合层次化描述效果有限
   - 不如 BiomedCLIP 层次化 (28.3% / 7.2%)

3. **BiomedCLIP 层次化 V4** (27.5% / 7.9%)
   - V4 自然语言优化带来 Novel 提升 (7.9% vs V2 的 6.1%)
   - 但不及 2080_02 上 BiomedCLIP 层次化 V2 TBS (9.8%)
   - Base 性能略低

**2080_03 最佳 Novel**: BiomedCLIP 层次化 V4 = 7.9%

---

*文档更新时间: 2026-02-02*
