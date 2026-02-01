# TCT_NGC V3 BiomedCLIP 实验总结

> **运行环境**: 2080_05 (8× RTX 2080 Ti 11GB)
>
> **相关文档**:
> - `docs/TCT_NGC_Experiments_Summary.md` - 全部4个实验的综合对比
> - `docs/TCT_NGC_V3_BiomedCLIP_Hierarchical_Results.md` - 实验3 (2080_02) 详细结果

## 概述

本文档记录了在 **2080_05 服务器**上使用 BiomedCLIP 文本编码器进行的实验（实验2和实验4）。

## 数据集信息

| 项目 | 值 |
|------|-----|
| 数据集 | TCT_NGC V3 (可检测性驱动划分) |
| 数据路径 | `/root/datasets/TCT_NGC/` |
| Base 类别 | 20 类 (包含 5 个 negative) |
| Novel 类别 | 11 类 (全部为病变类) |
| 训练集 | `annotations/train_base_v2.json` |
| Base 测试集 | `annotations/test_base_v2.json` |
| Novel 测试集 | `annotations/test_novel_v2.json` |

### 数据统计

| 数据集 | 图像数 | 标注数 | 平均标注/图 |
|--------|--------|--------|-------------|
| 训练集 (Base) | 69,590 | 338,721 | 4.87 |
| 测试集 (Base) | 12,850 | 68,506 | 5.33 |
| 测试集 (Novel) | 2,201 | 5,641 | 2.56 |

### V3 划分策略

V3 采用**可检测性驱动划分**策略：将 V1 中检测 AP 较低的难检测类别移至 Novel 集，测试模型对困难类别的零样本泛化能力。

### 类别划分

**Base 类别 (20类)**:
- 宫颈: normal, ascus, asch, lsil, agc_adenocarcinoma_em, vaginalis, dysbacteriosis_herpes_act, ec
- 浆膜腔: Serous effusion-Negative samples, Serous effusion-Diseased cells, Serous effusion-Breast cancer
- 甲状腺: Thyroid gland-Papillary cancer, Thyroid gland-Negative samples, Thyroid gland-Suspicious for Malignancy
- 尿液: Urine-Negative, Urine-SHGUC, Urine-AUC
- 呼吸道: respiratory tract-Negative samples, respiratory tract-Diseased cells, respiratory tract-adenocarcinoma

**Novel 类别 (11类)** - 零样本检测:
- 宫颈: hsil_scc_omn, monilia
- 浆膜腔: Serous effusion-Ovarian cancer, Serous effusion-adenocarcinoma
- 甲状腺: Thyroid gland-Suspicious papillary cancer, Thyroid gland-AUC, Thyroid gland-Malignant tumour, Thyroid gland-NS
- 尿液: Urine-HGUC
- 呼吸道: respiratory tract-Squamous cell cinoma, respiratory tract-Small cell carcinoma

**评估时排除的 Negative 类别 (5类)**:
- normal, Serous effusion-Negative samples, Thyroid gland-Negative samples, Urine-Negative, respiratory tract-Negative samples

---

## 实验 2: BiomedCLIP (冻结, 类名输入) [2080_05]

### 配置信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_classname/` |
| 最佳权重 | `best_coco_bbox_mAP_epoch_65.pth` |

### 文本编码器设置

```python
text_model=dict(
    type='BiomedCLIPLanguageBackbone',
    model_name='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
    frozen_modules=['all'],  # 完全冻结 BiomedCLIP
)
```

### 文本输入

**类型**: 简单类名

**示例** (`data/text/tct_ngc_v3_base_classes.json`):
```json
[
    ["normal"],
    ["ascus"],
    ["asch"],
    ["lsil"],
    ...
]
```

### 训练参数

| 参数 | 值 |
|------|-----|
| 总 Epochs | 100 |
| 最佳 Epoch | 65 |
| Base LR | 5e-5 |
| Batch Size | 8 × 8 GPU = 64 |
| 梯度累积 | 2 (有效 batch = 128) |
| 优化器 | AdamW |
| 混合精度 | 是 (--amp) |

### 冻结/训练状态

| 模块 | 状态 | 学习率 |
|------|------|--------|
| YOLOv8 Backbone (图像) | 训练 | 1x |
| BiomedCLIP (文本) | **冻结** | 0 |
| YOLOWorldDualPAFPN (Neck) | 训练 | 1x |
| YOLOWorldHead | 训练 | 1x |

### 结果

| 评估集 | mAP | mAP_50 | mAP_75 |
|--------|-----|--------|--------|
| **Base** (排除 negative) | **33.0%** | 48.9% | 37.8% |
| **Novel** (零样本) | **2.2%** | 3.1% | 2.5% |

### Base 各类别详细表现 (15类，排除5个negative)

| 类别 | mAP | 域 |
|------|-----|-----|
| Serous effusion-Breast cancer | 63.1% | 浆膜腔 |
| dysbacteriosis_herpes_act | 57.0% | 宫颈 |
| Thyroid gland-Papillary cancer | 53.8% | 甲状腺 |
| agc_adenocarcinoma_em | 43.7% | 宫颈 |
| ascus | 33.8% | 宫颈 |
| lsil | 31.5% | 宫颈 |
| Thyroid gland-Suspicious for Malignancy | 27.6% | 甲状腺 |
| vaginalis | 22.2% | 宫颈 |
| ec | 19.1% | 宫颈 |
| asch | 17.4% | 宫颈 |
| Urine-SHGUC | 6.3% | 尿液 |
| Serous effusion-Diseased cells | 5.2% | 浆膜腔 |
| respiratory tract-Diseased cells | 6.7% | 呼吸道 |
| respiratory tract-adenocarcinoma | 2.0% | 呼吸道 |
| Urine-AUC | 1.1% | 尿液 |

### Novel 各类别详细表现 (11类，零样本)

| 类别 | mAP | 域 |
|------|-----|-----|
| hsil_scc_omn | 4.5% | 宫颈 |
| monilia | 0.0% | 宫颈 |
| Serous effusion-Ovarian cancer | 0.0% | 浆膜腔 |
| Serous effusion-adenocarcinoma | 1.5% | 浆膜腔 |
| Thyroid gland-Suspicious papillary cancer | 5.9% | 甲状腺 |
| Thyroid gland-AUC | 0.0% | 甲状腺 |
| Thyroid gland-Malignant tumour | 0.0% | 甲状腺 |
| Thyroid gland-NS | 2.4% | 甲状腺 |
| Urine-HGUC | 8.0% | 尿液 |
| respiratory tract-Squamous cell cinoma | 0.7% | 呼吸道 |
| respiratory tract-Small cell carcinoma | 0.1% | 呼吸道 |

---

## 实验 4: BiomedCLIP 层次化 + 训练文本编码器 [2080_05]

### 配置信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text/` |
| 最佳权重 | `best_coco_bbox_mAP_epoch_16.pth` |

### 文本编码器设置

```python
text_model=dict(
    type='HierarchicalBiomedCLIPLanguageBackbone',
    model_name='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
    frozen_modules=[],       # BiomedCLIP 参与训练
    freeze_fusion=False,     # 融合层也训练
    num_attr_types=4,        # 4种属性类型
    embed_dim=512,
    num_heads=8,
    dropout=0.1,
    residual_alpha=0.3,
)
```

### 文本输入

**类型**: 层次化描述 (4种属性)

**示例** (`data/text/tct_ngc_v3_hierarchical_base_classes.json`):
```json
{
    "ascus": {
        "morphology": "Atypical squamous cells of undetermined significance with slightly enlarged nuclei",
        "nuclear": "Mild nuclear enlargement with slight hyperchromasia",
        "cytoplasm": "Variable cytoplasmic staining with preserved cell borders",
        "key_features": "Koilocyte-like cells without definitive HPV changes"
    },
    "lsil": {
        "morphology": "Low-grade squamous intraepithelial lesion with koilocytic changes",
        "nuclear": "Enlarged nuclei with irregular contours and hyperchromasia",
        "cytoplasm": "Perinuclear clearing with dense peripheral cytoplasm",
        "key_features": "Classic koilocytes with binucleation"
    },
    ...
}
```

**4种属性**:
1. `morphology` - 形态学描述
2. `nuclear` - 细胞核特征
3. `cytoplasm` - 细胞质特征
4. `key_features` - 关键鉴别特征

### 训练参数

| 参数 | 值 |
|------|-----|
| 总 Epochs | 80 |
| 最佳 Epoch | 16 |
| Base LR | 5e-5 |
| Batch Size | 4 × 8 GPU = 32 |
| 梯度累积 | 4 (有效 batch = 128) |
| 优化器 | AdamW |
| 混合精度 | 是 (--amp) |

### 冻结/训练状态

| 模块 | 状态 | 学习率倍数 |
|------|------|-----------|
| YOLOv8 Backbone (图像) | 训练 | 1x |
| BiomedCLIP 文本编码器 | **训练** | **0.1x** |
| 层次化融合模块 (Cross-Attention) | 训练 | 1x |
| 属性类型嵌入 (attr_type_embed) | 训练 | 1x |
| YOLOWorldDualPAFPN (Neck) | 训练 | 1x |
| YOLOWorldHead | 训练 | 1x |

### 优化器详细配置

```python
paramwise_cfg=dict(
    custom_keys={
        'backbone.text_model.model': dict(lr_mult=0.1),        # BiomedCLIP 0.1x
        'backbone.text_model.attr_type_embed': dict(lr_mult=1.0),
        'backbone.text_model.cross_attn': dict(lr_mult=1.0),
        'backbone.text_model.fusion_query': dict(lr_mult=1.0),
        'backbone.text_model.norm1': dict(lr_mult=1.0),
        'backbone.text_model.norm2': dict(lr_mult=1.0),
        'backbone.text_model.output_proj': dict(lr_mult=1.0),
        'backbone.text_model.alpha': dict(lr_mult=1.0, weight_decay=0.0),
    })
```

### 结果

| 评估集 | mAP | mAP_50 | mAP_75 |
|--------|-----|--------|--------|
| **Base** (排除 negative) | **28.2%** | 41.1% | 32.5% |
| **Novel** (零样本) | **5.6%** | 7.7% | 6.5% |

### Base 各类别详细表现 (15类，排除5个negative)

| 类别 | mAP | 域 |
|------|-----|-----|
| Serous effusion-Breast cancer | 70.5% | 浆膜腔 |
| Thyroid gland-Papillary cancer | 53.7% | 甲状腺 |
| Thyroid gland-Suspicious for Malignancy | 53.1% | 甲状腺 |
| dysbacteriosis_herpes_act | 52.6% | 宫颈 |
| agc_adenocarcinoma_em | 40.1% | 宫颈 |
| ascus | 27.5% | 宫颈 |
| lsil | 23.8% | 宫颈 |
| Urine-SHGUC | 22.8% | 尿液 |
| respiratory tract-Diseased cells | 22.6% | 呼吸道 |
| vaginalis | 18.0% | 宫颈 |
| asch | 14.7% | 宫颈 |
| ec | 12.9% | 宫颈 |
| Serous effusion-Diseased cells | 5.7% | 浆膜腔 |
| Urine-AUC | 4.9% | 尿液 |
| respiratory tract-adenocarcinoma | 0.6% | 呼吸道 |

### Novel 各类别详细表现 (11类，零样本)

| 类别 | mAP | 域 | 备注 |
|------|-----|-----|------|
| **Urine-HGUC** | **41.0%** | 尿液 | 与Base中Urine-SHGUC/AUC相似 |
| hsil_scc_omn | 9.5% | 宫颈 | |
| Thyroid gland-Suspicious papillary cancer | 5.9% | 甲状腺 | |
| Thyroid gland-NS | 2.4% | 甲状腺 | |
| Serous effusion-adenocarcinoma | 1.5% | 浆膜腔 | |
| respiratory tract-Squamous cell cinoma | 0.7% | 呼吸道 | |
| respiratory tract-Small cell carcinoma | 0.1% | 呼吸道 | |
| monilia | 0.0% | 宫颈 | |
| Serous effusion-Ovarian cancer | 0.0% | 浆膜腔 | |
| Thyroid gland-AUC | 0.0% | 甲状腺 | |
| Thyroid gland-Malignant tumour | 0.0% | 甲状腺 | |

### 训练曲线观察

- **快速收敛**: Epoch 1-16 mAP 从 9.5% 快速上升到 28.2%
- **早期达峰**: Epoch 16 达到最佳，后续训练无法突破
- **平台期**: Epoch 17-80 mAP 在 24-28% 之间波动

**原因分析**:
1. 数据量不足 (~8700 张训练图像) 导致文本编码器快速过拟合
2. 训练 BiomedCLIP 可能导致预训练知识的"灾难性遗忘"

---

## 实验对比总结

> 完整4个实验的对比请参见 `docs/TCT_NGC_Experiments_Summary.md`

| 实验 | 文本输入 | BiomedCLIP | 最佳Epoch | Base mAP | Novel mAP | 服务器 |
|------|----------|------------|-----------|----------|-----------|--------|
| 实验1 V3 CLIP | 类名 | OpenAI CLIP 冻结 | 56/100 | **34.2%** | 3.7% | 2080_02 |
| 实验2 BiomedCLIP | 类名 | 冻结 | 65/100 | 33.0% | 2.2% | **2080_05** |
| 实验3 层次化冻结 | 4属性 | 冻结 + 融合层训练 | 48/100 | 28.3% | **7.2%** | 2080_02 |
| 实验4 层次化训练 | 4属性 | 训练(0.1x) | 16/80 | 28.2% | 5.6% | **2080_05** |

### 关键发现

1. **Base 最佳**: OpenAI CLIP + 单类名 (34.2%) > BiomedCLIP + 类名 (33.0%)
   - 通用 CLIP 在 Base 类别上略优于医学专用 BiomedCLIP

2. **Novel 最佳**: BiomedCLIP 层次化冻结 (7.2%) > 层次化训练 (5.6%) > CLIP (3.7%)
   - 层次化描述显著提升零样本泛化能力
   - 冻结 BiomedCLIP 比训练效果更好

3. **Urine-HGUC 泛化最好**:
   - 层次化冻结: 46.3%
   - 层次化训练: 41.0%
   - 原因: 与训练集 Urine-SHGUC 语义相近

4. **训练稳定性**:
   - 冻结版本训练稳定 (最佳 epoch 48-65)
   - 训练文本编码器版本早期过拟合 (最佳 epoch 16)

---

## 已完成实验 (其他服务器)

| 实验 | 配置文件 | 服务器 | 状态 |
|------|----------|--------|------|
| 实验1 V3 CLIP | `yolo_world_l_tct_ngc_v3_base.py` | 2080_02 | ✅ 完成 |
| 实验3 层次化冻结 | `yolo_world_l_tct_ngc_v3_biomedclip_hierarchical.py` | 2080_02 | ✅ 完成 |

---

## 训练命令

### 实验1: BiomedCLIP (冻结)
```bash
./tools/dist_train.sh \
    configs/ours/yolo_world_l_tct_ngc_v3_biomedclip.py \
    8 --amp
```

### 实验2: BiomedCLIP 层次化 + 训练
```bash
./tools/dist_train.sh \
    configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text.py \
    8 --amp
```

---

## 评估命令

### 实验1 Base 评估
```bash
./tools/dist_test.sh \
    configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_classname/best_coco_bbox_mAP_epoch_65.pth \
    8
```

### 实验1 Novel 评估
```bash
./tools/dist_test.sh \
    configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_classname/best_coco_bbox_mAP_epoch_65.pth \
    8
```

### 实验2 Base 评估
```bash
./tools/dist_test.sh \
    configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text/best_coco_bbox_mAP_epoch_16.pth \
    8
```

### 实验2 Novel 评估
```bash
./tools/dist_test.sh \
    configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text/best_coco_bbox_mAP_epoch_16.pth \
    8
```

---

## 文件结构

```
configs/
├── ours/
│   ├── yolo_world_l_tct_ngc_v3_biomedclip.py                    # 实验1 训练配置
│   ├── yolo_world_l_tct_ngc_v3_biomedclip_hierarchical.py       # 待做: 层次化冻结
│   └── yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text.py  # 实验2 训练配置
├── eval/
│   ├── yolo_world_l_tct_ngc_v3_biomedclip_base_eval.py          # 实验1 Base评估
│   ├── yolo_world_l_tct_ngc_v3_biomedclip_novel_eval.py         # 实验1 Novel评估
│   ├── yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text_base_eval.py   # 实验2 Base评估
│   └── yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text_novel_eval.py  # 实验2 Novel评估

data/text/
├── tct_ngc_v3_base_classes.json                    # 简单类名 (Base)
├── tct_ngc_v3_novel_classes.json                   # 简单类名 (Novel)
├── tct_ngc_v3_hierarchical_base_classes.json       # 层次化描述 (Base)
└── tct_ngc_v3_hierarchical_novel_classes.json      # 层次化描述 (Novel)

work_dirs/
├── yolo_world_l_tct_ngc_v3_biomedclip_classname/
│   └── best_coco_bbox_mAP_epoch_65.pth             # 实验1 最佳权重
└── yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text/
    └── best_coco_bbox_mAP_epoch_16.pth             # 实验2 最佳权重
```

---

*文档创建时间: 2026-01-12*
*最后更新时间: 2026-01-14*
*运行环境: 2080_05*
