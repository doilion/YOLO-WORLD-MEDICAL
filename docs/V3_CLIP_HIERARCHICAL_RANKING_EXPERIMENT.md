# TCT_NGC V3 CLIP 层次化 + 排序损失 实验总结

> **运行环境**: 2080_02 (8× RTX 2080 Ti 11GB)
>
> **评估日期**: 2026-01-17
>
> **相关文档**:
> - `docs/TCT_NGC_Experiments_Summary.md` - 全部实验的综合对比
> - `docs/V3_BIOMEDCLIP_EXPERIMENTS.md` - BiomedCLIP 系列实验

## 概述

本实验在 TCT_NGC V3 数据集上测试 **OpenAI CLIP (冻结) + 层次化融合层 + 医学排序损失 (MedicalRankingLoss)** 的组合效果。

**核心创新点**:
1. **层次化文本编码**: 使用4属性描述 (morphology, nuclear, cytoplasm, key_features) 替代简单类名
2. **医学排序损失**: 通过严重程度等级约束文本嵌入空间的结构，提升零样本泛化能力

---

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

## 配置信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking/` |
| 最佳权重 | `best_coco_bbox_mAP_epoch_29.pth` |
| 总 Epochs | 80 |
| 最佳 Epoch | 29 |

---

## 模型配置

### 文本编码器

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

### 排序损失

```python
ranking_loss=dict(
    type='MedicalRankingLoss',
    severity_path='data/severity/tct_ngc_v3_severity.json',
    base_margin=0.1,
    margin_scale=0.05,
    loss_weight=0.1,
)
```

**MedicalRankingLoss 原理**:
- 基于医学严重程度等级 (如 TBS 分级) 构建三元组约束
- 核心约束: 严重程度接近的类别在特征空间中应该更近
- 同域内三元组: 若 |sev(i) - sev(j)| < |sev(i) - sev(k)|，则 sim(i,j) > sim(i,k)

### 文本输入

**类型**: 4属性层次化描述

**示例** (`data/text/tct_ngc_v3_hierarchical_base_classes.json`):
```json
{
    "ascus": {
        "morphology": "Atypical squamous cells of undetermined significance with slightly enlarged nuclei",
        "nuclear": "Mild nuclear enlargement with slight hyperchromasia",
        "cytoplasm": "Variable cytoplasmic staining with preserved cell borders",
        "key_features": "Koilocyte-like cells without definitive HPV changes"
    },
    ...
}
```

---

## 训练参数

| 参数 | 值 |
|------|-----|
| 总 Epochs | 80 |
| 最佳 Epoch | 29 |
| Base LR | 5e-5 |
| Batch Size | 4 × 8 GPU = 32 |
| 梯度累积 | 4 (有效 batch = 128) |
| 优化器 | AdamW |
| 混合精度 | 是 (--amp) |

### 冻结/训练状态

| 模块 | 状态 | 学习率倍数 |
|------|------|-----------|
| YOLOv8 Backbone (图像) | 训练 | 1x |
| OpenAI CLIP (文本) | **冻结** | 0 |
| 层次化融合模块 (Cross-Attention) | 训练 | **10x** |
| 属性类型嵌入 (attr_type_embed) | 训练 | **10x** |
| YOLOWorldDualPAFPN (Neck) | 训练 | 1x |
| YOLOWorldRankingHead | 训练 | 1x |

### 优化器详细配置

```python
paramwise_cfg=dict(
    custom_keys={
        # CLIP 完全冻结
        'backbone.text_model.model': dict(lr_mult=0),
        # 融合层使用更高学习率
        'backbone.text_model.attr_type_embed': dict(lr_mult=10.0),
        'backbone.text_model.cross_attn': dict(lr_mult=10.0),
        'backbone.text_model.fusion_query': dict(lr_mult=10.0, weight_decay=0.0),
        'backbone.text_model.output_proj': dict(lr_mult=10.0),
        'backbone.text_model.norm1': dict(lr_mult=10.0),
        'backbone.text_model.norm2': dict(lr_mult=10.0),
        'backbone.text_model.alpha': dict(lr_mult=10.0, weight_decay=0.0),
    })
```

---

## 评估结果总览

| 评估集 | mAP | mAP@50 | mAP@75 |
|--------|-----|--------|--------|
| **Base** (排除 negative, 15类) | **26.4%** | 39.0% | - |
| **Novel** (零样本, 11类) | **2.0%** | 3.2% | - |

---

## Base 评估详情 (15类，排除5个negative)

| 类别 | mAP | 域 |
|------|-----|-----|
| Serous effusion-Breast cancer | - | 浆膜腔 |
| dysbacteriosis_herpes_act | - | 宫颈 |
| Thyroid gland-Papillary cancer | - | 甲状腺 |
| Thyroid gland-Suspicious for Malignancy | - | 甲状腺 |
| agc_adenocarcinoma_em | - | 宫颈 |
| lsil | - | 宫颈 |
| ascus | - | 宫颈 |
| Serous effusion-Diseased cells | - | 浆膜腔 |
| Urine-SHGUC | - | 尿液 |
| vaginalis | - | 宫颈 |
| asch | - | 宫颈 |
| ec | - | 宫颈 |
| respiratory tract-Diseased cells | - | 呼吸道 |
| respiratory tract-adenocarcinoma | - | 呼吸道 |
| Urine-AUC | - | 尿液 |

> 注: 各类别详细 AP 待补充

---

## Novel 评估详情 (11类，零样本)

| 类别 | mAP | 域 |
|------|-----|-----|
| Urine-HGUC | - | 尿液 |
| hsil_scc_omn | - | 宫颈 |
| Thyroid gland-Suspicious papillary cancer | - | 甲状腺 |
| Thyroid gland-NS | - | 甲状腺 |
| Serous effusion-adenocarcinoma | - | 浆膜腔 |
| Serous effusion-Ovarian cancer | - | 浆膜腔 |
| respiratory tract-Squamous cell cinoma | - | 呼吸道 |
| respiratory tract-Small cell carcinoma | - | 呼吸道 |
| monilia | - | 宫颈 |
| Thyroid gland-AUC | - | 甲状腺 |
| Thyroid gland-Malignant tumour | - | 甲状腺 |

> 注: 各类别详细 AP 待补充

---

## 与其他实验对比

| # | 实验 | 文本编码器 | 文本格式 | 排序损失 | Best Epoch | Base mAP | Novel mAP |
|---|------|-----------|----------|---------|------------|----------|-----------|
| 1 | V3 CLIP | OpenAI CLIP (冻结) | 单类名 | 无 | 56 | **34.2%** | 3.7% |
| 2 | V3 BiomedCLIP | BiomedCLIP (冻结) | 单类名 | 无 | 65 | 33.0% | 2.2% |
| 3 | V3 BiomedCLIP 层次化 (冻结) | BiomedCLIP (冻结) + 融合层 | 4属性 | 无 | 48 | 28.3% | **7.2%** |
| 4 | V3 BiomedCLIP 层次化 (训练) | BiomedCLIP (训练0.1x) + 融合层 | 4属性 | 无 | 16 | 28.2% | 5.6% |
| **5** | **V3 CLIP 层次化 + 排序损失** | **OpenAI CLIP (冻结) + 融合层** | **4属性** | **有** | **29** | **26.4%** | **2.0%** |

---

## 分析与观察

### 1. Base 性能下降

相比基准实验 (V3 CLIP 34.2%, V3 BiomedCLIP 层次化 28.3%)，本实验 Base mAP 仅为 **26.4%**，下降明显。

**可能原因**:
- 排序损失引入额外约束，可能与检测损失产生冲突
- 融合层学习率设置为 10x 可能过高，导致不稳定
- OpenAI CLIP 的通用特征可能与医学层次化描述不太匹配

### 2. Novel 零样本泛化不理想

Novel mAP 仅为 **2.0%**，低于:
- V3 CLIP (3.7%)
- V3 BiomedCLIP 层次化冻结 (7.2%)
- V3 BiomedCLIP 层次化训练 (5.6%)

**可能原因**:
- 排序损失主要约束同域内类别的相对关系，可能不利于跨域泛化
- OpenAI CLIP 相比 BiomedCLIP 缺乏医学领域知识
- 排序损失权重 (0.1) 可能需要调整

### 3. 训练稳定性

最佳 Epoch 为 29，介于:
- BiomedCLIP 层次化训练 (16) - 早期过拟合
- BiomedCLIP 层次化冻结 (48) - 稳定训练

这表明 CLIP 冻结 + 融合层训练的策略相对稳定，但排序损失的引入可能加速了过拟合。

### 4. 关键发现

| 发现 | 描述 |
|------|------|
| 排序损失 vs 检测性能 | 排序损失约束文本空间结构，但可能牺牲检测精度 |
| CLIP vs BiomedCLIP | 在层次化设置下，BiomedCLIP 的医学知识更有助于泛化 |
| 损失权重敏感性 | 排序损失权重 0.1 可能需要进一步调优 |

---

## 评估命令

### Base 评估

```bash
./tools/dist_test.sh \
    configs/eval/yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking/best_coco_bbox_mAP_epoch_29.pth \
    8
```

### Novel 评估

```bash
./tools/dist_test.sh \
    configs/eval/yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking/best_coco_bbox_mAP_epoch_29.pth \
    8
```

---

## 训练命令

```bash
./tools/dist_train.sh \
    configs/ours/yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking.py \
    8 --amp
```

---

## 文件位置

### 配置文件

```
configs/
├── ours/
│   └── yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking.py  # 训练配置
└── eval/
    ├── yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking_base_eval.py   # Base评估
    └── yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking_novel_eval.py  # Novel评估

data/
├── text/
│   ├── tct_ngc_v3_hierarchical_base_classes.json   # 层次化描述 (Base)
│   └── tct_ngc_v3_hierarchical_novel_classes.json  # 层次化描述 (Novel)
└── severity/
    └── tct_ngc_v3_severity.json                    # 严重程度配置

work_dirs/
└── yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking/
    └── best_coco_bbox_mAP_epoch_29.pth             # 最佳权重
```

### 关键代码

```
yolo_world/models/
├── losses/
│   └── ranking_loss.py              # MedicalRankingLoss 实现
└── dense_heads/
    └── yolo_world_ranking_head.py   # YOLOWorldRankingHead (带排序损失)
```

---

## 总结

本实验探索了在 OpenAI CLIP 基础上结合层次化文本编码和医学排序损失的效果。结果显示:

1. **Base 性能**: 26.4% mAP，低于基线 (V3 CLIP 34.2%)
2. **Novel 零样本**: 2.0% mAP，未达预期提升效果
3. **稳定性**: 训练相对稳定 (epoch 29 达峰)

**结论**: 单纯引入排序损失并未带来预期的泛化提升。可能的改进方向:
- 调整排序损失权重
- 使用 BiomedCLIP 替代 OpenAI CLIP
- 改进三元组采样策略
- 尝试其他排序损失变体 (如 MedicalOrdinalRankingLoss)

---

*文档创建时间: 2026-01-17*
*运行环境: 2080_02*
