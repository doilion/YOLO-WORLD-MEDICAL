# TCT_NGC V3 数据集实验总结

本文档汇总了在 TCT_NGC V3 数据集上进行的所有 YOLO-World 实验。

---

## 实验概览

| # | 实验 | 文本编码器 | 文本格式 | Best Epoch | Base mAP | Novel mAP | 环境 |
|---|------|-----------|----------|------------|----------|-----------|------|
| 1 | V3 CLIP | OpenAI CLIP (冻结) | 单类名 | 56 | **34.2%** | 3.7% | 2080_02 |
| 2 | V3 BiomedCLIP | BiomedCLIP (冻结) | 单类名 | 65 | 33.0% | 2.2% | 2080_05 |
| 3 | V3 BiomedCLIP 层次化 (冻结) | BiomedCLIP (冻结) + 融合层 | 4属性 | 48 | 28.3% | **7.2%** | 2080_02 |
| 4 | V3 BiomedCLIP 层次化 (训练) | BiomedCLIP (训练0.1x) + 融合层 | 4属性 | 16 | 28.2% | 5.6% | 2080_05 |
| 5 | V3 CLIP 层次化 + 排序损失 | OpenAI CLIP (冻结) + 融合层 | 4属性 | 29 | 26.4% | 2.0% | 2080_02 |

**运行环境**:
- **2080_02**: 8× RTX 2080 Ti 11GB (当前服务器)
- **2080_05**: 8× RTX 2080 Ti 11GB (另一台服务器)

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

### V3 划分策略

**可检测性驱动划分**: 将 V1 中检测 AP 较低的难检测类别移至 Novel 集，测试模型对困难类别的零样本泛化能力。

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

## 实验 1: V3 CLIP [2080_02]

### 配置信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_base.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_base/` |
| Checkpoint | `best_coco_bbox_mAP_epoch_56.pth` |
| 总 Epochs | 100 |
| 最佳 Epoch | 56 |

### 模型配置

```python
text_model=dict(
    type='HuggingCLIPLanguageBackbone',
    model_name='openai/clip-vit-base-patch32',
    frozen_modules=['all'],  # 完全冻结
)
```

### 文本输入

**类型**: 单类别名

```json
[["normal"], ["ascus"], ["asch"], ...]
```

### 冻结/训练状态

| 模块 | 状态 | 学习率 |
|------|------|--------|
| YOLOv8 Backbone (图像) | 训练 | 1x |
| OpenAI CLIP (文本) | **冻结** | 0 |
| YOLOWorldDualPAFPN (Neck) | 训练 | 1x |
| YOLOWorldHead | 训练 | 1x |

### 训练参数

| 参数 | 值 |
|------|-----|
| Base LR | 5e-5 |
| Batch Size | 8 × 8 GPU = 64 |
| 梯度累积 | 2 (有效 batch = 128) |
| 优化器 | AdamW |

### 总体结果

| 评估集 | mAP | mAP@50 | mAP@75 |
|--------|-----|--------|--------|
| **Base** (排除 negative) | **34.2%** | 49.6% | 39.5% |
| **Novel** (零样本) | 3.7% | 5.3% | 4.1% |

### Base 各类别 AP (15类，排除5个negative)

| 类别 | mAP | mAP@50 | mAP@75 | 域 |
|------|-----|--------|--------|-----|
| Serous effusion-Breast cancer | 67.2% | 86.7% | 79.7% | 浆膜腔 |
| dysbacteriosis_herpes_act | 57.7% | 78.3% | 70.3% | 宫颈 |
| Thyroid gland-Suspicious for Malignancy | 56.4% | 80.2% | 69.5% | 甲状腺 |
| Thyroid gland-Papillary cancer | 54.5% | 74.0% | 63.4% | 甲状腺 |
| agc_adenocarcinoma_em | 46.5% | 69.9% | 52.7% | 宫颈 |
| lsil | 32.9% | 52.9% | 36.7% | 宫颈 |
| ascus | 30.7% | 47.8% | 35.3% | 宫颈 |
| Serous effusion-Diseased cells | 29.6% | 40.4% | 35.3% | 浆膜腔 |
| Urine-SHGUC | 28.6% | 36.7% | 35.2% | 尿液 |
| vaginalis | 25.2% | 48.9% | 21.3% | 宫颈 |
| asch | 23.2% | 41.5% | 23.5% | 宫颈 |
| ec | 20.4% | 34.1% | 22.7% | 宫颈 |
| respiratory tract-Diseased cells | 20.1% | 26.9% | 23.1% | 呼吸道 |
| respiratory tract-adenocarcinoma | 12.3% | 16.1% | 14.7% | 呼吸道 |
| Urine-AUC | 7.5% | 10.0% | 9.7% | 尿液 |

### Novel 各类别 AP (11类，零样本)

| 类别 | mAP | mAP@50 | mAP@75 | 域 |
|------|-----|--------|--------|-----|
| Urine-HGUC | 26.4% | 33.1% | 30.9% | 尿液 |
| Thyroid gland-Suspicious papillary cancer | 7.3% | 11.7% | 8.2% | 甲状腺 |
| hsil_scc_omn | 3.4% | 7.4% | 2.4% | 宫颈 |
| respiratory tract-Squamous cell cinoma | 1.4% | 3.3% | 0.9% | 呼吸道 |
| Serous effusion-Ovarian cancer | 1.0% | 1.0% | 1.0% | 浆膜腔 |
| respiratory tract-Small cell carcinoma | 0.7% | 0.8% | 0.8% | 呼吸道 |
| Thyroid gland-Malignant tumour | 0.5% | 0.6% | 0.6% | 甲状腺 |
| Thyroid gland-AUC | 0.0% | 0.1% | 0.1% | 甲状腺 |
| Serous effusion-adenocarcinoma | 0.0% | 0.0% | 0.0% | 浆膜腔 |
| monilia | 0.0% | 0.0% | 0.0% | 宫颈 |
| Thyroid gland-NS | 0.0% | 0.0% | 0.0% | 甲状腺 |

---

## 实验 2: V3 BiomedCLIP (冻结, 类名) [2080_05]

### 配置信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_classname/` |
| Checkpoint | `best_coco_bbox_mAP_epoch_65.pth` |
| 总 Epochs | 100 |
| 最佳 Epoch | 65 |

### 模型配置

```python
text_model=dict(
    type='BiomedCLIPLanguageBackbone',
    model_name='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
    frozen_modules=['all'],  # 完全冻结
)
```

### 文本输入

**类型**: 单类别名

```json
[["normal"], ["ascus"], ["asch"], ...]
```

### 冻结/训练状态

| 模块 | 状态 | 学习率 |
|------|------|--------|
| YOLOv8 Backbone (图像) | 训练 | 1x |
| BiomedCLIP (文本) | **冻结** | 0 |
| YOLOWorldDualPAFPN (Neck) | 训练 | 1x |
| YOLOWorldHead | 训练 | 1x |

### 训练参数

| 参数 | 值 |
|------|-----|
| Base LR | 5e-5 |
| Batch Size | 8 × 8 GPU = 64 |
| 梯度累积 | 2 (有效 batch = 128) |
| 优化器 | AdamW |

### 总体结果

| 评估集 | mAP | mAP@50 | mAP@75 |
|--------|-----|--------|--------|
| **Base** (排除 negative) | 33.0% | 48.9% | 37.8% |
| **Novel** (零样本) | 2.2% | 3.1% | 2.5% |

### Base 各类别 AP (15类，排除5个negative)

| 类别 | mAP | mAP@50 | mAP@75 | 域 |
|------|-----|--------|--------|-----|
| Serous effusion-Breast cancer | 63.1% | - | - | 浆膜腔 |
| dysbacteriosis_herpes_act | 57.0% | - | - | 宫颈 |
| Thyroid gland-Papillary cancer | 53.8% | - | - | 甲状腺 |
| agc_adenocarcinoma_em | 43.7% | - | - | 宫颈 |
| ascus | 33.8% | - | - | 宫颈 |
| lsil | 31.5% | - | - | 宫颈 |
| Thyroid gland-Suspicious for Malignancy | 27.6% | - | - | 甲状腺 |
| vaginalis | 22.2% | - | - | 宫颈 |
| ec | 19.1% | - | - | 宫颈 |
| asch | 17.4% | - | - | 宫颈 |
| respiratory tract-Diseased cells | 6.7% | - | - | 呼吸道 |
| Urine-SHGUC | 6.3% | - | - | 尿液 |
| Serous effusion-Diseased cells | 5.2% | - | - | 浆膜腔 |
| respiratory tract-adenocarcinoma | 2.0% | - | - | 呼吸道 |
| Urine-AUC | 1.1% | - | - | 尿液 |

### Novel 各类别 AP (11类，零样本)

| 类别 | mAP | mAP@50 | mAP@75 | 域 |
|------|-----|--------|--------|-----|
| Urine-HGUC | 8.0% | - | - | 尿液 |
| Thyroid gland-Suspicious papillary cancer | 5.9% | - | - | 甲状腺 |
| hsil_scc_omn | 4.5% | - | - | 宫颈 |
| Thyroid gland-NS | 2.4% | - | - | 甲状腺 |
| Serous effusion-adenocarcinoma | 1.5% | - | - | 浆膜腔 |
| respiratory tract-Squamous cell cinoma | 0.7% | - | - | 呼吸道 |
| respiratory tract-Small cell carcinoma | 0.1% | - | - | 呼吸道 |
| monilia | 0.0% | - | - | 宫颈 |
| Serous effusion-Ovarian cancer | 0.0% | - | - | 浆膜腔 |
| Thyroid gland-AUC | 0.0% | - | - | 甲状腺 |
| Thyroid gland-Malignant tumour | 0.0% | - | - | 甲状腺 |

---

## 实验 3: V3 BiomedCLIP 层次化 (冻结) [2080_02]

### 配置信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical/` |
| Checkpoint | `best_coco_bbox_mAP_epoch_48.pth` |
| 总 Epochs | 100 |
| 最佳 Epoch | 48 |

### 模型配置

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

### 文本输入

**类型**: 4属性层次化描述

每个类别包含4个详细的医学属性描述:
- **morphology**: 细胞形态学特征
- **nuclear**: 细胞核特征
- **cytoplasm**: 细胞质特征
- **key_features**: 诊断关键特征

```json
[
  "ascus-morphology: Atypical squamous cells appear singly or in small clusters...",
  "ascus-nuclear: Nuclei are enlarged 2-3× the area of a normal intermediate cell...",
  "ascus-cytoplasm: Cytoplasm is abundant and mature. N/C ratio is slightly increased...",
  "ascus-key_features: Diagnostic—nuclear changes exceed those of reactive processes..."
]
```

### 层次化融合架构

```
输入: text[batch][num_classes][4 attributes]
      ↓
BiomedCLIP 编码 (冻结): [B×C×4, 512]
      ↓
添加属性类型嵌入 (可学习): attr_type_embed[4, 512]
      ↓
交叉注意力融合 (可学习):
  - Query: fusion_query [1, 512]
  - Key/Value: 4个属性嵌入
      ↓
残差连接: α × cross_attn + (1-α) × mean(attrs)
      ↓
输出: txt_feats[B, C, 512]
```

### 冻结/训练状态

| 模块 | 状态 | 参数量 |
|------|------|--------|
| YOLOv8 Backbone (图像) | 训练 | ~25M |
| BiomedCLIP 文本编码器 | **冻结** | ~150M |
| 属性类型嵌入 (attr_type_embed) | 训练 | 2K |
| 融合查询 (fusion_query) | 训练 | 512 |
| 交叉注意力 (cross_attn) | 训练 | ~2.6M |
| 输出投影 (output_proj) | 训练 | ~1M |
| YOLOWorldDualPAFPN (Neck) | 训练 | ~15M |
| YOLOWorldHead | 训练 | ~5M |

**新增可训练参数**: ~3.6M (融合层)

### 训练参数

| 参数 | 值 |
|------|-----|
| Base LR | 5e-5 |
| Batch Size | 4 × 8 GPU = 32 |
| 梯度累积 | 4 (有效 batch = 128) |
| 优化器 | AdamW |

### 总体结果

| 评估集 | mAP | mAP@50 | mAP@75 |
|--------|-----|--------|--------|
| **Base** (排除 negative) | 28.3% | 41.2% | 32.5% |
| **Novel** (零样本) | **7.2%** | 8.9% | 8.2% |

### Base 各类别 AP (15类，排除5个negative)

| 类别 | mAP | mAP@50 | mAP@75 | 域 |
|------|-----|--------|--------|-----|
| Serous effusion-Breast cancer | 60.1% | - | - | 浆膜腔 |
| dysbacteriosis_herpes_act | 54.9% | - | - | 宫颈 |
| Thyroid gland-Suspicious for Malignancy | 50.7% | - | - | 甲状腺 |
| Thyroid gland-Papillary cancer | 49.4% | - | - | 甲状腺 |
| agc_adenocarcinoma_em | 41.9% | - | - | 宫颈 |
| ascus | 29.0% | - | - | 宫颈 |
| respiratory tract-Diseased cells | 26.6% | - | - | 呼吸道 |
| lsil | 26.3% | - | - | 宫颈 |
| vaginalis | 22.0% | - | - | 宫颈 |
| Urine-SHGUC | 20.3% | - | - | 尿液 |
| ec | 13.0% | - | - | 宫颈 |
| asch | 12.7% | - | - | 宫颈 |
| respiratory tract-adenocarcinoma | 8.0% | - | - | 呼吸道 |
| Urine-AUC | 6.6% | - | - | 尿液 |
| Serous effusion-Diseased cells | 2.9% | - | - | 浆膜腔 |

### Novel 各类别 AP (11类，零样本)

| 类别 | mAP | mAP@50 | mAP@75 | 域 | 备注 |
|------|-----|--------|--------|-----|------|
| **Urine-HGUC** | **46.3%** | - | - | 尿液 | 与Urine-SHGUC相似 |
| Serous effusion-adenocarcinoma | 13.1% | - | - | 浆膜腔 | |
| Serous effusion-Ovarian cancer | 11.0% | - | - | 浆膜腔 | |
| hsil_scc_omn | 6.3% | - | - | 宫颈 | |
| Thyroid gland-Suspicious papillary cancer | 1.4% | - | - | 甲状腺 | |
| Thyroid gland-Malignant tumour | 0.5% | - | - | 甲状腺 | |
| respiratory tract-Small cell carcinoma | 0.5% | - | - | 呼吸道 | |
| respiratory tract-Squamous cell cinoma | 0.1% | - | - | 呼吸道 | |
| monilia | 0.0% | - | - | 宫颈 | |
| Thyroid gland-AUC | 0.0% | - | - | 甲状腺 | |
| Thyroid gland-NS | 0.0% | - | - | 甲状腺 | |

---

## 实验 4: V3 BiomedCLIP 层次化 (训练) [2080_05]

### 配置信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text/` |
| Checkpoint | `best_coco_bbox_mAP_epoch_16.pth` |
| 总 Epochs | 80 |
| 最佳 Epoch | 16 |

### 模型配置

```python
text_model=dict(
    type='HierarchicalBiomedCLIPLanguageBackbone',
    model_name='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
    frozen_modules=[],       # BiomedCLIP 参与训练
    freeze_fusion=False,     # 融合层也训练
    num_attr_types=4,
    embed_dim=512,
    num_heads=8,
    dropout=0.1,
    residual_alpha=0.3,
)

# 优化器配置
paramwise_cfg=dict(
    custom_keys={
        'backbone.text_model.model': dict(lr_mult=0.1),  # BiomedCLIP 0.1x 学习率
        'backbone.text_model.attr_type_embed': dict(lr_mult=1.0),
        'backbone.text_model.cross_attn': dict(lr_mult=1.0),
        ...
    })
```

### 文本输入

**类型**: 4属性层次化描述 (同实验3)

### 冻结/训练状态

| 模块 | 状态 | 学习率倍数 |
|------|------|-----------|
| YOLOv8 Backbone (图像) | 训练 | 1x |
| BiomedCLIP 文本编码器 | **训练** | **0.1x** |
| 融合层 (Cross-Attention等) | 训练 | 1x |
| YOLOWorldDualPAFPN (Neck) | 训练 | 1x |
| YOLOWorldHead | 训练 | 1x |

### 训练参数

| 参数 | 值 |
|------|-----|
| Base LR | 5e-5 |
| Batch Size | 4 × 8 GPU = 32 |
| 梯度累积 | 4 (有效 batch = 128) |
| 优化器 | AdamW |

### 总体结果

| 评估集 | mAP | mAP@50 | mAP@75 |
|--------|-----|--------|--------|
| **Base** (排除 negative) | 28.2% | 41.1% | 32.5% |
| **Novel** (零样本) | 5.6% | 7.7% | 6.5% |

### Base 各类别 AP (15类，排除5个negative)

| 类别 | mAP | mAP@50 | mAP@75 | 域 |
|------|-----|--------|--------|-----|
| Serous effusion-Breast cancer | 70.5% | - | - | 浆膜腔 |
| Thyroid gland-Papillary cancer | 53.7% | - | - | 甲状腺 |
| Thyroid gland-Suspicious for Malignancy | 53.1% | - | - | 甲状腺 |
| dysbacteriosis_herpes_act | 52.6% | - | - | 宫颈 |
| agc_adenocarcinoma_em | 40.1% | - | - | 宫颈 |
| ascus | 27.5% | - | - | 宫颈 |
| lsil | 23.8% | - | - | 宫颈 |
| Urine-SHGUC | 22.8% | - | - | 尿液 |
| respiratory tract-Diseased cells | 22.6% | - | - | 呼吸道 |
| vaginalis | 18.0% | - | - | 宫颈 |
| asch | 14.7% | - | - | 宫颈 |
| ec | 12.9% | - | - | 宫颈 |
| Serous effusion-Diseased cells | 5.7% | - | - | 浆膜腔 |
| Urine-AUC | 4.9% | - | - | 尿液 |
| respiratory tract-adenocarcinoma | 0.6% | - | - | 呼吸道 |

### Novel 各类别 AP (11类，零样本)

| 类别 | mAP | mAP@50 | mAP@75 | 域 | 备注 |
|------|-----|--------|--------|-----|------|
| **Urine-HGUC** | **41.0%** | - | - | 尿液 | 与Urine-SHGUC相似 |
| hsil_scc_omn | 9.5% | - | - | 宫颈 | |
| Thyroid gland-Suspicious papillary cancer | 5.9% | - | - | 甲状腺 | |
| Thyroid gland-NS | 2.4% | - | - | 甲状腺 | |
| Serous effusion-adenocarcinoma | 1.5% | - | - | 浆膜腔 | |
| respiratory tract-Squamous cell cinoma | 0.7% | - | - | 呼吸道 | |
| respiratory tract-Small cell carcinoma | 0.1% | - | - | 呼吸道 | |
| monilia | 0.0% | - | - | 宫颈 | |
| Serous effusion-Ovarian cancer | 0.0% | - | - | 浆膜腔 | |
| Thyroid gland-AUC | 0.0% | - | - | 甲状腺 | |
| Thyroid gland-Malignant tumour | 0.0% | - | - | 甲状腺 | |

### 训练曲线观察

- **快速收敛**: Epoch 1-16 mAP 从 9.5% → 28.2%
- **早期达峰**: Epoch 16 即为最佳，后续无法突破
- **原因**: 小数据集 (~70k图像) 训练大模型容易过拟合

---

## 关键对比分析

### 1. 文本编码器对比

| 文本编码器 | 文本格式 | 冻结状态 | Base mAP | Novel mAP |
|-----------|----------|---------|----------|-----------|
| OpenAI CLIP | 单类名 | 冻结 | **34.2%** | 3.7% |
| BiomedCLIP | 单类名 | 冻结 | 33.0% | 2.2% |
| BiomedCLIP 层次化 | 4属性 | 冻结 | 28.3% | **7.2%** |
| BiomedCLIP 层次化 | 4属性 | 训练(0.1x) | 28.2% | 5.6% |

**发现**:
- **Base 最佳**: OpenAI CLIP + 单类名 (34.2%)
- **Novel 最佳**: BiomedCLIP 层次化 + 冻结 (7.2%)
- 层次化描述牺牲 Base 性能，但大幅提升零样本泛化

### 2. 冻结 vs 训练文本编码器

| 设置 | Base mAP | Novel mAP | 最佳 Epoch | 备注 |
|------|----------|-----------|-----------|------|
| BiomedCLIP 冻结 + 类名 | **33.0%** | 2.2% | 65 | 稳定训练 |
| BiomedCLIP 层次化 冻结 | 28.3% | **7.2%** | 48 | 较稳定 |
| BiomedCLIP 层次化 训练 | 28.2% | 5.6% | 16 | 早期过拟合 |

**结论**: 小数据集上冻结文本编码器更稳定

### 3. Novel 类别泛化能力

| 类别 | V3 CLIP | BiomedCLIP | 层次化(冻结) | 层次化(训练) |
|------|---------|------------|-------------|-------------|
| Urine-HGUC | 26.4% | 8.0% | **46.3%** | 41.0% |
| hsil_scc_omn | 3.4% | 4.5% | 6.3% | **9.5%** |
| Thyroid-Suspicious papillary | 7.3% | **5.9%** | 1.4% | 5.9% |
| Serous-adenocarcinoma | 0.0% | 1.5% | **13.1%** | 1.5% |
| Serous-Ovarian cancer | 1.0% | 0.0% | **11.0%** | 0.0% |

**分析**:
- **Urine-HGUC**: 层次化冻结最佳 (46.3%)，与训练集 Urine-SHGUC 语义相近
- **浆膜腔癌症**: 层次化冻结显著提升 (0→13.1%, 0→11.0%)
- **训练文本编码器反而降低泛化**: 过拟合导致 Novel 性能下降

---

## 文件路径汇总

### 训练配置 (`configs/ours/`)

| 实验 | 配置文件 | 环境 |
|------|---------|------|
| V3 CLIP | `yolo_world_l_tct_ngc_v3_base.py` | 2080_02 |
| V3 BiomedCLIP | `yolo_world_l_tct_ngc_v3_biomedclip.py` | 2080_05 |
| V3 BiomedCLIP 层次化 (冻结) | `yolo_world_l_tct_ngc_v3_biomedclip_hierarchical.py` | 2080_02 |
| V3 BiomedCLIP 层次化 (训练) | `yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text.py` | 2080_05 |
| V3 CLIP 层次化 + 排序损失 | `yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking.py` | 2080_02 |

### 评估配置 (`configs/eval/`)

| 实验 | Base 评估 | Novel 评估 |
|------|----------|-----------|
| V3 CLIP | `yolo_world_l_tct_ngc_v3_base_eval.py` | `yolo_world_l_tct_ngc_v3_novel_eval.py` |
| V3 BiomedCLIP | `yolo_world_l_tct_ngc_v3_biomedclip_base_eval.py` | `yolo_world_l_tct_ngc_v3_biomedclip_novel_eval.py` |
| V3 BiomedCLIP 层次化 (冻结) | `yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_base_eval.py` | `yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_novel_eval.py` |
| V3 BiomedCLIP 层次化 (训练) | `yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text_base_eval.py` | `yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text_novel_eval.py` |
| V3 CLIP 层次化 + 排序损失 | `yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking_base_eval.py` | `yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking_novel_eval.py` |

### Checkpoint

| 实验 | Checkpoint | 环境 |
|------|-----------|------|
| V3 CLIP | `work_dirs/yolo_world_l_tct_ngc_v3_base/best_coco_bbox_mAP_epoch_56.pth` | 2080_02 |
| V3 BiomedCLIP | `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_classname/best_coco_bbox_mAP_epoch_65.pth` | 2080_05 |
| V3 BiomedCLIP 层次化 (冻结) | `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical/best_coco_bbox_mAP_epoch_48.pth` | 2080_02 |
| V3 BiomedCLIP 层次化 (训练) | `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text/best_coco_bbox_mAP_epoch_16.pth` | 2080_05 |
| V3 CLIP 层次化 + 排序损失 | `work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking/best_coco_bbox_mAP_epoch_29.pth` | 2080_02 |

---

## 运行命令

### 训练
```bash
# V3 CLIP
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_base.py 8 --amp

# V3 BiomedCLIP
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_biomedclip.py 8 --amp

# V3 BiomedCLIP 层次化 (冻结)
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical.py 8 --amp

# V3 BiomedCLIP 层次化 (训练)
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text.py 8 --amp

# V3 CLIP 层次化 + 排序损失
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking.py 8 --amp
```

### 评估
```bash
# V3 BiomedCLIP 层次化 (冻结) Base 评估
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical/best_coco_bbox_mAP_epoch_48.pth 8

# V3 BiomedCLIP 层次化 (冻结) Novel 评估
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical/best_coco_bbox_mAP_epoch_48.pth 8
```

---

*文档创建时间: 2026-01-13*
*最后更新时间: 2026-01-17*
