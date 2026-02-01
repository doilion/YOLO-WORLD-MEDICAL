# TCT_NGC V3 CLIP 层次化 V2 实验总结

> **运行环境**: 2080_03 (8× RTX 2080 Ti 11GB)
>
> **实验时间**: 2026-01-27 ~ 2026-01-29
>
> **相关文档**:
> - `docs/TCT_NGC_Experiments_Summary.md` - 全部实验的综合对比
> - `docs/V3_BIOMEDCLIP_EXPERIMENTS.md` - BiomedCLIP 系列实验

## 概述

本实验使用 **OpenAI CLIP 文本编码器** 配合 **V2 层次化医学描述**（优化后的 TBS 知识库）进行训练。V2 版本的文本描述在 V1 基础上进行了优化，采用 `domain_class前缀 + 全称缩写 + TBS标准描述` 的格式。

## 实验动机

| 对比项 | V1 层次化 | V2 层次化 |
|--------|----------|----------|
| 类名前缀 | 无 | domain_class 前缀 (如 `cervical_`, `thyroid_`) |
| 缩写处理 | 仅缩写 | 全称 + 缩写 |
| TBS 描述 | 基础版本 | 优化后的 TBS 标准描述 |
| 属性数量 | 4 个 | 4 个 (morphology, nuclear, cytoplasm, key_features) |

本实验验证 CLIP（而非 BiomedCLIP）配合优化后的层次化描述是否能提升 Novel 类别的零样本检测能力。

---

## 配置信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2/` |
| 最佳权重 | `best_coco_bbox_mAP_epoch_35.pth` |

### 文本编码器设置

```python
text_model=dict(
    type='HierarchicalCLIPLanguageBackbone',
    model_name='openai/clip-vit-base-patch32',
    frozen_modules=['all'],  # CLIP 完全冻结
    num_attr_types=4,        # morphology, nuclear, cytoplasm, key_features
    embed_dim=512,
    num_heads=8,
    dropout=0.1,
    residual_alpha=0.3,      # 初始残差权重
    freeze_fusion=False,     # 融合层可学习
)
```

### 文本输入格式

**类型**: V2 层次化医学描述 (4属性: morphology, nuclear, cytoplasm, key_features)

**文件**: `data/text/tct_ngc_v3_hierarchical_v2_base_classes.json`

**Base 类别示例** (ascus):
```json
{
    "name": "cervical_ascus",
    "morphology": "atypical squamous cells of undetermined significance with enlarged cells and irregular borders",
    "nuclear": "nuclear enlargement 2.5-3x normal with mild hyperchromasia",
    "cytoplasm": "cytoplasmic changes may be present with perinuclear halo",
    "key_features": "koilocytotic-like changes or reactive changes, borderline between NILM and LSIL"
}
```

**Novel 类别示例** (Urine-HGUC):
```json
{
    "name": "urine_high_grade_urothelial_carcinoma",
    "morphology": "severely atypical urothelial cells with high nuclear-to-cytoplasmic ratio",
    "nuclear": "markedly enlarged nuclei with coarse chromatin and irregular nuclear membranes",
    "cytoplasm": "scant cytoplasm with dense basophilic staining",
    "key_features": "definitive features of high-grade urothelial carcinoma, Paris Category V"
}
```

### 训练参数

| 参数 | 值 |
|------|-----|
| 总 Epochs | 70 |
| 最佳 Epoch | 35 |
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
| CLIP (文本基座) | **冻结** | 0 |
| 层次化融合层 | 训练 | **10x** |
| YOLOWorldDualPAFPN (Neck) | 训练 | 1x |
| YOLOWorldHead | 训练 | 1x |

**融合层组件** (高学习率 10x):
- `attr_type_embed`: 属性类型嵌入
- `cross_attn`: 跨属性注意力
- `fusion_query`: 融合查询向量
- `output_proj`: 输出投影
- `norm1`, `norm2`: 层归一化
- `alpha`: 残差权重

---

## 结果

### 总体性能

| 评估集 | mAP | mAP_50 | Best Epoch |
|--------|-----|--------|------------|
| **Base** (排除 negative) | **28.5%** | - | 35 |
| **Novel** (零样本) | **6.1%** | - | - |

### Novel 各类别详细表现 (11类，零样本)

| 类别 | mAP | mAP_50 | 域 | 备注 |
|------|-----|--------|-----|------|
| **Urine-HGUC** | **47.2%** | 57.6% | 尿液 | 与 Base 中 Urine-SHGUC 语义相近 |
| Thyroid gland-Malignant tumour | 10.1% | 12.4% | 甲状腺 | |
| hsil_scc_omn | 6.6% | 12.2% | 宫颈 | |
| monilia | 0.0% | 0.0% | 宫颈 | |
| Serous effusion-Ovarian cancer | 0.0% | 0.0% | 浆膜腔 | |
| Serous effusion-adenocarcinoma | 0.0% | 0.0% | 浆膜腔 | |
| Thyroid gland-Suspicious papillary cancer | 0.0% | 0.0% | 甲状腺 | |
| Thyroid gland-AUC | 0.0% | 0.0% | 甲状腺 | |
| Thyroid gland-NS | 0.0% | 0.0% | 甲状腺 | |
| respiratory tract-Squamous cell cinoma | 0.0% | 0.0% | 呼吸道 | |
| respiratory tract-Small cell carcinoma | 0.0% | 0.0% | 呼吸道 | |

---

## 与其他实验对比

| 实验 | 文本编码器 | 文本格式 | Best Epoch | Base mAP | Novel mAP | 服务器 |
|------|-----------|----------|------------|----------|-----------|--------|
| V3 CLIP 基线 | OpenAI CLIP (冻结) | 类名 | 56/100 | **34.2%** | 3.7% | 2080_02 |
| V3 BiomedCLIP | BiomedCLIP (冻结) | 类名 | 65/100 | 33.0% | 2.2% | 2080_05 |
| V3 BiomedCLIP 层次化 | BiomedCLIP (冻结) | 4属性 V1 | 48/100 | 28.3% | **7.2%** | 2080_02 |
| V3 BiomedCLIP Expanded | BiomedCLIP (冻结) | Expanded | 37/100 | 31.1% | 6.0% | 2080_03 |
| **V3 CLIP 层次化 V2** | OpenAI CLIP (冻结) | 4属性 V2 | 35/70 | 28.5% | 6.1% | **2080_03** |

### 关键发现

1. **Base 性能**: CLIP 层次化 V2 (28.5%) 与 BiomedCLIP 层次化 (28.3%) 相当
   - 层次化描述对 Base 性能有一定负面影响
   - CLIP 和 BiomedCLIP 在层次化编码下表现相似

2. **Novel 性能**: CLIP 层次化 V2 (6.1%) 与 BiomedCLIP Expanded (6.0%) 相当
   - 优于 CLIP 类名 (3.7%) 和 BiomedCLIP 类名 (2.2%)
   - 略低于 BiomedCLIP 层次化 V1 (7.2%)

3. **训练效率**: 最佳 epoch 在 35/70
   - 70 epoch 配置足够，无需 100 epoch
   - 模型在中期达到最佳，后期没有显著改善

4. **Urine-HGUC 特殊现象**:
   - CLIP 层次化 V2: 47.2%
   - BiomedCLIP Expanded: 58.8%
   - BiomedCLIP 层次化: 50.4%
   - 该类别跨所有实验表现都很好，因为与 Base 类别 Urine-SHGUC 语义高度相似

5. **CLIP vs BiomedCLIP**:
   - 简单类名: CLIP (34.2%) > BiomedCLIP (33.0%)
   - 层次化: BiomedCLIP (7.2%) > CLIP V2 (6.1%)
   - CLIP 对简单文本更友好，BiomedCLIP 对医学长文本更有优势

---

## 训练曲线观察

- **Epoch 1-35**: mAP 稳步上升
- **Epoch 35**: 达到最佳 Base mAP (28.5%)
- **Epoch 36-70**: mAP 波动但未能超越最佳

---

## 训练命令

```bash
# 训练
./tools/dist_train.sh \
    configs/ours/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2.py \
    8 --amp

# Base 评估
./tools/dist_test.sh \
    configs/eval/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2/best_coco_bbox_mAP_epoch_35.pth \
    8

# Novel 评估
./tools/dist_test.sh \
    configs/eval/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2/best_coco_bbox_mAP_epoch_35.pth \
    8
```

---

## 文件结构

```
configs/
├── ours/
│   └── yolo_world_l_tct_ngc_v3_clip_hierarchical_v2.py          # 训练配置
├── eval/
│   ├── yolo_world_l_tct_ngc_v3_clip_hierarchical_v2_base_eval.py   # Base 评估
│   └── yolo_world_l_tct_ngc_v3_clip_hierarchical_v2_novel_eval.py  # Novel 评估

data/text/
├── tct_ngc_v3_hierarchical_v2_base_classes.json    # V2 层次化 Base 类别描述
└── tct_ngc_v3_hierarchical_v2_novel_classes.json   # V2 层次化 Novel 类别描述

work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_v2/
├── best_coco_bbox_mAP_epoch_35.pth          # 最佳权重
└── *.log                                     # 训练日志
```

---

## 结论

CLIP + 层次化 V2 实验结果表明：

1. **OpenAI CLIP 配合层次化描述的效果有限**
   - Base 性能 (28.5%) 明显低于简单类名 (34.2%)
   - Novel 性能 (6.1%) 有所提升，但不如 BiomedCLIP 层次化 (7.2%)

2. **V2 TBS 知识库的改进效果不显著**
   - CLIP 层次化 V2 (6.1%) vs BiomedCLIP 层次化 V1 (7.2%)
   - 说明文本编码器本身的医学领域适配性更重要

3. **推荐方案**:
   - **最佳 Base 性能**: OpenAI CLIP + 简单类名 (34.2%)
   - **最佳 Novel 泛化**: BiomedCLIP + 层次化 V1 (7.2%)
   - **平衡方案**: BiomedCLIP + Expanded (31.1% / 6.0%)

4. **训练配置优化**:
   - 70 epoch 足够，最佳模型通常在 35-50 epoch 出现
   - `max_epochs=70` + `save_epoch_intervals=1` 是合理配置

---

*文档创建时间: 2026-01-29*
*运行环境: 2080_03*
