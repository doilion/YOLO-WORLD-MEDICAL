# TCT_NGC V3 CLIP 层次化 V4 + Adapter 微调 实验总结

> **运行环境**: 2080_05 (8× RTX 2080 Ti 11GB)
>
> **评估日期**: 2026-02-01
>
> **相关文档**:
> - `docs/TCT_NGC_Experiments_Summary.md` - 全部实验的综合对比
> - `docs/V3_CLIP_HIERARCHICAL_RANKING_EXPERIMENT.md` - CLIP 层次化 + 排序损失实验
> - `docs/HIERARCHICAL_V4_TEXT_OPTIMIZATION.md` - V4 文本格式设计

## 概述

本实验在 TCT_NGC V3 数据集上测试 **OpenAI CLIP (冻结) + Adapter 参数高效微调 + 层次化融合层 + V4 文本格式** 的组合效果。

**核心创新点**:
1. **Adapter 微调**: 在 CLIP Transformer 最后 2 层注入轻量 Adapter 模块，仅训练 ~4.3% 参数实现领域适配
2. **V4 文本格式**: 优化后的 4 属性层次化描述 (morphology, nuclear, cytoplasm, key_features)
3. **参数高效**: CLIP 主体冻结，通过 Adapter (~130K) + 融合层 (~2.6M) 共 ~2.7M 可训练参数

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
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_clip_hierarchical_v4_adapter.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_v4_adapter/` |
| 最佳权重 | `best_coco_bbox_mAP_epoch_19.pth` |
| 总 Epochs | 70 |
| 最佳 Epoch | 19 |

---

## 模型配置

### 文本编码器

```python
text_model=dict(
    type='HierarchicalCLIPAdapterLanguageBackbone',
    model_name='openai/clip-vit-base-patch32',
    frozen_modules=['all'],  # CLIP 主体冻结
    num_attr_types=4,        # morphology, nuclear, cytoplasm, key_features
    embed_dim=512,
    num_heads=8,
    dropout=0.1,
    residual_alpha=0.3,
    freeze_fusion=False,     # 融合层可学习
    use_adapter=True,        # 启用 Adapter
    adapter_config=dict(
        target_layers=[-2, -1],   # 最后2层注入 Adapter
        bottleneck_dim=64,        # 512/8 瓶颈维度
        dropout=0.1,
        init_scale=1e-3,          # 小初始化确保稳定
        adapter_weight=0.2,       # Adapter 输出权重
    ),
)
```

### Adapter 架构

```
EnhancedAdapter (每层)
├── down_proj: Linear(512 → 64)
├── act: GELU
├── dropout: 0.1
├── up_proj: Linear(64 → 512)
└── scale: init 1e-3
```

**参数量估算**:
| 模块 | 参数量 |
|------|--------|
| Adapter (2层) | ~130K |
| 融合层 (Cross-Attention + output_proj) | ~2.6M |
| **总可训练参数** | **~2.7M / 63M (~4.3%)** |

### 文本输入

**类型**: V4 4属性层次化描述

**文本文件**: `data/text/tct_ngc_v3_hierarchical_v4_base_classes.json` / `..._novel_classes.json`

---

## 训练参数

| 参数 | 值 |
|------|-----|
| 总 Epochs | 70 |
| 最佳 Epoch | 19 |
| Base LR | 5e-5 |
| Batch Size | 8 × 8 GPU = 64 |
| 梯度累积 | 2 (有效 batch = 128) |
| 优化器 | AdamW |
| Weight Decay | 0.05 |
| 混合精度 | 是 (--amp) |
| Close Mosaic | 0 (不关闭) |

### 冻结/训练状态

| 模块 | 状态 | 学习率倍数 |
|------|------|-----------|
| YOLOv8 Backbone (图像) | 训练 | 1x |
| OpenAI CLIP (文本) | **冻结** | 0 |
| Adapter (最后2层) | 训练 | **5x** |
| 层次化融合模块 (Cross-Attention) | 训练 | **10x** |
| 属性类型嵌入 (attr_type_embed) | 训练 | **10x** |
| YOLOWorldDualPAFPN (Neck) | 训练 | 1x |
| YOLOWorldHead | 训练 | 1x |

### 优化器详细配置

```python
paramwise_cfg=dict(
    custom_keys={
        'backbone.text_model.model': dict(lr_mult=0),
        'backbone.text_model.attr_type_embed': dict(lr_mult=10.0),
        'backbone.text_model.cross_attn': dict(lr_mult=10.0),
        'backbone.text_model.fusion_query': dict(lr_mult=10.0, weight_decay=0.0),
        'backbone.text_model.output_proj': dict(lr_mult=10.0),
        'backbone.text_model.norm1': dict(lr_mult=10.0),
        'backbone.text_model.norm2': dict(lr_mult=10.0),
        'backbone.text_model.alpha': dict(lr_mult=10.0, weight_decay=0.0),
        'backbone.text_model.adapters': dict(lr_mult=5.0),
    })
```

---

## 评估结果总览

| 评估集 | mAP | mAP@50 | mAP@75 |
|--------|-----|--------|--------|
| **Base** (排除 negative, 15类) | **29.4%** | 42.8% | 33.8% |
| **Novel** (零样本, 11类) | **4.4%** | 5.6% | 4.9% |

---

## Base 评估详情 (15类，排除5个negative)

| 类别 | mAP | mAP@50 | 域 |
|------|-----|--------|-----|
| Serous effusion-Breast cancer | 0.681 | 0.845 | 浆膜腔 |
| dysbacteriosis_herpes_act | 0.541 | 0.746 | 宫颈 |
| Thyroid gland-Papillary cancer | 0.528 | 0.721 | 甲状腺 |
| Thyroid gland-Suspicious for Malignancy | 0.470 | 0.650 | 甲状腺 |
| agc_adenocarcinoma_em | 0.398 | 0.615 | 宫颈 |
| lsil | 0.280 | 0.472 | 宫颈 |
| respiratory tract-Diseased cells | 0.281 | 0.383 | 呼吸道 |
| Serous effusion-Diseased cells | 0.244 | 0.339 | 浆膜腔 |
| ascus | 0.233 | 0.381 | 宫颈 |
| vaginalis | 0.216 | 0.442 | 宫颈 |
| Urine-SHGUC | 0.210 | 0.274 | 尿液 |
| ec | 0.155 | 0.255 | 宫颈 |
| asch | 0.125 | 0.229 | 宫颈 |
| Urine-AUC | 0.036 | 0.048 | 尿液 |
| respiratory tract-adenocarcinoma | 0.012 | 0.016 | 呼吸道 |

---

## Novel 评估详情 (11类，零样本)

| 类别 | mAP | mAP@50 | 域 |
|------|-----|--------|-----|
| Urine-HGUC | 0.318 | 0.398 | 尿液 |
| respiratory tract-Small cell carcinoma | 0.088 | 0.108 | 呼吸道 |
| hsil_scc_omn | 0.030 | 0.052 | 宫颈 |
| Thyroid gland-Suspicious papillary cancer | 0.021 | 0.032 | 甲状腺 |
| Serous effusion-adenocarcinoma | 0.011 | 0.012 | 浆膜腔 |
| Serous effusion-Ovarian cancer | 0.006 | 0.007 | 浆膜腔 |
| Thyroid gland-Malignant tumour | 0.003 | 0.005 | 甲状腺 |
| respiratory tract-Squamous cell cinoma | 0.001 | 0.001 | 呼吸道 |
| monilia | 0.000 | 0.000 | 宫颈 |
| Thyroid gland-AUC | 0.000 | 0.000 | 甲状腺 |
| Thyroid gland-NS | 0.000 | 0.000 | 甲状腺 |

---

## 与其他实验对比

| # | 实验 | 文本编码器 | 文本格式 | Best Epoch | Base mAP | Novel mAP |
|---|------|-----------|----------|------------|----------|-----------|
| 1 | V3 CLIP | OpenAI CLIP (冻结) | 单类名 | 56 | **34.2%** | 3.7% |
| 2 | V3 BiomedCLIP | BiomedCLIP (冻结) | 单类名 | 65 | 33.0% | 2.2% |
| 3 | V3 BiomedCLIP 层次化 (冻结) | BiomedCLIP (冻结) + 融合层 | 4属性 | 48 | 28.3% | 7.2% |
| 4 | V3 BiomedCLIP 层次化 (训练) | BiomedCLIP (训练0.1x) + 融合层 | 4属性 | 16 | 28.2% | 5.6% |
| 5 | V3 CLIP 层次化 + 排序损失 | OpenAI CLIP (冻结) + 融合层 | 4属性 | 29 | 26.4% | 2.0% |
| 6 | V3 BiomedCLIP 层次化 V2 (TBS) | BiomedCLIP (冻结) + 融合层 | 4属性 V2 | 36 | 29.0% | **9.8%** |
| **7** | **V3 CLIP 层次化 V4 + Adapter** | **OpenAI CLIP (冻结) + Adapter + 融合层** | **4属性 V4** | **19** | **29.4%** | **4.4%** |

---

## 分析与观察

### 1. Base 性能

Base mAP 29.4%，与 BiomedCLIP 层次化 V2 (29.0%) 接近，但低于 CLIP 基线 (34.2%)。

- Adapter 微调并未显著提升 Base 性能
- 层次化编码引入的复杂度仍然对 Base 类别检测有一定负面影响

### 2. Novel 零样本泛化

Novel mAP 4.4%，处于中等水平:
- 高于: CLIP 排序损失 (2.0%), BiomedCLIP 类名 (2.2%), CLIP 类名 (3.7%)
- 低于: BiomedCLIP 层次化训练 (5.6%), BiomedCLIP 层次化冻结 (7.2%), BiomedCLIP V2 TBS (9.8%)

**Urine-HGUC 是唯一亮点** (31.8% mAP)，其余类别均低于 9%。

### 3. Adapter 的效果

与同为 CLIP 的实验 5 (排序损失, Base 26.4% / Novel 2.0%) 相比:
- Base 提升: 26.4% → 29.4% (+3.0%)
- Novel 提升: 2.0% → 4.4% (+2.4%)

Adapter 确实带来了改善，但幅度有限。

### 4. 早期过拟合

最佳 Epoch 仅为 19 (70 epoch 中)，说明模型很早就开始过拟合。可能原因:
- Adapter 引入的额外可训练参数加速了对训练集的拟合
- 5x 学习率倍数对 Adapter 来说可能偏高
- batch_size=8 (vs 其他实验的 4) 可能影响收敛行为

### 5. CLIP vs BiomedCLIP

在层次化设置下，BiomedCLIP 的医学领域知识对零样本泛化更为关键:
- BiomedCLIP 层次化冻结 Novel 7.2% vs CLIP + Adapter Novel 4.4%
- 即使加上 Adapter 微调，通用 CLIP 仍不及冻结的 BiomedCLIP

### 6. 关键发现

| 发现 | 描述 |
|------|------|
| Adapter 有正向效果 | 相比无 Adapter 的 CLIP 层次化 (实验5)，Base 和 Novel 均有提升 |
| 领域知识更重要 | BiomedCLIP 的医学预训练比 Adapter 微调更有效 |
| V4 文本格式中性 | V4 文本在 CLIP 上未展现明显优势 |
| 早期过拟合 | Epoch 19 即达峰，后续 51 个 epoch 未能超越 |

---

## 评估命令

### Base 评估

```bash
./tools/dist_test.sh \
    configs/eval/yolo_world_l_tct_ngc_v3_clip_hierarchical_v4_adapter_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_v4_adapter/best_coco_bbox_mAP_epoch_19.pth \
    8
```

### Novel 评估

```bash
./tools/dist_test.sh \
    configs/eval/yolo_world_l_tct_ngc_v3_clip_hierarchical_v4_adapter_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_v4_adapter/best_coco_bbox_mAP_epoch_19.pth \
    8
```

---

## 训练命令

```bash
./tools/dist_train.sh \
    configs/ours/yolo_world_l_tct_ngc_v3_clip_hierarchical_v4_adapter.py \
    8 --amp
```

---

## 文件位置

### 配置文件

```
configs/
├── ours/
│   └── yolo_world_l_tct_ngc_v3_clip_hierarchical_v4_adapter.py    # 训练配置
└── eval/
    ├── yolo_world_l_tct_ngc_v3_clip_hierarchical_v4_adapter_base_eval.py   # Base评估
    └── yolo_world_l_tct_ngc_v3_clip_hierarchical_v4_adapter_novel_eval.py  # Novel评估

data/text/
├── tct_ngc_v3_hierarchical_v4_base_classes.json   # V4 层次化描述 (Base)
└── tct_ngc_v3_hierarchical_v4_novel_classes.json  # V4 层次化描述 (Novel)

work_dirs/
└── yolo_world_l_tct_ngc_v3_clip_hierarchical_v4_adapter/
    └── best_coco_bbox_mAP_epoch_19.pth            # 最佳权重
```

### 关键代码

```
yolo_world/models/backbones/
└── mm_backbone.py    # HierarchicalCLIPAdapterLanguageBackbone 实现
```

---

## 总结

本实验探索了在 OpenAI CLIP 基础上通过 Adapter 参数高效微调实现医学领域适配的效果。

1. **Base 性能**: 29.4% mAP，与 BiomedCLIP 层次化 V2 持平
2. **Novel 零样本**: 4.4% mAP，优于 CLIP 基线 (3.7%) 但远低于 BiomedCLIP 层次化 (7.2-9.8%)
3. **过拟合**: Epoch 19 即达峰，训练效率低

**结论**: Adapter 微调对 CLIP 有一定改善，但无法弥补通用 CLIP 与医学专用 BiomedCLIP 之间的领域知识差距。未来应优先探索 BiomedCLIP + Adapter 的组合，或增大 Adapter 容量。

---

*文档创建时间: 2026-02-01*
*运行环境: 2080_05*
