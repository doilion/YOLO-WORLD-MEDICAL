# 2080_05 服务器实验记录

> **服务器**: 2080_05 (8× RTX 2080 Ti 11GB)
>
> **数据集**: TCT_NGC V3 (可检测性驱动划分)
>
> **更新时间**: 2026-02-01

---

## 实验概览

| # | 实验名称 | 文本编码器 | 文本格式 | 训练时间 | Best Epoch | Base mAP | Novel mAP |
|---|---------|-----------|----------|----------|------------|----------|-----------|
| 2 | BiomedCLIP + 类名 | BiomedCLIP (冻结) | 类名 | 12-26 ~ 12-29 | 65/100 | 33.0% | 2.2% |
| 4 | BiomedCLIP 层次化 (训练) | BiomedCLIP (训练) | 4属性 | 12-30 ~ 01-02 | 16/80 | 28.2% | 5.6% |
| 5 | BiomedCLIP 层次化 + 排序损失 | BiomedCLIP (冻结) | 4属性 | 01-14 ~ 01-19 | 44/80 | 27.3% | 4.6% |
| 7 | CLIP 层次化 V4 + Adapter | OpenAI CLIP (冻结) + Adapter | 4属性 V4 | 01-29 ~ 01-31 | 19/70 | 29.4% | 4.4% |

---

## 实验 2: BiomedCLIP + 类名

### 基本信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_classname/` |
| 最佳权重 | `best_coco_bbox_mAP_epoch_65.pth` |
| 最终权重 | `epoch_100.pth` |
| 训练时间 | 2025-12-26 ~ 2025-12-29 07:55 |

### 实验设置

```python
text_model=dict(
    type='BiomedCLIPLanguageBackbone',
    model_name='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
    frozen_modules=['all'],  # 完全冻结
)
```

**文本格式**: 简单类名 (如 `ascus`, `lsil`, `Thyroid gland-Papillary cancer`)

### 训练参数

| 参数 | 值 |
|------|-----|
| 总 Epochs | 100 |
| 最佳 Epoch | 65 |
| Base LR | 5e-5 |
| Batch Size | 8 × 8 GPU = 64 |
| 梯度累积 | 2 |

### 结果

| 评估集 | mAP |
|--------|-----|
| Base (排除 negative) | **33.0%** |
| Novel (零样本) | **2.2%** |

### 详细文档

→ `docs/V3_BIOMEDCLIP_EXPERIMENTS.md`

---

## 实验 4: BiomedCLIP 层次化 (训练)

### 基本信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text/` |
| 最佳权重 | `best_coco_bbox_mAP_epoch_16.pth` |
| 最终权重 | `epoch_80.pth` (已删除，仅保留 best) |
| 训练时间 | 2025-12-30 ~ 2026-01-02 |

### 实验设置

```python
text_model=dict(
    type='HierarchicalBiomedCLIPLanguageBackbone',
    model_name='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
    frozen_modules=[],       # BiomedCLIP 参与训练
    num_attr_types=4,        # morphology, nuclear, cytoplasm, key_features
    embed_dim=512,
    num_heads=8,
    dropout=0.1,
    residual_alpha=0.3,
    freeze_fusion=False,
)
```

**文本格式**: 4属性层次化医学描述
- morphology: 细胞形态学
- nuclear: 细胞核特征
- cytoplasm: 细胞质特征
- key_features: 诊断关键特征

### 训练参数

| 参数 | 值 |
|------|-----|
| 总 Epochs | 80 |
| 最佳 Epoch | 16 |
| Base LR | 5e-5 |
| Batch Size | 4 × 8 GPU = 32 |
| 梯度累积 | 2 |

### 结果

| 评估集 | mAP |
|--------|-----|
| Base (排除 negative) | **28.2%** |
| Novel (零样本) | **5.6%** |

### 备注

训练 BiomedCLIP 导致过早过拟合，best epoch 仅为 16。后续实验改为冻结 BiomedCLIP。

---

## 实验 5: BiomedCLIP 层次化 + 排序损失

### 基本信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_ranking.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_ranking/` |
| 最佳权重 | `best_coco_bbox_mAP_epoch_44.pth` |
| 最终权重 | `epoch_80.pth` |
| 训练时间 | 2026-01-14 ~ 2026-01-19 07:12 |

### 实验设置

```python
text_model=dict(
    type='HierarchicalBiomedCLIPLanguageBackbone',
    frozen_modules=['all'],  # BiomedCLIP 完全冻结
    num_attr_types=4,
)

bbox_head=dict(
    type='YOLOWorldRankingHead',
    ranking_loss=dict(
        type='MedicalRankingLoss',
        severity_path='data/severity/tct_ngc_v3_severity.json',
        base_margin=0.1,
        margin_scale=0.05,
        loss_weight=0.1,
    ),
)
```

**特点**: 在层次化文本基础上添加医学语义排序损失，通过 TBS 分级约束特征空间

### 训练参数

| 参数 | 值 |
|------|-----|
| 总 Epochs | 80 |
| 最佳 Epoch | 44 |
| Base LR | 5e-5 |
| Batch Size | 4 × 8 GPU = 32 |
| 梯度累积 | 2 |
| 排序损失权重 | 0.1 |

### 结果

| 评估集 | mAP |
|--------|-----|
| Base (排除 negative) | **27.3%** |
| Novel (零样本) | **4.6%** |

### 详细文档

→ `docs/V3_BIOMEDCLIP_HIERARCHICAL_RANKING_EXPERIMENT.md`

### 备注

排序损失效果不佳，相比无排序损失的层次化实验 (#3):
- Base mAP: 27.3% vs 28.3% (-1.0%)
- Novel mAP: 4.6% vs 7.2% (-2.6%)

可能原因: 排序损失约束过强，干扰了检测任务学习

---

## 实验 7: CLIP 层次化 V4 + Adapter 微调

### 基本信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_clip_hierarchical_v4_adapter.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_v4_adapter/` |
| 最佳权重 | `best_coco_bbox_mAP_epoch_19.pth` |
| 最终权重 | `epoch_70.pth` |
| 训练时间 | 2026-01-29 ~ 2026-01-31 00:42 |

### 实验设置

```python
text_model=dict(
    type='HierarchicalCLIPAdapterLanguageBackbone',
    model_name='openai/clip-vit-base-patch32',
    frozen_modules=['all'],  # CLIP 主体冻结
    num_attr_types=4,
    embed_dim=512,
    num_heads=8,
    dropout=0.1,
    residual_alpha=0.3,
    freeze_fusion=False,
    use_adapter=True,
    adapter_config=dict(
        target_layers=[-2, -1],
        bottleneck_dim=64,
        dropout=0.1,
        init_scale=1e-3,
        adapter_weight=0.2,
    ),
)
```

**特点**: 在冻结的 OpenAI CLIP 最后 2 层注入轻量 Adapter 模块 (~130K 参数)，配合 V4 文本格式和层次化融合层

### 训练参数

| 参数 | 值 |
|------|-----|
| 总 Epochs | 70 |
| 最佳 Epoch | 19 |
| Base LR | 5e-5 |
| Batch Size | 8 × 8 GPU = 64 |
| 梯度累积 | 2 |
| Adapter 学习率倍数 | 5x |
| 融合层学习率倍数 | 10x |

### 结果

| 评估集 | mAP | mAP@50 |
|--------|-----|--------|
| Base (排除 negative) | **29.4%** | 42.8% |
| Novel (零样本) | **4.4%** | 5.6% |

### 详细文档

→ `docs/V3_CLIP_HIERARCHICAL_V4_ADAPTER_EXPERIMENT.md`

### 备注

- Epoch 19 即达峰，严重早期过拟合
- Adapter 相比无 Adapter 的 CLIP 层次化 (实验5) 有提升 (Base +3.0%, Novel +2.4%)
- 但仍不及 BiomedCLIP 层次化系列的零样本泛化能力

---

## 运行命令参考

### 训练

```bash
# 实验 2: BiomedCLIP + 类名
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_biomedclip.py 8 --amp

# 实验 4: BiomedCLIP 层次化 (训练)
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text.py 8 --amp

# 实验 5: BiomedCLIP 层次化 + 排序损失
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_ranking.py 8 --amp

# 实验 7: CLIP 层次化 V4 + Adapter
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_clip_hierarchical_v4_adapter.py 8 --amp
```

### 评估

```bash
# BiomedCLIP + 类名 - Base
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_classname/best_coco_bbox_mAP_epoch_65.pth 8

# BiomedCLIP 层次化 + 排序损失 - Base
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_ranking_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_ranking/best_coco_bbox_mAP_epoch_44.pth 8

# BiomedCLIP 层次化 + 排序损失 - Novel
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_ranking_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_ranking/best_coco_bbox_mAP_epoch_44.pth 8
```

---

## 磁盘占用

```
work_dirs/
├── yolo_world_l_tct_ngc_v3_biomedclip_classname/              # 13GB (100 epochs)
├── yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text/ # 1.9GB (仅 best)
├── yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_ranking/   # 14GB (80 epochs)
└── yolo_world_l_tct_ngc_v3_clip_hierarchical_v4_adapter/     # ~87GB (70 epochs)
```

**总计**: ~116GB

---

## 结论

1. **BiomedCLIP + 类名** (#2): Base 33.0%, Novel 2.2%
   - BiomedCLIP 在 Base 类别上表现良好
   - 但零样本泛化能力弱 (Novel 仅 2.2%)

2. **BiomedCLIP 层次化 (训练)** (#4): Base 28.2%, Novel 5.6%
   - 训练文本编码器导致过早过拟合
   - Best epoch 仅 16，不推荐此方案

3. **BiomedCLIP 层次化 + 排序损失** (#5): Base 27.3%, Novel 4.6%
   - 排序损失干扰了检测任务
   - 不如不加排序损失的层次化方案

4. **CLIP 层次化 V4 + Adapter** (#7): Base 29.4%, Novel 4.4%
   - Adapter 微调有正向效果但幅度有限
   - 通用 CLIP + Adapter 仍不及医学专用 BiomedCLIP
   - Epoch 19 即达峰，严重早期过拟合

**推荐**: 使用冻结的 BiomedCLIP + 层次化文本 (2080_02 实验 #3 或 #6 V2)

---

*文档创建时间: 2026-01-29*
*最后更新: 2026-02-01*
