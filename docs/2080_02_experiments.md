# 2080_02 服务器实验记录

> 服务器: 2080_02 (8× RTX 2080 Ti 11GB)
> 更新日期: 2026-01-29

## 实验汇总

| # | 实验名称 | 状态 | Best Epoch | Base mAP | Novel mAP | 备注 |
|---|---------|------|------------|----------|-----------|------|
| 1 | V3 CLIP (冻结) + 类名 | ✅ 完成 | 56 | **34.2%** | 3.7% | 基线实验 |
| 2 | BiomedCLIP 层次化 (冻结) | ✅ 完成 | 48 | 28.3% | 7.2% | 4属性层次化描述 |
| 3 | CLIP 层次化 + 排序损失 | ✅ 完成 | 29 | 24.7% | 2.0% | 效果不佳 |
| 4 | CLIP 展开类名 | ✅ 完成 | 47 | 33.4% | 6.9% | 类名描述展开 |
| 5 | BiomedCLIP 层次化 V2 | ✅ 完成 | 36 | 29.0% | **9.8%** | 优化token分布 |

## 详细实验信息

### 1. V3 CLIP (冻结) + 类名

**配置**: `configs/ours/yolo_world_l_tct_ngc_v3_base.py`

**目录**: `work_dirs/yolo_world_l_tct_ngc_v3_base/`

**训练设置**:
- 文本编码器: CLIP (冻结)
- 文本描述: 简单类名
- 训练 epochs: 100
- Best checkpoint: `best_coco_bbox_mAP_epoch_56.pth`

**评估结果**:
- Base mAP: 34.2% (epoch 56)
- Novel mAP: 3.7%

**类别详情** (Base):
| 类别 | mAP |
|-----|-----|
| Serous effusion-Breast cancer | 67.2% |
| dysbacteriosis_herpes_act | 57.7% |
| Thyroid gland-Suspicious for Malignancy | 56.4% |
| Thyroid gland-Papillary cancer | 54.5% |
| agc_adenocarcinoma_em | 46.5% |

---

### 2. BiomedCLIP 层次化 (冻结)

**配置**: `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical.py`

**目录**: `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical/`

**训练设置**:
- 文本编码器: BiomedCLIP (冻结)
- 文本描述: 4属性层次化 (morphology, nuclear, cytoplasm, key_features)
- 训练 epochs: 100
- Best checkpoint: `best_coco_bbox_mAP_epoch_48.pth`

**评估结果**:
- Base mAP: 28.3% (epoch 48)
- Novel mAP: 7.2%

**关键发现**:
- Novel mAP 显著提升 (3.7% → 7.2%)
- Base mAP 下降 (34.2% → 28.3%)
- Urine-HGUC 在 Novel 中表现最好 (46.3%)

---

### 3. CLIP 层次化 + 排序损失

**配置**: `configs/ours/yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking.py`

**目录**: `work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking/`

**训练设置**:
- 文本编码器: CLIP (冻结)
- 文本描述: 层次化
- 排序损失: MedicalRankingLoss (weight=0.1)
- 训练 epochs: 80
- Best checkpoint: `best_coco_bbox_mAP_epoch_29.pth`

**评估结果**:
- Base mAP: 24.7% (epoch 80)
- Novel mAP: 2.0%

**结论**: 排序损失在 CLIP 上效果不佳，Base 和 Novel 均下降。

---

### 4. CLIP 展开类名

**配置**: `configs/ours/yolo_world_l_tct_ngc_v3_expanded.py`

**目录**: `work_dirs/yolo_world_l_tct_ngc_v3_expanded/`

**训练设置**:
- 文本编码器: CLIP (冻结)
- 文本描述: 展开类名 (如 "ascus" → "atypical squamous cells of undetermined significance")
- 训练 epochs: 100
- Best checkpoint: `best_coco_bbox_mAP_epoch_47.pth`

**评估结果**:
- Base mAP: 33.4% (epoch 47)
- Novel mAP: 6.9%

**类别详情** (Novel):
| 类别 | mAP |
|-----|-----|
| Urine-HGUC | 49.1% |
| hsil_scc_omn | 10.8% |
| Serous effusion-adenocarcinoma | 5.6% |

**结论**: 展开类名对 Novel 有明显提升 (3.7% → 6.9%)，Base 略有下降 (34.2% → 33.4%)。

---

### 5. BiomedCLIP 层次化 V2

**配置**: `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2.py`

**目录**: `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2/`

**训练设置**:
- 文本编码器: BiomedCLIP (冻结)
- 文本描述: 层次化 V2 (优化 token 分布，更均匀的属性长度)
- 训练 epochs: 80
- Best checkpoint: `best_coco_bbox_mAP_epoch_36.pth`

**评估结果**:
- Base mAP: 29.0% (epoch 36)
- Novel mAP: 9.8% ⭐ **当前最佳 Novel**

**类别详情** (Novel):
| 类别 | mAP |
|-----|-----|
| Urine-HGUC | 52.7% |
| Thyroid gland-Malignant tumour | 32.6% |
| hsil_scc_omn | 17.1% |

**关键改进**:
- Novel mAP: 7.2% → 9.8% (+2.6%)
- Thyroid gland-Malignant tumour: 0.5% → 32.6% (显著提升)
- Urine-HGUC: 46.3% → 52.7%

---

## 磁盘占用

```
work_dirs/yolo_world_l_tct_ngc_v3_base/                    ~5.2GB (保留最后5个epoch)
work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical/ ~2.0GB (仅 best)
work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking/ ~6.8GB
work_dirs/yolo_world_l_tct_ngc_v3_expanded/                ~130GB (全部100个epoch)
work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2/ ~189GB (全部80个epoch)
```

## 结论

1. **最佳 Base 性能**: V3 CLIP (冻结) + 类名 = 34.2%
2. **最佳 Novel 性能**: BiomedCLIP 层次化 V2 = 9.8%
3. **排序损失**: 效果不佳，不建议使用
4. **展开类名**: 简单有效，Novel 从 3.7% 提升到 6.9%
5. **层次化 V2**: 优化 token 分布后，Novel 达到 9.8%

## 后续实验建议

1. ❓ ICMF 迭代跨模态融合 - 待测试
2. ❓ 层次化 V3/V4 (自然语言描述) - 待测试
3. ❓ 组合: 展开类名 + 层次化 V2 - 待测试
