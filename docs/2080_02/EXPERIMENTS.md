# 2080_02 服务器实验记录

> **服务器**: 2080_02 (8× RTX 2080 Ti 11GB)
>
> **数据集**: TCT_NGC V3 (可检测性驱动划分)
>
> **更新时间**: 2026-02-02

---

## 实验概览

| # | 实验名称 | 文本编码器 | 文本格式 | 训练时间 | Best Epoch | Base mAP | Novel mAP |
|---|---------|-----------|----------|----------|------------|----------|-----------|
| 1 | V3 CLIP 基线 | CLIP (冻结) | 类名 | 12-20 ~ 12-23 | 56/100 | **34.2%** | 3.7% |
| 2 | BiomedCLIP 层次化 | BiomedCLIP (冻结) | 4属性 | 12-24 ~ 12-27 | 48/100 | 28.3% | 7.2% |
| 3 | CLIP 层次化 + 排序损失 | CLIP (冻结) | 层次化 | 01-10 ~ 01-13 | 29/80 | 24.7% | 2.0% |
| 4 | CLIP 展开类名 | CLIP (冻结) | Expanded | 01-01 ~ 01-05 | 47/100 | 33.4% | 6.9% |
| 5 | BiomedCLIP 层次化 V2 | BiomedCLIP (冻结) | 4属性 V2 | 01-06 ~ 01-10 | 36/80 | 29.0% | **9.8%** |
| 6 | CLIP 层次化 V4 | CLIP (冻结) | 4属性 V4 | 01-25 ~ 01-28 | 41/70 | 27.5% | 4.9% |
| 7 | BiomedCLIP 层次化 V3 | BiomedCLIP (冻结) | 4属性 V3 | 01-28 ~ 进行中 | 33/70 | 27.4% | 6.2% |

---

## 实验 1: V3 CLIP 基线

### 基本信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_base.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_base/` |
| 最佳权重 | `best_coco_bbox_mAP_epoch_56.pth` |
| 训练时间 | 2025-12-20 ~ 2025-12-23 |

### 实验设置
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

## 实验 2: BiomedCLIP 层次化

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

## 实验 3: CLIP 层次化 + 排序损失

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

## 实验 4: CLIP 展开类名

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

## 实验 5: BiomedCLIP 层次化 V2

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

## 实验 6: CLIP 层次化 V4

**配置**: `configs/ours/yolo_world_l_tct_ngc_v3_clip_hierarchical_v4.py`

**目录**: `work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_v4/`

**训练设置**:
- 文本编码器: CLIP (冻结) + 层次化融合层 (可学习)
- 文本描述: V4 层次化 (4属性自然语言描述)
- 训练 epochs: 70
- Best checkpoint: `best_coco_bbox_mAP_epoch_41.pth`

**配置特点**:
- `HierarchicalCLIPLanguageBackbone` (model: openai/clip-vit-base-patch32)
- 4属性: morphology, nuclear, cytoplasm, key_features
- 无排序损失 (使用标准 YOLOWorldHead)
- batch_size: 4, accumulative_counts: 4

**评估结果**:
- Base mAP: 27.5% (epoch 41) ❌
- Novel mAP: 4.9%

**类别详情** (Novel):
| 类别 | mAP |
|-----|-----|
| Thyroid gland-Malignant tumour | 26.9% |
| Urine-HGUC | 15.4% |
| Thyroid gland-Suspicious papillary cancer | 4.2% |
| respiratory tract-Small cell carcinoma | 2.7% |
| hsil_scc_omn | 2.0% |
| Serous effusion-adenocarcinoma | 1.5% |
| Serous effusion-Ovarian cancer | 1.2% |

**mAP 变化趋势** (epoch 40-69):
- 最高: epoch 41 = 27.5%
- 最后10个epoch: 在 24.3%-25.5% 波动，无提升

**结论**: CLIP 层次化 V4 虽然 Novel 提升 (3.7% → 4.9%)，但 Base 下降严重 (34.2% → 27.5%)，trade-off 不理想。BiomedCLIP 层次化方案更优。

---

## 实验 7: BiomedCLIP 层次化 V3

**配置**: `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v3.py`

**目录**: `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v3/`

**训练设置**:
- 文本编码器: BiomedCLIP (冻结) + 层次化融合层 (可学习)
- 文本描述: V3 层次化 (domain_class前缀 + 简短自然语言关键词)
- 训练 epochs: 70 (已训练至 epoch 43，后续可恢复)
- Best checkpoint: `best_coco_bbox_mAP_epoch_33.pth`

**配置特点**:
- `HierarchicalBiomedCLIPLanguageBackbone` (microsoft/BiomedCLIP)
- 4属性: morphology, nuclear, cytoplasm, key_features
- V3 文本: 简短关键词片段，无 TBS/Bethesda 分级术语
- 与 V2 实验唯一区别: 文本描述文件不同

**评估结果**:
- Base mAP: 27.4% (epoch 33) ❌
- Novel mAP: 6.2%

**类别详情** (Base):
| 类别 | V3 mAP | vs V2 |
|-----|--------|-------|
| ascus | 30.9% | +2.1 |
| asch | 9.6% | +5.1 |
| lsil | 28.7% | +0.4 |
| agc_adenocarcinoma_em | 36.4% | -6.4 |
| vaginalis | 22.4% | +0.6 |
| dysbacteriosis_herpes_act | 53.1% | -1.9 |
| ec | 16.6% | +0.1 |
| Serous effusion-Diseased cells | 12.3% | -6.1 |
| Serous effusion-Breast cancer | 65.5% | +1.1 |
| Thyroid gland-Papillary cancer | 41.9% | -6.1 |
| Thyroid gland-Suspicious for Malignancy | 37.0% | **-21.4** |
| Urine-SHGUC | 17.0% | +0.1 |
| Urine-AUC | 10.7% | +2.2 |
| respiratory tract-Diseased cells | 21.1% | +0.6 |
| respiratory tract-adenocarcinoma | 7.9% | +6.4 |

**类别详情** (Novel):
| 类别 | V3 mAP | vs V2 |
|-----|--------|-------|
| Urine-HGUC | 37.2% | -15.5 |
| Thyroid gland-Malignant tumour | 11.7% | -20.9 |
| Serous effusion-Ovarian cancer | 8.8% | +7.3 |
| Serous effusion-adenocarcinoma | 6.7% | +3.2 |
| hsil_scc_omn | 3.4% | -13.7 |
| monilia | 0.0% | 0 |
| Thyroid gland-Suspicious papillary cancer | 0.0% | -0.4 |
| Thyroid gland-AUC | 0.0% | 0 |
| Thyroid gland-NS | 0.0% | 0 |
| respiratory tract-Squamous cell cinoma | 0.0% | 0 |
| respiratory tract-Small cell carcinoma | 0.0% | 0 |

**与 V2 对比总结**:
- Base mAP: 27.4% vs 29.0% (-1.6%)
- Novel mAP: 6.2% vs 9.8% (-3.6%)
- 最大差距来源: Thyroid-Suspicious for Malignancy (Base -21.4%), Thyroid-Malignant tumour (Novel -20.9%)
- V3 简化文本丢失了 Bethesda/TBS 分级术语和鉴别诊断信息

**结论**: V3 简短关键词风格文本不如 V2 详细医学文献风格。BiomedCLIP 在 PubMed 上预训练，与 V2 的长文本描述更匹配。详细对比见 `docs/V3_BIOMEDCLIP_HIERARCHICAL_V2_VS_V3_COMPARISON.md`。

---

## 磁盘占用

```
work_dirs/yolo_world_l_tct_ngc_v3_base/                    ~5.2GB (保留最后5个epoch)
work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical/ ~2.0GB (仅 best)
work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking/ ~6.8GB
work_dirs/yolo_world_l_tct_ngc_v3_expanded/                ~130GB (全部100个epoch)
work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2/ ~189GB (全部80个epoch)
work_dirs/yolo_world_l_tct_ngc_v3_clip_hierarchical_v4/    ~87GB (全部70个epoch)
work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v3/ ~训练中 (43/70 epoch)
```

## 结论

1. **最佳 Base 性能**: V3 CLIP (冻结) + 类名 = 34.2%
2. **最佳 Novel 性能**: BiomedCLIP 层次化 V2 = 9.8%
3. **排序损失**: 效果不佳，不建议使用
4. **展开类名**: 简单有效，Novel 从 3.7% 提升到 6.9%
5. **层次化 V2**: 优化 token 分布后，Novel 达到 9.8%
6. **CLIP 层次化 V4**: Base 下降明显 (27.5%)，Novel 略升 (4.9%)，trade-off 不理想 ❌
7. **BiomedCLIP 层次化 V3**: V3 简化文本全面不如 V2 (Base -1.6%, Novel -3.6%) ❌

## 关键发现

- **CLIP 适合短文本**: 类名或简短展开描述效果最好
- **BiomedCLIP 适合长文本**: 层次化医学描述更适合 BiomedCLIP
- **层次化提升 Novel，牺牲 Base**: 这是一个 trade-off

## 后续实验建议

1. ❓ ICMF 迭代跨模态融合 - 待测试
2. ❌ ~~层次化 V4 (CLIP + 自然语言描述)~~ - 已完成，效果不佳
3. ❓ BiomedCLIP 层次化 V4 - 用 V4 文本配合 BiomedCLIP
4. ❓ 组合: 展开类名 + 层次化 V2 - 待测试

---

*文档更新时间: 2026-02-02*
