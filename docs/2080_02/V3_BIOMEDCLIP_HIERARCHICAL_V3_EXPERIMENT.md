# BiomedCLIP 层次化 V3 文本实验

> 服务器: 2080_02
> 日期: 2026-02-01

## 实验概述

| 配置项 | 值 |
|-------|-----|
| 配置文件 | `yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v3.py` |
| 评估配置 | `yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v3_novel_eval.py` |
| 文本编码器 | BiomedCLIP (冻结) + 层次化融合层 |
| 文本描述 | V3: domain_class前缀 + 简短自然语言关键词 |
| Max Epochs | 70 |
| Best Epoch | 33 |

## V3 文本特点

与 V2 文本（详细医学文献风格）相比，V3 采用简短自然语言关键词：
- 去除 Bethesda/Paris 分级术语
- 去除鉴别诊断描述
- 保留核心视觉特征关键词

**示例对比**:
```
V2: Thyroid suspicious for malignancy (Bethesda V). Nuclei are enlarged,
    oval or elongated. Patchy or incomplete nuclear changes...

V3: Thyroid. Enlarged oval nucleus. Pale chromatin. Rare grooves.
    No pseudoinclusions. Nuclear molding.
```

---

## 实验结果

### 总体性能

| 指标 | V3 | 对比 V2 |
|------|-----|---------|
| **Base mAP** | 27.4% | -1.6% |
| Base mAP_50 | 40.2% | -1.9% |
| Base mAP_75 | 31.6% | -1.6% |
| **Novel mAP** | 6.2% | -3.6% |
| Novel mAP_50 | 7.6% | -5.5% |
| Novel mAP_75 | 7.2% | -4.2% |

---

### Base 类别详细结果 (15 个非 negative 类)

| # | 类别 | 域 | mAP | 对比 V2 |
|---|-----|----|----|---------|
| 1 | ascus | 宫颈 | 30.9% | +2.1 |
| 2 | asch | 宫颈 | 9.6% | **+5.1** |
| 3 | lsil | 宫颈 | 28.7% | +0.4 |
| 4 | agc_adenocarcinoma_em | 宫颈 | 36.4% | -6.4 |
| 5 | vaginalis | 宫颈 | 22.4% | +0.6 |
| 6 | dysbacteriosis_herpes_act | 宫颈 | 53.1% | -1.9 |
| 7 | ec | 宫颈 | 16.6% | +0.1 |
| 8 | Serous effusion-Diseased cells | 浆膜腔 | 12.3% | -6.1 |
| 9 | Serous effusion-Breast cancer | 浆膜腔 | 65.5% | +1.1 |
| 10 | Thyroid gland-Papillary cancer | 甲状腺 | 41.9% | -6.1 |
| 11 | Thyroid gland-Suspicious for Malignancy | 甲状腺 | 37.0% | **-21.4** |
| 12 | Urine-SHGUC | 尿液 | 17.0% | +0.1 |
| 13 | Urine-AUC | 尿液 | 10.7% | +2.2 |
| 14 | respiratory tract-Diseased cells | 呼吸道 | 21.1% | +0.6 |
| 15 | respiratory tract-adenocarcinoma | 呼吸道 | 7.9% | **+6.4** |

#### Base 按域汇总

| 域 | 类别数 | mAP | 对比 V2 |
|----|--------|-----|---------|
| 宫颈 | 7 | 28.2% | -0.1 |
| 浆膜腔 | 2 | 38.9% | -2.5 |
| 甲状腺 | 2 | 39.5% | **-13.7** |
| 尿液 | 2 | 13.9% | +1.2 |
| 呼吸道 | 2 | 14.5% | +3.5 |

---

### Novel 类别详细结果 (11类)

| # | 类别 | 域 | mAP | 对比 V2 |
|---|-----|----|----|---------|
| 1 | hsil_scc_omn | 宫颈 | 3.4% | -13.7 |
| 2 | monilia | 宫颈 | 0.0% | 0 |
| 3 | Serous effusion-Ovarian cancer | 浆膜腔 | 8.8% | **+7.3** |
| 4 | Serous effusion-adenocarcinoma | 浆膜腔 | 6.7% | **+3.2** |
| 5 | Thyroid gland-Suspicious papillary cancer | 甲状腺 | 0.0% | -0.4 |
| 6 | Thyroid gland-AUC | 甲状腺 | 0.0% | 0 |
| 7 | Thyroid gland-Malignant tumour | 甲状腺 | 11.7% | -20.9 |
| 8 | Thyroid gland-NS | 甲状腺 | 0.0% | 0 |
| 9 | Urine-HGUC | 尿液 | 37.2% | **-15.5** |
| 10 | respiratory tract-Squamous cell cinoma | 呼吸道 | 0.0% | 0 |
| 11 | respiratory tract-Small cell carcinoma | 呼吸道 | 0.0% | 0 |

#### Novel 按域汇总

| 域 | 类别数 | mAP | 对比 V2 |
|----|--------|-----|---------|
| 宫颈 | 2 | 1.7% | -6.9 |
| 浆膜腔 | 2 | 7.8% | **+5.3** |
| 甲状腺 | 4 | 2.9% | -5.4 |
| 尿液 | 1 | 37.2% | -15.5 |
| 呼吸道 | 2 | 0.0% | 0 |

---

## 分析

### V3 优势类别

| 类别 | Base/Novel | mAP | 提升 |
|-----|-----------|-----|------|
| Serous effusion-Ovarian cancer | Novel | 8.8% | +7.3 |
| respiratory tract-adenocarcinoma | Base | 7.9% | +6.4 |
| asch | Base | 9.6% | +5.1 |

**特点**: 原本表现较差的类别，简短描述反而减少了文本噪声。

### V3 劣势类别

| 类别 | Base/Novel | mAP | 下降 |
|-----|-----------|-----|------|
| Thyroid-Suspicious for Malignancy | Base | 37.0% | -21.4 |
| Thyroid-Malignant tumour | Novel | 11.7% | -20.9 |
| Urine-HGUC | Novel | 37.2% | -15.5 |
| hsil_scc_omn | Novel | 3.4% | -13.7 |

**原因**: 这些类别高度依赖 Bethesda/Paris 分级术语，V3 简化后丢失关键诊断信息。

---

## 结论

1. **V3 整体不如 V2**: Base -1.6%, Novel -3.6%
2. **甲状腺域损失最大**: 依赖 Bethesda 分级的详细描述
3. **浆膜腔 Novel 是唯一优势域**: Ovarian cancer +7.3%
4. **BiomedCLIP 更匹配详细医学文本**: PubMed 预训练使其对文献风格描述理解更好
5. **建议**: 继续使用 V2 文本，或针对特定域混合使用 V2/V3

---

## 相关文件

- 训练配置: `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v3.py`
- Novel 评估: `configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v3_novel_eval.py`
- V3 Base 文本: `data/text/tct_ngc_v3_hierarchical_v3_base_classes.json`
- V3 Novel 文本: `data/text/tct_ngc_v3_hierarchical_v3_novel_classes.json`
- V2 vs V3 对比: `docs/2080_02/V3_BIOMEDCLIP_HIERARCHICAL_V2_VS_V3_COMPARISON.md`
