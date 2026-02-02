# BiomedCLIP 层次化文本 V2 vs V3 对比分析

> 日期: 2026-02-01

## 实验概述

| 配置项 | V2 | V3 |
|-------|----|----|
| 配置文件 | `yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2.py` | `yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v3.py` |
| 文本编码器 | BiomedCLIP (冻结) + 层次化融合层 | BiomedCLIP (冻结) + 层次化融合层 |
| 文本描述 | V2: domain_class前缀 + 全称缩写 + TBS描述 | V3: domain_class前缀 + 简短自然语言关键词 |
| Max Epochs | 80 | 70 |
| Best Epoch | 36 | 33 |
| 其他配置 | 完全相同 | 完全相同 |

**唯一变量: 文本描述文件** (`tct_ngc_v3_hierarchical_v2_base_classes.json` vs `tct_ngc_v3_hierarchical_v3_base_classes.json`)

---

## 总体结果

| 指标 | V2 | V3 | 差异 |
|------|----|----|------|
| **Base mAP** | **29.0%** | 27.4% | -1.6% |
| Base mAP_50 | **42.1%** | 40.2% | -1.9% |
| Base mAP_75 | **33.2%** | 31.6% | -1.6% |
| **Novel mAP** | **9.8%** | 6.2% | -3.6% |
| Novel mAP_50 | **13.1%** | 7.6% | -5.5% |
| Novel mAP_75 | **11.4%** | 7.2% | -4.2% |

---

## Base 类别详细对比 (15 个非 negative 类)

| # | 类别 | 域 | V2 | V3 | 差异 | 胜出 |
|---|-----|----|----|-----|------|------|
| 1 | ascus | 宫颈 | 28.8% | 30.9% | +2.1 | V3 |
| 2 | asch | 宫颈 | 4.5% | 9.6% | **+5.1** | **V3** |
| 3 | lsil | 宫颈 | 28.3% | 28.7% | +0.4 | ≈ |
| 4 | agc_adenocarcinoma_em | 宫颈 | 42.8% | 36.4% | **-6.4** | **V2** |
| 5 | vaginalis | 宫颈 | 21.8% | 22.4% | +0.6 | ≈ |
| 6 | dysbacteriosis_herpes_act | 宫颈 | 55.0% | 53.1% | -1.9 | V2 |
| 7 | ec | 宫颈 | 16.5% | 16.6% | +0.1 | ≈ |
| 8 | Serous effusion-Diseased cells | 浆膜腔 | 18.4% | 12.3% | **-6.1** | **V2** |
| 9 | Serous effusion-Breast cancer | 浆膜腔 | 64.4% | 65.5% | +1.1 | ≈ |
| 10 | Thyroid gland-Papillary cancer | 甲状腺 | 48.0% | 41.9% | -6.1 | V2 |
| 11 | Thyroid gland-Suspicious for Malignancy | 甲状腺 | 58.4% | 37.0% | **-21.4** | **V2** |
| 12 | Urine-SHGUC | 尿液 | 16.9% | 17.0% | +0.1 | ≈ |
| 13 | Urine-AUC | 尿液 | 8.5% | 10.7% | +2.2 | V3 |
| 14 | respiratory tract-Diseased cells | 呼吸道 | 20.5% | 21.1% | +0.6 | ≈ |
| 15 | respiratory tract-adenocarcinoma | 呼吸道 | 1.5% | 7.9% | **+6.4** | **V3** |
| | **Base 总 mAP** | | **29.0%** | **27.4%** | **-1.6%** | **V2** |

### Base 按域汇总

| 域 | 类别数 | V2 | V3 | 差异 |
|----|--------|----|----|------|
| 宫颈 | 7 | 28.3% | 28.2% | -0.1 |
| 浆膜腔 | 2 | 41.4% | 38.9% | -2.5 |
| 甲状腺 | 2 | **53.2%** | 39.5% | **-13.7** |
| 尿液 | 2 | 12.7% | **13.9%** | +1.2 |
| 呼吸道 | 2 | 11.0% | **14.5%** | +3.5 |
| **总计** | **15** | **29.0%** | **27.4%** | **-1.6** |

---

## Novel 类别详细对比 (11类)

| # | 类别 | 域 | V2 | V3 | 差异 | 胜出 |
|---|-----|----|----|-----|------|------|
| 1 | hsil_scc_omn | 宫颈 | 17.1% | 3.4% | **-13.7** | **V2** |
| 2 | monilia | 宫颈 | 0.0% | 0.0% | 0 | ≈ |
| 3 | Serous effusion-Ovarian cancer | 浆膜腔 | 1.5% | 8.8% | **+7.3** | **V3** |
| 4 | Serous effusion-adenocarcinoma | 浆膜腔 | 3.5% | 6.7% | **+3.2** | **V3** |
| 5 | Thyroid gland-Suspicious papillary cancer | 甲状腺 | 0.4% | 0.0% | -0.4 | ≈ |
| 6 | Thyroid gland-AUC | 甲状腺 | 0.0% | 0.0% | 0 | ≈ |
| 7 | Thyroid gland-Malignant tumour | 甲状腺 | 32.6% | 11.7% | **-20.9** | **V2** |
| 8 | Thyroid gland-NS | 甲状腺 | 0.0% | 0.0% | 0 | ≈ |
| 9 | Urine-HGUC | 尿液 | 52.7% | 37.2% | **-15.5** | **V2** |
| 10 | respiratory tract-Squamous cell cinoma | 呼吸道 | 0.0% | 0.0% | 0 | ≈ |
| 11 | respiratory tract-Small cell carcinoma | 呼吸道 | 0.0% | 0.0% | 0 | ≈ |
| | **Novel 总 mAP** | | **9.8%** | **6.2%** | **-3.6%** | **V2** |

### Novel 按域汇总

| 域 | 类别数 | V2 | V3 | 差异 |
|----|--------|----|----|------|
| 宫颈 | 2 | **8.6%** | 1.7% | **-6.9** |
| 浆膜腔 | 2 | 2.5% | **7.8%** | **+5.3** |
| 甲状腺 | 4 | **8.3%** | 2.9% | **-5.4** |
| 尿液 | 1 | **52.7%** | 37.2% | **-15.5** |
| 呼吸道 | 2 | 0.0% | 0.0% | 0 |
| **总计** | **11** | **9.8%** | **6.2%** | **-3.6** |

---

## 全部类别综合对比 (Base + Novel)

| 指标 | V2 | V3 | 差异 |
|------|----|----|------|
| Base mAP (15类) | **29.0%** | 27.4% | -1.6% |
| Novel mAP (11类) | **9.8%** | 6.2% | -3.6% |
| V2 胜出类别数 | **5** | 3 | |
| V3 胜出类别数 | 3 | **2** | |
| 持平类别数 | 7 | 6 | |

### V2 大幅领先的类别 (差异 > 5%)

| 类别 | Base/Novel | V2 | V3 | 差异 |
|-----|-----------|----|----|------|
| Thyroid-Suspicious for Malignancy | Base | 58.4% | 37.0% | -21.4 |
| Thyroid-Malignant tumour | Novel | 32.6% | 11.7% | -20.9 |
| Urine-HGUC | Novel | 52.7% | 37.2% | -15.5 |
| hsil_scc_omn | Novel | 17.1% | 3.4% | -13.7 |
| agc_adenocarcinoma_em | Base | 42.8% | 36.4% | -6.4 |
| Serous effusion-Diseased cells | Base | 18.4% | 12.3% | -6.1 |
| Thyroid-Papillary cancer | Base | 48.0% | 41.9% | -6.1 |

### V3 领先的类别 (差异 > 5%)

| 类别 | Base/Novel | V2 | V3 | 差异 |
|-----|-----------|----|----|------|
| Serous effusion-Ovarian cancer | Novel | 1.5% | 8.8% | +7.3 |
| resp-adenocarcinoma | Base | 1.5% | 7.9% | +6.4 |
| asch | Base | 4.5% | 9.6% | +5.1 |

---

## 文本描述差异示例

### Thyroid-Suspicious for Malignancy (V2 大幅领先 -21.4%)

**V2** (详细医学文献风格):
```
thyroid_suspicious_for_malignancy-nuclear: Thyroid suspicious for malignancy
(Bethesda V). Nuclei are enlarged, oval or elongated. Patchy or incomplete
nuclear changes: enlargement, pallor, grooves, irregularity or molding present
but lack nuclear pseudoinclusions. PTC nuclear features are focal or subtle,
not prevalent enough for Category VI.
```

**V3** (简短关键词风格):
```
thyroid_suspicious_for_malignancy-nuclear: Thyroid. Enlarged oval nucleus.
Pale chromatin. Rare grooves. No pseudoinclusions. Nuclear molding.
```

V2 包含 Bethesda V 分级、与 Category VI 的鉴别诊断，V3 完全丢失。

### Urine-HGUC (V2 领先 -15.5%, Novel)

**V2**:
```
urine_hguc-key_features: High-grade urothelial carcinoma (HGUC). Diagnostic—
Requires N/C ratio ≥0.7, severe hyperchromasia, markedly irregular nuclear
membrane, and coarse chromatin. Paris System Category HGUC with pooled ROHM
96.97%. DDx—vs SHGUC: distinguished by sufficient cell quantity...
```

**V3**:
```
urine_hguc-key_features: Urine. N/C ratio > 0.7. Severe hyperchromasia.
Coarse chromatin. Irregular membrane. Malignant urothelial.
```

V2 包含 Paris System 分级、ROHM 数值、与 SHGUC 的鉴别诊断。

### asch (V3 领先 +5.1%, Base)

**V2**:
```
cervical_asch-key_features: Atypical squamous cells cannot exclude high-grade
lesion (ASC-H). Diagnostic—cytologic features are specifically worrisome for
HSIL; interpretation is appropriate when only rare abnormal cells with
metaplastic cytoplasm and high N/C ratio are present...
```

**V3**:
```
cervical_asch-key_features: Cervical. High N/C ratio. Small cell size.
Crowding. Hyperchromasia. Immature metaplastic.
```

V3 更聚焦核心视觉特征，可能减少了文本噪声。

---

## 结论

1. **V2 整体优于 V3**: Base -1.6%, Novel -3.6%
2. **甲状腺和尿液域是差距主要来源**: 高度依赖 Bethesda/Paris 分级术语
3. **V3 在浆膜腔 Novel 类别有优势**: Ovarian cancer +7.3%, adenocarcinoma +3.2%
4. **V3 在低 mAP 类别偶有提升**: asch、resp-adenocarcinoma 等原本表现差的类别，简短描述反而更有效
5. **BiomedCLIP 更匹配详细医学文本**: PubMed 预训练使其对文献风格描述理解更好
