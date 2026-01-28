# V3 BiomedCLIP 层次化 V2 TBS文本实验

## 实验信息

| 项目 | 值 |
|------|-----|
| 实验名称 | BiomedCLIP + V2层次化TBS文本 |
| 服务器 | 2080_02 |
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2.py` |
| 文本文件 | `data/text/tct_ngc_v3_hierarchical_v2_base_classes.json` |
| 训练时间 | 2026-01-22 ~ 2026-01-26 |
| 总Epoch | 80 |
| Best Epoch | 36 |

## 实验目的

验证改进后的V2层次化TBS文本能否提升模型性能。V2文本相比原始版本的改进：

1. **class_id格式**: 从弱语义缩写 (`ec`, `ascus`) 改为 domain_class格式 (`cervical_endocervical_cells`, `cervical_ascus`)
2. **描述开头**: 添加全称 + 标准医学缩写
3. **跨器官一致性**: 统一使用 `domain_class` 格式

### V2文本格式示例

**原始版本:**
```
ascus-morphology: Atypical squamous cells appear singly...
```

**V2版本:**
```
cervical_ascus-morphology: Atypical squamous cells of undetermined significance (ASC-US). Atypical squamous cells appear singly...
```

## 实验结果

### 整体性能

| 指标 | 值 |
|------|-----|
| **Base mAP** | **29.0%** |
| **Novel mAP** | **9.8%** |
| Base mAP@50 | 42.1% |
| Novel mAP@50 | 13.1% |

### Base类别详细结果 (15类，排除5个negative)

| 类别 | AP |
|------|-----|
| dysbacteriosis_herpes_act | 55.0% |
| Serous effusion-Breast cancer | 64.4% |
| Thyroid gland-Suspicious for Malignancy | 58.4% |
| Thyroid gland-Papillary cancer | 48.0% |
| agc_adenocarcinoma_em | 42.8% |
| ascus | 28.8% |
| lsil | 28.3% |
| vaginalis | 21.8% |
| respiratory tract-Diseased cells | 20.5% |
| Serous effusion-Diseased cells | 18.4% |
| Urine-SHGUC | 16.9% |
| ec | 16.5% |
| Urine-AUC | 8.5% |
| asch | 4.5% |
| respiratory tract-adenocarcinoma | 1.5% |

### Novel类别详细结果 (11类)

| 类别 | AP |
|------|-----|
| Urine-HGUC | **52.7%** |
| Thyroid gland-Malignant tumour | **32.6%** |
| hsil_scc_omn | **17.1%** |
| Serous effusion-adenocarcinoma | 3.5% |
| Serous effusion-Ovarian cancer | 1.5% |
| Thyroid gland-Suspicious papillary cancer | 0.4% |
| monilia | 0.0% |
| Thyroid gland-AUC | 0.0% |
| Thyroid gland-NS | 0.0% |
| respiratory tract-Squamous cell cinoma | 0.0% |
| respiratory tract-Small cell carcinoma | 0.0% |

## 与之前实验对比

| 实验 | 文本编码器 | Best Epoch | Base mAP | Novel mAP |
|------|-----------|------------|----------|-----------|
| CLIP (冻结) + 类名 | CLIP | 56 | **34.2%** | 3.7% |
| BiomedCLIP (冻结) + 类名 | BiomedCLIP | 65 | 33.0% | 2.2% |
| BiomedCLIP 层次化 (冻结) | BiomedCLIP | 48 | 28.3% | 7.2% |
| **BiomedCLIP 层次化 V2 (冻结)** | BiomedCLIP | 36 | 29.0% | **9.8%** |

### 相比原始层次化的提升

| 指标 | 原始层次化 | V2层次化 | 提升 |
|------|-----------|----------|------|
| Base mAP | 28.3% | 29.0% | +0.7% |
| Novel mAP | 7.2% | 9.8% | **+2.6%** (+36%) |

## 关键发现

1. **V2文本格式有效提升Novel性能**: Novel mAP从7.2%提升到9.8%，提升36%
2. **Base性能略有提升**: 从28.3%提升到29.0%
3. **部分Novel类别显著提升**:
   - hsil_scc_omn: 提升明显（得益于展开的类名前缀）
   - Urine-HGUC: 52.7%（最高）
   - Thyroid gland-Malignant tumour: 32.6%
4. **仍有类别无法检测**: monilia, Thyroid-AUC/NS, respiratory tract类别AP仍为0

## 结论

V2层次化TBS文本通过以下改进有效提升了模型性能：
- domain_class格式增强了CLIP对类别的语义理解
- 描述开头的全称+缩写提供了更丰富的上下文

**推荐**: 后续实验应使用V2格式的层次化文本。

## 文件位置

- 训练配置: `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2.py`
- Base评估配置: `configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2_base_eval.py`
- Novel评估配置: `configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2_novel_eval.py`
- V2 Base文本: `data/text/tct_ngc_v3_hierarchical_v2_base_classes.json`
- V2 Novel文本: `data/text/tct_ngc_v3_hierarchical_v2_novel_classes.json`
- Checkpoint: `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2/best_coco_bbox_mAP_epoch_36.pth`
