# TCT_NGC V3 BiomedCLIP 层次化模型评估结果

## 实验概述

| 项目 | 值 |
|------|-----|
| 模型 | YOLO-World-L + HierarchicalBiomedCLIPLanguageBackbone |
| 文本编码器 | BiomedCLIP (冻结) + 可学习交叉注意力融合层 |
| 文本格式 | 4属性层次化描述 (morphology, nuclear, cytoplasm, key_features) |
| 数据集划分 | V3 可检测性驱动 (20 base + 11 novel) |
| 训练 Epochs | 100 |
| 最佳 Epoch | 48 |
| Checkpoint | `best_coco_bbox_mAP_epoch_48.pth` |

---

## Base 评估结果 (15个病变类)

**排除的 Negative 类别 (5个)**:
- normal
- Serous effusion-Negative samples
- Thyroid gland-Negative samples
- Urine-Negative
- respiratory tract-Negative samples

### 总体指标

| 指标 | 数值 |
|------|------|
| **mAP** | 0.283 |
| **mAP@50** | 0.412 |
| **mAP@75** | 0.325 |
| mAP_s (small) | 0.000 |
| mAP_m (medium) | 0.087 |
| mAP_l (large) | 0.288 |

### 各类别 AP

| 类别 | AP | 域 |
|------|-----|-----|
| dysbacteriosis_herpes_act | 0.549 | 宫颈 |
| Serous effusion-Breast cancer | 0.601 | 浆膜腔 |
| Thyroid gland-Suspicious for Malignancy | 0.507 | 甲状腺 |
| Thyroid gland-Papillary cancer | 0.494 | 甲状腺 |
| agc_adenocarcinoma_em | 0.419 | 宫颈 |
| ascus | 0.290 | 宫颈 |
| respiratory tract-Diseased cells | 0.266 | 呼吸道 |
| lsil | 0.263 | 宫颈 |
| vaginalis | 0.220 | 宫颈 |
| Urine-SHGUC | 0.203 | 尿液 |
| ec | 0.130 | 宫颈 |
| asch | 0.127 | 宫颈 |
| respiratory tract-adenocarcinoma | 0.080 | 呼吸道 |
| Urine-AUC | 0.066 | 尿液 |
| Serous effusion-Diseased cells | 0.029 | 浆膜腔 |

---

## Novel 评估结果 (11个类，零样本)

### 总体指标

| 指标 | 数值 |
|------|------|
| **mAP** | 0.072 |
| **mAP@50** | 0.089 |
| **mAP@75** | 0.082 |
| mAP_s (small) | 0.000 |
| mAP_m (medium) | 0.001 |
| mAP_l (large) | 0.073 |

### 各类别 AP

| 类别 | AP | 域 |
|------|-----|-----|
| Urine-HGUC | 0.463 | 尿液 |
| Serous effusion-adenocarcinoma | 0.131 | 浆膜腔 |
| Serous effusion-Ovarian cancer | 0.110 | 浆膜腔 |
| hsil_scc_omn | 0.063 | 宫颈 |
| Thyroid gland-Suspicious papillary cancer | 0.014 | 甲状腺 |
| Thyroid gland-Malignant tumour | 0.005 | 甲状腺 |
| respiratory tract-Small cell carcinoma | 0.005 | 呼吸道 |
| respiratory tract-Squamous cell cinoma | 0.001 | 呼吸道 |
| monilia | 0.000 | 宫颈 |
| Thyroid gland-AUC | 0.000 | 甲状腺 |
| Thyroid gland-NS | 0.000 | 甲状腺 |

---

## 结果分析

### Base 类别表现

**高性能类别 (AP > 0.4)**:
- Serous effusion-Breast cancer (0.601) - 浆膜腔乳腺癌细胞
- dysbacteriosis_herpes_act (0.549) - 宫颈感染类
- Thyroid gland-Suspicious for Malignancy (0.507) - 甲状腺可疑恶性
- Thyroid gland-Papillary cancer (0.494) - 甲状腺乳头状癌
- agc_adenocarcinoma_em (0.419) - 宫颈腺癌

**低性能类别 (AP < 0.1)**:
- Serous effusion-Diseased cells (0.029) - 样本量或形态多样性问题
- Urine-AUC (0.066) - 非典型尿路上皮细胞
- respiratory tract-adenocarcinoma (0.080) - 呼吸道腺癌

### Novel 零样本表现

**有效泛化 (AP > 0.1)**:
- Urine-HGUC (0.463) - 与训练集 Urine-SHGUC 语义相近
- Serous effusion-adenocarcinoma (0.131) - 与浆膜腔其他癌症类型共享特征
- Serous effusion-Ovarian cancer (0.110) - 同上

**泛化困难 (AP ≈ 0)**:
- 甲状腺系列 (AUC, NS, Malignant tumour) - 形态描述与训练类别差异大
- 呼吸道癌症 (Squamous, Small cell) - 训练集无同域癌症类别
- monilia (念珠菌) - 微生物类别，与细胞形态差异大

---

## 训练配置

```bash
# 训练命令
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical.py 8 --amp

# Base 评估
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical/best_coco_bbox_mAP_epoch_48.pth 8

# Novel 评估
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical/best_coco_bbox_mAP_epoch_48.pth 8
```

---

## 文件路径

| 文件 | 路径 |
|------|------|
| 训练配置 | `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical.py` |
| Base 评估配置 | `configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_base_eval.py` |
| Novel 评估配置 | `configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_novel_eval.py` |
| 最佳模型 | `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical/best_coco_bbox_mAP_epoch_48.pth` |
| Base 文本 | `data/text/tct_ngc_v3_hierarchical_base_classes.json` |
| Novel 文本 | `data/text/tct_ngc_v3_hierarchical_novel_classes.json` |
