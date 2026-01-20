# V3 BiomedCLIP 层次化 + 排序损失实验

> **运行环境**: 2080_05 (8× RTX 2080 Ti 11GB)
> **训练时间**: 2026-01-14 ~ 2026-01-19 (约5天)

## 实验配置

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_ranking.py` |
| 数据集 | TCT_NGC V3 (20 base + 11 novel) |
| 文本编码器 | BiomedCLIP 层次化 (冻结) |
| 文本输入 | 4属性描述 (morphology, nuclear, cytoplasm, key_features) |
| 排序损失 | MedicalRankingLoss (loss_weight=0.1) |
| 训练轮数 | 80 epochs |
| Best Epoch | 44 |

## 实验结果

| 指标 | 值 |
|------|-----|
| **Base mAP** | **27.3%** |
| **Novel mAP** | **4.6%** |

### Base 类别详细结果

| 类别 | mAP | mAP_50 |
|------|-----|--------|
| ascus | 28.9% | 45.3% |
| asch | 14.9% | 26.5% |
| lsil | 28.1% | 46.8% |
| agc_adenocarcinoma_em | 41.6% | 63.6% |
| vaginalis | 22.1% | 44.5% |
| dysbacteriosis_herpes_act | 55.1% | 75.8% |
| ec | 14.2% | 24.5% |
| Serous effusion-Diseased cells | 13.4% | 18.2% |
| Serous effusion-Breast cancer | 63.1% | 77.9% |
| Thyroid gland-Papillary cancer | 51.3% | 69.5% |
| Thyroid gland-Suspicious for Malignancy | 45.0% | 63.6% |
| Urine-SHGUC | 13.5% | 17.6% |
| Urine-AUC | 2.0% | 2.9% |
| respiratory tract-Diseased cells | 15.6% | 21.6% |
| respiratory tract-adenocarcinoma | 0.4% | 0.5% |

### Novel 类别详细结果

| 类别 | mAP |
|------|-----|
| hsil_scc_omn | 9.6% |
| monilia | 0.0% |
| Serous effusion-Ovarian cancer | 4.0% |
| Serous effusion-adenocarcinoma | 0.9% |
| Thyroid gland-Suspicious papillary cancer | 1.1% |
| Thyroid gland-AUC | 0.0% |
| Thyroid gland-Malignant tumour | 1.0% |
| Thyroid gland-NS | 0.0% |
| Urine-HGUC | 28.1% |
| respiratory tract-Squamous cell cinoma | 0.1% |
| respiratory tract-Small cell carcinoma | 5.5% |

## 与其他实验对比

| 实验 | Base mAP | Novel mAP | 差异 |
|------|----------|-----------|------|
| BiomedCLIP 层次化 (冻结) | 28.3% | **7.2%** | baseline |
| BiomedCLIP 层次化 + 排序损失 | 27.3% | 4.6% | Base -1.0%, Novel -2.6% |

## 结论

**排序损失效果不佳**：
- Base mAP 下降 1.0% (27.3% vs 28.3%)
- Novel mAP 下降 2.6% (4.6% vs 7.2%)

**可能原因**：
1. 排序损失约束过强，干扰了检测任务学习
2. loss_weight=0.1 可能不是最优值
3. 三元组排序约束与层次化描述的组合需要进一步调优
4. 严重程度分级可能不完全适用于所有类别

## 相关文件

- 训练配置: `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_ranking.py`
- 排序损失: `yolo_world/models/losses/ranking_loss.py`
- 严重程度定义: `data/severity/tct_ngc_v3_severity.json`
- Checkpoint: `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_ranking/best_coco_bbox_mAP_epoch_44.pth`
