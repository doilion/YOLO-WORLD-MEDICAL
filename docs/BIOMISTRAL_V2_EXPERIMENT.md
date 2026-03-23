# BioMistral Expanded V1 vs V2 实验对比

## 实验概述

基于 BioMistral-7B 替代 CLIP 文本编码器的方案，对比 V1 (pure_stego) 和 V2 (expanded_v2) 两个版本的训练配置和效果差异。

- **V1 (pure_stego)**: 原始配置，纯自蒸馏方案
- **V2 (expanded_v2)**: 调优配置，调整了多个超参数

## 配置差异对比

| 参数 | V1 (pure_stego) | V2 (expanded_v2) |
|------|-----------------|-------------------|
| max_epochs | 70 | 50 |
| close_mosaic_epochs | 0 | 10 |
| batch_size_per_gpu | 32 | 8 |
| MLP dropout | 0.1 | 0.0 |
| negative_pressure | 0.6 | 0.4 |
| correspondence_loss weight | 1.0 | 100.0 |
| gradient clip max_norm | 10.0 | 5.0 |
| PipelineSwitchHook | 无 | 有 (epoch 40 切换) |

### V2 主要改动说明

1. **降低 batch_size (32→8)**: 减少显存压力，每个样本获得更多梯度信号
2. **大幅提升 correspondence_loss (1.0→100.0)**: 加强 STEGO 自蒸馏约束
3. **降低 negative_pressure (0.6→0.4)**: 减少对负样本的惩罚
4. **关闭 MLP dropout (0.1→0.0)**: 冻结编码器下不需要额外正则化
5. **添加 PipelineSwitchHook**: epoch 40 后切换训练 pipeline
6. **缩短训练 (70→50 epochs)**: 避免过拟合

## 实验结果

### 训练收敛

| 实验 | Best Epoch | 总 Epochs |
|------|-----------|-----------|
| V1 (pure_stego) | 35 | 63 |
| V2 (expanded_v2) | 36 | 50 |

### Base mAP (训练时验证集，排除 negative 类别)

| 实验 | Base mAP |
|------|----------|
| V1 (pure_stego) | **29.7%** |
| V2 (expanded_v2) | 29.4% |

### Base 类别逐类 AP 对比 (Best Epoch)

| Base 类别 | V1 (pure_stego) | V2 (expanded_v2) | 差异 |
|-----------|----------------|-------------------|------|
| ascus | 29.9% | 30.5% | +0.6% |
| asch | 21.3% | 21.8% | +0.5% |
| lsil | 29.5% | 30.2% | +0.7% |
| agc_adenocarcinoma_em | 44.5% | 44.6% | +0.1% |
| vaginalis | 21.4% | 22.5% | +1.1% |
| dysbacteriosis_herpes_act | 53.8% | 55.1% | +1.3% |
| ec | 18.0% | 18.7% | +0.7% |
| Serous effusion-Diseased cells | **31.2%** | 23.5% | -7.7% |
| Serous effusion-Breast cancer | **67.0%** | 61.6% | -5.4% |
| Thyroid gland-Papillary cancer | 56.5% | 56.6% | +0.1% |
| Thyroid gland-Suspicious for Malignancy | **44.0%** | 39.8% | -4.2% |
| Urine-SHGUC | 7.4% | **11.9%** | +4.5% |
| Urine-AUC | 1.7% | **6.2%** | +4.5% |
| respiratory tract-Diseased cells | 11.7% | 10.2% | -1.5% |
| respiratory tract-adenocarcinoma | 7.6% | 8.3% | +0.7% |

**Base 逐类分析**：
- 宫颈类 (ascus/asch/lsil/agc/vaginalis/dysbacteriosis/ec) 全部**微幅提升**
- 浆膜腔类 V2 **下降明显** (Diseased cells -7.7%, Breast cancer -5.4%)，可能因 correspondence_loss 权重过大导致浆膜腔域特征被压制
- 尿液类 V2 **显著提升** (SHGUC +4.5%, AUC +4.5%)，与 Novel 中 Urine-HGUC 的提升一致
- 甲状腺 Suspicious for Malignancy V2 下降 4.2%

### Novel mAP (零样本检测，11 个 novel 类别)

| 实验 | Novel mAP | Novel mAP_50 |
|------|-----------|-------------|
| V1 (pure_stego) | 6.7% | 9.2% |
| V2 (expanded_v2) | **8.2%** | **11.0%** |

### Novel 类别逐类 AP 对比

| Novel 类别 | V1 (pure_stego) | V2 (expanded_v2) | 差异 |
|-----------|----------------|-------------------|------|
| hsil_scc_omn | 6.5% | 5.9% | -0.6% |
| monilia | 0.0% | 0.0% | 0.0% |
| Serous effusion-Ovarian cancer | 3.0% | 0.5% | -2.5% |
| Serous effusion-adenocarcinoma | 0.6% | **8.9%** | +8.3% |
| Thyroid gland-Suspicious papillary cancer | 6.6% | 5.9% | -0.7% |
| Thyroid gland-AUC | 0.0% | 0.0% | 0.0% |
| Thyroid gland-Malignant tumour | 13.3% | **16.2%** | +2.9% |
| Thyroid gland-NS | 0.0% | 0.0% | 0.0% |
| Urine-HGUC | 39.4% | **51.0%** | +11.6% |
| respiratory tract-Squamous cell cinoma | 0.9% | 0.5% | -0.4% |
| respiratory tract-Small cell carcinoma | 3.4% | 1.9% | -1.5% |

## 分析

### V2 的改进

1. **Novel mAP 提升 22%** (6.7% → 8.2%)：V2 的配置调优在零样本泛化上更优
2. **Urine-HGUC 大幅提升** (39.4% → 51.0%)：该类本身与 base 中的 Urine-SHGUC/AUC 有语义关联，提升 correspondence_loss 权重加强了文本空间对齐
3. **Serous effusion-adenocarcinoma 显著提升** (0.6% → 8.9%)：低 negative_pressure 让模型更多关注正样本特征
4. **Thyroid gland-Malignant tumour 提升** (13.3% → 16.2%)

### V2 的不足

1. **Base mAP 略降** (29.7% → 29.4%)：correspondence_loss 过大可能轻微影响 base 类别检测
2. **部分 novel 类下降**：hsil_scc_omn、respiratory tract 类有小幅下降
3. **monilia、Thyroid gland-AUC、Thyroid gland-NS 仍为 0%**：这些类别样本极少或与 base 类别语义距离较大

### 关键发现

- **correspondence_loss 权重是关键超参**：从 1.0 提升到 100.0 显著改善了文本空间对齐，带来 Novel 泛化提升
- **降低 negative_pressure 有助于 Novel 泛化**：0.4 比 0.6 更适合零样本场景
- **Base/Novel 存在 trade-off**：V2 牺牲了 0.3% Base mAP 换取了 1.5% Novel mAP 提升

## 与历史实验对比

| # | 实验 | Base mAP | Novel mAP |
|---|------|----------|-----------|
| 1 | CLIP 基线 | **34.2%** | 3.7% |
| 6 | BiomedCLIP Expanded | 31.1% | 6.0% |
| 8 | BiomedCLIP 层次化 V2 (TBS) | 29.0% | **9.8%** |
| 11 | BioMistral V1 (pure_stego) | 29.7% | 6.7% |
| 12 | **BioMistral V2 (expanded_v2)** | 29.4% | 8.2% |

- BioMistral V2 的 Novel mAP (8.2%) 接近历史最佳 BiomedCLIP V2 TBS (9.8%)
- BioMistral 方案的优势：使用 LLM 生成的 Expanded 文本描述，不需要手工设计层次化属性

## 评估命令

```bash
# V1 (pure_stego) Novel 评估
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_biomistral_pure_stego_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomistral_pure_stego/best_coco_bbox_mAP_epoch_35.pth 4

# V2 (expanded_v2) Novel 评估
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_biomistral_expanded_v2_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomistral_expanded_v2/best_coco_bbox_mAP_epoch_36.pth 4
```
