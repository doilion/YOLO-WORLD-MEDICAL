# BioMistral-7B + STEGO 纯自蒸馏实验

## 实验信息

| 项目 | 值 |
|------|-----|
| 实验名称 | BioMistral-7B + STEGO 纯自蒸馏对齐 |
| 服务器 | 3090 (2× RTX 3090) |
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_biomistral_expanded.py` |
| 文本文件 | `data/text/tct_ngc_v3_expanded_base_classes.json` |
| 训练时间 | 2026-03-16 ~ 2026-03-19 |
| 总Epoch | 70 |
| Best Epoch | 35 |
| GPU | 2× RTX 3090 24GB |

## 实验目的

验证 BioMistral-7B（纯文本大语言模型，4096d）能否替代 CLIP 作为 YOLO-World 的文本编码器。

**核心挑战**: BioMistral 是纯语言模型，没有经过视觉-文本对比学习预训练，其特征空间与视觉空间完全不对齐。

**方法**: 参考 STEGO 论文（Hamilton et al., ICLR 2022）的 correspondence distillation，设计纯自蒸馏方案：
- Teacher = BioMistral 冻结特征的类间余弦相似度矩阵 F [31×31]
- Student = MLP 投影后特征的类间余弦相似度矩阵 S [31×31]
- Correspondence Loss = `-mean(clamp(S_ij, 0) * (F_ij - b))`，b=0.6
- 两阶段：离线 MLP 预对齐（保结构）→ 在线检测训练（+ correspondence 正则化）

## 方法详述

### 架构

```
BioMistral-7B (冻结, 离线预计算)
    → 31类 × 4096d embeddings (存为 .npy)
    → MLP 投影 (4096 → 2048 → 512, LayerNorm+GELU+Dropout)
    → L2 归一化 → 512d text features
    → YOLO-World 检测管线 (RepVL-PAN + ContrastiveHead)
```

### 训练配置

| 参数 | 值 |
|------|-----|
| batch_size | 32/GPU × 2GPU = 64 |
| lr | 2e-4 (AdamW) |
| image backbone lr_mult | 0.01 |
| MLP projection lr_mult | 0.1 |
| scheduler | cosine (lr_factor=0.01) |
| correspondence loss weight | 1.0 |
| negative_pressure (b) | 0.6 |
| close_mosaic_epochs | 0 (全程Mosaic) |

### Bug 修复记录

本实验过程中发现并修复了一个严重 bug，导致初始实验 mAP 仅 5%：

**Bug: batch 内文本顺序错位**
- `RandomLoadText` 对每个样本独立随机打乱类别顺序
- `PrecomputedLLMBackbone` 只读 batch 第一个样本的文本顺序，广播给整个 batch
- 导致除第一个样本外，GT label 和文本特征对应关系全部错位
- `CorrespondenceDistillationLoss` 也依赖 batch 内随机顺序，与 teacher 固定顺序不匹配

**修复**:
1. `PrecomputedLLMBackbone.forward()`: 每个样本独立处理文本顺序
2. `CorrespondenceDistillationLoss`: 通过 projection 引用直接在原始类别顺序上计算 S 矩阵
3. `YOLOWorldDetector.__init__()`: 自动链接 correspondence loss 到 backbone projection
4. Correspondence loss 前向时临时切 eval 模式关闭 dropout（try/finally 保证状态恢复）

**修复效果**: Base mAP 从 5.7% → 29.7%（提升 5 倍）

## 实验结果

### 整体性能

| 指标 | 值 |
|------|-----|
| **Base mAP** | **29.7%** |
| **Novel mAP** | **6.7%** |
| Base mAP@50 | 43.9% |
| Base mAP@75 | 34.3% |
| Novel mAP@50 | 9.2% |
| Novel mAP@75 | 7.6% |

### Base 类别详细结果 (15类，排除5个negative)

| 类别 | AP | mAP_50 |
|------|-----|--------|
| Serous effusion-Breast cancer | **67.0%** | 86.3% |
| Thyroid gland-Papillary cancer | **56.5%** | 77.7% |
| dysbacteriosis_herpes_act | **53.8%** | 73.6% |
| agc_adenocarcinoma_em | **44.5%** | 66.9% |
| Thyroid gland-Suspicious for Malignancy | **44.0%** | 63.7% |
| Serous effusion-Diseased cells | 31.2% | 44.6% |
| ascus | 29.9% | 47.3% |
| lsil | 29.5% | 48.3% |
| asch | 21.3% | 38.8% |
| vaginalis | 21.4% | 42.9% |
| ec | 18.0% | 30.7% |
| respiratory tract-Diseased cells | 11.7% | 15.4% |
| respiratory tract-adenocarcinoma | 7.6% | 9.7% |
| Urine-SHGUC | 7.4% | 9.7% |
| Urine-AUC | 1.7% | 2.3% |

### Novel 类别详细结果 (11类，零样本)

| 类别 | AP | mAP_50 |
|------|-----|--------|
| Urine-HGUC | **39.4%** | 50.2% |
| Thyroid gland-Malignant tumour | **13.3%** | 17.3% |
| Thyroid gland-Suspicious papillary cancer | 6.6% | 11.4% |
| hsil_scc_omn | 6.5% | 12.6% |
| respiratory tract-Small cell carcinoma | 3.4% | 4.5% |
| Serous effusion-Ovarian cancer | 3.0% | 3.3% |
| respiratory tract-Squamous cell cinoma | 0.9% | 1.5% |
| Serous effusion-adenocarcinoma | 0.6% | 0.6% |
| monilia | 0.0% | 0.0% |
| Thyroid gland-AUC | 0.0% | 0.0% |
| Thyroid gland-NS | 0.0% | 0.0% |

### 训练曲线 (Base mAP vs Epoch)

| Epoch | mAP | Epoch | mAP | Epoch | mAP |
|-------|------|-------|------|-------|------|
| 1 | 13.8% | 13 | 26.5% | 34 | 29.8% |
| 3 | 21.4% | 15 | **27.9%** | **35** | **29.7%** |
| 5 | 23.4% | 20 | 27.7% | 40 | 29.7% |
| 6 | 25.7% | 21 | 27.9% | 45 | 28.3% |
| 9 | 26.0% | 27 | 28.9% | 50 | 28.8% |
| 12 | 27.0% | 30 | 28.0% | 55 | 28.4% |

## 与之前实验对比

| # | 实验 | 文本编码器 | 文本格式 | Best Epoch | Base mAP | Novel mAP |
|---|------|-----------|----------|------------|----------|-----------|
| 1 | CLIP 基线 | CLIP (冻结) | 类名 | 56 | **34.2%** | 3.7% |
| 2 | BiomedCLIP 基线 | BiomedCLIP (冻结) | 类名 | 65 | 33.0% | 2.2% |
| 3 | BiomedCLIP 层次化 | BiomedCLIP (冻结) | 4属性 | 48 | 28.3% | 7.2% |
| 8 | BiomedCLIP 层次化 V2 | BiomedCLIP (冻结) | 4属性 V2 | 36 | 29.0% | **9.8%** |
| 6 | BiomedCLIP Expanded | BiomedCLIP (冻结) | Expanded | 37 | 31.1% | 6.0% |
| **11** | **BioMistral + STEGO** | **BioMistral (冻结) + MLP** | **Expanded** | **35** | **29.7%** | **6.7%** |

## 关键发现

1. **BioMistral 可以替代 CLIP**: Base mAP 29.7% 接近 CLIP 34.2%（差距 4.5%），证明纯文本 LLM 经过适当对齐后可用于视觉检测
2. **Novel 泛化能力**: Novel mAP 6.7% 优于 CLIP 基线 3.7%（+81%），说明 BioMistral 的医学语义知识有助于零样本检测
3. **Urine-HGUC 表现突出**: 39.4% AP（Novel 类中最高），可能因为与 base 类 Urine-SHGUC 语义高度相关
4. **Bug 修复是关键**: batch 文本顺序错位导致初始实验完全失败（5% mAP），修复后性能提升 5 倍
5. **STEGO 自蒸馏有效**: correspondence loss 保持了 BioMistral 类间语义结构，协助 MLP 学习合理的投影空间
6. **训练在 Epoch 35 饱和**: 之后 35 个 epoch 未超越最佳，说明 corr_loss weight 和 lr 可能需要调整

## 未来方向

1. **调参优化**: 降低 corr_loss weight（1.0→0.1），增大 MLP lr_mult（0.1→1.0），可能释放更多视觉对齐空间
2. **关闭 Mosaic**: 在最后 10 epoch 关闭 Mosaic 增强（close_mosaic_epochs=10），可能提升 1-2%
3. **层次化文本**: 将 BioMistral Expanded 文本替换为层次化 4 属性描述，可能进一步提升 Novel 性能
4. **更大 MLP**: 增加 MLP 容量（3层），或使用 Adapter 微调 BioMistral 最后几层

## 文件位置

- 训练配置: `configs/ours/yolo_world_l_tct_ngc_v3_biomistral_expanded.py`
- Base评估配置: `configs/eval/yolo_world_l_tct_ngc_v3_biomistral_expanded_base_eval.py`
- Novel评估配置: `configs/eval/yolo_world_l_tct_ngc_v3_biomistral_expanded_novel_eval.py`
- Expanded Base文本: `data/text/tct_ngc_v3_expanded_base_classes.json`
- Expanded Novel文本: `data/text/tct_ngc_v3_expanded_novel_classes.json`
- Checkpoint: `work_dirs/yolo_world_l_tct_ngc_v3_biomistral_pure_stego/best_coco_bbox_mAP_epoch_35.pth`
- BioMistral 嵌入: `data/embeddings/biomistral_expanded_4096.npy`
- 预对齐 MLP: `data/embeddings/prealigned_mlp.pth`
- 预对齐脚本: `scripts/prealign_biomistral_mlp.py`
- Correspondence Loss: `yolo_world/models/losses/correspondence_loss.py`
- PrecomputedLLMBackbone: `yolo_world/models/backbones/llm_text_backbone.py`
