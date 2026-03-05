# TCT_NGC V3 BiomedCLIP 层次化 V4 实验总结

> **运行环境**: 2080_03 (8× RTX 2080 Ti 11GB)
>
> **实验时间**: 2026-01-29 ~ 2026-02-01
>
> **相关文档**:
> - `docs/TCT_NGC_Experiments_Summary.md` - 全部实验的综合对比
> - `docs/HIERARCHICAL_V4_TEXT_OPTIMIZATION.md` - V4 文本优化设计文档

## 概述

本实验使用 **BiomedCLIP 文本编码器** 配合 **V4 层次化医学描述**（自然语言优化版本）进行训练。V4 版本的核心改进是**用自然语言程度词替代具体数值**，解决了 CLIP 类模型无法理解数值语义的问题。

## 实验动机

### V4 优化背景

通过对 BiomedCLIP 数值理解能力的测试，我们发现：

| 问题 | 发现 |
|------|------|
| 数值区分度 | `N/C ratio 0.3` vs `N/C ratio 0.9` 相似度高达 **0.99+** |
| 自然语言区分度 | `very low` vs `very high` 相似度 **0.976**，区分度更好 |
| 方差对比 | 自然语言方差是数值的 **73 倍** |

### V4 vs V1 对比

| 对比项 | V1 层次化 | V4 层次化 |
|--------|----------|----------|
| N/C 比例 | `N/C ratio >1:2` | `High N/C ratio` |
| 核增大 | `Nucleus 3-4x enlarged` | `Markedly enlarged nucleus` |
| 细胞尺寸 | `cells 40-60um` | 删除具体尺寸 |
| 细胞数量 | `<5 cells` | `Few cells` |

---

## 配置信息

| 项目 | 值 |
|------|-----|
| 配置文件 | `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4.py` |
| 工作目录 | `work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4/` |
| 最佳权重 | `best_coco_bbox_mAP_epoch_18.pth` |

### 文本编码器设置

```python
text_model=dict(
    type='HierarchicalBiomedCLIPLanguageBackbone',
    model_name='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
    frozen_modules=['all'],  # BiomedCLIP 完全冻结
    num_attr_types=4,        # morphology, nuclear, cytoplasm, key_features
    embed_dim=512,
    num_heads=8,
    dropout=0.1,
    residual_alpha=0.3,      # 初始残差权重
    freeze_fusion=False,     # 融合层可学习
)
```

### 文本输入格式

**类型**: V4 层次化医学描述 (4属性: morphology, nuclear, cytoplasm, key_features)

**文件**: `data/text/tct_ngc_v3_hierarchical_v4_base_classes.json`

**V4 格式特点**: `domain_class-attribute: Domain. Keywords.`

**Base 类别示例** (ascus):
```json
[
    "cervical_ascus-morphology: Cervical. Atypical squamous cells. Single or small clusters. Variable cell shape. Slightly larger than intermediate cells. Indistinct borders.",
    "cervical_ascus-nuclear: Cervical. Mildly enlarged nucleus. Minimal hyperchromasia. Mild nuclear membrane irregularity. Finely granular chromatin.",
    "cervical_ascus-cytoplasm: Cervical. Abundant mature cytoplasm. Slightly increased N/C ratio. Dense orangeophilic staining. No distinct halo.",
    "cervical_ascus-key_features: Cervical. Mild nuclear enlargement. Subtle membrane irregularity. Minimal hyperchromasia. Squamous differentiation."
]
```

**Novel 类别示例** (Urine-HGUC):
```json
[
    "urine_hguc-morphology: Urine. Single dispersed cells. Discohesive. Pleomorphic shapes. Oval, elongated, or plasmacytoid cells. Non-superficial.",
    "urine_hguc-nuclear: Urine. Markedly enlarged nucleus. Severe hyperchromasia. Markedly irregular membrane. Coarse clumped chromatin. Eccentric nucleus.",
    "urine_hguc-cytoplasm: Urine. Scant cytoplasm. Very high N/C ratio. Dense or vacuolated. Nucleus occupies most of cell.",
    "urine_hguc-key_features: Urine. Very high N/C ratio. Severe hyperchromasia. Irregular membrane. Coarse chromatin. Many atypical cells. Malignant urothelial."
]
```

### 训练参数

| 参数 | 值 |
|------|-----|
| 总 Epochs | 70 |
| 最佳 Epoch | **18** |
| Base LR | 5e-5 |
| Batch Size | 4 × 8 GPU = 32 |
| 梯度累积 | 4 (有效 batch = 128) |
| 优化器 | AdamW |
| Weight Decay | 0.05 |
| 混合精度 | 是 (--amp) |

### 冻结/训练状态

| 模块 | 状态 | 学习率 |
|------|------|--------|
| YOLOv8 Backbone (图像) | 训练 | 1x |
| BiomedCLIP (文本基座) | **冻结** | 0 |
| 层次化融合层 | 训练 | **10x** |
| YOLOWorldDualPAFPN (Neck) | 训练 | 1x |
| YOLOWorldHead | 训练 | 1x |

**融合层组件** (高学习率 10x):
- `attr_type_embed`: 属性类型嵌入
- `cross_attn`: 跨属性注意力
- `fusion_query`: 融合查询向量
- `output_proj`: 输出投影
- `norm1`, `norm2`: 层归一化
- `alpha`: 残差权重

---

## 结果

### 总体性能

| 评估集 | mAP | mAP_50 | mAP_75 | Best Epoch |
|--------|-----|--------|--------|------------|
| **Base** (排除 negative) | **27.5%** | 40.6% | 31.4% | 18 |
| **Novel** (零样本) | **7.9%** ✨ | 9.7% | 9.3% | - |

### Base 各类别详细表现 (15类，排除 5 个 negative)

| 类别 | mAP | mAP_50 | mAP_75 | 域 |
|------|-----|--------|--------|-----|
| Serous effusion-Breast cancer | **68.9%** | 85.1% | 79.4% | 浆膜腔 |
| dysbacteriosis_herpes_act | 49.8% | 71.2% | 60.0% | 宫颈 |
| Thyroid gland-Suspicious for Malignancy | 40.2% | 57.4% | 47.8% | 甲状腺 |
| agc_adenocarcinoma_em | 35.5% | 55.0% | 39.6% | 宫颈 |
| Thyroid gland-Papillary cancer | 35.5% | 52.7% | 40.5% | 甲状腺 |
| lsil | 28.7% | 46.7% | 32.4% | 宫颈 |
| Serous effusion-Diseased cells | 28.6% | 39.5% | 33.9% | 浆膜腔 |
| ascus | 26.9% | 43.7% | 30.1% | 宫颈 |
| respiratory tract-Diseased cells | 26.3% | 36.1% | 31.1% | 呼吸道 |
| Urine-SHGUC | 18.5% | 25.5% | 23.2% | 尿液 |
| vaginalis | 17.9% | 37.0% | 13.3% | 宫颈 |
| ec | 16.4% | 27.7% | 18.4% | 宫颈 |
| Urine-AUC | 13.1% | 17.7% | 14.6% | 尿液 |
| asch | 6.8% | 12.8% | 6.6% | 宫颈 |
| respiratory tract-adenocarcinoma | **0.2%** | 0.3% | 0.3% | 呼吸道 |

### Novel 各类别详细表现 (11类，零样本)

| 类别 | mAP | mAP_50 | mAP_75 | 域 | 备注 |
|------|-----|--------|--------|-----|------|
| **Urine-HGUC** | **43.5%** | 55.5% | 55.5% | 尿液 | 与 Base 中 Urine-SHGUC 语义相近 |
| Serous effusion-Ovarian cancer | 20.8% | 24.4% | 24.4% | 浆膜腔 | |
| Serous effusion-adenocarcinoma | 15.9% | 15.9% | 15.9% | 浆膜腔 | |
| hsil_scc_omn | 3.8% | 7.8% | 3.2% | 宫颈 | |
| Thyroid gland-Malignant tumour | 1.6% | 2.2% | 2.2% | 甲状腺 | |
| respiratory tract-Small cell carcinoma | 1.0% | 1.1% | 1.1% | 呼吸道 | |
| monilia | 0.0% | 0.0% | 0.0% | 宫颈 | |
| Thyroid gland-Suspicious papillary cancer | 0.0% | 0.0% | 0.0% | 甲状腺 | |
| Thyroid gland-AUC | 0.0% | 0.0% | 0.0% | 甲状腺 | |
| Thyroid gland-NS | 0.0% | 0.0% | 0.0% | 甲状腺 | |
| respiratory tract-Squamous cell cinoma | 0.0% | 0.0% | 0.0% | 呼吸道 | |

---

## 与其他实验对比

| # | 实验 | 文本编码器 | 文本格式 | Best Epoch | Base mAP | Novel mAP | 服务器 |
|---|------|-----------|----------|------------|----------|-----------|--------|
| 1 | CLIP 基线 | CLIP (冻结) | 类名 | 56 | **34.2%** | 3.7% | 2080_02 |
| 2 | BiomedCLIP 基线 | BiomedCLIP (冻结) | 类名 | 65 | 33.0% | 2.2% | 2080_05 |
| 3 | BiomedCLIP 层次化 V1 | BiomedCLIP (冻结) | 4属性 TBS | 48 | 28.3% | 7.2% | 2080_02 |
| 4 | BiomedCLIP 层次化 (训练) | BiomedCLIP (训练) | 4属性 | 16 | 28.2% | 5.6% | 2080_05 |
| 5 | BiomedCLIP 层次化 + 排序 | BiomedCLIP (冻结) | 4属性 | 44 | 27.3% | 4.6% | 2080_05 |
| 6 | BiomedCLIP Expanded | BiomedCLIP (冻结) | Expanded | 37 | 31.1% | 6.0% | 2080_03 |
| 7 | CLIP 层次化 V2 | CLIP (冻结) | 4属性 V2 | 35 | 28.5% | 6.1% | 2080_03 |
| **8** | **BiomedCLIP 层次化 V4** | BiomedCLIP (冻结) | 4属性 自然语言 | **18** | 27.5% | **7.9%** ✨ | **2080_03** |

### 关键发现

1. **Novel mAP 7.9% 是目前所有实验中的最佳结果**
   - 比 BiomedCLIP 层次化 V1 (7.2%) 提升了 **0.7%**
   - 比 CLIP 基线 (3.7%) 提升了 **4.2%**
   - V4 自然语言优化有效提升了零样本泛化能力

2. **收敛速度显著加快**
   - Best epoch 18，比 V1 的 48 epoch 快了 **2.7 倍**
   - 模型在早期就达到最佳，后期没有显著改善
   - 可能原因：自然语言描述更符合 BiomedCLIP 的预训练分布

3. **Base 性能略有下降**
   - V4 (27.5%) vs V1 (28.3%)，下降 0.8%
   - 属于 Base-Novel 权衡的正常范围
   - 最佳 Base 仍然是 CLIP + 类名 (34.2%)

4. **Urine-HGUC 持续表现优异**
   - V4: 43.5%，V1: 50.4%，略有下降
   - 该类别跨所有实验表现都很好，因为与 Base 类别 Urine-SHGUC 语义高度相似

5. **浆膜腔类别 Novel 提升明显**
   - Serous effusion-Ovarian cancer: 20.8% (V4) vs 0.0% (V1)
   - Serous effusion-adenocarcinoma: 15.9% (V4) vs 0.0% (V1)
   - 自然语言描述帮助模型更好地理解浆膜腔恶性肿瘤特征

---

## 训练曲线观察

- **Epoch 1-18**: mAP 快速上升
- **Epoch 18**: 达到最佳 Base mAP (27.5%)
- **Epoch 19-70**: mAP 波动但未能超越最佳

---

## 训练命令

```bash
# 训练
./tools/dist_train.sh \
    configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4.py \
    8 --amp

# Base 评估
./tools/dist_test.sh \
    configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4/best_coco_bbox_mAP_epoch_18.pth \
    8

# Novel 评估
./tools/dist_test.sh \
    configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4/best_coco_bbox_mAP_epoch_18.pth \
    8
```

---

## 文件结构

```
configs/
├── ours/
│   └── yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4.py       # 训练配置
├── eval/
│   ├── yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4_base_eval.py   # Base 评估
│   └── yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4_novel_eval.py  # Novel 评估

data/text/
├── tct_ngc_v3_hierarchical_v4_base_classes.json    # V4 层次化 Base 类别描述
└── tct_ngc_v3_hierarchical_v4_novel_classes.json   # V4 层次化 Novel 类别描述

work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v4/
├── best_coco_bbox_mAP_epoch_18.pth          # 最佳权重
└── *.log                                     # 训练日志
```

---

## 结论

BiomedCLIP + 层次化 V4 实验结果表明：

1. **V4 自然语言优化有效**
   - Novel mAP 7.9%，创造了新的最佳记录
   - 验证了"用自然语言替代数值"的优化方向正确
   - BiomedCLIP 对自然语言程度词（mild/moderate/severe）的理解优于数值

2. **训练效率大幅提升**
   - 最佳 epoch 从 48 降至 18，训练时间缩短 60%+
   - 自然语言描述更符合预训练分布，收敛更快

3. **Base-Novel 权衡**
   - Base 27.5%，略低于 V1 的 28.3%
   - Novel 7.9%，高于 V1 的 7.2%
   - 符合零样本学习的典型权衡模式

4. **推荐方案更新**:
   - **最佳 Base 性能**: OpenAI CLIP + 简单类名 (34.2%)
   - **最佳 Novel 泛化**: **BiomedCLIP + 层次化 V4 (7.9%)** ✨
   - **平衡方案**: BiomedCLIP + Expanded (31.1% / 6.0%)

5. **后续方向**:
   - 探索 V4 文本 + ICMF 融合模块的组合效果
   - 尝试对 Novel 类别困难样本进行针对性文本优化
   - 研究 Adapter 微调对 V4 格式的增益

---

*文档创建时间: 2026-02-02*
*运行环境: 2080_03*
