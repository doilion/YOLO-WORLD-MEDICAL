# BioMistral-7B 替代 CLIP 实验问题分析

## 1. 实验概况

| 项目 | 值 |
|------|-----|
| 实验名称 | `yolo_world_l_tct_ngc_v3_biomistral_expanded` |
| 文本编码器 | BioMistral-7B 预计算 embedding + MLP 投影 (4096→2048→512) |
| 文本格式 | Expanded (每类1条英文扩展描述) |
| 训练环境 | 2× RTX 3090 24GB, batch=32/GPU |
| 优化器 | AdamW, base_lr=2e-4, weight_decay=0.05 |
| 学习率策略 | Cosine Annealing, warmup |
| 当前进度 | Epoch 20/70 |
| 预训练权重 | YOLO-World-L (O365+GoldG CLIP 预训练) |

### 架构

```
原始 YOLO-World:
  图像 → CSPDarknet → (P3,P4,P5)
  文本 → CLIP Text Encoder → [B, C, 512]  ← 已预训练的视觉-文本对齐空间
  → RepVL-PAN (图文融合) → Contrastive Head (点积匹配)

BioMistral 实验:
  图像 → CSPDarknet → (P3,P4,P5)
  文本 → 预计算 BioMistral embedding [C, 4096] → MLP(4096→2048→512) → [B, C, 512]
  → RepVL-PAN (图文融合) → Contrastive Head (点积匹配)
```

## 2. 训练结果

### 2.1 Base mAP 曲线 (验证集)

| Epoch | mAP | mAP_50 | 趋势 |
|-------|-----|--------|------|
| 2 | 3.0% | 4.5% | - |
| 3 | 3.8% | 5.5% | ↑ |
| 4 | 3.5% | 5.2% | ↓ |
| 5 | 4.6% | 6.3% | ↑ |
| 6 | 4.5% | 6.3% | → |
| 7 | 4.2% | 5.8% | ↓ |
| 8 | 3.7% | 5.3% | ↓ |
| 9 | 4.4% | 6.2% | ↑ |
| 10 | 3.9% | 5.5% | ↓ |
| 11 | 5.0% | 6.7% | ↑ |
| 12 | 4.5% | 6.4% | ↓ |
| 13 | 4.5% | 6.2% | → |
| 14 | 4.8% | 6.7% | ↑ |
| 15 | 4.4% | 6.5% | ↓ |
| 16 | 4.2% | 6.0% | ↓ |
| 17 | 4.5% | 6.6% | ↑ |
| 18 | 5.0% | 7.0% | ↑ |
| 19 | 5.0% | 7.1% | → |

**特征**: mAP 在 3.0%-5.0% 之间震荡，无明显上升趋势。Epoch 11、18、19 达到最高 5.0%。

### 2.2 与历史实验对比

| # | 实验 | 文本编码器 | Best Epoch | Base mAP | Novel mAP |
|---|------|-----------|------------|----------|-----------|
| 1 | CLIP 基线 | CLIP (冻结) | 56 | **34.2%** | 3.7% |
| 2 | BiomedCLIP 基线 | BiomedCLIP (冻结) | 65 | 33.0% | 2.2% |
| 3 | BiomedCLIP 层次化 V2 | BiomedCLIP (冻结) | 36 | 29.0% | **9.8%** |
| **→** | **BioMistral (当前)** | **BioMistral-7B + MLP** | **19** | **5.0%** | **未评估** |

**差距**: BioMistral 的 Base mAP (5.0%) 是 CLIP 基线 (34.2%) 的 **1/7**，是最弱实验 BiomedCLIP 层次化 V2 (29.0%) 的 **1/6**。

### 2.3 训练 Loss 曲线

| Epoch | Total Loss | loss_cls | loss_bbox | grad_norm |
|-------|-----------|----------|-----------|-----------|
| 2 | 398.3 | 224.5 | 100.0 | 1126 |
| 5 | 376.9 | 211.1 | 94.6 | 876 |
| 10 | 366.4 | 204.6 | 92.4 | 944 |
| 15 | 359.0 | 199.3 | 90.2 | 1026 |
| 19 | 355.9 | 198.1 | 89.6 | 1063 |

**异常信号**:
- Loss 下降极缓慢 (Epoch 2→19 仅从 398→356，下降 10.5%)
- `loss_cls` 持续在 198-224 之间，远高于正常水平
- `grad_norm` 始终在 900-1100，异常偏高（正常训练后期应降到 <100）
- Loss 数值本身异常大（正常 YOLO-World 训练 loss_cls 应在 1-10 量级）

### 2.4 各类别 AP 分析

| 类别 | Epoch 19 AP | 特征 |
|------|-----------|------|
| Thyroid-Papillary cancer | 30.5% | 唯一较好的类（形态独特） |
| ascus | 9.6% | 震荡剧烈 (2.9%-12.5%) |
| lsil | 8.3% | 震荡剧烈 |
| agc_adenocarcinoma_em | 2.8% | 极低 |
| Serous effusion-Breast cancer | 5.8% | 从 27.2% 跌到 5.8% |
| dysbacteriosis_herpes_act | 4.6% | 低 |
| Urine-SHGUC | 0.2% | 几乎为零 |
| Urine-AUC | 0.0% | 完全无法检测 |
| respiratory tract-adenocarcinoma | 0.2% | 几乎为零 |

**特征**: 大部分类别 AP < 10%，只有 Thyroid-Papillary cancer 达到 30%，说明模型几乎没有学到有效的类别区分能力。

## 3. 问题诊断

### 3.1 核心问题：跨模态对齐缺失

**CLIP/BiomedCLIP 能工作的原因**:
```
CLIP 训练: 400M 图文对 → Contrastive Learning → 图像和文本在同一嵌入空间
BiomedCLIP 训练: PubMed 图文对 → Contrastive Learning → 生物医学图文对齐

→ 文本特征天然与视觉特征兼容
→ YOLO-World 的 contrastive head (点积匹配) 直接可用
```

**BioMistral 的问题**:
```
BioMistral 训练: 纯文本语料 → Next Token Prediction → 只有语言语义空间
                  ❌ 从未见过任何图像
                  ❌ 输出空间与视觉完全不对齐

→ MLP(4096→512) 试图映射到视觉兼容空间
→ 但 2 层 MLP (~900K 参数) 无法补偿缺失的跨模态预训练
```

**类比**: 这就像用一个只读过医学教科书(文字)的人，让他通过一个简单的转换表，就能在显微镜下识别细胞。他虽然知道"LSIL 是低级别鳞状上皮内病变"，但不知道这在显微镜下长什么样。

### 3.2 预训练权重不兼容

```
加载的预训练权重: YOLO-World-L (CLIP 预训练)
  - backbone.image_model: ✅ 正常加载
  - neck (RepVL-PAN): ✅ 加载，但 attention 层是为 CLIP 512d 文本特征训练的
  - head (contrastive): ✅ 加载，但 logit_scale 等是为 CLIP 特征校准的
  - text_model: ❌ 完全跳过 (CLIP → BioMistral 架构不同)
  - projection (MLP): ❌ 随机初始化

问题: Neck 和 Head 期望接收 CLIP 空间的 512d 文本特征，
     但现在收到的是 MLP 随机映射的 512d 向量，
     分布和 CLIP 特征完全不同。
```

### 3.3 学习率分配问题

| 模块 | lr_mult | 实际 LR (epoch 19) | 角色 |
|------|---------|-------------------|------|
| backbone.image_model | 0.01 | ~1.7e-6 | 视觉特征提取 |
| backbone.text_model.projection (MLP) | 1.0 | ~1.7e-4 | 跨模态映射 |
| neck + head | 1.0 (默认) | ~1.7e-4 | 图文融合 + 检测 |

MLP 的学习率 1.7e-4 看似合理，但问题不在学习率，而在于：
- MLP 需要学习的是一个**跨模态对齐映射**，这本质上需要大量图文配对数据
- 目前只有 ~几万张医学细胞检测图像，且每张图只有 bbox 标注，没有 image-text pair
- 训练信号太弱（只有检测 loss 间接反传），MLP 很难收敛到好的映射

### 3.4 梯度范数异常偏高

```
正常训练 (CLIP 基线):
  前期 grad_norm: ~100-500
  后期 grad_norm: ~10-50

BioMistral 实验:
  前期 grad_norm: ~1200-1500
  后期 grad_norm: ~900-1100   ← Epoch 19 仍然很高!
```

**原因**: MLP 投影出的特征与 neck/head 期望的 CLIP 特征分布差异巨大，导致梯度信号混乱，模型在"挣扎"地试图弥合这个 gap，但力不从心。

### 3.5 Loss 数量级异常

```
正常 YOLO-World 训练:
  loss_cls 通常在 1-10 量级

BioMistral 实验:
  loss_cls 在 198-224 量级   ← 高 20-100 倍!
```

**原因**: Contrastive head 计算图文点积相似度时，BioMistral MLP 投出的文本特征几乎是"随机"的（相对于视觉特征），导致正样本的匹配分数极低，分类 loss 极高。

## 4. 技术验证

### 4.1 文本索引映射验证 ✅
所有 20 个 base 类的 expanded text 都能正确匹配到 class_info.json 中的索引，排除了映射错误的可能。

### 4.2 MLP 架构验证 ✅
```python
LLMProjectionMLP:
  LayerNorm(4096) → Linear(4096,2048) → GELU → Dropout(0.1) → Linear(2048,512) → L2 normalize
```
架构本身没有 bug，参数量 ~900K，初始化也合理 (Xavier + small init)。

### 4.3 数据流验证 ✅
- 预计算 embedding [31, 1, 4096] 正确加载
- RandomLoadText 的 shuffle + 重映射工作正常
- MLP 输出 [B, C, 512] L2 归一化，格式与 CLIP 兼容

## 5. 结论

### 5.1 根本原因

**BioMistral-7B 作为纯文本 LLM，其语义空间与视觉空间完全不对齐。一个 2 层 MLP 投影无法在小规模检测数据上学习到跨模态对齐映射。** 这不是调参能解决的架构性问题。

### 5.2 为什么之前的 Phase 0 语义分析结果是"好"的

Phase 0 验证的是 BioMistral 输出的**文本间语义距离**（如 LSIL 和 HSIL 比 LSIL 和 Normal 更近），这只说明 BioMistral 在**文本语义空间**内的关系是合理的。但这完全不等于这些特征能和**视觉特征**做对比匹配。

类比：两本不同语言的字典可以各自内部排列合理，但不代表可以直接用一本字典查另一本的词。

### 5.3 是否继续训练

从 Epoch 2 到 19 的趋势看：
- mAP 在 3%-5% 之间震荡，没有明显上升趋势
- Loss 下降极缓慢且数值异常偏高
- grad_norm 没有下降趋势

即使训练到 70 epoch，预期 Base mAP 也不太可能超过 10%，远低于可用水平 (>25%)。

## 6. 可能的改进方向

### 方案 A：放弃直接替换，用 BioMistral 增强文本描述 (推荐)
```
BioMistral 角色: 生成更好的医学文本描述
编码器: 仍用 CLIP/BiomedCLIP

流程: BioMistral 生成丰富描述 → BiomedCLIP 编码 → YOLO-World
优点: 利用 BioMistral 的医学知识，保留 CLIP 的视觉对齐
```

### 方案 B：知识蒸馏
```
用 BioMistral 的语义关系作为"教师"信号，
引导 BiomedCLIP 文本空间的类间距离，
而非直接替换特征。

具体: 添加 KL 散度损失，让 BiomedCLIP 的类间相似度矩阵
     接近 BioMistral 的类间相似度矩阵。
```

### 方案 C：更大的投影网络 + 更多对齐数据
```
将 MLP 替换为更大的投影网络 (Transformer 层)，
并引入额外的图文配对数据进行对齐预训练。

问题: 需要大量生物医学图文数据，工程成本高。
```

### 方案 D：两阶段训练
```
阶段1: 冻结 neck/head，只训练 MLP，用大 LR 让 MLP 先学到基本的空间映射
阶段2: 解冻 neck/head，联合微调

问题: 阶段1 缺少直接的对齐监督信号。
```

## 7. 建议

1. **停止当前训练** — 继续训练意义不大
2. **优先考虑方案 A** — 利用 BioMistral 生成更好的文本描述，配合 BiomedCLIP 编码，成本最低且已有 BiomedCLIP 层次化 V2 的成功经验 (Novel 9.8%)
3. **方案 B 作为次选** — 知识蒸馏方案可以在现有最佳模型 (BiomedCLIP 层次化 V2) 基础上进一步优化
