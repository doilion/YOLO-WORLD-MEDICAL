# GLIP vs YOLO-World 零样本检测能力对比分析

> 分析日期：2026年1月
> 目的：深入分析为什么 GLIP 在 TCT_NGC V3 数据集上的零样本泛化能力优于 YOLO-World

## 1. 实验结果回顾

### 1.1 总体性能对比

| 方法 | 文本编码器 | Base mAP | Novel mAP | 最佳 Epoch |
|------|-----------|----------|-----------|------------|
| **GLIP** | BERT (训练) | 31.7% | **13.8%** | 24 |
| Grounding DINO | BERT (冻结) | 32.2% | 10.3% | 18 |
| YOLO-World (CLIP) | CLIP (冻结) | **34.2%** | 3.7% | 56 |
| YOLO-World (BiomedCLIP 层次化) | BiomedCLIP (冻结) | 28.3% | 7.2% | 48 |

### 1.2 关键 Novel 类别性能

| Novel 类别 | GLIP | YOLO-World 最佳 | 差距 |
|------------|------|-----------------|------|
| Urine-HGUC | 59.7% | 46.3% | +13.4% |
| Thyroid-Malignant tumour | **53.8%** | 0.5% | +53.3% |
| respiratory-Small cell carcinoma | **32.1%** | 0.5% | +31.6% |
| hsil_scc_omn | 0.1% | 6.3% | -6.2% |

**关键发现**：GLIP 在多个 Novel 类别上大幅领先，尤其是 Thyroid-Malignant 和 respiratory-Small cell。

---

## 2. 架构对比

### 2.1 整体架构

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              GLIP 架构                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   Image ──→ Swin-T ──→ FPN ──→ VLDyHead (6层) ──→ 检测结果                  │
│                              ↑↓                                             │
│   Text ───→ BERT ────────────┘  (双向融合 × 30次)                           │
│                                                                             │
│   特点:                                                                     │
│   - 6层 DyHead，每层都做双向跨模态融合                                        │
│   - 5个尺度 (P3-P7)，每个尺度都参与融合                                       │
│   - 总计 6×5 = 30 次双向注意力交互                                           │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                           YOLO-World 架构                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   Image ──→ CSPDarknet ──→ RepVL-PAN ──→ YOLOWorldHead ──→ 检测结果         │
│                              ↑↓                                             │
│   Text ───→ CLIP ────────────┘  (双向融合，但深度有限)                       │
│                                                                             │
│   特点:                                                                     │
│   - Top-Down: 文本→图像 (3次)                                               │
│   - Text Enhancement: 图像→文本 (1次，27个池化特征)                          │
│   - Bottom-Up: 增强文本→图像 (3次)                                          │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 双向融合机制对比

**两者都有双向融合**，但实现方式和深度不同：

#### GLIP: BiMultiHeadAttention

```python
class BiMultiHeadAttention:
    """双向多头注意力 - GLIP 核心"""

    def forward(self, v, l):
        # 视觉查询语言 (V→L)
        Q_v = self.v_proj(v)
        K_l = self.l_proj(l)
        V_l = self.values_l_proj(l)
        attn_v2l = softmax(Q_v @ K_l.T / sqrt(d))
        delta_v = attn_v2l @ V_l

        # 语言查询视觉 (L→V)
        Q_l = self.l_proj(l)  # 复用
        K_v = self.v_proj(v)  # 复用
        V_v = self.values_v_proj(v)
        attn_l2v = softmax(Q_l @ K_v.T / sqrt(d))
        delta_l = attn_l2v @ V_v

        # 双向更新
        v_out = v + gamma_v * delta_v
        l_out = l + gamma_l * delta_l

        return v_out, l_out  # 两者都更新！
```

#### YOLO-World: ImagePoolingAttentionModule

```python
class ImagePoolingAttentionModule:
    """图像池化注意力 - YOLO-World 的 Text Enhancement"""

    def forward(self, text_features, image_features):
        # 池化多尺度图像特征
        # 每个尺度 3×3 池化，3个尺度共 27 个特征
        pooled_img = [pool(proj(x)) for x, proj, pool in ...]
        pooled_img = concat(pooled_img)  # [B, 27, D]

        # 文本查询图像 (只有 L→V 方向)
        Q = self.query(text_features)     # [B, num_classes, D]
        K = self.key(pooled_img)          # [B, 27, D]
        V = self.value(pooled_img)        # [B, 27, D]

        attn = softmax(Q @ K.T / sqrt(d))  # [B, num_classes, 27]
        x = attn @ V

        # 更新文本特征
        return x * scale + text_features  # 只更新文本！
```

### 2.3 关键差异总结

| 特性 | GLIP | YOLO-World |
|------|------|------------|
| **融合方向** | 双向 (V↔L) | 双向，但不对称 |
| **融合次数** | 30次 (6层×5尺度) | 7次 (3+1+3) |
| **图像→文本次数** | 30次 | **1次** |
| **图像特征粒度** | 全分辨率 (H×W) | **27个池化特征** |
| **文本编码器** | BERT (默认训练) | CLIP (默认冻结) |
| **迭代深度** | 逐层迭代加深 | 单次融合 |

---

## 3. 为什么这些差异导致零样本性能差距？

### 3.1 图像→文本融合深度不足

```
GLIP:
  文本特征经过30次迭代调整
  → 可以充分适应当前图像的视觉内容
  → Novel 类别的文本可以"借用"图像中相似区域的信息

YOLO-World:
  文本特征只调整1次，且用的是27个粗粒度特征
  → 调整能力有限
  → Novel 类别更依赖预训练编码器的先验知识
```

### 3.2 池化导致空间信息丢失

```
GLIP:
  每个空间位置 (如 80×80=6400个) 都能查询到相关的文本 token
  → 细粒度的区域-词对齐
  → 可以发现图像中与 Novel 类别相似的区域

YOLO-World:
  只用27个池化特征来更新文本
  → 空间细节丢失
  → 难以建立精确的区域-类别对应
```

### 3.3 文本编码器训练的影响

```
GLIP:
  BERT 在 Base 类别上微调
  → 学习医学细胞的语义表示
  → 类别间的语义关系可迁移到 Novel

YOLO-World:
  CLIP 权重固定
  → 只能依赖预训练知识
  → 对医学领域的适应性差
```

### 3.4 具体案例分析

以 **Urine-HGUC** (Novel) 为例：

| 条件 | GLIP | YOLO-World |
|------|------|------------|
| Base 类中有 Urine-SHGUC | ✓ | ✓ |
| HGUC 与 SHGUC 语义相似 | BERT 能理解 | CLIP 理解较弱 |
| 图像中有类似形态 | 30次融合可发现 | 1次融合难以发现 |
| **结果** | 59.7% mAP | 46.3% mAP |

---

## 4. 配置对比

### 4.1 GLIP 训练配置

```yaml
# /root/code/GLIP/configs/pretrain/glip_A_Swin_T_O365.yaml

MODEL:
  META_ARCHITECTURE: "GeneralizedVLRCNN"
  RPN_ARCHITECTURE: "VLDYHEAD"

  BACKBONE:
    CONV_BODY: "SWINT-FPN-RETINANET"
    FREEZE_CONV_BODY_AT: -1  # 不冻结

  LANGUAGE_BACKBONE:
    FREEZE: False  # 关键：BERT 默认训练
    MODEL_TYPE: "bert-base-uncased"

  DYHEAD:
    CHANNELS: 256
    NUM_CONVS: 6  # 6层融合
    USE_CHECKPOINT: True  # 梯度检查点节省显存

    FUSE_CONFIG:
      TYPE: "MHA-B"  # Multi-Head Attention Bidirectional
      USE_DOT_PRODUCT_TOKEN_LOSS: True

SOLVER:
  BASE_LR: 0.0001
  LANG_LR: 0.00001  # 文本编码器用较低学习率
```

### 4.2 YOLO-World 训练配置

```python
# /root/code/YOLO-World/configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical.py

model = dict(
    backbone=dict(
        text_model=dict(
            type='HierarchicalBiomedCLIPLanguageBackbone',
            frozen_modules=['all'],  # 关键：文本编码器冻结
        )),
    neck=dict(
        type='YOLOWorldDualPAFPN',
        text_enhancder=dict(  # 只有1个 Text Enhancement 模块
            type='ImagePoolingAttentionModule',
            embed_channels=256,
            num_heads=8,
            pool_size=3)),  # 3×3 池化
)
```

---

## 5. 可能的改进方向

### 5.1 增加图像→文本融合深度

| 方案 | 实现方式 | 预期效果 | 显存影响 |
|------|----------|----------|----------|
| 多次 Text Enhancement | 在 Top-Down 每层都做 | 中-高 | 中等增加 |
| 迭代融合 (参数共享) | 同一模块调用多次 | 中 | 少量增加 |
| 迭代融合 (独立参数) | 多个模块堆叠 | 高 | 显著增加 |

### 5.2 提升融合粒度

```python
# 当前: 27个池化特征
pooled_img = AdaptiveMaxPool2d((3, 3))  # 每尺度 9 个

# 改进: 更多特征
pooled_img = AdaptiveMaxPool2d((7, 7))  # 每尺度 49 个，共 147 个
# 或者不池化，直接用全分辨率 (显存代价高)
```

### 5.3 训练文本编码器

```python
# 当前: 完全冻结
frozen_modules=['all']

# 改进: 部分训练
frozen_modules=[]
paramwise_cfg=dict(
    custom_keys={
        'backbone.text_model': dict(lr_mult=0.1),  # 0.1x 学习率
    })
```

### 5.4 显存优化

如果增加融合深度，可以用 Gradient Checkpointing：

```python
import torch.utils.checkpoint as checkpoint

class IterativeBiAttention(nn.Module):
    def __init__(self, num_iters=6):
        self.shared_attn = BiAttentionBlock(...)
        self.num_iters = num_iters

    def forward(self, v, l):
        for i in range(self.num_iters):
            v, l = checkpoint.checkpoint(self.shared_attn, v, l)
        return v, l
```

**显存-时间权衡**：

| 方案 | 参数量 | 显存 | 训练时间 |
|------|--------|------|----------|
| 无 checkpoint | 6X | 12X | 1T |
| 有 checkpoint | 6X | ~3X | 1.3T |
| 参数共享 + checkpoint | 1X | ~2X | 1.3T |

---

## 6. 结论

### 6.1 核心发现

1. **GLIP 和 YOLO-World 都有双向融合**，但深度和强度差异巨大
2. **图像→文本融合是关键**：GLIP 30次 vs YOLO-World 1次
3. **池化损失空间信息**：27个特征 vs 全分辨率
4. **文本编码器训练**：GLIP 默认训练，YOLO-World 默认冻结

### 6.2 YOLO-World 的 trade-off

```
YOLO-World 设计目标: 实时检测 + 开放词汇
    ↓
牺牲: 深度跨模态融合 (为了速度)
    ↓
结果: Base 性能好 (34.2%)，Novel 性能弱 (3.7-7.2%)
```

### 6.3 建议

如果零样本泛化是核心目标：
- 考虑切换到 GLIP 作为 baseline
- 或在 YOLO-World 上实现更深的融合机制（代价是速度下降）

如果需要平衡速度和零样本能力：
- 增加 Text Enhancement 次数（如 3-6 次）
- 提升池化分辨率（如 7×7）
- 部分训练文本编码器

---

## 7. 相关文件

| 文件 | 说明 |
|------|------|
| `/root/code/GLIP/configs/pretrain/glip_A_Swin_T_O365.yaml` | GLIP 基础配置 |
| `/root/code/GLIP/configs/odinw_13/tct_ngc_v3_base.yaml` | GLIP TCT_NGC V3 配置 |
| `/root/code/GLIP/maskrcnn_benchmark/modeling/rpn/vldyhead.py` | GLIP VLDyHead 实现 |
| `/root/code/GLIP/maskrcnn_benchmark/utils/fuse_helper.py` | GLIP BiAttention 实现 |
| `/root/code/YOLO-World/yolo_world/models/necks/yolo_world_pafpn.py` | YOLO-World RepVL-PAN |
| `/root/code/YOLO-World/yolo_world/models/layers/yolo_bricks.py` | YOLO-World 融合模块 |
