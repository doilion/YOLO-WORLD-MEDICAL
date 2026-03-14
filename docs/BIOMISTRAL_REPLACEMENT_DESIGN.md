# BioMistral-7B 替换 CLIP 文本编码器：设计文档

> **运行环境**: 3090 (RTX 3090 24GB)
>
> **状态**: 设计阶段
>
> **相关文档**:
> - `docs/2080_03/V3_BIOMEDCLIP_HIERARCHICAL_V4_EXPERIMENT.md` - 当前最佳 Novel 实验
> - `docs/HIERARCHICAL_V4_TEXT_OPTIMIZATION.md` - V4 文本优化设计

## 概述

将 YOLO-World 的文本编码器从 CLIP（通用视觉-语言模型）替换为 **BioMistral-7B**（PubMed 预训练的医学 LLM），通过 MLP 投影层将 4096 维输出压缩到 512 维，保持下游 Neck/Head 完全不变。

**核心假设**: CLIP 对病理术语（如 "koilocytotic changes"、"SHGUC"）缺乏语义理解，BioMistral 在 PubMed Central 上训练过大量病理学文献，对这些术语有更好的语义编码能力，可能提升 Novel 类别的零样本检测性能。

**一句话总结**:

```
原来:  文本 → CLIP (输出512维)          → Neck/Head
现在:  文本 → BioMistral (输出4096维)   → MLP投影(4096→512) → Neck/Head
```

---

## BioMistral-7B 适配度分析

### 模型信息

| 项目 | 值 |
|------|-----|
| 基座模型 | Mistral-7B (decoder-only, grouped-query attention) |
| 预训练数据 | PubMed Central Open Access 全文 (病理学、细胞学、肿瘤学等) |
| Hidden Size | 4096 |
| Layers | 32 |
| Attention Heads | 32 (KV heads 8) |
| 许可 | Apache 2.0 |
| HuggingFace ID | `BioMistral/BioMistral-7B` |

### 显存需求 (3090 24GB)

| 精度 | 模型显存 | 剩余给训练 | 可行性 |
|------|---------|-----------|--------|
| FP16 | ~14 GB | ~10 GB | 可行，batch_size=2-4 |
| INT8 | ~8 GB | ~16 GB | 舒适，batch_size=4-8 |
| INT4 | ~4.5 GB | ~19.5 GB | 充裕，接近原始 batch_size |

### 医学基准表现

在 10 项医学 QA 任务（MedQA, PubMedQA, MedMCQA, Clinical KG 等）上，BioMistral-7B 是同量级开源模型中表现最好的，3-shot 设定下在所有任务上超过 MedAlpaca-7B 和 MediTron-7B。

### 对本项目的关键优势

BioMistral 在 PubMed Central 上训练过大量病理学文献，对 "SHGUC"、"koilocytotic changes"、"papillary thyroid carcinoma"、"adenocarcinoma" 等术语有真实的语义理解，这是 CLIP 完全不具备的。

---

## 整体方案架构

```
Phase 0: 验证实验（1天）
  ├── CLIP vs BioMistral 语义结构对比
  └── go/no-go 决策

Phase 1: 离线 Embedding 提取（1天）
  ├── 31类 × 多条描述 → BioMistral → mean pool → 4096d 向量
  └── 保存为 .npy 缓存

Phase 2: 投影层训练 + YOLO-World 联合微调
  ├── 冻结 BioMistral + 可训练 MLP(4096→512)
  └── YOLO-World 检测训练

Phase 3: 评估
  ├── 20 base 类检测 mAP
  └── 11 novel 类零样本 mAP
```

---

## 技术方案详解

### Pipeline 架构图

#### 路径 A — 在线编码（训练时实时计算）

```
输入: 类别文本描述
  ["Adenocarcinoma: large cells with...", "HSIL: high-grade...", ...]
                            │
                            ▼
                ┌───────────────────────┐
                │   BioMistral-7B       │
                │   (冻结, FP16/INT4)    │
                │                       │
                │  Tokenizer → Token IDs│
                │       │               │
                │       ▼               │
                │  32层 Transformer      │
                │       │               │
                │       ▼               │
                │  last_hidden_state    │
                │  [B×N, seq_len, 4096] │
                │       │               │
                │  mean pooling(去pad)   │
                │       │               │
                │       ▼               │
                │  [B×N, 4096]          │
                └───────┬───────────────┘
                        │
                        ▼
              ┌──────────────────┐
              │  MLP 投影层(可训练) │
              │                  │
              │  LayerNorm(4096) │
              │       │         │
              │  Linear(4096→2048)│
              │       │         │
              │     GELU        │
              │       │         │
              │  Dropout(0.1)   │
              │       │         │
              │  Linear(2048→512)│
              └──────┬──────────┘
                     │
                     ▼
              L2 Normalize
                     │
                     ▼
              reshape → [B, N, 512]
                     │
                     ▼
        ┌────────────────────────────┐
        │  txt_feats 送入下游         │
        │  Neck (RepVL-PAN) + Head   │
        │  与图像特征做跨模态融合       │
        └────────────────────────────┘
```

#### 路径 B/C — 离线预计算（推荐）

```
 ========= 离线阶段（只跑一次）=========

  每个类别 × 多条描述文本
  ┌─────────────────────────────┐
  │ 类别0: ["描述1", "描述2", ...] │
  │ 类别1: ["描述1", "描述2", ...] │
  │ ...                         │
  └─────────┬───────────────────┘
            │
            ▼
   BioMistral-7B (FP16, 单次推理)
            │
       mean pooling
            │
            ▼
   保存为 .npy 文件
   shape: [C, N_desc, 4096]
   (C=类别数, N_desc=每类描述数)


 ========= 训练阶段（每个epoch）=========

   加载 .npy 文件
            │
            ▼
  ┌────────────────────────────────┐
  │  路径B: PrecomputedLLMBackbone │──→ 查表 + MLP投影(可训练)
  │  路径C: SimpleYOLOWorldDetector│──→ nn.Parameter 可微调
  └─────────┬──────────────────────┘
            │
      每个类随机选1条描述 (文本增强)
            │
            ▼
      MLP投影 (4096→512)
            │
      L2 Normalize
            │
            ▼
      [B, N, 512]
            │
            ▼
      Neck + Head (与 CLIP 方案完全一样)
```

### 三种集成路径对比

| 路径 | 实现方式 | 训练时显存 | 文本增强 | 推荐场景 |
|------|---------|-----------|---------|---------|
| A: 在线编码 | `BioMistralTextBackbone` 在 `MultiModalYOLOBackbone` 中 | 高 (~14GB FP16) | 支持动态文本 | 最终方案 |
| B: 离线 + LLMBackbone | `PrecomputedLLMBackbone` 加载 `.npy` | 低 (仅 MLP) | 随机采样描述 | **推荐 — 快速验证** |
| C: SimpleYOLOWorldDetector | `nn.Parameter` 嵌入 | 最低 | 不支持 | Prompt Tuning |

**推荐路径**: 先用 B 做快速验证，效果好再考虑 A。

### 维度匹配约束

以下三个维度**必须严格一致**，否则 einsum 运算报 shape 错误：

```
LLMProjectionMLP.output_dim = 512
         ↕
neck.guide_channels = 512        (MaxSigmoidAttnBlock.guide_fc 输入维度)
         ↕
bbox_head.head_module.embed_dims = 512   (ContrastiveHead 文本维度)
```

完整维度链: BioMistral hidden(4096) → MLP → 512 → guide_fc → embed_channels(128/256/512 per FPN level)

---

## Phase 0: 验证实验

**目标**: 验证核心假设 — CLIP 对病理术语的编码是否接近随机，BioMistral 是否有合理的医学语义结构。

**文件**: `scripts/verify_embedding_quality.py`

**方法**:
1. 用 V3 的 31 个类别的详细描述文本（取自 `data/text/tct_ngc_v3_hierarchical_v2_base_classes.json` 和对应 novel 文件）
2. 分别用 CLIP 和 BioMistral 编码
3. 计算类间余弦相似度矩阵
4. 对比关键语义对的相似度

**关键语义对预期**:

| 类别对 | CLIP 预期 | BioMistral 预期 | 医学含义 |
|--------|----------|----------------|---------|
| Urine-SHGUC ↔ Urine-HGUC | ~0.3 (无区分) | >0.8 (高度相似) | 同为高级别尿路上皮 |
| Urine-SHGUC ↔ Urine-Negative | ~0.3 (无区分) | <0.3 (明确区分) | 恶性 vs 正常 |
| LSIL ↔ HSIL_SCC | ~0.3 (无区分) | ~0.6 (中高相似) | 同为宫颈鳞状上皮异常 |
| Normal ↔ HSIL_SCC | ~0.3 (无区分) | <0.3 (明确区分) | 正常 vs 高级别恶性 |

**Go/No-Go 判断标准**:
- **Go**: BioMistral 相似度矩阵方差显著大于 CLIP，关键语义对符合医学预期
- **No-Go**: BioMistral 相似度分布与 CLIP 差异不大

**BioMistral 特殊处理 — 双向注意力**:

BioMistral 是 decoder-only 模型（因果注意力），直接用作文本编码器效果不佳。需要 monkey-patch 去掉 causal mask：

```python
import types

def _no_causal_mask(self, *args, **kwargs):
    return None
model._update_causal_mask = types.MethodType(_no_causal_mask, model)
```

**INT4 量化**（在 2080 Ti 上运行时需要）:

```python
from transformers import BitsAndBytesConfig
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
```

3090 24GB 可直接用 FP16，无需量化。

---

## Phase 1: 离线 Embedding 提取

**目标**: 提取 V3 全部 31 类（20 base + 11 novel）的 BioMistral 文本嵌入并缓存。

**文件**: `scripts/extract_biomistral_embeddings.py`

**输入**: 每个类别 5-10 条不同粒度的描述文本（短标签 + TBS 格式详细描述）

**输出**:
- `data/embeddings/biomistral_raw_4096.npy` — shape `[31, max_desc, 4096]`
- `data/embeddings/class_info.json` — 类别元信息（ID、split、描述数等）

**Embedding 提取方法**:
1. Tokenize 文本（max_length=256）
2. 过 BioMistral 得到 `last_hidden_state [N, seq_len, 4096]`
3. Attention mask 加权 mean pooling → `[N, 4096]`
4. L2 归一化
5. 保存原始 4096 维向量（投影在训练时做，可以端到端学习）

**文本来源**: 可复用项目现有的 `data/text/tct_ngc_v3_hierarchical_v2_*_classes.json` 中的描述，或编写新的自然语言描述。

---

## Phase 2: 代码修改

### 新增文件清单

| 文件路径 | 用途 |
|---------|------|
| `yolo_world/models/layers/llm_projection.py` | MLP 投影层 (4096→2048→512) |
| `yolo_world/models/backbones/llm_text_backbone.py` | 预计算 LLM Embedding 的语言 Backbone |
| `configs/ours/yolo_world_l_tct_ngc_v3_biomistral.py` | 训练配置 |
| `configs/eval/yolo_world_l_tct_ngc_v3_biomistral_base_eval.py` | Base 评估配置 |
| `configs/eval/yolo_world_l_tct_ngc_v3_biomistral_novel_eval.py` | Novel 评估配置 |
| `scripts/verify_embedding_quality.py` | Phase 0 验证脚本 |
| `scripts/extract_biomistral_embeddings.py` | Phase 1 提取脚本 |

### 修改文件清单

| 文件路径 | 修改内容 |
|---------|---------|
| `yolo_world/models/layers/__init__.py` | 添加 `LLMProjectionMLP` 导出 |
| `yolo_world/models/backbones/__init__.py` | 添加 `PrecomputedLLMBackbone` 导出 |

### 2.1 LLMProjectionMLP — MLP 投影层

**文件**: `yolo_world/models/layers/llm_projection.py`

**设计**:
```python
@MODELS.register_module()
class LLMProjectionMLP(BaseModule):
    """LLM 4096d → YOLO-World 512d 投影层"""
    # LayerNorm(4096) → Linear(4096, 2048) → GELU → Dropout(0.1) → Linear(2048, 512)
    # 最后一层小权重初始化 (std=0.01)，避免初始投影值过大
    # 输出 L2 归一化
```

**关键参数**:
- `input_dim=4096` — BioMistral hidden size
- `hidden_dim=2048` — 中间层
- `output_dim=512` — 必须等于 `text_channels`
- `dropout=0.1`
- `normalize=True` — L2 归一化输出

### 2.2 PrecomputedLLMBackbone — 预计算 Embedding 的语言 Backbone

**文件**: `yolo_world/models/backbones/llm_text_backbone.py`

**设计**:
```python
@MODELS.register_module()
class PrecomputedLLMBackbone(BaseModule):
    """加载预计算的 LLM embeddings + MLP 投影"""
    # 加载 .npy → register_buffer('raw_embeddings')
    # 训练时: 每个类随机采样1条描述 (文本增强)
    # 评估时: 使用指定描述 (desc_index_for_eval)
    # forward() 返回 [1, num_classes, 512]
    # forward_text() 兼容 HuggingCLIPLanguageBackbone 接口
```

**接口兼容性**:
- `forward(text=None)` — 忽略 text 参数，直接从预计算 buffer 取嵌入
- `forward_text(text=None)` — 别名，兼容现有调用链
- 输出 shape `[1, N, 512]` 与 CLIP 一致

**关键参数**:
- `embeddings_path` — `.npy` 文件路径
- `class_info_path` — `class_info.json` 路径
- `projection_cfg` — MLP 投影层配置 dict
- `num_train_classes=20` — V3 base 类数
- `num_test_classes=31` — V3 全部类数
- `augment_descriptions=True` — 训练时随机采样描述
- `desc_index_for_eval=1` — 评估时用第几条描述

### 2.3 训练配置

**文件**: `configs/ours/yolo_world_l_tct_ngc_v3_biomistral.py`

**命名规则**: 遵循 `yolo_world_l_tct_ngc_v3_{encoder}_{feature}.py`

**关键配置**:

```python
text_channels = 512
num_train_classes = 20   # V3 base
num_test_classes = 31    # V3 base + novel

model = dict(
    type='YOLOWorldDetector',
    mm_neck=True,
    backbone=dict(
        type='MultiModalYOLOBackbone',
        image_model=dict(type='YOLOv8CSPDarknet', ...),  # 不变
        text_model=dict(
            type='PrecomputedLLMBackbone',
            embeddings_path='data/embeddings/biomistral_raw_4096.npy',
            class_info_path='data/embeddings/class_info.json',
            projection_cfg=dict(
                type='LLMProjectionMLP',
                input_dim=4096, hidden_dim=2048, output_dim=512),
            num_train_classes=20,
            num_test_classes=31)),
    neck=dict(type='YOLOWorldDualPAFPN', guide_channels=512, ...),  # 不变
    bbox_head=dict(..., embed_dims=512, ...))                        # 不变
```

**数据集**: V3 划分
- 训练标注: `/root/datasets/TCT_NGC/annotations/train_base.json` (20 base 类)
- 测试标注: `/root/datasets/TCT_NGC/annotations/test_base.json` / `test_novel.json`

### 2.4 差异化学习率

```python
optim_wrapper = dict(
    optimizer=dict(type='AdamW', lr=2e-4, weight_decay=0.05),
    paramwise_cfg=dict(custom_keys={
        'backbone.image_model': dict(lr_mult=0.01),           # 视觉骨干: 小学习率
        'backbone.text_model.raw_embeddings': dict(lr_mult=0.0),  # LLM嵌入: 冻结
        'backbone.text_model.projection': dict(lr_mult=1.0),     # MLP投影: 正常
        'neck': dict(lr_mult=1.0),
        'bbox_head': dict(lr_mult=1.0),
        'logit_scale': dict(weight_decay=0.0),
    }))
```

### 2.5 训练参数

| 参数 | 值 | 说明 |
|------|-----|------|
| max_epochs | 70 | 与现有实验一致 |
| close_mosaic_epochs | 0 | 不关闭 Mosaic |
| save_epoch_intervals | 1 | 每 epoch 保存 |
| max_keep_ckpts | -1 | 保留所有 checkpoint |
| batch_size_per_gpu | 8 | 离线方案不占额外显存 |
| accumulative_counts | 2 | 有效 batch = 8×GPU数×2 |
| 混合精度 | 是 (--amp) | |

---

## Phase 3: 评估

### 评估配置

分别创建 base_eval 和 novel_eval 配置（遵循项目规范）:
- `configs/eval/yolo_world_l_tct_ngc_v3_biomistral_base_eval.py`
- `configs/eval/yolo_world_l_tct_ngc_v3_biomistral_novel_eval.py`

使用 `ExcludeClassCocoMetric` 自动排除 negative 类别。

### 评估命令

```bash
# 训练
./tools/dist_train.sh \
    configs/ours/yolo_world_l_tct_ngc_v3_biomistral.py 8 --amp

# Base 评估
./tools/dist_test.sh \
    configs/eval/yolo_world_l_tct_ngc_v3_biomistral_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomistral/best_coco_bbox_mAP_epoch_XX.pth 8

# Novel 评估
./tools/dist_test.sh \
    configs/eval/yolo_world_l_tct_ngc_v3_biomistral_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomistral/best_coco_bbox_mAP_epoch_XX.pth 8
```

### 对比基线

| # | 实验 | 文本编码器 | 文本格式 | Base mAP | Novel mAP |
|---|------|-----------|----------|----------|-----------|
| 1 | CLIP 基线 | CLIP (冻结) | 类名 | **34.2%** | 3.7% |
| 2 | BiomedCLIP 基线 | BiomedCLIP (冻结) | 类名 | 33.0% | 2.2% |
| 8 | BiomedCLIP 层次化 V2 (TBS) | BiomedCLIP (冻结) | 4属性 V2 | 29.0% | **9.8%** |
| 10 | BiomedCLIP 层次化 V4 | BiomedCLIP (冻结) | 4属性 V4 | 27.5% | 7.9% |
| **NEW** | **BioMistral (离线)** | **BioMistral (冻结)** | **TBS 描述** | **?** | **?** |

**成功标准**: Novel mAP > 9.8%（超过当前最佳的 BiomedCLIP 层次化 V2）

---

## 预训练权重加载策略

从 YOLO-World 预训练 checkpoint 加载时，`text_model` 相关权重会因维度不匹配被自动跳过（CLIP 512d vs MLP 投影 4096d 输入）。这是正常的：

- 视觉骨干 + Neck + Head: 从预训练初始化
- MLP 投影层: 从头训练

如需精确控制:
```python
ckpt = torch.load('pretrained/yolo_world_v2_l.pth')
state = {k: v for k, v in ckpt['state_dict'].items() if 'text_model' not in k}
model.load_state_dict(state, strict=False)
```

---

## 文件结构总结

```
YOLO-World/
├── yolo_world/models/
│   ├── backbones/
│   │   ├── __init__.py                 # 添加 PrecomputedLLMBackbone
│   │   ├── mm_backbone.py              # 不修改
│   │   └── llm_text_backbone.py        # 新增: 预计算 LLM Backbone
│   └── layers/
│       ├── __init__.py                 # 添加 LLMProjectionMLP
│       └── llm_projection.py           # 新增: MLP 投影层
├── configs/
│   ├── ours/
│   │   └── yolo_world_l_tct_ngc_v3_biomistral.py          # 新增: 训练配置
│   └── eval/
│       ├── yolo_world_l_tct_ngc_v3_biomistral_base_eval.py  # 新增: Base 评估
│       └── yolo_world_l_tct_ngc_v3_biomistral_novel_eval.py # 新增: Novel 评估
├── scripts/
│   ├── verify_embedding_quality.py      # 新增: Phase 0 验证
│   └── extract_biomistral_embeddings.py # 新增: Phase 1 提取
├── data/
│   ├── embeddings/                      # 新增目录
│   │   ├── biomistral_raw_4096.npy      # Phase 1 输出
│   │   └── class_info.json              # 类别元信息
│   └── text/                            # 现有文本定义 (可复用)
│       ├── tct_ngc_v3_hierarchical_v2_base_classes.json
│       └── tct_ngc_v3_hierarchical_v2_novel_classes.json
└── docs/
    └── BIOMISTRAL_REPLACEMENT_DESIGN.md  # 本文档
```

---

## 注意事项

1. **Causal Mask 移除**: BioMistral 是 Mistral 架构（Sliding Window Attention），monkey-patch `_update_causal_mask` 需要验证是否完全去除了因果约束
2. **device_map 与 DDP**: 在线方案中 `device_map="auto"` 与多卡 DDP 冲突，单卡没问题；离线方案不存在此问题
3. **3090 vs 2080**: 3090 24GB 可直接用 FP16，无需 INT4 量化；离线方案下显存与 CLIP 基线一致

---

*文档创建时间: 2026-03-10*
*运行环境: 3090*
