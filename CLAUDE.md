# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

**医学细胞检测项目** - 基于 YOLO-World 的开放词汇目标检测，专门用于医学图像中的细胞识别。

| 项目信息 | 值 |
|---------|-----|
| 主分支 | master |
| Python环境 | yolo-world (Python 3.8) |
| GPU配置 | 8× RTX 2080 Ti 11GB |
| 框架 | MMDetection 3.0 + MMYOLO 0.6 |

## 常用命令

```bash
# 训练 (8 GPU, 混合精度)
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v2_base.py 8 --amp

# 测试 (需要指定checkpoint路径)
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v2_base_eval.py work_dirs/<exp>/epoch_X.pth 8

# 单GPU测试
python tools/test.py <config> <checkpoint>

# 单GPU训练 (调试用)
python tools/train.py configs/ours/yolo_world_l_tct_ngc_v2_base.py --work-dir work_dirs/debug

# 监控显存
watch -n 0.5 nvidia-smi

# 恢复训练
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v2_base.py 8 --amp --resume

# 代码检查
pre-commit run --all-files
flake8 yolo_world/ --max-line-length=79
```

## 数据集

| 数据集 | 路径 | 类别数 |
|-------|------|--------|
| all_5 (17类) | `/root/datasets/all_5/` | 17 base |
| TCT_NGC (23+8类) | `/root/datasets/TCT_NGC/` | 23 base + 8 novel |
| TCT_NGC_V2 (22+9类) | `/root/datasets/TCT_NGC_v2/` | 22 base + 9 novel (域划分) |
| TCT_NGC_V3 (20+11类) | `/root/datasets/TCT_NGC/` | 20 base + 11 novel (可检测性划分) |

**标注格式**: COCO JSON (`annotations/train_base.json`, `annotations/test_base.json`)

### TCT_NGC V1/V2/V3 对比

| 特性 | V1 | V2 | V3 |
|------|-----|-----|-----|
| 划分策略 | 随机划分 | **按域划分** | **可检测性驱动** |
| Base | 23类 (5个negative) | 22类 (宫颈+浆膜腔+甲状腺) | 20类 (5域混合) |
| Novel | 8类 | 9类 (尿液+呼吸道整域) | 11类 (低AP类) |
| 数据源 | TCT_NGC | TCT_NGC_v2 | TCT_NGC (v2标注) |

- **V2目的**: 测试跨域泛化能力，模型在宫颈/浆膜腔/甲状腺训练，零样本检测尿液和呼吸道
- **V3目的**: 将V1中AP较低的难检测类移至Novel，测试对困难类别的泛化能力

## 配置文件

**训练配置** (`configs/ours/`):
- `yolo_world_l_tct_ngc_base.py` - TCT_NGC 23类训练 (V1)
- `yolo_world_l_tct_ngc_v2_base.py` - TCT_NGC_V2 22类训练 (V2, 域划分)
- `yolo_world_l_tct_ngc_v2_base_train_text.py` - V2 + 训练文本编码器
- `yolo_world_l_tct_ngc_v3_base.py` - TCT_NGC 20类训练 (V3, 可检测性划分)
- `yolo_world_l_tct_ngc_v3_biomedclip.py` - V3 + BiomedCLIP (冻结)
- `yolo_world_l_tct_ngc_v3_biomedclip_hierarchical.py` - V3 + BiomedCLIP 层次化 (冻结)
- `yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text.py` - V3 + BiomedCLIP 层次化 (训练)
- `yolo_world_l_with_base.py` - 17类基础训练
- `yolo_world_l_with_base_train_text.py` - 17类 + 训练文本编码器

**评估配置** (`configs/eval/`):
- `yolo_world_l_tct_ngc_base_eval.py` / `novel_eval.py` - V1评估
- `yolo_world_l_tct_ngc_v2_base_eval.py` / `novel_eval.py` - V2评估
- `yolo_world_l_tct_ngc_v3_base_eval.py` / `novel_eval.py` - V3评估
- `yolo_world_l_tct_ngc_v3_biomedclip_base_eval.py` / `novel_eval.py` - V3 BiomedCLIP评估
- `yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_train_text_base_eval.py` / `novel_eval.py` - V3 BiomedCLIP层次化评估

**文本定义** (`data/text/`):
- `tct_ngc_base_classes.json` / `novel_classes.json` - V1类别
- `tct_ngc_v2_base_classes.json` / `novel_classes.json` - V2类别
- `tct_ngc_v3_base_classes.json` / `novel_classes.json` - V3类别 (简单类名)
- `tct_ngc_v3_hierarchical_base_classes.json` / `novel_classes.json` - V3层次化描述 (4属性)

## 架构

```
YOLOWorldDetector
├── backbone: MultiModalYOLOBackbone
│   ├── image_model: YOLOv8 CSPDarknet (P3/P4/P5 多尺度特征)
│   └── text_model: 可选编码器
│       ├── HuggingCLIPLanguageBackbone (通用CLIP)
│       ├── BiomedCLIPLanguageBackbone (医学BiomedCLIP)
│       └── HierarchicalBiomedCLIPLanguageBackbone (层次化4属性)
├── neck: YOLOWorldDualPAFPN (视觉-文本融合)
└── bbox_head: YOLOWorldHead (文本引导分类)
```

**核心数据流**:
1. 图像 → CSPDarknet → P3[256,H/8], P4[512,H/16], P5[512,H/32]
2. 文本 → CLIP/BiomedCLIP → txt_feats[B, num_classes, 512]
3. (P3,P4,P5) + txt_feats → DualPAFPN (Cross-Attention融合)
4. 融合特征 → YOLOWorldHead → 检测结果

**关键文件**:
- `yolo_world/models/detectors/yolo_world.py` - 主检测器 (`extract_feat`处理多模态)
- `yolo_world/models/backbones/mm_backbone.py` - 多模态backbone和文本编码器
  - `HuggingCLIPLanguageBackbone` - 通用CLIP文本编码器
  - `BiomedCLIPLanguageBackbone` - BiomedCLIP文本编码器
  - `HierarchicalBiomedCLIPLanguageBackbone` - 层次化4属性融合
- `yolo_world/models/necks/yolo_world_pafpn.py` - PAFPN特征融合
- `yolo_world/evaluation/custom_coco_metric.py` - 自定义评估器 (ExcludeClassCocoMetric)
- `yolo_world/datasets/transformers.py` - 数据转换 (HierarchicalLoadText, HierarchicalRandomLoadText)

## 文本编码器选项

### 1. CLIP (默认)
```python
text_model=dict(
    type='HuggingCLIPLanguageBackbone',
    model_name='openai/clip-vit-base-patch32',
    frozen_modules=['all'],  # 冻结
)
```

### 2. BiomedCLIP (医学领域)
```python
text_model=dict(
    type='BiomedCLIPLanguageBackbone',
    model_name='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
    frozen_modules=['all'],  # 冻结
)
```

### 3. BiomedCLIP 层次化 (4属性融合)
```python
text_model=dict(
    type='HierarchicalBiomedCLIPLanguageBackbone',
    model_name='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
    frozen_modules=[],       # 可选: [] 训练, ['all'] 冻结
    num_attr_types=4,        # morphology, nuclear, cytoplasm, key_features
    embed_dim=512,
    num_heads=8,
    dropout=0.1,
    residual_alpha=0.3,
)
```

## 当前训练配置特点

```python
# 训练参数
base_lr = 5e-5
train_batch_size_per_gpu = 8
accumulative_counts = 2  # 有效batch = 8×8×2 = 128
```

## 评估说明

**ExcludeClassCocoMetric**: 评估时自动排除 negative 类别

```python
# V1: 5个negative类别
# V2: 3个negative类别 (normal, Serous effusion-Negative, Thyroid-Negative)
# V3: 5个negative类别 (normal, Serous effusion-Negative, Thyroid-Negative, Urine-Negative, respiratory tract-Negative)
```

## 显存优化

- `--amp`: 混合精度训练
- `frozen_modules=['all']`: 冻结文本编码器
- `accumulative_counts`: 梯度累积

## V3 BiomedCLIP 实验结果

| 实验 | 文本输入 | BiomedCLIP | 最佳Epoch | Base mAP | Novel mAP |
|------|----------|------------|-----------|----------|-----------|
| BiomedCLIP (冻结) | 类名 | 冻结 | 65/100 | **33.0%** | 2.2% |
| BiomedCLIP 层次化 + 训练 | 4属性描述 | 训练(0.1x) | 16/80 | 28.2% | **5.6%** |

**关键发现**:
- 冻结 BiomedCLIP 在 Base 类别上表现更好 (33.0% vs 28.2%)
- 训练 BiomedCLIP 在 Novel 零样本泛化上更好 (5.6% vs 2.2%)
- 小数据集上训练大模型容易过拟合，导致早期达峰 (epoch 16)

详见 `docs/V3_BIOMEDCLIP_EXPERIMENTS.md`

## 排序损失 (Ranking Loss)

通过医学严重程度等级约束文本嵌入空间结构，提升零样本泛化能力。

**核心文件**:
- `yolo_world/models/losses/ranking_loss.py` - 排序损失实现
- `yolo_world/models/dense_heads/yolo_world_ranking_head.py` - 带排序损失的检测头
- `data/severity/tct_ngc_v3_severity.json` - 严重程度定义

**严重程度分级示例** (基于 TBS 分级):
```
宫颈: normal(0) → ascus(1) → lsil(2) → asch(3) → hsil/agc(4)
尿液: Negative(0) → AUC(1) → SHGUC(2) → HGUC(3)
```

**配置示例**:
```python
bbox_head=dict(
    type='YOLOWorldRankingHead',
    ranking_loss=dict(
        type='MedicalRankingLoss',
        severity_path='data/severity/tct_ngc_v3_severity.json',
        base_margin=0.1,
        margin_scale=0.05,
        loss_weight=0.1,  # 可调整: 0.05(保守), 0.2(强约束)
    ),
)
```

## 实验状态

### 正在进行

| 服务器 | 实验 | 配置文件 | 状态 |
|--------|------|----------|------|
| 2080_05 | BiomedCLIP 层次化 + 排序损失 | `yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_ranking.py` | 🔄 训练中 |
| 2080_02 | CLIP 层次化 + 排序损失 | `yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking.py` | 🔄 训练中 |
| 2080_03 | CLIP 层次化 (冻结) 无排序 | `yolo_world_l_tct_ngc_v3_clip_hierarchical.py` | 🔄 训练中 |

### 待跑实验 (按优先级)

| 优先级 | 实验 | 配置文件 | 状态 | 说明 |
|--------|------|----------|------|------|
| ~~1~~ | ~~CLIP 层次化 (冻结) 无排序~~ | - | ✅ 2080_03 在跑 | 作为 CLIP+排序 的 baseline |
| 2 | 调整排序损失权重 (0.05/0.2) | 需修改 | ❌ 未跑 | 等当前实验结果 |
| **3** | 冻结 BiomedCLIP + 排序损失 (无层次化) | 需创建 | ❌ 未跑 | 测试排序损失是否需要层次化 |
| 4 | 序数排序损失 (MedicalOrdinalRankingLoss) | 需创建 | ❌ 未跑 | 更简单的排序约束 |

### 已完成实验

| 实验 | Base mAP | Novel mAP | 服务器 |
|------|----------|-----------|--------|
| CLIP (冻结) + 类名 | **34.2%** | 3.7% | 2080_02 |
| BiomedCLIP (冻结) + 类名 | 33.0% | 2.2% | 2080_05 |
| BiomedCLIP 层次化 (冻结) | 28.3% | **7.2%** | 2080_02 |
| BiomedCLIP 层次化 (训练 0.1x) | 28.2% | 5.6% | 2080_05 |

## 待做实验详情

### 1. CLIP 层次化 (冻结) 无排序 [优先级高]
- **目的**: 作为 CLIP+排序损失 的 baseline
- **配置**: 需创建 `yolo_world_l_tct_ngc_v3_clip_hierarchical.py`
- **需要**: 新增 `HierarchicalCLIPLanguageBackbone` 到 `mm_backbone.py`

### 2. 调整排序损失权重
当前 `loss_weight=0.1`，可尝试：
- `loss_weight=0.05` - 更保守，减少对检测损失的干扰
- `loss_weight=0.2` - 更强约束，强化特征空间结构

### 3. 冻结 BiomedCLIP + 排序损失 (无层次化) [优先级高]
- **目的**: 测试排序损失对简单类名输入的效果
- **配置**: 基于 `yolo_world_l_tct_ngc_v3_biomedclip.py` 添加 ranking_loss
- **对比**: 确认是否需要层次化描述配合排序损失

### 4. 序数排序损失 (MedicalOrdinalRankingLoss)
- 已实现但未测试 (`ranking_loss.py`)
- 更简单的排序约束: 直接强制同域类别按严重程度排序
- 可能更稳定，适合类别数较少的场景
```python
ranking_loss=dict(
    type='MedicalOrdinalRankingLoss',
    severity_path='data/severity/tct_ngc_v3_severity.json',
    margin=0.1,
    loss_weight=0.1,
)
```

## 实验性特性 (configs_old/)

- **SAVPE编码器**: 视觉条件提取 (双输出: visual_condition + visual_guidance)
- **Sparsemax聚合**: 稀疏文本选择，避免"四不像"问题
- **Conch编码器**: 病理学专用 (需Python 3.9)

详见 `docs/SAVPE_SPARSEMAX_INTEGRATION.md`

## 预计算文本特征 (可选)

节省2-4GB显存，训练速度提升20-30%:

```bash
# 提取CLIP特征
python tools/extract_text_features.py \
    --text-path data/text/tct_ngc_v2_base_classes.json \
    --output embeddings/tct_ngc_v2_base.pth \
    --encoder clip
```

## 重要目录

```
configs/ours/        # 主要训练配置 (V3 BiomedCLIP推荐)
configs/eval/        # 评估配置 (base/novel分开评估)
configs_old/         # 历史/实验配置 (SAVPE, Conch等)
data/text/           # 类别文本定义 JSON
work_dirs/           # 训练输出 (checkpoints, logs)
pretrained_models/   # 预训练权重
docs/                # 文档 (实验记录、设计文档等)
```

## 新增配置注意事项

创建新配置时需同步修改:
1. `configs/ours/` - 训练配置 (定义模型、数据集、优化器)
2. `configs/eval/` - 评估配置 (指定test数据集、评估器)
3. `data/text/` - 类别文本JSON (与标注类别ID对应)

**类别ID映射**: COCO JSON的category_id从1开始，内部索引从0开始，`cat_ids`负责映射。

## 常见调试

```bash
# 检查数据集类别
python -c "import json; d=json.load(open('/root/datasets/TCT_NGC_v2/annotations/train_base.json')); print([c['name'] for c in d['categories']])"

# 检查text定义
python -c "import json; print(json.load(open('data/text/tct_ngc_v2_base_classes.json')))"

# 验证配置文件语法
python -c "from mmengine.config import Config; c=Config.fromfile('configs/ours/yolo_world_l_tct_ngc_v2_base.py'); print('OK')"
```
