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
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_base.py 8 --amp

# 测试
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_base_eval.py <checkpoint> 8

# 单GPU测试
python tools/test.py <config> <checkpoint>

# 监控显存
watch -n 0.5 nvidia-smi
```

## 数据集

| 数据集 | 路径 | 类别数 |
|-------|------|--------|
| all_5 (17类) | `/root/datasets/all_5/` | 17 base |
| TCT_NGC (23+8类) | `/root/datasets/TCT_NGC/` | 23 base + 8 novel |
| TCT_NGC_V2 (22+9类) | `/root/datasets/TCT_NGC_v2/` | 22 base + 9 novel (域划分) |

**标注格式**: COCO JSON (`annotations/train_base.json`, `annotations/test_base.json`)

### TCT_NGC V1 vs V2 对比

| 特性 | V1 | V2 |
|------|-----|-----|
| 划分策略 | 随机划分 | **按域划分** |
| Base | 23类 (5个negative) | 22类 (宫颈+浆膜腔+甲状腺) |
| Novel | 8类 | 9类 (尿液+呼吸道整域) |

V2设计目的：测试**真正的跨域泛化能力**，模型在宫颈/浆膜腔/甲状腺上训练，零样本检测完全未见的尿液和呼吸道细胞。

## 配置文件

**训练配置** (`configs/ours/`):
- `yolo_world_l_tct_ngc_base.py` - TCT_NGC 23类训练 (V1)
- `yolo_world_l_tct_ngc_v2_base.py` - TCT_NGC_V2 22类训练 (V2, 域划分)
- `yolo_world_l_with_base.py` - 17类基础训练

**评估配置** (`configs/eval/`):
- `yolo_world_l_tct_ngc_base_eval.py` / `novel_eval.py` - V1评估
- `yolo_world_l_tct_ngc_v2_base_eval.py` / `novel_eval.py` - V2评估

**文本定义** (`data/text/`):
- `tct_ngc_base_classes.json` / `novel_classes.json` - V1类别
- `tct_ngc_v2_base_classes.json` / `novel_classes.json` - V2类别

## 架构

```
YOLOWorldDetector
├── backbone: MultiModalYOLOBackbone
│   ├── image_model: YOLOv8 CSPDarknet
│   └── text_model: HuggingCLIPLanguageBackbone (frozen)
├── neck: YOLOWorldDualPAFPN (视觉-文本融合)
└── bbox_head: YOLOWorldHead (文本引导分类)
```

**关键文件**:
- `yolo_world/models/detectors/yolo_world.py` - 主检测器
- `yolo_world/models/backbones/mm_backbone.py` - 多模态backbone
- `yolo_world/models/necks/yolo_world_pafpn.py` - 特征融合
- `yolo_world/evaluation/exclude_class_metric.py` - 排除类别评估器

## 当前训练配置特点

```python
# 文本编码器: 完全冻结，不训练
text_model=dict(
    type='HuggingCLIPLanguageBackbone',
    model_name='openai/clip-vit-base-patch32',
    frozen_modules=['all'],
)

# 文本输入: 仅类别名称 (无多描述)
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
```

## 显存优化

- `--amp`: 混合精度训练
- `frozen_modules=['all']`: 冻结文本编码器
- `accumulative_counts`: 梯度累积

## 实验性特性 (configs_old/)

- **SAVPE编码器**: 视觉条件提取
- **Sparsemax聚合**: 稀疏文本选择
- **Conch编码器**: 病理学专用 (需Python 3.9)

详见 `docs/SAVPE_SPARSEMAX_INTEGRATION.md`

## 重要目录

```
configs/ours/        # 主要训练配置
configs/eval/        # 评估配置
configs_old/         # 历史/实验配置 (保留)
data/text/           # 类别文本定义
work_dirs/           # 训练输出
pretrained_models/   # 预训练权重
```
