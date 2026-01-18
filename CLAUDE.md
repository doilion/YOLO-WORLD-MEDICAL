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
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_base.py 8 --amp

# 测试 (需要指定checkpoint路径)
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_base_eval.py work_dirs/<exp>/epoch_X.pth 8

# 单GPU测试
python tools/test.py <config> <checkpoint>

# 单GPU训练 (调试用)
python tools/train.py configs/ours/yolo_world_l_tct_ngc_v3_base.py --work-dir work_dirs/debug

# 恢复训练
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_base.py 8 --amp --resume

# 代码检查
pre-commit run --all-files
flake8 yolo_world/ --max-line-length=79

# 验证配置文件语法
python -c "from mmengine.config import Config; c=Config.fromfile('configs/ours/yolo_world_l_tct_ngc_v3_base.py'); print('OK')"

# 检查数据集类别
python -c "import json; d=json.load(open('/root/datasets/TCT_NGC/annotations/train_base_v2.json')); print([c['name'] for c in d['categories']])"
```

## 数据集 (TCT_NGC V3)

| 项目 | 值 |
|------|-----|
| 数据路径 | `/root/datasets/TCT_NGC/` |
| 划分策略 | 可检测性驱动 (将低AP类移至Novel) |
| Base 类别 | 20 类 (包含 5 个 negative) |
| Novel 类别 | 11 类 (全部为病变类) |
| 训练集 | `annotations/train_base_v2.json` |
| Base 测试集 | `annotations/test_base_v2.json` |
| Novel 测试集 | `annotations/test_novel_v2.json` |

**标注格式**: COCO JSON

**评估时排除的 Negative 类别 (5类)**: normal, Serous effusion-Negative samples, Thyroid gland-Negative samples, Urine-Negative, respiratory tract-Negative samples

## 架构

```
YOLOWorldDetector (yolo_world/models/detectors/yolo_world.py)
├── backbone: MultiModalYOLOBackbone (yolo_world/models/backbones/mm_backbone.py)
│   ├── image_model: YOLOv8 CSPDarknet → P3[256,H/8], P4[512,H/16], P5[512,H/32]
│   └── text_model: 可选编码器 (见下方)
├── neck: YOLOWorldDualPAFPN (yolo_world/models/necks/yolo_world_pafpn.py)
│   └── Cross-Attention 融合图像和文本特征
└── bbox_head: YOLOWorldHead / YOLOWorldRankingHead
    └── 文本引导分类 (txt_feats 与视觉特征做相似度计算)
```

**核心数据流**:
1. 图像 → CSPDarknet → 多尺度特征 (P3, P4, P5)
2. 文本 → 文本编码器 → txt_feats [B, num_classes, 512]
3. 融合: DualPAFPN 通过 Cross-Attention 将文本注入视觉特征
4. 检测头: 用 txt_feats 作为分类器权重

## 文本编码器选项

| 类型 | 类名 | 文本格式 | 适用场景 |
|------|-----|---------|---------|
| OpenAI CLIP | `HuggingCLIPLanguageBackbone` | 单类名 | 通用检测 |
| BiomedCLIP | `BiomedCLIPLanguageBackbone` | 单类名 | 医学领域 |
| 层次化 CLIP | `HierarchicalCLIPLanguageBackbone` | 4属性描述 | 零样本泛化 |
| 层次化 BiomedCLIP | `HierarchicalBiomedCLIPLanguageBackbone` | 4属性描述 | 医学零样本 |

**层次化 4 属性**: morphology (形态), nuclear (细胞核), cytoplasm (细胞质), key_features (关键特征)

配置示例见 `configs/ours/yolo_world_l_tct_ngc_v3_*.py`

## 关键文件

**模型**:
- `yolo_world/models/detectors/yolo_world.py` - 主检测器 (`extract_feat` 处理多模态)
- `yolo_world/models/backbones/mm_backbone.py` - 所有文本编码器实现
- `yolo_world/models/necks/yolo_world_pafpn.py` - PAFPN 特征融合
- `yolo_world/models/dense_heads/yolo_world_head.py` - 检测头
- `yolo_world/models/dense_heads/yolo_world_ranking_head.py` - 带排序损失的检测头

**数据**:
- `yolo_world/datasets/transformers/mm_transforms.py` - 文本加载转换 (`LoadText`, `RandomLoadText`)
- `yolo_world/evaluation/custom_coco_metric.py` - 自定义评估器 (`ExcludeClassCocoMetric`)

**损失**:
- `yolo_world/models/losses/ranking_loss.py` - 医学排序损失 (`MedicalRankingLoss`)

## 配置文件结构

**训练配置** (`configs/ours/`):
- `yolo_world_l_tct_ngc_v3_base.py` - CLIP 基线
- `yolo_world_l_tct_ngc_v3_biomedclip.py` - BiomedCLIP
- `yolo_world_l_tct_ngc_v3_biomedclip_hierarchical.py` - 层次化 BiomedCLIP (冻结)
- `yolo_world_l_tct_ngc_v3_clip_hierarchical_ranking.py` - 层次化 CLIP + 排序损失

**评估配置** (`configs/eval/`): 每个训练配置对应 `*_base_eval.py` 和 `*_novel_eval.py`

**文本定义** (`data/text/`):
- `tct_ngc_v3_base_classes.json` / `novel_classes.json` - 简单类名
- `tct_ngc_v3_hierarchical_base_classes.json` / `novel_classes.json` - 4属性描述

## 新增实验配置

创建新配置需同步修改:
1. `configs/ours/<name>.py` - 训练配置
2. `configs/eval/<name>_base_eval.py` 和 `<name>_novel_eval.py` - 评估配置
3. `data/text/<name>_classes.json` - 类别文本 (如需新格式)

**关键参数**:
```python
# 文本编码器冻结
text_model=dict(
    type='HuggingCLIPLanguageBackbone',
    frozen_modules=['all'],  # ['all'] 冻结, [] 训练
)

# 训练参数
base_lr = 5e-5
train_batch_size_per_gpu = 8
accumulative_counts = 2  # 有效batch = 8 GPU × 8 × 2 = 128

# 文本编码器差异化学习率
paramwise_cfg=dict(
    custom_keys={
        'backbone.text_model': dict(lr_mult=0.1),  # 0.1x 学习率
    })
```

**类别ID映射**: COCO JSON 的 category_id 从 1 开始，内部索引从 0 开始

## 显存优化

- `--amp`: 混合精度训练
- `frozen_modules=['all']`: 冻结文本编码器 (推荐, 小数据集更稳定)
- `accumulative_counts`: 梯度累积 (减小 batch_size 同时保持有效 batch)

## 实验结果汇总

| 实验 | 文本编码器 | Best Epoch | Base mAP | Novel mAP |
|------|-----------|------------|----------|-----------|
| V3 CLIP | OpenAI CLIP (冻结) | 56 | **34.2%** | 3.7% |
| V3 BiomedCLIP | BiomedCLIP (冻结) | 65 | 33.0% | 2.2% |
| V3 BiomedCLIP 层次化 (冻结) | BiomedCLIP + 融合层 | 48 | 28.3% | **7.2%** |
| V3 CLIP 层次化 + 排序损失 | OpenAI CLIP + 融合层 | 29 | 26.4% | 2.0% |

**关键发现**: Base 最佳用 CLIP+单类名; Novel 最佳用层次化+冻结; 小数据集冻结文本编码器更稳定

详见 `docs/TCT_NGC_Experiments_Summary.md`

## 重要目录

```
configs/ours/        # 训练配置
configs/eval/        # 评估配置
data/text/           # 类别文本定义 JSON
data/severity/       # 医学严重程度配置 (排序损失用)
work_dirs/           # 训练输出
pretrained_models/   # 预训练权重
docs/                # 实验记录文档
```
