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
./tools/dist_train.sh configs/ours/<config>.py 8 --amp

# 测试
./tools/dist_test.sh configs/eval/<config>_eval.py work_dirs/<exp>/epoch_X.pth 8

# 单GPU训练/测试 (调试)
python tools/train.py --config configs/ours/<config>.py --work-dir work_dirs/debug
python tools/test.py <config> <checkpoint>

# 恢复训练
./tools/dist_train.sh configs/ours/<config>.py 8 --amp --resume

# 代码检查
pre-commit run --all-files
flake8 yolo_world/ --max-line-length=79

# 验证配置语法
python -c "from mmengine.config import Config; c=Config.fromfile('configs/ours/<config>.py'); print('OK')"
```

## 多机运行约定

- `2080 official family`: 正式训练、正式 seed、正式评估、冻结配置
  smoke；始终运行在同一个 frozen commit 上
- `3090 family`: 本地代码修改、配置验证、bridge/supporting-family
  训练、debug、分析、高显存 prototype
- 不要把 `2080 official family` 和 `3090 family` 的结果混做同一组
  `mean+-std`
- 所有代码修改先在 3090 完成，再冻结 commit，同步到两台 2080
- runbook 只保留占位符和流程，真实主机/IP/路径/当前冻结 hash
  记录在私有运维笔记里
- 详细流程和命令模板见
  [docs/MULTI_SERVER_RUNBOOK.md](docs/MULTI_SERVER_RUNBOOK.md)

## 数据集

| 数据集 | 路径 | 划分策略 |
|-------|------|---------|
| TCT_NGC V1 | `/home1/liwenjie/TCT_NGC/` | 随机划分 (23 base + 8 novel) |
| TCT_NGC V2 | `/home1/liwenjie/TCT_NGC_v2/` | 域划分 (22 base + 9 novel) |
| TCT_NGC V3 | `/home1/liwenjie/TCT_NGC/` | 可检测性划分 (20 base + 11 novel) |

**标注格式**: COCO JSON (`annotations/train_base.json`, `annotations/test_base.json`)

- **V2**: 按域划分 - 宫颈/浆膜腔/甲状腺训练，零样本检测尿液和呼吸道
- **V3**: 按可检测性划分 - 低AP难检测类移至Novel

## 架构

```
YOLOWorldDetector
├── backbone: MultiModalYOLOBackbone
│   ├── image_model: YOLOv8 CSPDarknet (P3/P4/P5)
│   └── text_model: CLIP / BiomedCLIP / Conch / HierarchicalBiomedCLIP
├── neck: YOLOWorldDualPAFPN / YOLOWorldICMFPAFPN
└── bbox_head: YOLOWorldHead / YOLOWorldCorrespondenceHead
```

**数据流**: 图像→CSPDarknet→(P3,P4,P5) + 文本→CLIP→txt_feats → DualPAFPN融合 → Head检测

**关键文件**:
- `yolo_world/models/detectors/yolo_world.py` - 主检测器
- `yolo_world/models/backbones/mm_backbone.py` - 文本编码器 (CLIP/BiomedCLIP/Conch/Hierarchical)
- `yolo_world/models/necks/yolo_world_pafpn.py` - PAFPN + ICMF 融合 (`YOLOWorldICMFPAFPN` 类)
- `yolo_world/models/layers/iterative_fusion.py` - ICMF 迭代跨模态融合模块
- `yolo_world/models/dense_heads/yolo_world_correspondence_head.py` - 对应蒸馏头
- `yolo_world/evaluation/custom_coco_metric.py` - ExcludeClassCocoMetric
- `yolo_world/models/layers/sparsemax_aggregator.py` - 文本聚合 (Sparsemax/Entmax15/Softmax)

## 配置文件结构

```
configs/ours/          # 训练配置
configs/eval/          # 评估配置 (base_eval.py / novel_eval.py)
data/text/             # 类别文本定义 JSON
```

**命名规则**: `yolo_world_l_tct_ngc_v{1,2,3}_{encoder}_{feature}.py`
- encoder: `base` (CLIP), `biomedclip`, `clip_hierarchical`
- feature: `train_text`, `hierarchical`, `icmf`, `expanded`, `adapter`

## 文本编码器

### CLIP (默认)
```python
text_model=dict(type='HuggingCLIPLanguageBackbone', frozen_modules=['all'])
```

### BiomedCLIP (医学)
```python
text_model=dict(type='BiomedCLIPLanguageBackbone', frozen_modules=['all'])
```

### BiomedCLIP 层次化 (4属性)
```python
text_model=dict(
    type='HierarchicalBiomedCLIPLanguageBackbone',
    num_attr_types=4,  # morphology, nuclear, cytoplasm, key_features
    frozen_modules=[],  # [] 训练, ['all'] 冻结
)
```

### Conch (病理学编码器)
```python
text_model=dict(type='ConchLanguageBackbone', frozen_modules=['all'])
```
**注意**: Conch 需要 Python 3.9+，使用独立环境：
```bash
conda create -n yolo-world-py39 python=3.9 -y
pip install conch-fork
```

### BioMistral (医学 LLM)
```python
text_model=dict(
    type='BioMistralLanguageBackbone',
    model_name='BioMistral/BioMistral-7B',
    frozen_modules=['all'],
    use_stego=True,  # 使用 STEGO 自蒸馏
)
```
**特点**: 使用 BioMistral-7B 替代 CLIP，通过 MLP 投影层将 LLM 输出映射到视觉空间，配合 STEGO 自蒸馏优化文本特征对齐。

### 层次化文本版本
- **V2**: token级分析优化
- **V3**: 改进特征描述
- **V4**: 数值到自然语言转换 (如 "中等大小" 替代具体尺寸)

对应文件: `data/text/tct_ngc_v3_hierarchical_v{2,3,4}_{base,novel}_classes.json`

## 核心创新模块

### ICMF (迭代跨模态融合)
解决 YOLO-World 图像→文本融合不足问题 (vs GLIP 30次融合，YOLO-World 仅1次)

**实现位置**: `yolo_world/models/necks/yolo_world_pafpn.py` (`YOLOWorldICMFPAFPN` 类)

```python
neck=dict(
    type='YOLOWorldICMFPAFPN',
    icmf_cfg=dict(
        type='IterativeCrossModalFusion',
        num_iters=3,     # 迭代次数
        sample_size=7,   # 7×7=49 特征/尺度
    ))
```

## 评估

**ExcludeClassCocoMetric**: 自动排除 negative 类别 (normal, *-Negative)

评估时需分别运行 base 和 novel 配置:
```bash
# Base 类别
./tools/dist_test.sh configs/eval/..._base_eval.py <ckpt> 8
# Novel 类别 (零样本)
./tools/dist_test.sh configs/eval/..._novel_eval.py <ckpt> 8
```

## 训练参数建议

根据实验经验，最优epoch一般不超过70，建议配置：

```python
max_epochs = 70              # 总epoch数设为70（最优epoch一般不超过70）
close_mosaic_epochs = 0      # 取消最后N个epoch关闭Mosaic（设为0）
save_epoch_intervals = 1     # 每个epoch都评估并可更新best
```

**checkpoint配置**:
```python
checkpoint=dict(
    max_keep_ckpts=3,        # 只保留最近3个常规checkpoint
    save_best='coco/bbox_mAP',
    interval=save_epoch_intervals,
)
```

正式实验仍应保留 `best_coco_bbox_mAP_epoch_xx.pth`。

## 显存优化

- `--amp`: 混合精度
- `frozen_modules=['all']`: 冻结文本编码器
- `accumulative_counts`: 梯度累积 (默认2，有效batch=8×8×2=128)

## 新增配置注意事项

创建新配置需同步:
1. `configs/ours/` - 训练配置
2. `configs/eval/` - base_eval 和 novel_eval 配置
3. `data/text/` - 类别文本JSON

**类别ID映射**: COCO的category_id从1开始，内部索引从0开始

## 常见调试

```bash
# 检查数据集类别
python -c "import json; d=json.load(open('/home1/liwenjie/TCT_NGC_v2/annotations/train_base.json')); print([c['name'] for c in d['categories']])"

# 检查text定义
python -c "import json; print(json.load(open('data/text/tct_ngc_v3_hierarchical_base_classes.json')))"

# 监控显存
watch -n 0.5 nvidia-smi
```

## V3 实验结果汇总

| # | 实验 | 文本编码器 | 文本格式 | Best Epoch | Base mAP | Novel mAP | 服务器 |
|---|------|-----------|----------|------------|----------|-----------|--------|
| 1 | CLIP 基线 | CLIP (冻结) | 类名 | 56 | **34.2%** | 3.7% | 2080_02 |
| 2 | BiomedCLIP 基线 | BiomedCLIP (冻结) | 类名 | 65 | 33.0% | 2.2% | 2080_05 |
| 3 | BiomedCLIP 层次化 | BiomedCLIP (冻结) | 4属性 | 48 | 28.3% | 7.2% | 2080_02 |
| 4 | BiomedCLIP 层次化 (训练) | BiomedCLIP (训练) | 4属性 | 16 | 28.2% | 5.6% | 2080_05 |
| 5 | BiomedCLIP 层次化 + 排序 | BiomedCLIP (冻结) | 4属性 | 44 | 27.3% | 4.6% | 2080_05 |
| 6 | BiomedCLIP Expanded | BiomedCLIP (冻结) | Expanded | 37 | 31.1% | 6.0% | 2080_03 |
| 7 | CLIP 层次化 V2 | CLIP (冻结) | 4属性 V2 | 35 | 28.5% | 6.1% | 2080_03 |
| 8 | BiomedCLIP 层次化 V2 (TBS) | BiomedCLIP (冻结) | 4属性 V2 | 36 | 29.0% | **9.8%** | 2080_02 |
| 9 | CLIP 层次化 V4 + Adapter | CLIP (冻结) + Adapter | 4属性 V4 | 19 | 29.4% | 4.4% | 2080_05 |
| 10 | BiomedCLIP 层次化 V4 | BiomedCLIP (冻结) | 4属性 V4 | 18 | 27.5% | 7.9% | 2080_03 |
| 11 | BioMistral + STEGO 纯自蒸馏 | BioMistral (冻结) + MLP | Expanded | 35 | 29.7% | 6.7% | 3090 |
| 12 | BioMistral V2 (调优) | BioMistral (冻结) + MLP | Expanded | 36 | 29.4% | 8.2% | 3090 |

**关键发现**:
- 最佳 Base: CLIP (冻结) + 类名 34.2%
- 最佳 Novel: BiomedCLIP 层次化 V2 (TBS) 9.8%
- Expanded 描述是 Base/Novel 的折中方案 (31.1% / 6.0%)
- 训练文本编码器容易过拟合，冻结更稳定
- Adapter 微调对 CLIP 有改善但不如医学专用 BiomedCLIP
- V4 自然语言优化 (7.9%) 不及 V2 TBS 格式 (9.8%)
- BioMistral-7B 替代 CLIP 可行 (29.7% Base)，Novel 泛化优于 CLIP 基线 (6.7% vs 3.7%)
- BioMistral V2 调优 (correspondence_loss=100, negative_pressure=0.4) 将 Novel 提升至 8.2%

## 重要文档

- `docs/ICMF_DESIGN.md` - ICMF 设计文档
- `docs/GLIP_VS_YOLOWORLD_ANALYSIS.md` - GLIP vs YOLO-World 分析
- `docs/2080_02/TCT_NGC_Experiments_Summary.md` - V3 实验详细结果
- `docs/2080_02/V3_BIOMEDCLIP_HIERARCHICAL_V2_EXPERIMENT.md` - V2 层次化 TBS 文本实验
- `docs/2080_03/V3_CLIP_HIERARCHICAL_V2_EXPERIMENT.md` - CLIP 层次化 V2 实验
- `docs/2080_03/V3_BIOMEDCLIP_EXPANDED_EXPERIMENT.md` - BiomedCLIP Expanded 实验
- `docs/2080_03/V3_BIOMEDCLIP_HIERARCHICAL_V4_EXPERIMENT.md` - BiomedCLIP 层次化 V4 实验
- `docs/2080_05/V3_BIOMEDCLIP_EXPERIMENTS.md` - BiomedCLIP 层次化实验
- `docs/2080_05/V3_CLIP_HIERARCHICAL_V4_ADAPTER_EXPERIMENT.md` - CLIP 层次化 V4 + Adapter 实验
- `docs/HIERARCHICAL_V4_TEXT_OPTIMIZATION.md` - V4 文本优化设计
- `docs/HIERARCHICAL_V2_VS_V4_COMPARISON.md` - V2 vs V4 版本对比
- `docs/BIOMISTRAL_STEGO_EXPERIMENT.md` - BioMistral + STEGO 纯自蒸馏实验
- `docs/BIOMISTRAL_EXPERIMENT_ANALYSIS.md` - BioMistral 实验失败分析
- `docs/BIOMISTRAL_REPLACEMENT_DESIGN.md` - BioMistral 替代方案设计
- `docs/BIOMISTRAL_V2_EXPERIMENT.md` - BioMistral V1 vs V2 实验对比

## 代码风格

- 缩进: 4 空格
- 行长: 79 字符
- 格式化: YAPF + isort (`third_party/mmyolo/setup.cfg`)
- 类名: `PascalCase`，函数/变量: `snake_case`
- 模块注册: 使用 `@MODELS.register_module()` 装饰器
- 冻结模块: `requires_grad = False` + `module.eval()` + `torch.no_grad()`

## 测试 (MMYOLO 上游)

```bash
# 运行所有测试 (在 third_party/mmyolo 目录)
cd third_party/mmyolo && pytest tests

# 运行单个测试文件
pytest tests/test_datasets/test_yolov5_coco.py
```
