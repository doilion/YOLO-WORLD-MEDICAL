# 问题记录：子数据集测试性能低下

## 问题描述

使用预计算Conch特征在子数据集（如Urine）上测试时，性能显著低于全数据集测试。

## 实验结果对比

| 数据集 | 配置文件 | mAP | mAP_50 | mAP_75 |
|--------|---------|-----|--------|--------|
| All_5 (24类) | `configs/ours/yolo_world_l_precomputed_conch.py` | 0.327 | 0.477 | 0.373 |
| Urine (4类) | `configs/ours_test/yolo_world_l_precomputed_conch.py` | 0.101 | 0.134 | 0.131 |

### Urine数据集详细结果

```
| category      | mAP   | mAP_50 | mAP_75 | mAP_s | mAP_m | mAP_l |
|---------------|-------|--------|--------|-------|-------|-------|
| Urine-AUC     | 0.101 | 0.134  | 0.131  | nan   | nan   | 0.104 |
| Urine-HGUC    | 0.225 | 0.366  | 0.244  | nan   | nan   | 0.226 |
| Urine-NILM    | 0.0   | 0.0    | 0.0    | nan   | 0.0   | 0.0   |
| Urine-SHGUC   | 0.0   | 0.0    | 0.0    | nan   | nan   | 0.0   |
```

**关键观察：**
- Urine-NILM (2674个标注，占83%) 的 mAP = 0.0
- Urine-SHGUC (315个标注) 的 mAP = 0.0
- 只有 Urine-AUC 和 Urine-HGUC 有检测结果

## 配置差异分析

### 训练配置 (configs/ours/yolo_world_l_precomputed_conch.py)

```python
# 数据集
data_root = '/root/datasets/all_5'
ann_file = 'train.json'  # 训练集

# 类别：24类（5个子数据集的并集）
classes = ["normal", "ascus", ..., "respiratory tract-adenocarcinoma"]  # 24类
num_training_classes = 24
num_test_classes = 24

# 特征文件
text_embed_path = "embeddings/conch_24_classes_base.pth"  # 24类特征
class_text_path = "data/texts/24_classes_name.json"

# 模型配置
backbone.text_model.text_embed_path = "embeddings/conch_24_classes_base.pth"
bbox_head.head_module.num_classes = 24
train_cfg.assigner.num_classes = 24
```

### 测试配置 (configs/ours_test/yolo_world_l_precomputed_conch.py)

```python
# 数据集（以Urine为例）
name = 'urine'
data_root = '/root/datasets/urine'
ann_file = 'test.json'  # 测试集

# 类别：4类（仅Urine子数据集）
classes = ["Urine-AUC", "Urine-HGUC", "Urine-NILM", "Urine-SHGUC"]  # 4类
num_training_classes = 24  # ⚠️ 保持24类
num_test_classes = 4       # ⚠️ 测试时4类

# 特征文件
text_embed_path = "embeddings/urine_conch_base.pth"  # ⚠️ 仅4类特征
class_text_path = "data/texts/urine.json"

# 模型配置
backbone.text_model.text_embed_path = "embeddings/urine_conch_base.pth"  # ⚠️
bbox_head.head_module.num_classes = 24  # ⚠️ 保持24类
train_cfg.assigner.num_classes = 24
```

## 核心矛盾

### 矛盾点1：特征空间不匹配
- **训练时**：模型在24类特征空间中学习，`embeddings/conch_24_classes_base.pth` 包含24个类别的512维特征
- **测试时**：只提供4类特征 `embeddings/urine_conch_base.pth`，但模型期望24维的类别空间

### 矛盾点2：类别映射问题
- **训练类别**：`["normal", "ascus", ..., "Urine-NILM", ...]` (24类，包含所有子数据集)
- **测试类别**：`["Urine-AUC", "Urine-HGUC", "Urine-NILM", "Urine-SHGUC"]` (4类)
- **问题**：测试时的4类在训练的24类中的位置/索引不同

### 矛盾点3：negative类别语义差异
- **训练时的negative类别**：`"normal"` (来自TCT数据集)
- **测试时的negative类别**：`"Urine-NILM"` (尿液数据集的阴性样本)
- **问题**：两者语义不同，特征编码也不同，即使都是阴性样本

## 特征提取详情

### 全量特征 (embeddings/conch_24_classes_base.pth)
```bash
python tools/extract_text_features.py \
    --text-path data/texts/24_classes_name.json \
    --output embeddings/conch_24_classes_base.pth \
    --encoder conch
```
- 类别数：24
- 包含：normal (TCT阴性), Urine-NILM, Thyroid gland-Negative samples 等所有negative类别
- **每个negative类别有独立的特征向量**

### 子数据集特征 (embeddings/urine_conch_base.pth)
```bash
python tools/extract_text_features.py \
    --text-path data/texts/urine.json \
    --output embeddings/urine_conch_base.pth \
    --encoder conch
```
- 类别数：4
- 包含：Urine-AUC, Urine-HGUC, Urine-NILM, Urine-SHGUC
- Urine-NILM 的特征与训练时的 normal 特征不同

## 可能的原因假设

### 假设1：特征维度不匹配导致的加载错误
模型训练时使用24类特征，测试时只加载4类特征，可能导致特征索引错位或缺失。

### 假设2：类别索引映射错误
训练时 Urine-NILM 是第12个类别（索引11），但测试时它是第3个类别（索引2），导致分类头的权重对不上。

### 假设3：negative类别特征不一致
训练时模型学习的是 "normal" 的特征作为negative基准，但测试时提供的是 "Urine-NILM" 的特征，两者语义虽然都是阴性，但编码不同。

### 假设4：PrecomputedLanguageBackbone的类别数限制
`PrecomputedLanguageBackbone` 在加载特征时可能对类别数有内部限制或假设，导致4类特征无法正确映射到24类的模型空间。

## 数据集统计

### Urine测试集标注分布
```
Urine-AUC:    101 个标注 (3.1%)
Urine-HGUC:   155 个标注 (4.8%)
Urine-NILM:  2674 个标注 (82.4%)  ⚠️ 主要类别，但mAP=0
Urine-SHGUC:  315 个标注 (9.7%)   ⚠️ mAP=0
------------------------------------
总计:        3245 个标注
```

**关键观察**：占比最大的 Urine-NILM (82.4%) 完全无法检测，说明不是数据问题，而是模型/配置问题。

## 相关文件

### 配置文件
- 训练配置：`configs/ours/yolo_world_l_precomputed_conch.py`
- 测试配置：`configs/ours_test/yolo_world_l_precomputed_conch.py`

### 特征文件
- 训练特征：`embeddings/conch_24_classes_base.pth` (24类，51KB)
- 测试特征：`embeddings/urine_conch_base.pth` (4类，9.0KB)

### 文本定义
- 训练文本：`data/texts/24_classes_name.json` (24类)
- 测试文本：`data/texts/urine.json` (4类)

### 数据集
- 训练数据：`/root/datasets/all_5/train.json`
- 测试数据：`/root/datasets/urine/test.json`

### 模型权重
- 预训练权重：`pretrained_models/yolo_world_l_clip_base_dual_vlpan_2e-3adamw_32xb16_100e_o365_goldg_train_pretrained-0e566235.pth`
- 训练后权重：`work_dirs/yolo_world_l_precomputed_conch/` (epoch 44, mAP 30.1%)

## 待验证的调试方向

### 方向1：统一使用24类特征
**思路**：测试时也使用完整的24类特征，而不是子数据集的4类特征。

**修改**：
```python
# configs/ours_test/yolo_world_l_precomputed_conch.py
text_embed_path = "embeddings/conch_24_classes_base.pth"  # 使用24类
class_text_path = "data/texts/24_classes_name.json"       # 使用24类定义
classes = [...24个类别...]  # 保持24类

num_test_classes = 24  # 改为24
```

**预期**：特征空间匹配，模型应该能正确工作。

### 方向2：使用类别名称映射
**思路**：利用 `PrecomputedLanguageBackbone` 的 `class_name_mapping` 功能，将测试类别映射到训练类别。

**修改**：
```python
text_model=dict(
    type='PrecomputedLanguageBackbone',
    text_embed_path="embeddings/conch_24_classes_base.pth",  # 24类特征
    class_name_mapping={
        "Urine-AUC": "Urine-AUC",      # 保持原名
        "Urine-HGUC": "Urine-HGUC",    # 保持原名
        "Urine-NILM": "Urine-NILM",    # 保持原名
        "Urine-SHGUC": "Urine-SHGUC",  # 保持原名
    }
)
```

**预期**：使用训练时的特征，通过名称查找对应的embedding。

### 方向3：统一negative类别特征
**思路**：在提取特征时，将所有negative类别统一映射到 "normal" 的特征。

**已实现**：`tools/extract_text_features.py` 的 `--unified-negative` 参数

**需要**：
1. 重新提取特征：
```bash
python tools/extract_text_features.py \
    --text-path data/texts/urine.json \
    --output embeddings/urine_conch_unified.pth \
    --encoder conch \
    --unified-negative
```

2. 更新配置使用统一特征

**预期**：Urine-NILM 使用与 normal 相同的特征编码，保持语义一致性。

### 方向4：检查模型加载逻辑
**思路**：检查 `YOLOWorldDetector` 和 `PrecomputedLanguageBackbone` 在测试时如何处理类别数变化。

**需要调查**：
1. `yolo_world/models/detectors/yolo_world.py` 的 `extract_feat()` 方法
2. `yolo_world/models/backbones/precomputed_backbone.py` 的特征加载逻辑
3. `YOLOWorldHead` 如何使用文本特征进行分类

## 下一步行动

### 优先级1：验证方向1（推荐）
最直接的方法，测试时保持使用24类特征和24类类别定义，验证是否能正常工作。

### 优先级2：代码调试
在测试代码中添加调试输出，查看：
- 加载的文本特征维度
- bbox_head 接收到的特征维度
- 类别索引映射关系

### 优先级3：对比实验
在同一个Urine测试集上运行两个配置：
- 配置A：使用24类特征 (应该正常)
- 配置B：使用4类特征 (当前有问题)

通过对比找出差异根源。

## 时间线

- **2025-10-16 02:29**: 提取 `embeddings/conch_24_classes_base.pth` (24类)
- **2025-10-19 00:58-01:00**: 提取子数据集特征 (tct, urine, thyroid, serousy, respiratory)
- **2025-10-19 01:14**: 在Urine数据集上测试，发现mAP=0.101，远低于全数据集的0.327
- **2025-10-19 01:16**: 确认问题，开始记录

## 参考代码位置

- YOLOWorldDetector: `yolo_world/models/detectors/yolo_world.py:252`
- PrecomputedLanguageBackbone: `yolo_world/models/backbones/precomputed_backbone.py:21-146`
- YOLOWorldHead: `yolo_world/models/dense_heads/yolo_world_head.py`
- MultiModalYOLOBackbone: `yolo_world/models/backbones/mm_backbone.py`
