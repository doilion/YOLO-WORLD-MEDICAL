# Pseudo-Novel 验证集划分计划

> 状态：待审核
> 创建时间：2026-03-26
> 关联分析：项目现状诊断分析

---

## 1. 背景与动机

### 问题

当前实验设置存在一个严重的方法学问题：**所有超参数调优和模型选择决策都直接在真实的 11 类 Novel 测试集上进行评估**。

经过 12 组实验（Novel mAP 从 3.7% 提升到 9.8%），我们实际上已经在 Novel 测试集上做了大量隐式调参，这会导致：
- 报告的 Novel mAP 可能被高估（因为我们选的是在这个集合上表现最好的配置）
- 无法区分"真正的方法改进"和"测试集上的随机波动"
- 后续实验越来越难判断是否有真实提升

### 解决方案

创建 **pseudo-novel 验证集**：从当前 20 个 Base 类中拿出 4 个类，训练时不使用，专门用于调参和模型选择。

```
当前流程（有问题）：
  训练 20 Base → 直接在 11 真 Novel 上测试 → 看结果 → 调参 → 再测试 ...
  （反复测试 = 间接在测试集上调优 = 测试集泄漏）

改进后流程：
  训练 16 Pseudo-Base → 在 4 Pseudo-Novel 上调参/选模型 →
  确定最佳方案 → 回到 20 Base 训练 → 最后才在 11 真 Novel 上测一次
```

| 角色 | 类别数 | 训练时参与？ | 用途 |
|------|--------|------------|------|
| Pseudo-Base | 16 | 是 | 训练模型 |
| Pseudo-Novel | 4 | **否** | 调参、选模型（可反复评估） |
| True Novel | 11 | 否 | 最终评估（只看一次） |

---

## 2. Pseudo-Novel 类别选择

### 选定的 4 个 Pseudo-Novel 类

| # | 类名 | 所属域 | 测试集标注数 | 选择理由 |
|---|------|--------|------------|---------|
| 1 | `asch` | 宫颈 | 2517 | 中等难度，ASC-H 有细粒度区分需求 |
| 2 | `Serous effusion-Breast cancer` | 浆膜腔 | 1548 | 特异性疾病类，不是通用 Diseased cells |
| 3 | `Urine-SHGUC` | 尿液 | 137 | 尿液域当前实验表现尚可，保留域代表性 |
| 4 | `respiratory tract-Diseased cells` | 呼吸道 | 4018 | 呼吸道域唯一高样本量疾病类 |

> ⚠️ Urine-SHGUC 仅 137 标注，mAP 波动可能较大。评估时需同时看其他 3 个 pseudo-novel 类的趋势，不单独依赖尿液域的数值做决策。

### 选择原则

- **4 个域各 1 个**（宫颈、浆膜腔、尿液、呼吸道）
- **不选 Negative 类**（它们在评估时本来就会被排除）
- **不选最简单或最难的**（避免验证集信号太强或太弱）
- **甲状腺域不选**（非 negative 类样本量都 <200，不适合做验证集）

### Pseudo-Base 剩余 16 类

```
宫颈（7）：normal, ascus, lsil, agc_adenocarcinoma_em,
           vaginalis, dysbacteriosis_herpes_act, ec
浆膜腔（2）：Negative samples, Diseased cells
甲状腺（3）：Papillary cancer, Negative samples, Suspicious for Malignancy
尿液（2）：Negative, AUC
呼吸道（2）：Negative samples, adenocarcinoma
```

---

## 3. 需要创建的文件

### 3.1 标注文件（3 个）

从现有 `train_base_v2.json` 和 `test_base_v2.json` 按类别 ID 过滤生成。

| 文件 | 来源 | 内容 |
|------|------|------|
| `/home1/liwenjie/TCT_NGC/annotations/train_pseudo_base.json` | train_base_v2.json | 16 类训练数据 |
| `/home1/liwenjie/TCT_NGC/annotations/test_pseudo_base.json` | test_base_v2.json | 16 类 base 评估数据 |
| `/home1/liwenjie/TCT_NGC/annotations/test_pseudo_novel.json` | test_base_v2.json | 4 类 pseudo-novel 评估数据 |

**注意**：类别 ID 需要重新映射到连续范围 [1, 16]（pseudo-base）和 [1, 4]（pseudo-novel）。

### 3.2 文本提示文件（4 个）

从现有 V3 文本文件中根据类别选择提取。

| 文件 | 内容 |
|------|------|
| `data/text/tct_ngc_v3_pseudo_base_classes.json` | 16 个类名（简单文本） |
| `data/text/tct_ngc_v3_pseudo_novel_classes.json` | 4 个类名（简单文本） |
| `data/text/tct_ngc_v3_hierarchical_v2_pseudo_base_classes.json` | 16 类的 4 属性层次化描述 |
| `data/text/tct_ngc_v3_hierarchical_v2_pseudo_novel_classes.json` | 4 类的 4 属性层次化描述 |

### 3.3 训练配置（2 个）

| 文件 | 基于 | 关键修改 |
|------|------|---------|
| `configs/ours/yolo_world_l_tct_ngc_v3_pseudo_base.py` | v3_base.py | num_classes=16, 数据路径改为 pseudo |
| `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2_pseudo.py` | v3_biomedclip_hierarchical_v2.py | 同上 + 层次化文本路径 |

### 3.4 评估配置（4 个）

| 文件 | 评估对象 |
|------|---------|
| `configs/eval/yolo_world_l_tct_ngc_v3_pseudo_base_eval.py` | 16 类 pseudo-base（排除 negative） |
| `configs/eval/yolo_world_l_tct_ngc_v3_pseudo_novel_eval.py` | 4 类 pseudo-novel |
| `configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2_pseudo_base_eval.py` | 同上，层次化版 |
| `configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2_pseudo_novel_eval.py` | 同上，层次化版 |

**共计 13 个新文件。**

---

## 4. 训练配置关键差异

### CLIP 基线版（pseudo_base.py vs base.py）

```python
# 修改点
num_classes = 16                    # 原来 20
num_training_classes = 16           # 原来 20
classes = pseudo_base_classes       # 16 个类列表

# 数据路径
ann_file='annotations/train_pseudo_base.json'   # 原来 train_base_v2.json
ann_file='annotations/test_pseudo_base.json'     # 原来 test_base_v2.json

# 文本路径
class_text_path='data/text/tct_ngc_v3_pseudo_base_classes.json'

# Negative 类排除（pseudo-base 中有 4 个 negative）
negative_classes = [
    'normal',                              # 宫颈
    'Serous effusion-Negative samples',    # 浆膜腔
    'Thyroid gland-Negative samples',      # 甲状腺
    'Urine-Negative',                      # 尿液
    # 注意：呼吸道 Negative 也在 pseudo-base 中
    'respiratory tract-Negative samples',  # 呼吸道
]
# 共 5 个 negative，评估时有效类 = 16 - 5 = 11 个
```

### BiomedCLIP 层次化 V2 版

在 CLIP 基线版基础上额外修改：
```python
text_model=dict(
    type='HierarchicalBiomedCLIPLanguageBackbone',
    num_attr_types=4,
    frozen_modules=['all'],
)
class_text_path='data/text/tct_ngc_v3_hierarchical_v2_pseudo_base_classes.json'
```

---

## 5. 验证策略

### 阶段 1：建立基线

1. 在 16 个 pseudo-base 类上训练 CLIP 基线
2. 在 16 个 pseudo-base 类上训练 BiomedCLIP V2 层次化
3. 分别评估 pseudo-base（16 类）和 pseudo-novel（4 类）
4. 预期结果：
   - Pseudo-base mAP: ~30-32%
   - Pseudo-novel mAP: ~5-10%

### 阶段 2：调参和方法探索（所有后续实验）

- **主要指标**：pseudo-novel mAP
- **可以反复调的**：prompt 格式、loss 权重、calibration、score 融合
- **只在阶段结束测一次的**：true novel 11 类

### 阶段 3：最终验证

- 在 pseudo-novel 上确定最佳方法
- 在完整 20 个 base 类上重新训练
- 在 true novel 11 类上评估（**只测一次**，作为最终报告数据）

---

## 6. 预期收益

1. **防止测试集泄漏**：所有模型选择不再依赖 true novel 结果
2. **稳定的验证信号**：pseudo-novel 4 类 + 反复评估 → 更可靠的比较
3. **加速实验迭代**：可以放心在 pseudo-novel 上密集调参
4. **可信的最终结果**：最终在 true novel 上报告的数字未被污染

---

## 7. 风险与注意事项

### 7.1 Pseudo-Novel 与 True Novel 的代表性

Pseudo-novel 的 4 个类不一定能完全代表 true novel 的 11 个类（域分布不同、难度不同）。但这不影响核心目的：我们需要的是一个**不会被污染的验证集**来做模型选择，不需要它完美预测最终结果。

### 7.2 训练集缩小的影响

从 20 类缩到 16 类，训练数据减少约 20%。这可能导致：
- 绝对性能略低于完整 20 类训练
- 但**相对排序**（哪个方法更好）通常是保持一致的

### 7.3 类别 ID 重映射

COCO 格式要求 category_id 和内部索引对应。过滤标注时需要重新映射 ID，否则会导致评估错误。

### 7.4 呼吸道域的覆盖

呼吸道域没有选出 pseudo-novel 类（因为 base 类太少）。如果后续发现呼吸道的 Novel 类（Squamous cell carcinoma, Small cell carcinoma）表现异常，需要单独分析。

---

## 8. 后续诊断实验（待 pseudo-novel 建立后）

| 优先级 | 实验 | 目的 | 依赖 |
|--------|------|------|------|
| 1 | 详细错误分析 | 找出瓶颈在定位还是分类 | 现有工具即可 |
| 2 | 31 类闭集 Oracle | 建立性能上界 | 需要新配置 |
| 3 | GT-crop 分类器 | 拆分视觉判别和检测 | 需要新脚本 |
| 4 | 双提示银行 | 同时保住 Base + 提升 Novel | pseudo-novel 验证 |
| 5 | Domain-conditioned bias | 处理域异质性 | pseudo-novel 验证 |

这些实验的优先级和设计将基于 pseudo-novel 验证集的结果来确定。
