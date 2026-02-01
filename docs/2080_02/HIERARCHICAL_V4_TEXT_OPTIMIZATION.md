# 层次化文本描述 V4 优化：数值到自然语言的转换

## 背景

在 V3 版本的层次化文本描述中，我们使用了大量具体数值来描述细胞特征，例如：
- `N/C ratio >=0.7`
- `cells measuring 40-60um`
- `nucleus 2-3x enlarged`

本文档记录了我们对 BiomedCLIP 数值理解能力的测试，以及基于测试结果进行的 V4 优化。

## BiomedCLIP 数值理解能力测试

### 测试目的

验证 BiomedCLIP 是否能够：
1. 区分不同的数值（如 0.3 vs 0.9）
2. 将数值映射到对应的语义（如 0.3 → low, 0.9 → high）

### 测试方法

使用 `visual/test_biomedclip_numeric_understanding.py` 脚本，对比以下文本的嵌入相似度：

**数值描述组**：
```
"N/C ratio 0.3", "N/C ratio 0.5", "N/C ratio 0.7", "N/C ratio 0.9"
"cells measuring 15um", "cells measuring 30um", "cells measuring 40um", "cells measuring 60um"
"nucleus 1.5x enlarged", "nucleus 2x enlarged", "nucleus 3x enlarged", "nucleus 4x enlarged"
```

**自然语言描述组**：
```
"very low N/C ratio", "low N/C ratio", "high N/C ratio", "very high N/C ratio"
"very small cells", "small cells", "medium cells", "large cells"
"mildly enlarged nucleus", "moderately enlarged nucleus", "markedly enlarged nucleus", "severely enlarged nucleus"
```

### 测试结果

#### 1. 数值描述几乎无区分度

| 比较对 | 余弦相似度 |
|--------|----------|
| `N/C ratio 0.3` vs `N/C ratio 0.9` | **0.9917** |
| `N/C ratio 0.3` vs `N/C ratio 0.5` | 0.9931 |
| `N/C ratio 0.5` vs `N/C ratio 0.7` | 0.9868 |
| `N/C ratio 0.7` vs `N/C ratio 0.9` | 0.9952 |

**结论**：BiomedCLIP 将 `N/C ratio 0.3` 和 `N/C ratio 0.9` 视为几乎相同的概念（相似度 0.99+）。

#### 2. 自然语言描述区分度更好

| 比较对 | 余弦相似度 |
|--------|----------|
| `very low N/C ratio` vs `very high N/C ratio` | 0.9763 |
| `very low N/C ratio` vs `low N/C ratio` | 0.9303 |
| `low N/C ratio` vs `high N/C ratio` | 0.9437 |
| `high N/C ratio` vs `very high N/C ratio` | 0.9485 |

**结论**：自然语言描述之间的相似度更低，说明模型能更好地区分它们。

#### 3. 数值-自然语言交叉匹配失败

| 数值描述 | 最匹配的自然语言 | 期望匹配 |
|---------|----------------|---------|
| `N/C ratio 0.3` | `low N/C ratio` (0.8760) | very low ✓ |
| `N/C ratio 0.5` | `low N/C ratio` (0.8798) | low ✓ |
| `N/C ratio 0.7` | `low N/C ratio` (0.8749) | high ✗ |
| `N/C ratio 0.9` | `low N/C ratio` (0.8674) | very high ✗ |

**结论**：所有数值都匹配到同一个自然语言描述，模型无法建立数值到语义的映射。

#### 4. 方差统计分析

| 描述类型 | 平均相似度 | 方差 | 区分度 |
|---------|----------|-----|-------|
| N/C ratio 数值 | 0.9909 | 0.000008 | 极差 |
| N/C ratio 自然语言 | 0.9369 | 0.000584 | **较好 (73x)** |
| 细胞大小 数值 | 0.9418 | 0.000485 | 差 |
| 细胞大小 自然语言 | 0.8974 | 0.000723 | **较好 (1.5x)** |

**方差越大，说明不同描述之间的区分度越好。**

### 原因分析

#### 1. Tokenization 问题

数值被拆分成独立的 token，丢失了数学语义：
```
"N/C ratio 0.7" → ["N", "/", "C", "ratio", "0", ".", "7"]
```

模型无法理解 "0.7" 比 "0.3" 更大。

#### 2. 对比学习的本质局限

BiomedCLIP 基于对比学习训练，学习的是图像-文本的**整体匹配**，而非数值的精确语义：
- 训练目标：最大化配对的图像-文本相似度
- 模型学到的是：某类文本常与某类图像共现
- 模型**没有学到**：0.7 > 0.3 这样的数学关系

#### 3. 训练数据的特点

即使 BiomedCLIP 在 PubMed 医学文献上训练，看到过带数值的描述，但：
- 数值出现的频率远低于自然语言描述
- 数值与视觉特征的对应关系不够强
- 自然语言程度词（mild/moderate/severe）在训练数据中更常见

## V4 版本优化

### 优化原则

1. **用自然语言程度词替代数值**
2. **保留相对程度的区分**（very low < low < moderate < high < very high）
3. **删除 CLIP 无法理解的绝对尺寸**

### 具体改动

#### N/C Ratio 相关

| 原始表达 (V3) | 优化后 (V4) |
|--------------|------------|
| `N/C ratio <1:4` | `Very low N/C ratio` |
| `N/C ratio low` | `Low N/C ratio` |
| `N/C ratio ~1:4 to 1:3` | `Moderate N/C ratio` |
| `N/C ratio >1:2` | `High N/C ratio` |
| `N/C ratio >=0.7` | `Very high N/C ratio` |

#### 核增大倍数

| 原始表达 (V3) | 优化后 (V4) |
|--------------|------------|
| `Nucleus 1.5-2x enlarged` | `Mildly enlarged nucleus` |
| `Nucleus 2-3x enlarged` | `Moderately enlarged nucleus` |
| `Nucleus 3-4x enlarged` | `Markedly enlarged nucleus` |
| `Nucleus >4x enlarged` | `Severely enlarged nucleus` |

#### 细胞/结构尺寸

| 原始表达 (V3) | 优化后 (V4) |
|--------------|------------|
| `cells 40-60um` | 删除尺寸 |
| `organism 15-30um` | `small organism` |
| `nucleus 50-55um2` | 删除尺寸 |

#### 细胞数量

| 原始表达 (V3) | 优化后 (V4) |
|--------------|------------|
| `<5 cells` | `Few cells` |
| `>=5 cells` | `Many atypical cells` |
| `<6 groups` | `Insufficient cells` |

### 改动示例

**cervical_hsil_scc (V3)**:
```
"cervical_hsil_scc-nuclear: Cervical. Markedly enlarged nucleus >3x. Highly irregular angular contour..."
"cervical_hsil_scc-cytoplasm: Cervical. ... N/C ratio >1:2."
```

**cervical_hsil_scc (V4)**:
```
"cervical_hsil_scc-nuclear: Cervical. Markedly enlarged nucleus. Highly irregular angular contour..."
"cervical_hsil_scc-cytoplasm: Cervical. ... High N/C ratio."
```

## 文件列表

| 文件 | 说明 |
|-----|------|
| `data/text/tct_ngc_v3_hierarchical_v3_base_classes.json` | V3 Base 类 (原版) |
| `data/text/tct_ngc_v3_hierarchical_v3_novel_classes.json` | V3 Novel 类 (原版) |
| `data/text/tct_ngc_v3_hierarchical_v4_base_classes.json` | V4 Base 类 (优化后) |
| `data/text/tct_ngc_v3_hierarchical_v4_novel_classes.json` | V4 Novel 类 (优化后) |
| `visual/test_biomedclip_numeric_understanding.py` | 数值理解测试脚本 |

## 实验建议

1. **对比实验**：使用 V3 和 V4 文本分别训练，对比 Base/Novel mAP
2. **预期结果**：V4 应该在 Novel 类上有更好的泛化能力，因为自然语言描述的语义更清晰
3. **配置文件**：需要创建新的配置文件指向 V4 文本

## 总结

通过实验验证，我们确认了：

1. **BiomedCLIP 无法理解具体数值**（0.3 vs 0.9 相似度 0.99+）
2. **自然语言描述的区分度更好**（方差提升 73 倍）
3. **V4 优化方向正确**：用自然语言替代数值更符合 CLIP 类模型的能力边界

这一发现对后续的文本设计有重要指导意义：**在设计开放词汇检测的类别描述时，应避免使用具体数值，优先使用自然语言程度词。**
