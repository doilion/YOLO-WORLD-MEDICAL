# 层次化文本描述 V2 Token 超限问题分析

> **文档创建时间**: 2026-01-27
> **相关文件**: `data/text/tct_ngc_v3_hierarchical_v2_base_classes.json`

---

## 1. 问题背景

在使用 `hierarchical_v2` 层次化文本描述进行实验时，发现：
- **Base mAP 下降**：从 34.2% (CLIP+类名) 降至约 28%
- **Novel mAP 部分上升**：尿液、呼吸道等跨域类别泛化能力提升

本文档分析该现象的根本原因及优化建议。

---

## 2. Token 超限分析

### 2.1 CLIP Token 限制

| 编码器 | 最大 Token 数 | 超出处理 |
|--------|--------------|----------|
| OpenAI CLIP | **77** | 截断 |
| BiomedCLIP | **77** | 截断 |

### 2.2 当前描述长度统计

以 `cervical_ascus` 的 morphology 属性为例：

```
"cervical_ascus-morphology: Atypical squamous cells of undetermined significance
(ASC-US). Atypical squamous cells appear singly or in small clusters. Cell size
is slightly larger than normal intermediate cells (20-40 µm); cell shape is
variable, with borders that may be slightly indistinct; squamous differentiation
is required."
```

| 指标 | 值 |
|------|-----|
| 字符数 | ~350 |
| 估算 Token 数 | **80-100** |
| 超出限制 | **是 (超出 3-23 tokens)** |

### 2.3 各属性平均长度

| 属性类型 | 平均字符数 | 估算 Token 数 | 是否超限 |
|----------|-----------|--------------|----------|
| morphology | 300-400 | 80-110 | ❌ 超限 |
| nuclear | 350-450 | 90-120 | ❌ 超限 |
| cytoplasm | 250-350 | 70-95 | ⚠️ 临界 |
| key_features | 400-500 | 100-130 | ❌ 严重超限 |

---

## 3. 截断后的"前缀同质化"问题

### 3.1 宫颈类别在 Base 中的占比

| 域 | 类别数 | 占比 | 类别列表 |
|----|--------|------|----------|
| **宫颈** | **8** | **40%** | normal, ascus, asch, lsil, agc_adenocarcinoma, vaginalis, dysbacteriosis, ec |
| 浆膜腔 | 3 | 15% | Negative, Diseased, Breast cancer |
| 甲状腺 | 3 | 15% | Papillary, Negative, Suspicious |
| 尿液 | 3 | 15% | Negative, SHGUC, AUC |
| 呼吸道 | 3 | 15% | Negative, Diseased, adenocarcinoma |

### 3.2 截断后保留的内容对比

当 77 tokens 截断后，宫颈类别的描述变成：

| 类别 | 截断后保留的内容（约前 250 字符） |
|------|----------------------------------|
| normal | `cervical_normal-morphology: Cervical normal cells (NILM). Mature squamous cells (intermediate: 40-60 µm, superficial: 50-70 µm) and endocervical cells are typically present. Squamous cells are large and flat...` |
| ascus | `cervical_ascus-morphology: Atypical squamous cells of undetermined significance (ASC-US). Atypical squamous cells appear singly or in small clusters. Cell size is slightly larger than normal...` |
| asch | `cervical_asch-morphology: Atypical squamous cells cannot exclude high-grade lesion (ASC-H). Atypical cells (often atypical immature metaplastic type) usually occur singly or in small, sparse groups...` |
| lsil | `cervical_lsil-morphology: Low-grade squamous intraepithelial lesion (LSIL). Mature squamous cells, larger than normal (30-60 µm); appear singly or in loose sheets; cell borders are well-defined...` |

### 3.3 问题：关键区分特征被截断

**被保留的内容**（前 77 tokens）：
- 类别前缀 `cervical_xxx-morphology:`
- 诊断全称
- 通用形态描述（细胞出现方式、大小范围）

**被截断的内容**（77 tokens 之后）：
- ❌ 核大小倍数（2-3x, 3-4x）
- ❌ N/C 比具体数值
- ❌ 染色质特征（hyperchromasia, coarse chromatin）
- ❌ 诊断关键特征（koilocytosis, nuclear membrane irregularity）

**结果**：不同宫颈类别的嵌入向量高度相似，导致分类混淆。

---

## 4. 跨域泛化分析

### 4.1 为什么 Novel 中部分类别能泛化？

Novel 类别与 Base 类别的**域前缀不同**：

| Novel 类别 | 域前缀 | Base 中同域类别 | 泛化效果 |
|------------|--------|----------------|----------|
| Urine-HGUC | `urine_` | Urine-SHGUC, Urine-AUC | ✅ 很好 (46.3%) |
| respiratory-adenocarcinoma | `respiratory_` | respiratory-Negative, Diseased | ⚠️ 一般 |
| hsil_scc_omn | `cervical_` | 8个宫颈类别 | ❌ 较差 (6.3%) |

### 4.2 域前缀的区分度

即使被截断到 77 tokens，以下前缀仍然保留：
- `urine_xxx` vs `cervical_xxx` → **可区分**
- `respiratory_xxx` vs `cervical_xxx` → **可区分**
- `cervical_normal` vs `cervical_ascus` → **难区分**（前缀相同）

---

## 5. TBS 排序损失的副作用

### 5.1 TBS 排序体系

宫颈细胞学 TBS (The Bethesda System) 分级：
```
NILM (正常) < ASC-US < LSIL < ASC-H < HSIL < SCC (癌)
```

### 5.2 排序损失的影响

如果使用排序损失强制上述顺序：

| 效果 | 说明 |
|------|------|
| ❌ 压缩类间距离 | ASC-US 被强制介于 NILM 和 LSIL 之间 |
| ❌ 破坏非宫颈类别 | 浆膜腔、甲状腺等不适用 TBS 排序 |
| ❌ 线性假设过强 | 实际形态学关系可能是非线性的 |

### 5.3 实验验证

| 实验 | 排序损失 | Base mAP | Novel mAP |
|------|----------|----------|-----------|
| BiomedCLIP 层次化 (冻结) | 无 | 28.3% | **7.2%** |
| CLIP 层次化 + 排序损失 | 有 | **26.4%** | 2.0% |

**结论**：排序损失导致 Base 和 Novel 均下降。

---

## 6. 实验结果汇总

| # | 实验 | 文本输入 | Base mAP | Novel mAP | 分析 |
|---|------|----------|----------|-----------|------|
| 1 | CLIP + 类名 | 单词 | **34.2%** | 3.7% | Base 最佳 |
| 2 | BiomedCLIP + 类名 | 单词 | 33.0% | 2.2% | - |
| 3 | BiomedCLIP 层次化 (冻结) | 4属性 | 28.3% | **7.2%** | Novel 最佳 |
| 4 | BiomedCLIP 层次化 (训练) | 4属性 | 28.2% | 5.6% | 过拟合 |
| 5 | CLIP 层次化 + 排序损失 | 4属性 | 26.4% | 2.0% | 排序损失负面 |
| 6 | CLIP 展开类名 | 短语 | 33.4% | 6.9% | 平衡较好 |

### 关键发现

1. **层次化描述牺牲 Base 换取 Novel**：Base 下降约 6%，Novel 提升约 3.5%
2. **Token 截断是主因**：宫颈类别前缀同质化导致混淆
3. **排序损失无效**：进一步压缩类间距离，两项指标均下降
4. **跨域泛化有效**：尿液、呼吸道等域前缀不同的类别能有效迁移

---

## 7. 优化建议

### 7.1 核心原则

1. **控制 Token 长度**：每个属性 ≤ 60 tokens
2. **关键特征前置**：量化指标放在描述开头
3. **去除冗余前缀**：不需要 `cervical_xxx-morphology:` 格式

### 7.2 宫颈类别重写示例

#### 原格式（问题）
```
"cervical_ascus-morphology: Atypical squamous cells of undetermined significance
(ASC-US). Atypical squamous cells appear singly or in small clusters. Cell size
is slightly larger than normal intermediate cells (20-40 µm)..."
```

#### 优化格式（建议）
```
"ASC-US: Nuclear 2-3x enlarged (70-100µm²), minimal hyperchromasia, subtle
membrane irregularity. N/C ratio ~1:4. Cervical atypical squamous cells,
insufficient for LSIL diagnosis."
```

### 7.3 各宫颈类别优化建议

| 类别 | 关键区分特征（应前置） |
|------|----------------------|
| normal (NILM) | 核 1x (35-50µm²), N/C <1:4, 染色质均匀 |
| ascus | 核 2-3x (70-100µm²), N/C ~1:4, 轻度不规则 |
| asch | 核 1.5-2.5x, N/C >1:2, 疑 HSIL |
| lsil | 核 3-4x (150-175µm²), 空泡化, HPV 效应 |
| agc_adenocarcinoma | 腺体分化, 核 3-5x, 粗糙染色质 |
| vaginalis | 梨形生物体, 偏心核, 鞭毛 |
| dysbacteriosis | 线索细胞, 3M 特征 (HSV), 放线菌团 |
| ec | 蜂窝状/栅栏状排列, 柱状细胞, 黏液帽 |

### 7.4 其他域保持不变

尿液、呼吸道、甲状腺、浆膜腔类别的描述可保持现状，因为：
- 域前缀已提供足够区分度
- 跨域泛化效果良好

---

## 8. 下一步行动

1. [ ] 重写 8 个宫颈类别的层次化描述
2. [ ] 控制每个属性在 50-60 tokens 以内
3. [ ] 量化特征（核大小、N/C 比）放在开头
4. [ ] 重新训练并对比 Base/Novel mAP

---

*文档作者: Claude Code*
*最后更新: 2026-01-27*
