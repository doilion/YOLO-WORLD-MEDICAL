# 层次化文本版本对比：V2 vs V4

## 版本概览

| 版本 | 文件大小 | 单条长度 | 主要特点 |
|------|---------|---------|---------|
| **V2** | ~49KB | 200-400字符 | 完整医学描述，包含数值 |
| **V4** | ~19KB | 80-120字符 | 精简关键词，自然语言程度词 |

---

## 核心差异对比

### 1. 文本长度

**V2（冗长）**：
```
"cervical_normal-nuclear: Cervical normal cells (NILM). Nuclei are normal size
(1×, approximately 35-50 µm² for intermediate cells), round or oval. Chromatin
is finely and evenly distributed (normochromatic or vesicular). Nuclear outlines
are smooth, round, and uniform. Nucleoli are typically inconspicuous..."
```

**V4（精简）**：
```
"cervical_normal-nuclear: Cervical. Smooth round uniform nucleus. Fine powdery
chromatin. Regular nuclear membrane. Inconspicuous nucleoli. Normal small size."
```

**改进**：V4 长度减少 **60%**，更适合 CLIP 的 token 限制（77 tokens）。

---

### 2. 数值表达

| 特征 | V2 表达 | V4 表达 |
|------|--------|--------|
| 细胞大小 | `40-60 µm`, `50-70 µm` | 删除 |
| 核增大 | `2-3× the area`, `3-5× normal` | `Mildly/Markedly enlarged` |
| N/C 比 | `<1:4`, `>1:2`, `~1:4 to 1:3` | `Very low/Low/High N/C ratio` |
| 核面积 | `35-50 µm²`, `70-100 µm²` | 删除 |

**改进依据**：BiomedCLIP 测试证明数值无区分度（0.3 vs 0.9 相似度 0.99+）。

---

### 3. 内容结构

**V2 包含但 V4 删除的内容**：

| 内容类型 | 示例 | 删除原因 |
|---------|------|---------|
| 鉴别诊断 | "Differential—from LSIL by lacking..." | 对目标检测无帮助 |
| 完整术语 | "Negative for Intraepithelial Lesion or Malignancy - NILM" | 冗余 |
| 临床背景 | "reactive/reparative cells may form..." | 非视觉特征 |
| 缩写展开 | "Atypical squamous cells of undetermined significance (ASC-US)" | 冗余 |

**V4 保留的核心内容**：
- 形态学特征（大小、形状、排列）
- 核特征（染色质、核膜、核仁）
- 细胞质特征（量、染色、空泡）
- 关键诊断特征

---

## 具体示例对比

### cervical_lsil（宫颈低级别鳞状上皮内病变）

**V2**：
```
morphology: "Low-grade squamous intraepithelial lesion (LSIL). Mature squamous
cells, larger than normal (30-60 µm); appear singly or in loose sheets; cell
borders are well-defined; cell shape may be polygonal or slightly irregular;
polarity is preserved."

nuclear: "Nuclei are enlarged 3–4× the area of a normal intermediate cell
nucleus (approx. 150–175 µm²); irregular nuclear contour with angular or
indented membrane; hyperchromatic with coarse or smudgy chromatin; binucleation
and multinucleation are common; nucleoli are usually inconspicuous."

cytoplasm: "Cytoplasm is abundant and mature; N/C ratio is mildly increased
(~1:4 to 1:3); characteristic koilocytosis (perinuclear clearing) with sharply
delineated halo and peripheral cytoplasmic condensation; cells may show
orangeophilic keratinization."
```

**V4**：
```
morphology: "Cervical. Large mature squamous cells. Loose sheets. Polygonal or
irregular shape. Binucleation common. Polarity preserved."

nuclear: "Cervical. Markedly enlarged nucleus. Dark coarse smudgy chromatin.
Jagged angular nuclear membrane. Hyperchromatic."

cytoplasm: "Cervical. Abundant cytoplasm. Perinuclear clearing (Halo). Moderate
N/C ratio. Condensed peripheral rim. Orangeophilic keratinization."
```

---

## 改进预期效果

| 方面 | V2 问题 | V4 改进 |
|------|--------|--------|
| **Token 效率** | 可能超出 CLIP 77 token 限制 | 控制在限制内 |
| **语义区分** | 数值无法被模型区分 | 程度词区分度更好（方差提升73倍） |
| **噪声干扰** | 鉴别诊断文本引入噪声 | 聚焦视觉特征 |
| **跨类泛化** | 过于具体的数值可能过拟合 | 自然语言更泛化 |

---

## 文件路径

| 版本 | Base 类 | Novel 类 |
|------|---------|---------|
| V2 | `data/text/tct_ngc_v3_hierarchical_v2_base_classes.json` | `data/text/tct_ngc_v3_hierarchical_v2_novel_classes.json` |
| V4 | `data/text/tct_ngc_v3_hierarchical_v4_base_classes.json` | `data/text/tct_ngc_v3_hierarchical_v4_novel_classes.json` |

---

## 实验建议

1. **对比实验**：使用 V2 和 V4 分别训练，对比：
   - Base mAP（监督学习效果）
   - Novel mAP（零样本泛化能力）

2. **预期结果**：
   - V4 在 Novel 类上应有更好的泛化（因为语义更清晰）
   - V4 训练可能更稳定（因为文本更一致）

3. **配置文件**：需要创建指向 V4 文本的新配置
