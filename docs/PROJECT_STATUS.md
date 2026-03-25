# YOLO-World 医学细胞检测项目现状报告

## 项目概述

### 任务定义

**开放词汇目标检测 (Open-Vocabulary Object Detection)** 在医学细胞图像上的应用，目标是实现：

1. **Base 类别检测**：在训练集中见过的 20 个细胞类别上达到高精度检测
2. **Novel 类别零样本检测**：在训练时未见过的 11 个细胞类别上实现泛化检测能力

### 核心挑战

- **域多样性**：数据来自 5 个不同医学域（宫颈、浆膜腔、甲状腺、尿液、呼吸道）
- **类别不平衡**：部分类别样本极少（如 monilia）
- **细粒度识别**：细胞形态差异微小，需要精细的视觉-语义对齐
- **零样本泛化**：Novel 类别与 Base 类别语义距离较大

### 数据集划分 (TCT_NGC V3)

| 类型 | 数量 | 划分策略 |
|------|------|---------|
| Base 类别 | 20 | 按可检测性划分，保留高 AP 类别用于训练 |
| Novel 类别 | 11 | 低 AP 难检测类移至 Novel，测试零样本能力 |
| Negative 类别 | 5 | 评估时自动排除（normal, *-Negative） |

**数据路径**: `/home1/liwenjie/TCT_NGC/`

## 技术方案

### 基础架构

基于 **YOLO-World** 框架，结合多模态文本编码器实现开放词汇检测：

```
YOLOWorldDetector
├── backbone: MultiModalYOLOBackbone
│   ├── image_model: YOLOv8 CSPDarknet (P3/P4/P5)
│   └── text_model: CLIP / BiomedCLIP / BioMistral
├── neck: YOLOWorldDualPAFPN (图文融合)
└── bbox_head: YOLOWorldHead (检测头)
```

### 核心创新点

1. **医学领域文本编码器**：使用 BiomedCLIP / BioMistral 替代通用 CLIP
2. **层次化文本描述**：设计 4 属性结构（形态/核/胞质/关键特征）
3. **STEGO 自蒸馏**：通过 correspondence loss 优化文本特征对齐
4. **Expanded 文本生成**：使用 LLM 生成详细医学描述

## 实验历程

### 实验 1-2: 基线对比 (CLIP vs BiomedCLIP)

| 实验 | 文本编码器 | Base mAP | Novel mAP |
|------|-----------|----------|-----------|
| 1 | CLIP (冻结) + 类名 | **34.2%** | 3.7% |
| 2 | BiomedCLIP (冻结) + 类名 | 33.0% | 2.2% |

**发现**：
- CLIP 在 Base 上表现最佳，但 Novel 泛化极差
- BiomedCLIP 未能如预期提升医学域性能

### 实验 3-5: 层次化文本探索

| 实验 | 配置 | Base mAP | Novel mAP |
|------|------|----------|-----------|
| 3 | BiomedCLIP + 4属性 (冻结) | 28.3% | 7.2% |
| 4 | BiomedCLIP + 4属性 (训练) | 28.2% | 5.6% |
| 5 | BiomedCLIP + 4属性 + 排序 | 27.3% | 4.6% |

**发现**：
- 层次化文本显著提升 Novel 泛化 (3.7% → 7.2%)
- 训练文本编码器容易过拟合，冻结更稳定
- 属性排序策略未带来改善

### 实验 6: Expanded 文本生成

| 实验 | 文本格式 | Base mAP | Novel mAP |
|------|---------|----------|-----------|
| 6 | BiomedCLIP + Expanded | 31.1% | 6.0% |

**发现**：
- Expanded 是 Base/Novel 的折中方案
- 自动生成的描述质量不如手工设计的层次化结构

### 实验 7-8: 层次化文本 V2 优化

| 实验 | 文本版本 | Base mAP | Novel mAP |
|------|---------|----------|-----------|
| 7 | CLIP + 层次化 V2 | 28.5% | 6.1% |
| 8 | BiomedCLIP + 层次化 V2 (TBS) | 29.0% | **9.8%** |

**发现**：
- V2 采用 token 级分析优化，Novel 达到历史最佳 9.8%
- TBS (Tab-Separated) 格式比自然语言更适合 CLIP 编码

### 实验 9-10: Adapter 微调 & V4 自然语言优化

| 实验 | 配置 | Base mAP | Novel mAP |
|------|------|----------|-----------|
| 9 | CLIP + 层次化 V4 + Adapter | 29.4% | 4.4% |
| 10 | BiomedCLIP + 层次化 V4 | 27.5% | 7.9% |

**发现**：
- Adapter 微调对 CLIP 有改善但不如医学专用 BiomedCLIP
- V4 自然语言优化 (7.9%) 不及 V2 TBS 格式 (9.8%)

### 实验 11-12: BioMistral 替代方案

| 实验 | 配置 | Base mAP | Novel mAP |
|------|------|----------|-----------|
| 11 | BioMistral V1 (pure_stego) | 29.7% | 6.7% |
| 12 | BioMistral V2 (调优) | 29.4% | **8.2%** |

**V2 关键调优**：
- correspondence_loss: 1.0 → 100.0
- negative_pressure: 0.6 → 0.4
- batch_size: 32 → 8

**发现**：
- BioMistral-7B 替代 CLIP 可行，Base 性能接近 (29.7%)
- V2 调优将 Novel 从 6.7% 提升至 8.2%，接近 BiomedCLIP V2 TBS (9.8%)
- 尿液类大幅提升：Urine-HGUC +11.6% (Novel), Urine-SHGUC/AUC 各 +4.5% (Base)
- 浆膜腔类下降：Diseased cells -7.7%, Breast cancer -5.4%

## 当前最佳结果

### 整体性能

| 指标 | 最佳实验 | 值 |
|------|---------|-----|
| **Base mAP** | CLIP 基线 (实验 1) | **34.2%** |
| **Novel mAP** | BiomedCLIP 层次化 V2 TBS (实验 8) | **9.8%** |
| **Base/Novel 平衡** | BioMistral V2 (实验 12) | 29.4% / 8.2% |

### 关键发现总结

1. **文本编码器选择**：
   - Base 性能：CLIP > BiomedCLIP > BioMistral
   - Novel 泛化：BiomedCLIP 层次化 > BioMistral > CLIP

2. **文本格式设计**：
   - TBS 格式 > 自然语言 > 类名
   - 层次化结构显著提升 Novel 泛化

3. **训练策略**：
   - 冻结文本编码器更稳定
   - correspondence_loss 权重是关键超参（100.0 最优）
   - negative_pressure 降低有助于零样本泛化（0.4 优于 0.6）

4. **Base/Novel Trade-off**：
   - 提升 Novel 往往牺牲 Base 性能
   - 最佳 Base (34.2%) 与最佳 Novel (9.8%) 来自不同实验

## 技术难点与解决方案

### 难点 1: 文本-视觉对齐不足

**问题**：YOLO-World 仅 1 次图文融合，不如 GLIP 的 30 次融合

**解决方案**：
- 设计 ICMF (迭代跨模态融合) 模块
- 在 PAFPN 中进行 3 次迭代融合
- 每次融合采样 7×7=49 个特征点

**效果**：未在当前实验中单独验证，后续可测试

### 难点 2: 医学文本编码器选择

**问题**：BiomedCLIP 未如预期提升性能

**解决方案**：
- 尝试 BioMistral-7B (医学 LLM)
- 通过 MLP 投影层映射到视觉空间
- 配合 STEGO 自蒸馏优化对齐

**效果**：Novel 泛化优于 CLIP 基线 (8.2% vs 3.7%)

### 难点 3: 零样本泛化能力不足

**问题**：Novel mAP 初始仅 3.7%

**解决方案**：
- 层次化文本描述 (4 属性结构)
- TBS 格式优化 token 级分析
- 调整 correspondence_loss 和 negative_pressure

**效果**：Novel mAP 提升至 9.8% (相对提升 165%)

## 下一步计划

### 短期目标

1. **ICMF 模块验证**：
   - 在最佳配置上测试 ICMF 效果
   - 对比 1 次 vs 3 次融合的性能差异

2. **超参数网格搜索**：
   - correspondence_loss: [50, 100, 150]
   - negative_pressure: [0.3, 0.4, 0.5]
   - 寻找 Base/Novel 最佳平衡点

3. **集成方案**：
   - 融合 CLIP (Base 最优) 和 BiomedCLIP V2 (Novel 最优)
   - 测试双编码器集成效果

### 中期目标

1. **数据增强**：
   - 针对 Novel 类别设计特定增强策略
   - 探索 Few-shot 场景 (1/5/10 样本)

2. **模型蒸馏**：
   - 使用 CLIP 教师模型蒸馏 BiomedCLIP 学生模型
   - 保留 Base 性能同时提升 Novel 泛化

3. **多尺度融合**：
   - 优化 P3/P4/P5 特征融合策略
   - 针对不同尺度细胞设计自适应融合

### 长期目标

1. **扩展到其他医学域**：
   - 病理切片 (Pathology)
   - 血液细胞 (Hematology)
   - 验证方案通用性

2. **实时检测优化**：
   - 模型剪枝和量化
   - 部署到临床设备

3. **论文发表**：
   - 整理实验结果
   - 撰写技术报告和论文

## 资源配置

### 硬件环境

- **GPU**: 8× RTX 2080 Ti 11GB (2080_02/03/05 服务器)
- **GPU**: 8× RTX 3090 24GB (3090 服务器，用于 BioMistral)
- **训练时间**: 约 12-18 小时/实验 (70 epochs)

### 软件环境

- **Python**: 3.8 (yolo-world 环境)
- **框架**: MMDetection 3.0 + MMYOLO 0.6
- **依赖**: PyTorch 1.13, CUDA 11.7

### 数据存储

- **数据集**: `/home1/liwenjie/TCT_NGC/` (约 50GB)
- **Checkpoints**: `work_dirs/` (每个实验约 5-10GB)
- **日志**: 训练日志保存在 `work_dirs/<exp>/train.log`

## 参考文档

- [ICMF 设计文档](ICMF_DESIGN.md)
- [GLIP vs YOLO-World 分析](GLIP_VS_YOLOWORLD_ANALYSIS.md)
- [BioMistral V1 vs V2 对比](BIOMISTRAL_V2_EXPERIMENT.md)
- [V3 实验汇总](2080_02/TCT_NGC_Experiments_Summary.md)
- [层次化文本 V2 vs V4 对比](HIERARCHICAL_V2_VS_V4_COMPARISON.md)

---

**最后更新**: 2026-03-25
**负责人**: 李文杰
**项目状态**: 进行中 (Phase 2: 超参数优化与模块验证)
