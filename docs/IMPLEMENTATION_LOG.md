# SAVPE + Sparsemax 集成实施日志

**分支**: `feature/savpe-sparsemax-integration`
**开始时间**: 2025-10-21
**实施者**: Claude (基于用户需求设计)

---

## 📋 项目背景

### 目标
将YOLOE论文的SAVPE (Semantic-Activated Visual Prompt Encoder) 和Sparsemax稀疏文本聚合集成到YOLO-World医学细胞检测项目中。

### 核心问题
1. **全局图像条件效果不佳**:
   - CLIP: +0.6 mAP (提升微弱)
   - Conch: -0.3 mAP (反而下降)
   - 原因: 全局平均池化(GAP)太粗糙，医学细胞检测需要细粒度特征

2. **文本描述平均导致特征模糊**:
   - 每个类别有6个文本描述
   - 简单平均会稀释重要特征
   - 需要选择性激活机制

### 解决方案
1. **SAVPE编码器**: 双分支架构提取细粒度视觉条件
2. **Sparsemax聚合**: 稀疏加权选择重要的文本描述
3. **Visual-Guided PAFPN**: 视觉特征引导backbone增强

---

## 🔧 实施步骤

### Step 1: 创建SAVPE编码器 ✅

**时间**: 2025-10-21 15:00
**文件**: `yolo_world/models/layers/savpe_encoder.py` (新建)

#### 修改内容

**新增模块**: `SAVPEEncoder`

**核心设计**:
```python
class SAVPEEncoder:
    输入: (P3, P4, P5) backbone多尺度特征
    输出:
      1. visual_condition [B, 512] - 引导文本聚合
      2. visual_guidance [B, 512, H, W] - 增强backbone特征

    双分支架构:
      - Semantic Branch: 多尺度卷积提取语义特征 (保留空间维度)
      - Activation Branch: 生成分组激活权重 (num_groups=16)
```

**关键差异 vs YOLOE原文**:
| 维度 | YOLOE原文 | 本项目实现 |
|------|-----------|-----------|
| 输入 | 外部visual prompts (mask) | backbone特征 (P3,P4,P5) |
| Semantic Branch | 针对mask区域提取 | 多尺度卷积融合 |
| 输出 | 单一prompt embedding | 双输出 (condition + guidance) |
| 用途 | 推理时用户交互 | 训练时自动提取 |

**代码亮点**:
1. **多尺度融合**: 同时利用P3(细节)、P4(中层)、P5(语义)
2. **分组聚合**: 16组独立加权，平衡表达能力和效率
3. **空间归一化**: Activation权重在空间维度softmax，保证和为1
4. **双输出设计**: condition用于文本，guidance用于视觉增强

**维度验证**:
```python
输入:
  P3: [B, 256, 80, 80]
  P4: [B, 512, 40, 40]
  P5: [B, 512, 20, 20]

输出:
  visual_condition: [B, 512]
  visual_guidance: [B, 512, 80, 80]
```

**测试命令**:
```python
# 单元测试
import torch
from yolo_world.models.layers.savpe_encoder import SAVPEEncoder

encoder = SAVPEEncoder(in_channels=[256, 512, 512], embed_dims=512, num_groups=16)
P3 = torch.randn(2, 256, 80, 80)
P4 = torch.randn(2, 512, 40, 40)
P5 = torch.randn(2, 512, 20, 20)
img_feats = (P3, P4, P5)

visual_condition, visual_guidance = encoder(img_feats)
assert visual_condition.shape == (2, 512)
assert visual_guidance.shape == (2, 512, 80, 80)
print("✅ SAVPE编码器测试通过")
```

---

### Step 2: 创建Sparsemax文本聚合器 🔄 进行中

**时间**: 2025-10-21 15:30
**文件**: `yolo_world/models/layers/sparsemax_aggregator.py` (新建)

#### 设计说明

**目标**: 实现稀疏文本聚合，处理 [B, 24, 6, 512] → [B, 24, 512]

**关键需求**:
1. 逐类别计算权重（避免跨类别竞争）
2. 自动稀疏（大部分权重归零）
3. 端到端可微分
4. 返回权重用于可视化

**实现方案**:
- `SparsemaxTextAggregation`: 基于Sparsemax
- `Entmax15TextAggregation`: 基于Entmax-1.5 (介于Softmax和Sparsemax之间)

**依赖安装**:
```bash
pip install entmax
```

---

## 📊 维度变化追踪

### 完整数据流

```
输入图像 [B, 3, 640, 640]
    ↓
[YOLOv8 Backbone]
    ↓
P3 [B, 256, 80, 80]
P4 [B, 512, 40, 40]
P5 [B, 512, 20, 20]
    ↓
    ├─────────────────────────┬────────────────────┐
    │                         │                    │
[SAVPE Encoder]         [Text Model]       [继续传递]
    ↓                         ↓                    ↓
visual_condition         CLIP编码          img_feats不变
[B, 512]                [B×24×6, 512]           │
    │                         ↓                    │
    │                    Reshape                   │
    │                   [B, 24, 6, 512]            │
    │                         ↓                    │
    └──→ [Sparsemax Agg] ←───┘                   │
              ↓                                     │
        [B, 24, 512]                               │
              ↓                                     │
    + visual_guidance [B, 512, 80, 80]            │
              ↓                                     ↓
       [Visual-Guided PAFPN] ←────────────────────┘
              ↓
       融合后的多尺度特征
              ↓
       [Detection Head]
```

---

## 🔍 关键技术点

### 1. SAVPE的双输出设计

**visual_condition**:
- 维度: [B, 512]
- 用途: 引导Sparsemax计算文本描述权重
- 生成方式: 分组聚合 (16组，每组32通道)
- 归一化: L2归一化，用于余弦相似度

**visual_guidance**:
- 维度: [B, 512, H, W]
- 用途: 增强PAFPN中的backbone特征
- 生成方式: 语义特征 × 平均激活权重
- 保留空间信息: 用于局部特征增强

### 2. Sparsemax vs Softmax

| 特性 | Softmax | Sparsemax |
|------|---------|-----------|
| 输出范围 | (0, 1) | [0, 1] |
| 稀疏性 | 无 | 自动稀疏 (大部分为0) |
| 可微分 | ✅ | ✅ |
| 计算复杂度 | O(n) | O(n log n) |
| 超参数 | temperature | temperature |

**预期效果**:
- Softmax: [0.18, 0.16, 0.17, 0.15, 0.19, 0.15] (均匀分布)
- Sparsemax: [0.45, 0.35, 0, 0.20, 0, 0] (稀疏分布)

---

## ⚠️ 重要注意事项

### 1. 维度匹配检查

**文本编码维度变化**:
```python
# 原有流程:
text: [B, 24] → CLIP → [B×24, 512] → mean → [B, 24, 512]

# 新流程:
text: [B, 24] (每个元素包含6个描述)
  → flatten → [B×24×6个字符串]
  → CLIP → [B×24×6, 512]
  → reshape → [B, 24, 6, 512]
  → Sparsemax → [B, 24, 512]
```

**关键点**: 必须保持 [B, num_classes, num_descs, D] 的层次结构

### 2. SAVPE输出尺寸

**visual_guidance的尺寸**:
- 默认: [B, 512, 80, 80] (与P3相同)
- 在PAFPN中会插值到P3/P4/P5各自的尺寸

**为什么选择P3尺寸?**
- P3包含最多的细节信息
- 医学细胞检测需要高分辨率特征
- 后续在PAFPN中再分别调整到各尺度

---

## 🐛 潜在问题与解决方案

### 问题1: 训练初期权重分布可能不稳定

**现象**: Sparsemax可能全部归零或集中到一个描述

**解决方案**:
1. 添加warmup策略 (前N个epoch使用softmax)
2. 使用Entmax-1.5作为折中方案
3. 调节temperature参数 (初始值0.07)

### 问题2: SAVPE可能引入额外的显存开销

**显存分析**:
- Semantic Branch: 3个conv层 (256→512, 512→512, 512→512)
- Activation Branch: 3个1×1 conv (总参数量小)
- 估算: ~5-10MB额外显存

**优化策略**:
- 如果显存不足，可以减少num_groups (16→8)
- 使用gradient checkpointing

### 问题3: 维度不匹配导致的错误

**易错点**:
```python
# ❌ 错误: flatten后无法保持类别结构
text_flat = text_embeds.reshape(B, 24*6, 512)

# ✅ 正确: 保持3D结构
text_embeds = text_embeds.reshape(B, 24, 6, 512)
```

---

## 📝 下一步计划

### 待完成任务

- [ ] 完成Sparsemax聚合器实现
- [ ] 修改ImageConditionedCLIPLanguageBackbone
- [ ] 修改MultiModalYOLOBackbone
- [ ] 创建Visual-Guided PAFPN
- [ ] 修改YOLOWorldDetector
- [ ] 创建配置文件
- [ ] 单元测试
- [ ] 端到端训练测试

### 实验计划

**阶段1: 基础验证** (1-2天)
- Baseline训练
- SAVPE Only训练
- Sparsemax Only训练
- 对比mAP差异

**阶段2: 完整集成** (2-3天)
- SAVPE + Sparsemax联合训练
- Visual-Guided PAFPN集成
- 完整pipeline测试

**阶段3: 调优与分析** (2-3天)
- 超参数调优 (num_groups, temperature)
- 可视化分析 (权重分布、激活模式)
- 消融实验

---

## 📚 参考资料

1. **YOLOE论文**:
   - Wang et al., "YOLOE: Real-Time Seeing Anything", arXiv:2503.07465
   - Section 3.3: SAVPE设计
   - Figure 3(b): SAVPE架构图

2. **Sparsemax论文**:
   - Martins & Astudillo, "From Softmax to Sparsemax", ICML 2016

3. **项目设计文档**:
   - `docs/DESIGN_MOE_SAVPE.md`: 初始设计方案
   - `CLAUDE.md`: 项目指导文档

---

## ✅ 完成检查清单

### SAVPE编码器
- [x] 双分支架构实现
- [x] 多尺度融合逻辑
- [x] 分组聚合机制
- [x] 维度验证
- [x] 文档注释
- [ ] 单元测试

### Sparsemax聚合器
- [ ] SparsemaxTextAggregation类
- [ ] Entmax15TextAggregation类
- [ ] 维度处理逻辑
- [ ] 权重可视化接口
- [ ] 文档注释
- [ ] 单元测试

---

## 🔄 更新记录

**2025-10-21 15:00** - 创建SAVPE编码器
- 实现双输出设计
- 添加详细文档注释
- 通过维度验证

**2025-10-21 15:30** - 开始Sparsemax聚合器
- 规划实现方案
- 确定接口设计

---

_本文档将持续更新，记录每一步的修改细节和遇到的问题。_
