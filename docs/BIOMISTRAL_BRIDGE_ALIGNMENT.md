# BioMistral Bridge Alignment 设计文档

## 1. 问题背景

### 1.1 现有 BioMistral 管线

YOLO-World 的文本分支原本使用 CLIP 编码器产生 512d 文本特征，整个 detector（neck + head）都是在 CLIP 512d 空间上预训练的。BioMistral 方案用 BioMistral-7B 预计算的 4096d 嵌入替代 CLIP，通过一个 MLP（4096→2048→512）投影到 512d。

```
BioMistral-7B 预计算 → [31, 4096] → LLMProjectionMLP → [31, 512] → Detector
```

### 1.2 原有预对齐方案：纯 STEGO 自蒸馏

MLP 投影前通过 `prealign_biomistral_mlp.py` 做预对齐，使用 STEGO 自蒸馏：

- Teacher: BioMistral 自身的 31×31 类间余弦相似度矩阵 F
- Student: MLP 投影后的 31×31 相似度矩阵 S
- Loss: `L = -mean(clamp(S_ij, 0, 0.8) * (F_ij - b))`
- 目标: 保留 BioMistral 的类间语义拓扑结构

**关键限制: 没有外部对齐锚点。** MLP 输出虽然保留了内部结构，但落在 512d 空间中与 CLIP/BiomedCLIP 完全正交的区域。

### 1.3 量化问题

| 指标 | 纯 STEGO MLP | 理想值 |
|------|-------------|--------|
| MLP输出 vs BiomedCLIP 余弦相似度 | **≈ -0.02** | > 0.5 |
| Spearman 拓扑保留 | **≈ 0.99** | > 0.7 |
| Detector 训练负担 | 同时学对齐+检测 | 只学检测 |

后果: Base mAP 从 34.2% (CLIP) 降到 29.4% (BioMistral V2)，因为 detector 被迫同时重建文本-视觉对齐。

## 2. Bridge Alignment 方案

### 2.1 核心思路

在 STEGO 自蒸馏基础上，增加一个 BiomedCLIP 方向性对齐损失，让 MLP 输出：
1. **方向上**对齐到 BiomedCLIP 512d 空间（detector 能直接消费）
2. **结构上**保留 BioMistral 的类间语义关系（零样本泛化）

```
原方案: L = L_corr (STEGO)
新方案: L = L_corr + α·L_align + γ·L_var
```

### 2.2 损失函数

**L_corr (STEGO 拓扑保留):**
```
S_ij = cos(MLP(bio_i), MLP(bio_j))     # student 类间相似度
F_ij = cos(bio_i, bio_j)                # teacher 类间相似度
L_corr = -mean(clamp(S_ij, 0, 0.8) * (F_ij - b))
```

**L_align (BiomedCLIP 方向对齐):**
```
L_align = mean(1 - cos(MLP(bio_i), ref_i))
```
其中 `ref_i` 是 BiomedCLIP 对同一类文本的 512d 编码（已预提取为 `biomedclip_expanded_512.npy`）。

**L_var (VICReg 防坍缩):**
```
L_var = mean(max(γ - std(features, dim=0), 0))
```

### 2.3 权重选择

两个目标存在天然张力: BioMistral 和 BiomedCLIP 的拓扑 Spearman 只有 0.50，完全对齐必然损失 BioMistral 拓扑。

实验对比:

| align_weight (α) | Spearman (拓扑) | Cos (对齐) | Cross-sim gap |
|-------------------|----------------|-----------|---------------|
| 0 (纯 STEGO) | 0.99 | -0.02 | N/A |
| **0.2** | **0.71** | **0.977** | **0.265** |
| 0.5 | 0.68 | 0.985 | 0.286 |
| 1.0 | 0.61 | 0.993 | 0.315 |
| 5.0 | 0.53 | 0.999 | 0.056 |

**选定 α=0.2**: 最佳平衡点，拓扑和对齐均通过质量门控（rho > 0.7, cos > 0.4, gap > 0.1）。

### 2.4 模型选择标准

原方案按 Spearman 选最佳 checkpoint。新方案改为 harmonic mean(rho, cos_mean)，确保两个目标同时满足:

```python
score = 2 * rho * cos_mean / (rho + cos_mean)
```

## 3. 训练配置变更

### 3.1 与 BioMistral V2 的差异

| 参数 | V2 | Bridged | 理由 |
|------|-----|---------|------|
| pretrained_projection | `prealigned_mlp.pth` | `prealigned_mlp_bridged.pth` | 使用 bridge 对齐的 MLP |
| correspondence_loss.loss_weight | 100.0 | 30.0 | MLP 已对齐，不需要那么强的正则化 |
| 其余参数 | 同 V2 | 同 V2 | 控制变量 |

### 3.2 文件清单

| 文件 | 用途 |
|------|------|
| `scripts/prealign_biomistral_mlp.py` | 预对齐脚本（新增 --biomedclip, --align_weight） |
| `data/embeddings/prealigned_mlp_bridged.pth` | Bridge 对齐后的 MLP 权重 |
| `data/embeddings/biomedclip_expanded_512.npy` | BiomedCLIP 参考嵌入 [31, 512]（已有） |
| `configs/ours/yolo_world_l_tct_ngc_v3_biomistral_bridged.py` | 训练配置 |
| `configs/eval/yolo_world_l_tct_ngc_v3_biomistral_bridged_base_eval.py` | Base 评估 |
| `configs/eval/yolo_world_l_tct_ngc_v3_biomistral_bridged_novel_eval.py` | Novel 评估 |

## 4. 预期效果与决策树

### 4.1 预期

- **Base mAP**: ≥ 32%（恢复视觉对齐，减轻训练负担）
- **Novel mAP**: ≥ 9%（BioMistral 医学语义 + 正确的空间对齐）

### 4.2 结果决策树

```
训练完成后分别跑 base_eval + novel_eval
    |
    +-- Novel > 9.8% → 成功，超越 BiomedCLIP hierarchical V2
    |
    +-- Novel 8~9.8% → Phase 2b: 在训练时也加 alignment reg
    |                   修改 CorrespondenceDistillationLoss
    |                   加入 reference_embeddings_path 参数
    |
    +-- Novel < 8% → 方案失败，转 Prototype Bank 备选方案
                      用 SimpleYOLOWorldDetector + BiomedCLIP 初始化
```

### 4.3 Phase 2b: 训练时对齐正则化（如果需要）

如果 MLP 在训练过程中偏离 BiomedCLIP 对齐空间，可以在 `CorrespondenceDistillationLoss` 中加入运行时 alignment 正则:

```python
# correspondence_loss.py 修改
def __init__(self, ..., reference_embeddings_path=None, align_weight=0.1):
    if reference_embeddings_path:
        ref = np.load(reference_embeddings_path)
        self.register_buffer('reference_feats', torch.from_numpy(ref))
        self.align_weight = align_weight

def forward(self, text_feats):
    # 现有 STEGO loss ...
    if self.reference_feats is not None:
        cos = F.cosine_similarity(feats, self.reference_feats, dim=-1)
        loss += (1 - cos).mean() * self.align_weight
    return self.loss_weight * loss
```

## 5. 与其他方案的关系

### 5.1 为什么不用 Prototype Bank？

Class Prototype Bank（31×512 可学习参数，BiomedCLIP 初始化 + BioMistral 拓扑正则）是一个有吸引力的备选方案，但:

- BioMistral 降级为 31×31 相似度先验，丢失 4096d 语义内容
- 叙事上从"BioMistral 文本编码器"变成"BiomedCLIP + 相似度先验"
- 先修 MLP 对齐成本更低（改 1 个脚本），应先试

### 5.2 为什么不先加层次化文本？

BioMistral 已有 `biomistral_hierarchical_4096.npy` [31, 4, 4096]（4 属性: morphology/nuclear/cytoplasm/key_features），但:

- 需要改 `PrecomputedLLMBackbone` 支持多属性 + 加融合机制
- 对齐问题是根因: 即使文本更丰富，如果 512d 方向错误，detector 照样消费不了
- 两个改进正交，应先修对齐，再叠加层次化文本

### 5.3 为什么不用 Gated Fusion？

Residual/Gated Fusion (`t_i = normalize((1-σ(g))·ref_i + σ(g)·MLP(bio_i))`) 能让 detector 从 BiomedCLIP 平滑过渡到 BioMistral，但:

- 增加代码复杂度（新增 GatedFusionProjection 模块）
- Gate 可能坍缩到纯 BiomedCLIP 或纯 BioMistral
- 仅在 Bridge MLP 给出 Base > 32% 且 Novel 在 8~9.8% 时才值得尝试

## 6. 运行命令

```bash
# 1. 预对齐（已完成，可重跑验证）
python scripts/prealign_biomistral_mlp.py \
    --align_weight 0.2 \
    --output data/embeddings/prealigned_mlp_bridged.pth

# 2. 训练
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_biomistral_bridged.py 2 --amp

# 3. 评估
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_biomistral_bridged_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomistral_bridged/best_coco_bbox_mAP_epoch_*.pth 2

./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_biomistral_bridged_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomistral_bridged/best_coco_bbox_mAP_epoch_*.pth 2
```

---

*创建日期: 2026-04-12*
