# 迭代跨模态融合模块 (ICMF) 设计文档

> 日期：2026年1月
> 目标：提升 YOLO-World 的零样本检测能力

## 1. 问题分析

### 1.1 YOLO-World 现有问题

根据对 GLIP 和 YOLO-World 的对比分析（详见 `GLIP_VS_YOLOWORLD_ANALYSIS.md`），YOLO-World 在零样本检测（Novel mAP）上显著落后于 GLIP：

| 方法 | Base mAP | Novel mAP |
|------|----------|-----------|
| GLIP | 31.7% | **13.8%** |
| YOLO-World (最佳) | **34.2%** | 7.2% |

**核心原因**：图像→文本融合深度不足

| 特性 | GLIP | YOLO-World |
|------|------|------------|
| 图像→文本融合次数 | **30次** | 1次 |
| 融合粒度 | 全分辨率 | 27个池化特征 |
| 双向迭代 | 6层×5尺度 | 无迭代 |

### 1.2 问题根源

```
YOLO-World 的 ImagePoolingAttentionModule:
  - 每个尺度 3×3 池化 = 9 个特征
  - 3 个尺度共 27 个特征
  - 只做 1 次文本更新

结果:
  - 文本特征无法充分感知图像内容
  - Novel 类别的文本表示无法"借用"相似区域的信息
  - 零样本泛化能力弱
```

## 2. ICMF 设计方案

### 2.1 核心思想

**迭代跨模态融合 (Iterative Cross-Modal Fusion, ICMF)**：通过多次迭代的轻量级双向注意力，加深图像和文本特征的交互，同时保持计算效率。

```
设计原则:
1. 增加融合深度 - 从1次增加到3-6次迭代
2. 参数共享 - 所有迭代复用同一组参数，控制模型增量
3. 提升粒度 - 采样大小从 3×3 增加到 7×7
4. 双向更新 - 每次迭代同时更新图像和文本特征
```

### 2.2 架构设计

```
┌─────────────────────────────────────────────────────────────────┐
│                    ICMF 模块架构                                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   多尺度图像特征                    文本特征                       │
│   [P3, P4, P5]                    [B, num_classes, 512]        │
│        │                               │                        │
│        ▼                               │                        │
│   ┌─────────────┐                      │                        │
│   │ AdaptivePool │  (7×7 采样)         │                        │
│   └─────────────┘                      │                        │
│        │                               │                        │
│        ▼                               ▼                        │
│   ┌─────────────────────────────────────────┐                   │
│   │         迭代双向融合 (× num_iters)        │                   │
│   │  ┌───────────────────────────────────┐  │                   │
│   │  │  img_tokens ◄───────► txt_tokens  │  │                   │
│   │  │      │                    │       │  │                   │
│   │  │      └──── Cross-Attn ────┘       │  │                   │
│   │  │           (参数共享)              │  │                   │
│   │  └───────────────────────────────────┘  │                   │
│   └─────────────────────────────────────────┘                   │
│                          │                                      │
│                          ▼                                      │
│                   增强后的文本特征                                 │
│                   [B, num_classes, 512]                         │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 2.3 伪代码

```python
class IterativeCrossModalFusion:
    def __init__(self,
                 img_channels=512,      # 图像特征通道数
                 txt_channels=512,      # 文本特征通道数
                 embed_dim=256,         # 融合嵌入维度
                 num_heads=8,           # 注意力头数
                 num_iters=3,           # 迭代次数 (关键参数)
                 sample_size=7):        # 采样大小 (7×7=49, > 原来的27)

        # 图像特征采样器
        self.img_sampler = AdaptiveAvgPool2d((sample_size, sample_size))

        # 特征投影 (统一到 embed_dim)
        self.img_proj = Linear(img_channels, embed_dim)
        self.txt_proj = Linear(txt_channels, embed_dim)

        # 双向注意力 (参数共享)
        self.img_to_txt = CrossAttention(embed_dim)  # 图像查询文本
        self.txt_to_img = CrossAttention(embed_dim)  # 文本查询图像

        # 输出投影
        self.txt_out_proj = Linear(embed_dim, txt_channels)

        # LayerScale (稳定训练)
        self.gamma_img = Parameter(0.1 * ones(embed_dim))
        self.gamma_txt = Parameter(0.1 * ones(embed_dim))

    def forward(self, img_feats_list, txt_feats):
        # 1. 采样并拼接多尺度图像特征
        img_tokens = []
        for img_feat in img_feats_list:
            sampled = self.img_sampler(img_feat)  # [B, C, 7, 7]
            sampled = sampled.flatten(2).transpose(1, 2)  # [B, 49, C]
            img_tokens.append(sampled)
        img_tokens = concat(img_tokens, dim=1)  # [B, 3×49, C]

        # 2. 投影到统一维度
        img_tokens = self.img_proj(img_tokens)  # [B, 147, embed_dim]
        txt_tokens = self.txt_proj(txt_feats)   # [B, num_classes, embed_dim]

        # 3. 迭代双向融合 (核心创新)
        for i in range(self.num_iters):
            # 图像 → 文本: 让文本特征看到图像内容
            txt_delta = self.img_to_txt(
                query=txt_tokens,
                key_value=img_tokens
            )
            txt_tokens = txt_tokens + self.gamma_txt * txt_delta

            # 文本 → 图像: 让图像特征感知文本语义
            img_delta = self.txt_to_img(
                query=img_tokens,
                key_value=txt_tokens
            )
            img_tokens = img_tokens + self.gamma_img * img_delta

        # 4. 输出增强后的文本特征
        txt_feats_updated = self.txt_out_proj(txt_tokens)

        return txt_feats_updated
```

### 2.4 与原有方法对比

| 特性 | ImagePoolingAttention | ICMF |
|------|----------------------|------|
| 采样大小 | 3×3 = 9 | **7×7 = 49** |
| 总特征数 | 27 | **147** |
| 迭代次数 | 1 | **3-6** |
| 双向更新 | 否 | **是** |
| 参数量增加 | 基准 | ~10% |
| 计算量增加 | 基准 | ~50% (可接受) |

## 3. 实现细节

### 3.1 文件结构

```
yolo_world/models/
├── layers/
│   ├── __init__.py              # 添加导出
│   └── iterative_fusion.py      # ICMF 实现 (新增)
├── necks/
│   └── yolo_world_pafpn.py      # 添加 YOLOWorldICMFPAFPN
```

### 3.2 关键配置

```python
# configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_icmf.py

model = dict(
    neck=dict(
        type='YOLOWorldICMFPAFPN',
        icmf_cfg=dict(
            type='IterativeCrossModalFusion',
            num_iters=3,           # 迭代次数
            sample_size=7,         # 采样大小
            embed_dim=256,         # 融合维度
            num_heads=8,           # 注意力头数
            dropout=0.0,           # Dropout
            use_layer_scale=True,  # LayerScale
            init_scale=0.1,        # 初始缩放值
        )))
```

### 3.3 超参数建议

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| num_iters | 3 | 初始实验用3，效果好可增加到6 |
| sample_size | 7 | 7×7=49个特征，平衡精度和效率 |
| embed_dim | 256 | 与 neck 的 embed_channels 一致 |
| init_scale | 0.1 | LayerScale 初始值，稳定训练 |
| dropout | 0.0 | 小数据集不建议用 dropout |

## 4. 训练指南

### 4.1 训练命令

```bash
# 8 GPU 训练
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_icmf.py 8 --amp

# 单 GPU 调试
python tools/train.py --config configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_icmf.py --work-dir work_dirs/debug
```

### 4.2 评估命令

```bash
# Base 评估
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_icmf_base_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_icmf/epoch_X.pth 8

# Novel 评估 (零样本)
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_icmf_novel_eval.py \
    work_dirs/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_icmf/epoch_X.pth 8
```

### 4.3 显存估算

| 配置 | 显存 (单GPU) |
|------|-------------|
| 原始 DualPAFPN | ~8 GB |
| ICMF (num_iters=3) | ~9 GB |
| ICMF (num_iters=6) | ~10 GB |

如果显存不足：
1. 减小 `train_batch_size_per_gpu` (4 → 2)
2. 增加 `accumulative_counts` (4 → 8)
3. 使用 `--amp` 混合精度

## 5. 扩展方向

### 5.1 ICMFWithSeverity

结合医学严重程度先验：

```python
model = dict(
    neck=dict(
        icmf_cfg=dict(
            type='ICMFWithSeverity',
            severity_path='data/severity/tct_ngc_v3_severity.json',
            severity_weight=0.1,
            # ... 其他参数
        )))
```

### 5.2 可调参数实验

| 实验 | 参数变化 | 预期效果 |
|------|----------|----------|
| 增加迭代 | num_iters: 3→6 | Novel↑, 显存↑ |
| 增加采样 | sample_size: 7→11 | 精度↑, 计算↑ |
| 增加维度 | embed_dim: 256→512 | 容量↑, 可能过拟合 |

## 6. 相关文件

| 文件 | 说明 |
|------|------|
| `yolo_world/models/layers/iterative_fusion.py` | ICMF 核心实现 |
| `yolo_world/models/necks/yolo_world_pafpn.py` | YOLOWorldICMFPAFPN |
| `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_icmf.py` | 训练配置 |
| `configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_icmf_base_eval.py` | Base 评估配置 |
| `configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_icmf_novel_eval.py` | Novel 评估配置 |
| `docs/GLIP_VS_YOLOWORLD_ANALYSIS.md` | GLIP vs YOLO-World 分析 |
