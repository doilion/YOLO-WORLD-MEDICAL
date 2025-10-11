# Image-Conditioned Text Adapter for YOLO-World

## 概述

图像条件文本适配器（Image-Conditioned Text Adapter）是一个受 CoCoOp（Conditional Context Optimization）启发的轻量级模块，用于让 YOLO-World 的文本embedding随图像内容动态变化。

### 核心思想

**问题**：在标准的 YOLO-World 中，同一个类别的文本embedding是固定的，无论图像内容如何。例如，"normal cell" 这个类别在所有图像中都使用相同的文本表示。

**解决方案**：使用图像特征来动态调整文本表示。如果一个类别有多个描述（如 `["normal", "normal cell", "healthy cell"]`），我们使用图像全局特征来计算每个描述的注意力权重，然后加权聚合得到图像相关的类别embedding。

### 机制流程

```
输入图像 → YOLOv8 Backbone → [P3, P4, P5]
                                   ↓
                         P5 做全局平均池化 → 全局特征 [B, 512]
                                   ↓
类别描述 → CLIP编码 → [emb1, emb2, emb3]
                                   ↓
           全局特征 → MLP Adapter → 条件向量 [B, 512]
                                   ↓
        条件向量 · emb_i → 注意力分数 → Softmax → 权重 [w1, w2, w3]
                                   ↓
                     加权聚合: w1*emb1 + w2*emb2 + w3*emb3
                                   ↓
                        最终类别embedding（图像相关）
```

## 特性

- ✅ **轻量级**：仅增加 ~200K 参数（2层MLP）
- ✅ **即插即用**：兼容现有模型，可通过配置开关
- ✅ **灵活性**：支持任意数量的类别描述
- ✅ **训练高效**：只训练adapter，CLIP和YOLO主体完全冻结
- ✅ **几乎无推理开销**：额外计算可忽略

## 使用方法

### 1. 准备多描述文本文件

修改类别文本文件，为每个类别提供多个描述：

```json
[
  ["normal", "normal cell", "healthy cell"],
  ["ascus", "atypical squamous cells", "ASC-US"],
  ["cancer", "cancerous cell", "malignant cell"],
  ...
]
```

### 2. 配置文件

使用新的配置文件 `configs/ours_new/yolo_world_l_img_conditioned.py`：

```python
model = dict(
    type='YOLOWorldDetector',
    backbone=dict(
        type='MultiModalYOLOBackbone',
        text_model=dict(
            type='ImageConditionedCLIPLanguageBackbone',  # 关键
            model_name='openai/clip-vit-base-patch32',
            frozen_modules=['all'],  # 冻结CLIP
            img_channels=512,  # P5特征维度
            adapter_hidden_dim=256,  # MLP隐藏层
            adapter_dropout=0.1,
            temperature=0.07,  # Softmax温度系数
            enable_adapter=True,  # 启用adapter
        )),
    ...
)
```

### 3. 训练

```bash
# 单GPU训练
python tools/train.py configs/ours_new/yolo_world_l_img_conditioned.py

# 多GPU训练（推荐）
./tools/dist_train.sh configs/ours_new/yolo_world_l_img_conditioned.py 8

# 使用混合精度
./tools/dist_train.sh configs/ours_new/yolo_world_l_img_conditioned.py 8 --amp
```

### 4. 测试

```bash
python tools/test.py \
    configs/ours_new/yolo_world_l_img_conditioned.py \
    work_dirs/yolo_world_l_img_conditioned/latest.pth
```

## 消融实验

### 关闭 Adapter（对照组）

```python
text_model=dict(
    type='ImageConditionedCLIPLanguageBackbone',
    enable_adapter=False,  # 关闭adapter，使用简单平均
    ...
)
```

### 调整温度系数

```python
temperature=0.05  # 更sharp的权重分布（权重差异更大）
temperature=0.1   # 更smooth的权重分布（权重更平均）
```

### 使用多尺度特征

如果想使用P3/P4/P5的融合特征而不是只用P5：

```python
# TODO: 实现 MultiScaleImageConditionedCLIPLanguageBackbone
```

## 代码架构

### 主要组件

1. **ImageConditionedTextAdapter** (`yolo_world/models/layers/image_conditioned_adapter.py`)
   - 轻量级2层MLP
   - 输入：图像全局特征 [B, 512]
   - 输出：归一化条件向量 [B, 512]

2. **ImageConditionedCLIPLanguageBackbone** (`yolo_world/models/backbones/mm_backbone.py`)
   - 继承标准CLIP组件
   - 添加图像条件加权逻辑
   - 支持多描述动态聚合

3. **MultiModalYOLOBackbone** (修改)
   - 添加 `extract_global_feature()` 方法
   - forward 时自动检测是否使用图像条件

### 数据流

```python
# 训练时
img_feats = backbone.image_model(image)  # (P3, P4, P5)
global_feat = extract_global_feature(img_feats)  # [B, 512] from P5
txt_feats = backbone.text_model(text, img_global_feat=global_feat)

# 多描述文本
text = [
    [["normal", "healthy"], ["cancer", "malignant"]],  # batch 1
    [["normal", "healthy"], ["cancer", "malignant"]],  # batch 2
]

# 输出
txt_feats: [B, num_classes, 512]  # 每个类别的embedding随图像而异
```

## 性能预期

| 指标 | 预期变化 |
|------|---------|
| mAP | +1-3% |
| 参数量 | +200K (~0.1%) |
| 推理速度 | -1-2% (可忽略) |
| 显存占用 | 几乎不变 |

## 原理解释

### 为什么有效？

1. **上下文适应性**：不同图像中，同一类别的最佳描述可能不同
   - 例如："normal cell" 在背景干净时更合适，"healthy tissue" 在复杂背景时更合适
   
2. **描述互补性**：多个描述提供不同角度的语义信息
   - "cancer" (简短通用) vs "malignant tumor cell" (详细具体)
   
3. **动态选择**：图像特征自动选择最相关的描述

### 与CoCoOp的关系

- **CoCoOp**：使用可学习的context tokens + 图像条件
- **本方法**：使用现有的多个文本描述 + 图像条件加权
- **优势**：无需学习context，直接利用人类提供的多个描述

## 调试和可视化

### 查看注意力权重

可以在代码中添加打印查看权重分布：

```python
# 在 ImageConditionedCLIPLanguageBackbone.forward 中
weights = F.softmax(scores / self.temperature, dim=0)
print(f"Class {class_idx} weights: {weights}")
# 输出示例: tensor([0.6, 0.3, 0.1])  # 第一个描述权重最高
```

### 可视化不同图像的文本embedding

```python
# 提取特征
img1_txt_feat = model.extract_feat(img1, texts)[1]  # [1, num_classes, 512]
img2_txt_feat = model.extract_feat(img2, texts)[1]  # [1, num_classes, 512]

# 计算相似度
similarity = F.cosine_similarity(img1_txt_feat, img2_txt_feat, dim=-1)
print(f"Text embedding similarity: {similarity}")  # 应该 < 1.0
```

## 常见问题

### Q1: 如果某个类别只有一个描述怎么办？
A: 代码会自动处理，单描述类别会直接使用该描述，不进行加权。

### Q2: 可以在推理时关闭adapter吗？
A: 可以，设置 `enable_adapter=False` 或直接使用标准的 `HuggingCLIPLanguageBackbone`。

### Q3: 如何确定训练是否生效？
A: 
1. 检查日志中adapter参数是否有梯度更新
2. 观察validation mAP是否提升
3. 可视化不同图像的文本embedding，应该有差异

### Q4: 为什么只用P5而不是多尺度？
A: P5包含最高层的语义信息，足以捕获图像的全局上下文。多尺度融合会增加计算开销，但收益有限。

## 引用

如果这个方法对你的研究有帮助，请引用：

```bibtex
@article{zhou2022coop,
  title={Learning to Prompt for Vision-Language Models},
  author={Zhou, Kaiyang and Yang, Jingkang and Loy, Chen Change and Liu, Ziwei},
  journal={International Journal of Computer Vision},
  year={2022}
}

@article{zhou2022cocoop,
  title={Conditional Prompt Learning for Vision-Language Models},
  author={Zhou, Kaiyang and Yang, Jingkang and Loy, Chen Change and Liu, Ziwei},
  journal={CVPR},
  year={2022}
}
```

## 贡献者

- 实现：YOLO-World Medical Team
- 灵感来源：CoCoOp (Zhou et al., 2022)

## License

GPL-v3

---

**Happy Training! 🚀**

