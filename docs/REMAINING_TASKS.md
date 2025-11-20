# 剩余实施任务详细规划

**当前进度**: ✅ 核心模块已完成 (SAVPE + Sparsemax)
**下一步**: 集成到现有架构

---

## 🎯 任务总览

| # | 任务 | 优先级 | 预计时间 | 状态 |
|---|------|--------|---------|------|
| 1 | 修改ImageConditionedCLIPLanguageBackbone | 🔥 高 | 2h | 🔄 进行中 |
| 2 | 修改MultiModalYOLOBackbone | 🔥 高 | 1h | ⏸ 待开始 |
| 3 | 创建Visual-Guided PAFPN | 🔶 中 | 2h | ⏸ 待开始 |
| 4 | 修改YOLOWorldDetector | 🔶 中 | 1h | ⏸ 待开始 |
| 5 | 创建配置文件 | 🔶 中 | 0.5h | ⏸ 待开始 |
| 6 | 注册模块到MODELS | 🔥 高 | 0.5h | ⏸ 待开始 |
| 7 | 单元测试 | 🔷 低 | 2h | ⏸ 待开始 |
| 8 | 端到端测试 | 🔷 低 | 4h | ⏸ 待开始 |

**总预计时间**: 13小时

---

## 📋 任务1: 修改ImageConditionedCLIPLanguageBackbone (进行中)

### 目标文件
`yolo_world/models/backbones/mm_backbone.py`

### 修改位置
`ImageConditionedCLIPLanguageBackbone` 类 (第187-445行)

### 需要添加的参数

```python
def __init__(self,
             ...,  # 原有参数
             aggregation_type: str = 'softmax',  # 🔥 新增
             aggregator_config: dict = None):    # 🔥 新增
```

**参数说明**:
- `aggregation_type`: 聚合类型
  - `'softmax'`: 原有方式 (默认，向后兼容)
  - `'sparsemax'`: Sparsemax稀疏聚合
  - `'entmax15'`: Entmax-1.5中度稀疏
- `aggregator_config`: 聚合器配置
  ```python
  {
      'embed_dim': 512,
      'temperature': 0.07,
      'use_projection': True
  }
  ```

### 修改步骤

#### Step 1.1: 修改__init__方法

**位置**: 第226-278行

**修改内容**:
```python
def __init__(self, ..., aggregation_type='softmax', aggregator_config=None):
    # ...原有代码...

    # 🔥 新增: 创建Sparsemax聚合器
    self.aggregation_type = aggregation_type

    if aggregation_type in ['sparsemax', 'entmax15']:
        if aggregator_config is None:
            aggregator_config = {
                'embed_dim': self.text_channels,
                'temperature': self.temperature,
                'use_projection': True
            }

        if aggregation_type == 'sparsemax':
            from yolo_world.models.layers.sparsemax_aggregator import SparsemaxTextAggregation
            self.aggregator = SparsemaxTextAggregation(**aggregator_config)
        elif aggregation_type == 'entmax15':
            from yolo_world.models.layers.sparsemax_aggregator import Entmax15TextAggregation
            self.aggregator = Entmax15TextAggregation(**aggregator_config)

        print(f"使用 {aggregation_type} 聚合器")
    else:
        self.aggregator = None
        print("使用标准 Softmax 聚合 (原有方式)")
```

#### Step 1.2: 修改forward方法 - 处理可变长度描述

**位置**: 第300-439行

**核心挑战**: JSON中每个类别描述数量不等 (1-6个)

**当前逻辑**:
```python
# Step 1: 收集所有描述
all_descriptions = []
desc_structure = []  # 记录每个class的描述数量

for batch_texts in text:
    for class_descs in batch_texts:
        if isinstance(class_descs, list):
            desc_structure.append(len(class_descs))
            all_descriptions.extend(class_descs)

# Step 2: CLIP编码
desc_embeds = self.model(**tokenized).text_embeds  # [B×24×N, 512] (N不等)

# Step 3: 根据desc_structure聚合
# 问题: N不等，无法直接reshape成 [B, 24, N, 512]
```

**新逻辑 (需要实现)**:
```python
# Step 1: 找出最大描述数
max_descs = max(desc_structure)  # 通常是6

# Step 2: Padding短描述列表
padded_descriptions = []
desc_masks = []  # 用于标记哪些是真实描述

idx = 0
for batch_idx in range(batch_size):
    for class_idx in range(num_classes):
        num_desc = desc_structure[batch_idx * num_classes + class_idx]

        # 获取当前class的所有描述
        class_descs = all_descriptions[idx:idx+num_desc]

        # Padding到max_descs
        pad_size = max_descs - num_desc
        padded_descs = class_descs + [''] * pad_size  # 用空字符串padding

        # 创建mask (1=真实, 0=padding)
        mask = [1.0] * num_desc + [0.0] * pad_size

        padded_descriptions.extend(padded_descs)
        desc_masks.extend(mask)

        idx += num_desc

# Step 3: CLIP编码 (包括padding的空字符串)
tokenized = self.tokenizer(
    text=padded_descriptions,  # [B×24×max_descs个字符串]
    ...
)
desc_embeds = self.model(**tokenized).text_embeds  # [B×24×max_descs, 512]
desc_embeds = desc_embeds / desc_embeds.norm(p=2, dim=-1, keepdim=True)

# Step 4: Reshape为3D结构
desc_embeds = desc_embeds.reshape(batch_size, num_classes, max_descs, 512)
# 例如: [2, 24, 6, 512]

# Step 5: 创建mask tensor
desc_mask = torch.tensor(desc_masks, device=desc_embeds.device)
desc_mask = desc_mask.reshape(batch_size, num_classes, max_descs)
# 例如: [2, 24, 6], 值为0或1

# Step 6: 使用Sparsemax聚合 (如果启用)
if img_global_feat is not None and self.aggregator is not None:
    # Sparsemax需要mask信息
    txt_feats, weights = self.aggregator(
        desc_embeds,      # [B, 24, 6, 512]
        img_global_feat,  # [B, 512]
        mask=desc_mask    # [B, 24, 6] 🔥 新增参数
    )
    # txt_feats: [B, 24, 512]
    # weights: [B, 24, 6]

    # 可选: 保存权重用于可视化
    if self.training:
        self.last_aggregation_weights = weights.detach()
        # 可以分析每个类别激活了哪些描述
else:
    # 回退: 使用mask加权平均
    # 只平均非padding的描述
    desc_mask_expanded = desc_mask.unsqueeze(-1)  # [B, 24, 6, 1]
    masked_embeds = desc_embeds * desc_mask_expanded
    txt_feats = masked_embeds.sum(dim=2) / desc_mask.sum(dim=2, keepdim=True)
    # txt_feats: [B, 24, 512]

# Step 7: 归一化
txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)

return txt_feats
```

#### Step 1.3: 修改Sparsemax聚合器支持mask

**位置**: `yolo_world/models/layers/sparsemax_aggregator.py`

**需要修改**: `SparsemaxTextAggregation.forward()` 方法

**添加mask参数**:
```python
def forward(self, text_embeds, visual_condition, mask=None):
    """
    Args:
        text_embeds: [B, num_classes, num_descs, D]
        visual_condition: [B, D]
        mask: [B, num_classes, num_descs] - 1=真实, 0=padding
    """
    # ...计算相似度...
    similarities = torch.einsum('bnkd,bnd->bnk', text_proj, visual_expanded)
    similarities = similarities / max(self.temperature, 1e-6)

    # 🔥 如果有mask，padding位置设为-inf
    if mask is not None:
        similarities = similarities.masked_fill(mask == 0, float('-inf'))

    # Sparsemax (padding位置权重自动为0)
    similarities_flat = similarities.reshape(B * num_classes, num_descs)
    weights_flat = sparsemax(similarities_flat, dim=-1)
    weights = weights_flat.reshape(B, num_classes, num_descs)

    # ...后续逻辑不变...
```

### 测试方法

```python
# 测试代码
import torch
from yolo_world.models.backbones.mm_backbone import ImageConditionedCLIPLanguageBackbone

# 创建模型
text_model = ImageConditionedCLIPLanguageBackbone(
    model_name='openai/clip-vit-base-patch32',
    frozen_modules=['all'],
    aggregation_type='sparsemax',  # 🔥 启用Sparsemax
    aggregator_config={
        'embed_dim': 512,
        'temperature': 0.07,
        'use_projection': True
    }
)

# 模拟输入 (2张图, 24类, 每类描述数量不等)
text = [
    [
        ["normal cell"],  # Class 0: 1个描述
        ["ascus desc1", "ascus desc2", "ascus desc3",
         "ascus desc4", "ascus desc5", "ascus desc6"],  # Class 1: 6个描述
        # ... 其他22个类
    ],
    [
        ["normal cell"],
        ["ascus desc1", "ascus desc2", "ascus desc3",
         "ascus desc4", "ascus desc5", "ascus desc6"],
        # ...
    ]
]

# 模拟visual_condition
img_global_feat = torch.randn(2, 512)

# Forward
txt_feats = text_model(text, img_global_feat=img_global_feat)

# 验证
assert txt_feats.shape == (2, 24, 512)
print("✅ 维度正确")

# 检查权重
if hasattr(text_model, 'last_aggregation_weights'):
    weights = text_model.last_aggregation_weights  # [2, 24, 6]

    # 分析Class 0 (只有1个描述)
    class0_weights = weights[0, 0]  # [6]
    print(f"Class 0权重: {class0_weights}")
    # 期望: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0] (只有第1个非padding)

    # 分析Class 1 (有6个描述)
    class1_weights = weights[0, 1]  # [6]
    print(f"Class 1权重: {class1_weights}")
    # 期望: 如 [0.5, 0.3, 0.0, 0.2, 0.0, 0.0] (部分激活)

    # 统计稀疏度
    zero_ratio = (weights < 1e-6).float().mean()
    print(f"零权重比例: {zero_ratio:.2%}")
    # 期望: 70-80%
```

### 潜在问题

**问题1**: 空字符串的CLIP编码可能不稳定

**解决方案**:
```python
# 方案A: 用特殊token替代空字符串
padded_descs = class_descs + ['[PAD]'] * pad_size

# 方案B: 用第一个描述重复填充
padded_descs = class_descs + [class_descs[0]] * pad_size

# 方案C: (推荐) 用类别名填充
padded_descs = class_descs + [class_name] * pad_size
```

**问题2**: Padding导致的显存增加

**分析**:
- 原有: B×24×N个描述 (N∈[1,6], 平均~4)
- 新方案: B×24×6个描述 (固定6)
- 显存增加: ~50%

**优化方案**:
```python
# 方案A: 动态batch (不padding，逐类别处理)
# 缺点: 慢，不支持并行

# 方案B: 分组batch (相同描述数的类别一起处理)
# 缺点: 复杂

# 方案C: (推荐) 接受50%显存增加，换取简洁性和并行性
```

---

## 📋 任务2: 修改MultiModalYOLOBackbone

### 目标文件
`yolo_world/models/backbones/mm_backbone.py`

### 修改位置
`MultiModalYOLOBackbone` 类 (第1305-1404行)

### 需要添加的参数

```python
def __init__(self,
             ...,  # 原有参数
             use_savpe: bool = False,     # 🔥 新增
             savpe_config: dict = None):  # 🔥 新增
```

**参数说明**:
- `use_savpe`: 是否使用SAVPE编码器
- `savpe_config`: SAVPE配置
  ```python
  {
      'in_channels': [256, 512, 512],
      'embed_dims': 512,
      'num_groups': 16
  }
  ```

### 修改步骤

#### Step 2.1: 修改__init__方法

**位置**: 第1318-1332行

```python
def __init__(self, ..., use_savpe=False, savpe_config=None):
    super().__init__(init_cfg)

    # ...原有代码...

    # 🔥 新增: 创建SAVPE编码器
    self.use_savpe = use_savpe
    if use_savpe:
        if savpe_config is None:
            # 默认配置: 适配YOLOv8-L
            savpe_config = {
                'in_channels': [256, 512, 512],  # P3, P4, P5
                'embed_dims': 512,
                'num_groups': 16
            }

        from yolo_world.models.layers.savpe_encoder import SAVPEEncoder
        self.savpe_encoder = SAVPEEncoder(**savpe_config)
        print(f"SAVPE编码器已启用: {savpe_config}")
    else:
        self.savpe_encoder = None
```

#### Step 2.2: 修改extract_global_feature方法

**位置**: 第1350-1367行

**当前代码**:
```python
def extract_global_feature(self, img_feats):
    """从多尺度特征提取全局特征"""
    # 对P5做全局平均池化
    p5 = img_feats[2]  # [B, 512, H/32, W/32]
    global_feat = F.adaptive_avg_pool2d(p5, 1).squeeze(-1).squeeze(-1)
    return global_feat
```

**新代码**:
```python
def extract_global_feature(self, img_feats):
    """
    从多尺度特征提取全局特征

    如果启用SAVPE，返回visual_condition + visual_guidance
    否则使用原有的全局平均池化
    """
    if self.use_savpe and self.savpe_encoder is not None:
        # 🔥 使用SAVPE提取
        visual_condition, visual_guidance = self.savpe_encoder(img_feats)
        return visual_condition, visual_guidance
    else:
        # 原有逻辑: GAP on P5
        p5 = img_feats[2]
        global_feat = F.adaptive_avg_pool2d(p5, 1).squeeze(-1).squeeze(-1)
        return global_feat, None  # 🔥 返回None作为visual_guidance
```

#### Step 2.3: 修改forward方法

**位置**: 第1369-1396行

**当前代码**:
```python
def forward(self, image, text):
    img_feats = self.image_model(image)  # (P3, P4, P5)

    if text is not None and self.with_text_model:
        if hasattr(self.text_model, 'adapter'):
            global_feat = self.extract_global_feature(img_feats)
            txt_feats = self.text_model(text, img_global_feat=global_feat)
        else:
            txt_feats = self.text_model(text)
        return img_feats, txt_feats
    else:
        return img_feats, None
```

**新代码**:
```python
def forward(self, image, text):
    """
    前向传播

    Returns:
        img_feats: (P3, P4, P5)
        txt_feats: [B, num_classes, 512]
        visual_guidance: [B, 512, H, W] or None  # 🔥 新增返回
    """
    # 1. 提取图像特征
    img_feats = self.image_model(image)  # (P3, P4, P5)

    # 2. 提取visual condition和guidance
    visual_guidance = None
    if text is not None and self.with_text_model:
        if hasattr(self.text_model, 'adapter') or self.use_savpe:
            # 使用SAVPE或原有adapter
            visual_condition, visual_guidance = self.extract_global_feature(img_feats)
            # visual_condition: [B, 512]
            # visual_guidance: [B, 512, H, W] or None

            txt_feats = self.text_model(text, img_global_feat=visual_condition)
        else:
            # 无adapter也无SAVPE
            txt_feats = self.text_model(text)

        return img_feats, txt_feats, visual_guidance  # 🔥 新增返回
    else:
        return img_feats, None, None
```

### 向后兼容性

**问题**: 现有代码期望返回2个值，新代码返回3个值

**解决方案**:
```python
# 方案A: 修改所有调用处 (推荐)
img_feats, txt_feats, visual_guidance = self.backbone(image, text)

# 方案B: 使用解包技巧
result = self.backbone(image, text)
if len(result) == 3:
    img_feats, txt_feats, visual_guidance = result
else:
    img_feats, txt_feats = result
    visual_guidance = None
```

### 测试方法

```python
# 测试代码
import torch
from yolo_world.models.backbones.mm_backbone import MultiModalYOLOBackbone

# 创建模型 (启用SAVPE)
backbone = MultiModalYOLOBackbone(
    image_model=dict(type='YOLOv8CSPDarknet', ...),
    text_model=dict(
        type='ImageConditionedCLIPLanguageBackbone',
        aggregation_type='sparsemax',
        ...
    ),
    use_savpe=True,  # 🔥 启用SAVPE
    savpe_config={
        'in_channels': [256, 512, 512],
        'embed_dims': 512,
        'num_groups': 16
    }
)

# 输入
image = torch.randn(2, 3, 640, 640)
text = [[["class1"], ["class2"], ...], ...]  # 24类

# Forward
img_feats, txt_feats, visual_guidance = backbone(image, text)

# 验证
assert len(img_feats) == 3  # P3, P4, P5
assert img_feats[0].shape == (2, 256, 80, 80)  # P3
assert img_feats[1].shape == (2, 512, 40, 40)  # P4
assert img_feats[2].shape == (2, 512, 20, 20)  # P5
assert txt_feats.shape == (2, 24, 512)
assert visual_guidance.shape == (2, 512, 80, 80)  # 🔥 新增输出

print("✅ MultiModalYOLOBackbone测试通过")
```

---

## 📋 任务3: 创建Visual-Guided PAFPN

### 目标文件
`yolo_world/models/necks/visual_guided_pafpn.py` (新建)

### 设计思路

在原有YOLOWorldPAFPN基础上，增加视觉引导功能：

```
原有流程: img_feats + txt_feats → Cross-Attention → 融合特征

新增流程:
  Step 1: img_feats + visual_guidance → 门控融合 → enhanced_img_feats
  Step 2: enhanced_img_feats + txt_feats → Cross-Attention → 最终特征
```

### 完整代码实现

```python
"""
Visual-Guided YOLO-World PAFPN

在原有文本-图像融合基础上，增加视觉引导机制。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.utils import ConfigType, OptMultiConfig
from mmyolo.registry import MODELS
from yolo_world.models.necks.yolo_world_pafpn import YOLOWorldPAFPN


class VisualGuidanceAdapter(nn.Module):
    """
    单尺度的视觉引导适配器

    使用门控机制融合visual_guidance到img_feat
    """

    def __init__(self, img_channels, guide_channels=512):
        super().__init__()

        # 变换guidance到img维度
        self.transform = nn.Sequential(
            nn.Conv2d(guide_channels, img_channels, 1, bias=False),
            nn.BatchNorm2d(img_channels),
            nn.SiLU(inplace=True)
        )

        # 门控网络 (类似SE-Net)
        self.gate = nn.Sequential(
            nn.Conv2d(img_channels + guide_channels, img_channels, 1, bias=False),
            nn.BatchNorm2d(img_channels),
            nn.Sigmoid()
        )

    def forward(self, img_feat, visual_guidance):
        """
        Args:
            img_feat: [B, C, H, W] - backbone特征
            visual_guidance: [B, 512, H, W] - SAVPE引导 (已插值到相同尺寸)

        Returns:
            enhanced: [B, C, H, W] - 增强后的特征
        """
        # 1. 变换guidance到img维度
        guidance_transformed = self.transform(visual_guidance)  # [B, C, H, W]

        # 2. 生成门控权重
        concat = torch.cat([img_feat, visual_guidance], dim=1)  # [B, C+512, H, W]
        gate = self.gate(concat)  # [B, C, H, W], 值在[0,1]

        # 3. 门控融合
        enhanced = img_feat + gate * guidance_transformed

        return enhanced


@MODELS.register_module()
class VisualGuidedYOLOWorldPAFPN(YOLOWorldPAFPN):
    """
    增强版YOLO-World PAFPN

    在原有文本-图像融合基础上，增加视觉引导：
    1. visual_guidance通过门控机制增强backbone特征
    2. 增强后的特征再进行文本-图像Cross-Attention

    Args:
        use_visual_guidance (bool): 是否启用视觉引导，默认True
        guide_channels (int): visual_guidance的通道数，默认512
        其他参数与YOLOWorldPAFPN相同

    Example:
        >>> neck = VisualGuidedYOLOWorldPAFPN(
        ...     in_channels=[256, 512, 512],
        ...     out_channels=[256, 512, 512],
        ...     guide_channels=512,
        ...     use_visual_guidance=True,
        ...     ...
        ... )
        >>> img_feats = (P3, P4, P5)
        >>> txt_feats = torch.randn(2, 24, 512)
        >>> visual_guidance = torch.randn(2, 512, 80, 80)
        >>> output = neck(img_feats, txt_feats, visual_guidance)
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 guide_channels: int = 512,
                 use_visual_guidance: bool = True,
                 **kwargs):

        # 调用父类初始化 (YOLOWorldPAFPN)
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            **kwargs
        )

        self.use_visual_guidance = use_visual_guidance
        self.guide_channels = guide_channels

        # 为每个尺度创建视觉引导适配器
        if use_visual_guidance:
            self.visual_adapters = nn.ModuleList([
                VisualGuidanceAdapter(
                    img_channels=out_channels[i],
                    guide_channels=guide_channels
                ) for i in range(len(in_channels))  # 通常是3个 (P3, P4, P5)
            ])
            print(f"Visual-Guided PAFPN已启用, guide_channels={guide_channels}")
        else:
            self.visual_adapters = None
            print("Visual-Guided PAFPN未启用 (回退到标准YOLOWorldPAFPN)")

    def forward(self, img_feats, txt_feats=None, visual_guidance=None):
        """
        前向传播

        Args:
            img_feats (tuple): (P3, P4, P5) backbone多尺度特征
            txt_feats (Tensor): [B, num_classes, 512] 文本特征
            visual_guidance (Tensor): [B, 512, H, W] SAVPE生成的空间引导

        Returns:
            tuple: 3个尺度的融合后特征 (P3_out, P4_out, P5_out)
        """
        # Step 1: 如果有visual_guidance，先增强img_feats
        if visual_guidance is not None and self.use_visual_guidance:
            enhanced_feats = []

            for i, feat in enumerate(img_feats):
                # 将visual_guidance插值到当前尺度
                guidance_resized = F.interpolate(
                    visual_guidance,
                    size=feat.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                )

                # 门控融合
                enhanced = self.visual_adapters[i](feat, guidance_resized)
                enhanced_feats.append(enhanced)

            # 使用增强后的特征
            img_feats = tuple(enhanced_feats)

        # Step 2: 调用父类的forward (原有的文本-图像Cross-Attention)
        output = super().forward(img_feats, txt_feats)

        return output
```

### 注册到MODELS

**位置**: `yolo_world/models/necks/__init__.py`

```python
from .yolo_world_pafpn import YOLOWorldPAFPN, YOLOWorldDualPAFPN
from .visual_guided_pafpn import VisualGuidedYOLOWorldPAFPN  # 🔥 新增

__all__ = ['YOLOWorldPAFPN', 'YOLOWorldDualPAFPN', 'VisualGuidedYOLOWorldPAFPN']
```

### 测试方法

```python
# 测试代码
import torch
from yolo_world.models.necks.visual_guided_pafpn import VisualGuidedYOLOWorldPAFPN

# 创建neck
neck = VisualGuidedYOLOWorldPAFPN(
    in_channels=[256, 512, 512],
    out_channels=[256, 512, 512],
    guide_channels=512,
    embed_channels=[128, 256, 256],
    num_heads=[4, 8, 8],
    use_visual_guidance=True
)

# 输入
P3 = torch.randn(2, 256, 80, 80)
P4 = torch.randn(2, 512, 40, 40)
P5 = torch.randn(2, 512, 20, 20)
img_feats = (P3, P4, P5)

txt_feats = torch.randn(2, 24, 512)
visual_guidance = torch.randn(2, 512, 80, 80)

# Forward
output = neck(img_feats, txt_feats, visual_guidance)

# 验证
assert len(output) == 3
assert output[0].shape == (2, 256, 80, 80)
assert output[1].shape == (2, 512, 40, 40)
assert output[2].shape == (2, 512, 20, 20)

print("✅ Visual-Guided PAFPN测试通过")
```

---

## 📋 任务4: 修改YOLOWorldDetector

### 目标文件
`yolo_world/models/detectors/yolo_world.py`

### 修改位置
`YOLOWorldDetector` 类的 `extract_feat` 方法

### 修改内容

**位置**: 找到 `extract_feat` 方法 (通常在100-150行左右)

**当前代码**:
```python
def extract_feat(self, img):
    """提取特征"""
    # 获取文本
    text = self._get_text()

    # Backbone
    img_feats, txt_feats = self.backbone(img, text)

    # Neck
    neck_feats = self.neck(img_feats, txt_feats)

    return neck_feats
```

**新代码**:
```python
def extract_feat(self, img):
    """
    提取特征

    支持visual_guidance传递到neck
    """
    # 获取文本
    text = self._get_text()

    # Backbone (可能返回2个或3个值，取决于是否启用SAVPE)
    backbone_output = self.backbone(img, text)

    if len(backbone_output) == 3:
        # 新版本: (img_feats, txt_feats, visual_guidance)
        img_feats, txt_feats, visual_guidance = backbone_output
    else:
        # 旧版本: (img_feats, txt_feats)
        img_feats, txt_feats = backbone_output
        visual_guidance = None

    # Neck (传入visual_guidance)
    if visual_guidance is not None:
        neck_feats = self.neck(img_feats, txt_feats, visual_guidance)
    else:
        neck_feats = self.neck(img_feats, txt_feats)

    return neck_feats
```

### 测试方法

由于Detector是完整模型，测试需要完整配置。在配置文件中测试即可。

---

## 📋 任务5: 创建配置文件

### 目标文件
`configs/ours/yolo_world_l_with_savpe_sparsemax.py` (新建)

### 完整配置

```python
_base_ = './yolo_world_l.py'

# 模型配置
model = dict(
    type='YOLOWorldDetector',

    # ========== Backbone配置 ==========
    backbone=dict(
        type='MultiModalYOLOBackbone',

        # 图像模型 (保持不变)
        image_model=dict(
            type='YOLOv8CSPDarknet',
            arch='P5',
            last_stage_out_channels=512,
            deepen_factor=1.0,
            widen_factor=1.0,
            norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
            act_cfg=dict(type='SiLU', inplace=True)
        ),

        # 文本模型 (启用Sparsemax)
        text_model=dict(
            type='ImageConditionedCLIPLanguageBackbone',
            model_name='openai/clip-vit-base-patch32',
            frozen_modules=['all'],
            dropout=0.0,

            # 🔥 新增: Sparsemax配置
            aggregation_type='sparsemax',  # 'softmax' | 'sparsemax' | 'entmax15'
            aggregator_config=dict(
                embed_dim=512,
                temperature=0.07,  # 初始值，可调节
                use_projection=True
            ),

            # 原有adapter配置
            img_channels=512,
            adapter_hidden_dim=256,
            adapter_dropout=0.1,
            temperature=0.07,
            enable_adapter=True,
            warmup_steps=1000,
            use_layer_norm=True,
            use_residual=True
        ),

        # 🔥 新增: SAVPE配置
        use_savpe=True,
        savpe_config=dict(
            in_channels=[256, 512, 512],  # P3, P4, P5通道数
            embed_dims=512,
            num_groups=16,  # 可调节: 8, 16, 32
            output_stride=8
        ),

        frozen_stages=-1,
        with_text_model=True
    ),

    # ========== Neck配置 ==========
    neck=dict(
        type='VisualGuidedYOLOWorldPAFPN',  # 🔥 新的neck类型

        # 基础PAFPN配置 (与yolo_world_l.py相同)
        in_channels=[256, 512, 512],
        out_channels=[256, 512, 512],
        deepen_factor=1.0,
        widen_factor=1.0,
        num_csp_blocks=3,
        freeze_all=False,

        # 文本-图像融合配置
        guide_channels=512,
        embed_channels=[128, 256, 256],
        num_heads=[4, 8, 8],

        # 🔥 新增: 视觉引导配置
        use_visual_guidance=True,  # 启用visual guidance

        block_cfg=dict(type='CSPLayerWithTwoConv'),
        norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
        act_cfg=dict(type='SiLU', inplace=True)
    ),

    # ========== Head配置 (保持不变) ==========
    bbox_head=dict(
        type='YOLOWorldHead',
        head_module=dict(
            type='YOLOWorldHeadModule',
            embed_dims=512,
            num_classes=24,  # 24种医学细胞
            in_channels=[256, 512, 512],
            widen_factor=1.0,
            # ...其他参数与yolo_world_l.py相同...
        ),
        # ...其他参数...
    )
)

# ========== 数据配置 (保持不变) ==========
data_root = 'data/'
dataset_type = 'MultiModalDataset'

train_pipeline = [
    # ...与yolo_world_l.py相同...
]

# ========== 训练配置 ==========
train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=30,  # 🔥 可能需要更多epoch (原来100)
    val_interval=5,
    dynamic_intervals=[(280, 1)]
)

# 学习率调度
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.001,
        by_epoch=False,
        begin=0,
        end=1000),  # warmup
    dict(
        type='CosineAnnealingLR',
        eta_min=0.0002,
        begin=1,
        T_max=30,  # 与max_epochs一致
        end=30,
        by_epoch=True,
        convert_to_iter_based=True)
]

# 优化器配置
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=0.002,  # 基础学习率
        weight_decay=0.025,
        betas=(0.9, 0.999)
    ),
    paramwise_cfg=dict(
        custom_keys={
            'backbone.image_model': dict(lr_mult=0.1),  # backbone学习率×0.1
            'backbone.text_model': dict(lr_mult=1.0),
            'backbone.savpe_encoder': dict(lr_mult=1.0),  # 🔥 SAVPE学习率
            'neck.visual_adapters': dict(lr_mult=1.0),  # 🔥 Visual adapter学习率
        },
        norm_decay_mult=0.0,
        bias_decay_mult=0.0
    )
)

# ========== 运行配置 ==========
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=5,
        save_best='auto'
    ),
    logger=dict(type='LoggerHook', interval=50)
)

# 🔥 实验标签 (用于区分实验)
exp_name = 'yolo_world_l_savpe_sparsemax'
work_dir = f'./work_dirs/{exp_name}'

# ========== 评估配置 ==========
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'coco/annotations/instances_val2017.json',
    metric=['bbox'],
    format_only=False
)

test_evaluator = val_evaluator

# ========== 可视化配置 (用于调试) ==========
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer'
)

# ========== 消融实验配置 ==========
# 可以通过修改这些参数进行消融实验:
# 1. 只测试Sparsemax: use_savpe=False, aggregation_type='sparsemax'
# 2. 只测试SAVPE: use_savpe=True, aggregation_type='softmax'
# 3. 完整pipeline: use_savpe=True, aggregation_type='sparsemax'
```

### 使用方法

```bash
# 训练
./tools/dist_train.sh \
    configs/ours/yolo_world_l_with_savpe_sparsemax.py \
    8 \
    --amp

# 测试
python tools/test.py \
    configs/ours/yolo_world_l_with_savpe_sparsemax.py \
    work_dirs/yolo_world_l_savpe_sparsemax/best.pth \
    --eval bbox

# 可视化权重 (如果实现了可视化工具)
python tools/visualize_sparse_weights.py \
    --config configs/ours/yolo_world_l_with_savpe_sparsemax.py \
    --checkpoint work_dirs/yolo_world_l_savpe_sparsemax/best.pth
```

---

## 📋 任务6: 注册模块到MODELS

### 需要修改的文件

#### 6.1 `yolo_world/models/layers/__init__.py`

```python
from .image_conditioned_adapter import (
    ImageConditionedTextAdapter,
    MultiScaleImageConditionedAdapter
)
from .savpe_encoder import SAVPEEncoder  # 🔥 新增
from .sparsemax_aggregator import (     # 🔥 新增
    SparsemaxTextAggregation,
    Entmax15TextAggregation,
    SoftmaxTextAggregation
)

__all__ = [
    'ImageConditionedTextAdapter',
    'MultiScaleImageConditionedAdapter',
    'SAVPEEncoder',
    'SparsemaxTextAggregation',
    'Entmax15TextAggregation',
    'SoftmaxTextAggregation'
]
```

#### 6.2 `yolo_world/models/necks/__init__.py`

```python
from .yolo_world_pafpn import YOLOWorldPAFPN, YOLOWorldDualPAFPN
from .visual_guided_pafpn import VisualGuidedYOLOWorldPAFPN  # 🔥 新增

__all__ = [
    'YOLOWorldPAFPN',
    'YOLOWorldDualPAFPN',
    'VisualGuidedYOLOWorldPAFPN'
]
```

---

## 📋 任务7: 单元测试

### 测试文件结构

创建 `tests/test_savpe_sparsemax/` 目录:
```
tests/test_savpe_sparsemax/
├── __init__.py
├── test_savpe_encoder.py
├── test_sparsemax_aggregator.py
├── test_visual_guided_pafpn.py
└── test_integration.py
```

### 7.1 test_savpe_encoder.py

```python
import pytest
import torch
from yolo_world.models.layers.savpe_encoder import SAVPEEncoder


def test_savpe_basic():
    """测试SAVPE基础功能"""
    encoder = SAVPEEncoder(
        in_channels=[256, 512, 512],
        embed_dims=512,
        num_groups=16
    )

    P3 = torch.randn(2, 256, 80, 80)
    P4 = torch.randn(2, 512, 40, 40)
    P5 = torch.randn(2, 512, 20, 20)
    img_feats = (P3, P4, P5)

    visual_condition, visual_guidance = encoder(img_feats)

    assert visual_condition.shape == (2, 512)
    assert visual_guidance.shape == (2, 512, 80, 80)

    # 检查归一化
    norms = torch.norm(visual_condition, p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_savpe_different_groups():
    """测试不同分组数"""
    for num_groups in [8, 16, 32]:
        encoder = SAVPEEncoder(
            in_channels=[256, 512, 512],
            embed_dims=512,
            num_groups=num_groups
        )

        P3 = torch.randn(1, 256, 80, 80)
        P4 = torch.randn(1, 512, 40, 40)
        P5 = torch.randn(1, 512, 20, 20)

        visual_condition, visual_guidance = encoder((P3, P4, P5))

        assert visual_condition.shape == (1, 512)
        assert visual_guidance.shape == (1, 512, 80, 80)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
```

### 7.2 test_sparsemax_aggregator.py

```python
import pytest
import torch
from yolo_world.models.layers.sparsemax_aggregator import (
    SparsemaxTextAggregation,
    Entmax15TextAggregation,
    SoftmaxTextAggregation
)


def test_sparsemax_basic():
    """测试Sparsemax基础功能"""
    aggregator = SparsemaxTextAggregation(embed_dim=512, temperature=0.07)

    text_embeds = torch.randn(2, 24, 6, 512)
    visual_condition = torch.randn(2, 512)

    aggregated, weights = aggregator(text_embeds, visual_condition)

    assert aggregated.shape == (2, 24, 512)
    assert weights.shape == (2, 24, 6)

    # 检查权重和为1
    weights_sum = weights.sum(dim=-1)
    assert torch.allclose(weights_sum, torch.ones_like(weights_sum), atol=1e-5)


def test_sparsemax_sparsity():
    """测试Sparsemax稀疏性"""
    aggregator = SparsemaxTextAggregation(embed_dim=512, temperature=0.07)

    text_embeds = torch.randn(4, 24, 6, 512)
    visual_condition = torch.randn(4, 512)

    _, weights = aggregator(text_embeds, visual_condition)

    # 统计稀疏度
    stats = aggregator.get_sparsity_stats(weights)

    print(f"零权重比例: {stats['zero_ratio']:.2%}")
    print(f"平均激活描述数: {stats['active_descs_avg']:.2f}")
    print(f"平均熵: {stats['entropy_avg']:.3f}")

    # 期望70-80%的权重为0
    assert stats['zero_ratio'] > 0.5, "Sparsemax应该产生稀疏权重"


def test_sparsemax_with_mask():
    """测试带mask的Sparsemax"""
    aggregator = SparsemaxTextAggregation(embed_dim=512, temperature=0.07)

    text_embeds = torch.randn(2, 24, 6, 512)
    visual_condition = torch.randn(2, 512)

    # 创建mask (模拟padding)
    mask = torch.ones(2, 24, 6)
    mask[0, 0, 1:] = 0  # Class 0只有1个描述
    mask[1, 5, 4:] = 0  # Class 5有4个描述

    aggregated, weights = aggregator(text_embeds, visual_condition, mask=mask)

    # 检查padding位置权重为0
    assert torch.allclose(weights[0, 0, 1:], torch.zeros(5), atol=1e-6)
    assert torch.allclose(weights[1, 5, 4:], torch.zeros(2), atol=1e-6)

    # 检查非padding位置权重和为1
    assert torch.allclose(weights[0, 0, 0:1].sum(), torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(weights[1, 5, 0:4].sum(), torch.tensor(1.0), atol=1e-5)


def test_aggregator_comparison():
    """对比3种聚合器"""
    text_embeds = torch.randn(2, 24, 6, 512)
    visual_condition = torch.randn(2, 512)

    results = {}
    for name, AggClass in [
        ('Softmax', SoftmaxTextAggregation),
        ('Entmax15', Entmax15TextAggregation),
        ('Sparsemax', SparsemaxTextAggregation)
    ]:
        agg = AggClass(embed_dim=512, temperature=0.07)
        _, weights = agg(text_embeds, visual_condition)
        stats = agg.get_sparsity_stats(weights)
        results[name] = stats

    print("\n对比结果:")
    for name, stats in results.items():
        print(f"{name:12s} - 零权重比例: {stats['zero_ratio']:.2%}, "
              f"激活描述数: {stats['active_descs_avg']:.2f}, "
              f"熵: {stats['entropy_avg']:.3f}")

    # Sparsemax应该最稀疏
    assert results['Sparsemax']['zero_ratio'] > results['Entmax15']['zero_ratio']
    assert results['Entmax15']['zero_ratio'] > results['Softmax']['zero_ratio']


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
```

---

## 📋 任务8: 端到端测试

### 测试脚本

创建 `tests/test_end_to_end.py`:

```python
"""
端到端测试: 完整的forward流程
"""

import torch
from mmengine.config import Config
from mmdet.registry import MODELS


def test_end_to_end():
    """测试完整模型forward"""

    # 加载配置
    cfg = Config.fromfile('configs/ours/yolo_world_l_with_savpe_sparsemax.py')

    # 构建模型
    model = MODELS.build(cfg.model)
    model.eval()

    # 准备输入
    img = torch.randn(2, 3, 640, 640)

    # Forward
    with torch.no_grad():
        # Detector的forward需要data_samples等参数
        # 这里只测试extract_feat
        feats = model.extract_feat(img)

    # 验证输出
    assert len(feats) == 3  # P3, P4, P5
    print("✅ 端到端测试通过")


if __name__ == '__main__':
    test_end_to_end()
```

---

## ⚠️ 实施注意事项

### 关键检查点

1. **依赖安装**: `pip install entmax`
2. **维度匹配**: 每一步都检查tensor shape
3. **向后兼容**: 确保不破坏现有功能
4. **Git提交**: 每完成一个任务就提交一次
5. **测试驱动**: 先写测试，再改代码

### 常见错误

1. **维度不匹配**: 仔细检查reshape操作
2. **mask处理**: padding位置必须mask掉
3. **模块注册**: 新模块必须注册到MODELS
4. **配置错误**: type名称必须与注册名一致

---

## 📈 进度追踪

| 任务 | 预计 | 实际 | 状态 |
|------|------|------|------|
| Task 1 | 2h | - | 🔄 |
| Task 2 | 1h | - | ⏸ |
| Task 3 | 2h | - | ⏸ |
| Task 4 | 1h | - | ⏸ |
| Task 5 | 0.5h | - | ⏸ |
| Task 6 | 0.5h | - | ⏸ |
| Task 7 | 2h | - | ⏸ |
| Task 8 | 4h | - | ⏸ |

---

_本文档将持续更新。每完成一个任务，更新对应状态。_
