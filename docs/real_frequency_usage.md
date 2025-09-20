# 使用真实类别频率统计指南

## 🎯 为什么需要真实频率？

目前损失函数中的类别频率是**估算值**：
- `normal: 15000` - 估算的
- `hsil_scc_omn: 300` - 估算的
- `respiratory tract-adenocarcinoma: 60` - 估算的

使用真实频率可以：
1. **更准确的权重计算** - 基于实际数据分布
2. **更好的性能** - 权重与真实不平衡程度匹配
3. **自适应不同数据集** - 无需手动调整

## 📊 步骤1: 计算真实频率

```bash
# 计算训练集的类别频率
python tools/calculate_class_frequency.py \
    --ann-file /root/datasets/all_5/train.json \
    --output data/class_frequency.json \
    --generate-config
```

输出示例：
```
📈 数据集统计:
  总实例数: 45,623
  类别数: 24
  最大频率: 18,234 (normal)
  最小频率: 42 (respiratory tract-adenocarcinoma)
  不平衡比例: 434.1:1

📊 类别分布:
  头部类别 (>10%): 3 个
  中等类别 (1%-10%): 12 个
  长尾类别 (<1%): 9 个

⚠️ 恶性肿瘤类别统计:
  hsil_scc_omn: 187 (1.03%)
  agc_adenocarcinoma_em: 156 (0.86%)
  respiratory tract-adenocarcinoma: 42 (0.23%)
```

## 📝 步骤2: 使用真实频率

### 方法1: 修改配置文件（推荐）

```python
# configs/ours/yolo_world_l_long_tail_loss.py
loss_cls=dict(
    type='MedicalLongTailLoss',
    # ... 其他参数
    use_class_freq=True,  # 启用频率加权
    freq_file='data/class_frequency.json'  # 指定频率文件
)
```

### 方法2: 创建专门的配置

```python
# configs/ours/yolo_world_l_long_tail_real_freq.py
_base_ = './yolo_world_l_long_tail_loss.py'

# 覆盖损失函数配置
model = dict(
    bbox_head=dict(
        loss_cls=dict(
            freq_file='data/class_frequency.json'  # 使用真实频率
        )
    )
)
```

### 方法3: 不使用频率加权（对比实验）

```python
loss_cls=dict(
    type='MedicalLongTailLoss',
    use_class_freq=False,  # 关闭频率加权
    # 只使用Focal Loss，不使用CB权重
)
```

## 🔬 步骤3: 对比实验

建议运行三组实验对比效果：

```bash
# 1. 基线 - 原始CrossEntropyLoss
./tools/dist_train.sh configs/ours/yolo_world_l.py 8 --amp

# 2. 长尾损失 - 估算频率
./tools/dist_train.sh configs/ours/yolo_world_l_long_tail_loss.py 8 --amp

# 3. 长尾损失 - 真实频率
# 先修改freq_file路径，然后：
./tools/dist_train.sh configs/ours/yolo_world_l_long_tail_loss.py 8 --amp
```

## 📈 步骤4: 分析效果

```bash
# 生成对比报告
python tools/compare_results.py \
    --baseline work_dirs/yolo_world_l/best.pth \
    --estimated work_dirs/yolo_world_l_long_tail_loss/best.pth \
    --real_freq work_dirs/yolo_world_l_real_freq/best.pth \
    --output comparison_report.html
```

## 🎯 预期差异

| 配置 | 优势 | 劣势 |
|------|------|------|
| **估算频率** | 无需统计，开箱即用 | 可能与实际不符 |
| **真实频率** | 权重精确，性能最优 | 需要预先统计 |
| **无频率加权** | 训练稳定 | 长尾类别性能差 |

## ⚠️ 注意事项

1. **频率文件格式**
```json
{
  "normal": 18234,
  "ascus": 9876,
  "hsil_scc_omn": 187,
  ...
}
```

2. **频率更新时机**
- 数据集更新后重新计算
- 每次重新划分训练集后更新
- 增量训练时考虑累积频率

3. **参数调整建议**
- 严重不平衡(>100:1): `beta=0.9999`
- 中等不平衡(10-100:1): `beta=0.999`
- 轻微不平衡(<10:1): `beta=0.99`

## 🚀 快速开始

```bash
# 一键计算频率并训练
bash scripts/train_with_real_freq.sh
```

脚本内容：
```bash
#!/bin/bash
# scripts/train_with_real_freq.sh

# 1. 计算频率
python tools/calculate_class_frequency.py \
    --ann-file /root/datasets/all_5/train.json \
    --output data/class_frequency.json

# 2. 更新配置
sed -i "s|freq_file=None|freq_file='data/class_frequency.json'|g" \
    configs/ours/yolo_world_l_long_tail_loss.py

# 3. 开始训练
./tools/dist_train.sh configs/ours/yolo_world_l_long_tail_loss.py 8 --amp
```

## 📊 监控指标

训练时重点关注：
```python
# 长尾类别的指标
tail_classes = ['hsil_scc_omn', 'respiratory tract-adenocarcinoma', ...]

# 监控项
1. Per-class AP趋势
2. 长尾类别Recall提升
3. 头部类别AP是否下降
4. Loss收敛速度
```

---

**总结**: 使用真实频率统计能显著提升长尾损失函数的效果，建议在正式训练前先统计真实分布！