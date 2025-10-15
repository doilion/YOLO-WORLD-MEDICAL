# Conch配置状态说明

## 配置验证状态

### ✅ 已验证配置

#### 1. `configs/ours/yolo_world_l_with_conch.py` - 动态Conch编码
**状态**: ✅ **已验证可用**

- 使用ConchLanguageBackbone动态编码文本
- Conch模型加载到GPU内存
- 训练命令已测试成功
- 环境: Python 3.9.13, PyTorch 2.0.1+cu117

**使用方法**:
```bash
conda activate yolo-world-py39
./tools/dist_train.sh configs/ours/yolo_world_l_with_conch.py 8 --amp
```

**显存占用**: ~8-10GB per GPU
**Batch Size**: 6

---

### ⚠️ 未验证配置

#### 2. `configs/ours/yolo_world_l_precomputed_conch.py` - 预计算Conch特征
**状态**: ⚠️ **未验证！仅为理论配置**

- 使用PrecomputedLanguageBackbone加载静态特征
- 完全不加载Conch模型到内存
- **尚未进行实际训练测试**
- 理论上可降低显存2-4GB

**使用方法** (需要先验证):
```bash
# 步骤1: 提取Conch特征
conda activate yolo-world-py39
python tools/extract_text_features.py \
    --text-path data/texts/24_classes_name.json \
    --output embeddings/conch_24_classes.pth \
    --encoder conch

# 步骤2: 使用预计算特征训练（需要验证）
./tools/dist_train.sh configs/ours/yolo_world_l_precomputed_conch.py 8 --amp
```

**理论显存占用**: ~6-8GB per GPU
**理论Batch Size**: 8

**验证待做事项**:
- [ ] 验证tools/extract_text_features.py是否支持conch编码器
- [ ] 验证PrecomputedLanguageBackbone是否正确加载Conch特征
- [ ] 验证训练能否正常进行
- [ ] 验证特征维度匹配（Conch输出512维）
- [ ] 对比动态编码和预计算特征的精度差异

---

## 推荐使用

### 当前推荐 ⭐
使用 **`yolo_world_l_with_conch.py`** (动态编码)
- ✅ 已完整验证
- ✅ 训练稳定可靠
- ✅ 文档完整

### 未来可选
如果显存严重不足，可以尝试验证 **`yolo_world_l_precomputed_conch.py`**
- ⚠️ 需要先进行完整测试
- ⚠️ 可能需要调整配置参数
- ⚠️ 建议先在小数据集上验证

---

## 配置对比

| 配置 | 验证状态 | Conch模型加载 | 显存占用 | 训练速度 | Batch Size | 推荐度 |
|------|---------|--------------|----------|----------|-----------|--------|
| 动态编码 | ✅ 已验证 | 加载到GPU | ~8-10GB | 基准 | 6 | ⭐⭐⭐⭐⭐ |
| 预计算特征 | ⚠️ 未验证 | 不加载 | ~6-8GB (理论) | +20-30% (理论) | 8 (理论) | ⚠️ 需验证 |

---

## 为什么预计算配置未验证？

1. **时间限制**: Conch集成刚完成，优先验证了核心功能（动态编码）
2. **依赖工具**: 需要验证extract_text_features.py是否支持Conch编码器
3. **特征兼容性**: 需要确认Conch特征格式与PrecomputedLanguageBackbone兼容
4. **精度验证**: 需要对比预计算特征是否会影响检测精度

---

## 验证计划

如果您想使用预计算Conch特征配置，建议按以下步骤验证：

### 步骤1: 验证特征提取工具
```bash
conda activate yolo-world-py39
python tools/extract_text_features.py --help
# 检查是否支持 --encoder conch
```

### 步骤2: 提取测试特征
```bash
python tools/extract_text_features.py \
    --text-path data/texts/24_classes_name.json \
    --output embeddings/test_conch_24_classes.pth \
    --encoder conch

# 检查特征文件
python -c "
import torch
features = torch.load('embeddings/test_conch_24_classes.pth')
print(f'特征形状: {features.shape}')
print(f'特征类型: {features.dtype}')
print(f'期望形状: (24, 512)')
"
```

### 步骤3: 小规模训练测试
```bash
# 修改配置使用少量epoch测试
# max_epochs = 1

./tools/dist_train.sh configs/ours/yolo_world_l_precomputed_conch.py 1 --amp

# 观察是否有错误
```

### 步骤4: 对比精度
```bash
# 与动态编码版本对比mAP
# 确保预计算特征不会显著降低精度
```

---

## 更新日志

**2025-10-15**: 
- 创建配置状态说明文档
- 标注yolo_world_l_with_conch.py为已验证
- 标注yolo_world_l_precomputed_conch.py为未验证
- 提供验证计划

---

**结论**: 
- ✅ 使用 `yolo_world_l_with_conch.py` 进行生产训练
- ⚠️ `yolo_world_l_precomputed_conch.py` 仅供实验和验证
- 📋 如需验证预计算配置，请遵循上述验证计划
