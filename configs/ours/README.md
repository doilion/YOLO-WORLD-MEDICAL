# YOLO-World 自定义配置文件说明

本目录包含了用于YOLO-World模型训练和评估的自定义配置文件，主要针对医学细胞检测任务进行了优化。

## 数据集信息

- **类别数量**: 13个医学细胞类别
- **学习率**: 3e-4
- **批次大小**: 每GPU 3个样本
- **训练轮数**: 50轮
- **预训练权重**: yolo_world_l_clip_base_dual_vlpan_2e-3adamw_32xb16_100e_o365_goldg_train_pretrained-0e566235.pth

### 检测类别

1. `normal` - 正常细胞
2. `ascus` - 鳞状上皮细胞意义不明
3. `asch` - 高级别鳞状上皮内病变
4. `lsil` - 低级别鳞状上皮内病变
5. `hsil_scc_omn` - 高级别鳞状上皮内病变/鳞状细胞癌
6. `dysbacteriosis_herpes_act` - 菌群失调/疱疹病毒感染
7. `ec` - 内膜细胞
8. `Serous effusion-Diseased cells` - 浆液性积液-病变细胞
9. `Serous effusion-Ovarian cancer` - 浆液性积液-卵巢癌
10. `Thyroid gland-Suspicious for Malignancy` - 甲状腺-可疑恶性
11. `Thyroid gland-Malignant tumour` - 甲状腺-恶性肿瘤
12. `Urine-SHGUC` - 尿液-高级别尿路上皮癌
13. `respiratory tract-Diseased cells` - 呼吸道-病变细胞

## 配置文件详解

### 1. `yolo_world_l.py` - 基础配置

**用途**: 标准YOLO-World模型的基础配置文件，用于训练baseline模型。

**特点**:
- 使用原始YOLO-World架构
- 训练学习率: 3e-4
- 适用于对比实验的基准模型

**使用方法**:
```bash
# 训练
./tools/dist_train.sh configs/ours/yolo_world_l.py 8 --amp

# 测试
./tools/dist_test.sh configs/ours/yolo_world_l.py <checkpoint_path> 8
```

### 2. `yolo_world_l_with_tbs_mean.py` - TBS知识库均值嵌入

**用途**: 通过增加TBS知识库的均值嵌入方式进行消融实验。

**特点**:
- 集成TBS知识库
- 使用均值嵌入方式融合外部知识
- 需要修改 `mmbackbone.py` 文件中的模型forward函数

**注意事项**:
- 使用前需要确保TBS知识库已正确配置
- 需要修改骨干网络的forward函数以支持知识库融合

### 3. `yolo_world_l_with_adapter.py` - Adapter适配器版本

**用途**: 通过增加adapter适配器的方式，移除TBS知识库的版本。

**特点**:
- 使用adapter架构进行模型适配
- 移除了TBS知识库依赖
- 保持与基础版本相同的类别定义

**优势**:
- 更灵活的模型适配方式
- 减少外部知识库依赖
- 便于模型部署和迁移

### 4. `yolo_world_l_with_tbs_mean_adapter.py` - TBS+Adapter组合版本

**用途**: 结合TBS知识库均值嵌入和adapter适配器的组合方案。

**特点**:
- 同时使用TBS知识库和adapter架构
- 充分利用外部知识和模型适配能力
- 适用于复杂场景的消融实验

### 5. `yolo_world_l_with_tbs_weight.py` - TBS权重版本

**用途**: 使用TBS知识库的加权方式进行特征融合。

**特点**:
- 采用加权平均的方式融合TBS知识库
- 需要修改mmbackbone的forward函数
- 适用于权重融合的消融实验

### 6. `yolo_world_l_with_tbs_weight_adapter.py` - TBS权重+Adapter版本

**用途**: 结合TBS知识库权重融合和adapter适配器的完整方案。

**特点**:
- 集成所有实验特性
- 最复杂的模型配置
- 适用于全面的消融实验对比

## 使用指南

### 训练命令

```bash
# 基础训练
./tools/dist_train.sh configs/ours/yolo_world_l.py 8 --amp

# 使用TBS知识库训练
./tools/dist_train.sh configs/ours/yolo_world_l_with_tbs_mean.py 8 --amp

# 使用Adapter训练
./tools/dist_train.sh configs/ours/yolo_world_l_with_adapter.py 8 --amp
```

### 测试命令

```bash
# 测试模型
./tools/dist_test.sh configs/ours/yolo_world_l.py work_dirs/yolo_world_l/epoch_50.pth 8
```

### 推理演示

```bash
# 图像推理
python demo/image_demo.py \
    --config configs/ours/yolo_world_l.py \
    --checkpoint work_dirs/yolo_world_l/epoch_50.pth \
    --image path/to/image.jpg \
    --texts "normal,ascus,asch,lsil,hsil_scc_omn"
```

## 消融实验设计

这些配置文件设计用于以下消融实验：

1. **基础性能**: 使用 `yolo_world_l.py` 作为baseline
2. **知识库影响**: 对比有/无TBS知识库的性能差异
3. **融合方式**: 比较均值嵌入vs加权融合的效果
4. **适配器效果**: 评估adapter架构对模型性能的影响
5. **组合方案**: 测试不同技术组合的最佳方案

## 注意事项

1. **环境要求**: 确保已安装所有必要依赖
2. **预训练权重**: 确保预训练模型权重路径正确
3. **数据集**: 确保数据集格式符合YOLO-World要求
4. **GPU内存**: 建议使用至少8GB显存的GPU
5. **代码修改**: 使用TBS相关配置时需要相应修改backbone代码

## 实验结果

训练完成后，模型权重和日志文件将保存在 `work_dirs/` 目录下对应的子目录中。可以通过比较不同配置的验证结果来分析各种改进方案的效果。

## 故障排除

如果遇到问题，请检查：
1. 配置文件路径是否正确
2. 预训练权重是否存在
3. 数据集路径是否正确
4. GPU内存是否足够
5. 依赖包版本是否兼容