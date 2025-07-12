# YOLO-World 自定义配置文件说明

本目录包含了用于YOLO-World模型训练和评估的自定义配置文件，主要针对医学细胞检测任务进行了优化。

## 数据集信息

- **类别数量**: 25个医学细胞类别
- **学习率**: 5e-5 (降低学习率提高训练稳定性)
- **批次大小**: 每GPU 3个样本 (有效批次大小: 3×8×3=72)
- **训练轮数**: 50轮
- **预训练权重**: yolo_world_l_clip_base_dual_vlpan_2e-3adamw_32xb16_100e_o365_goldg_train_pretrained-0e566235.pth

## 检测类别 (25类)

### 宫颈细胞学类别
1. `normal` - 正常细胞
2. `ascus` - 鳞状上皮细胞意义不明
3. `asch` - 不能排除高级别鳞状上皮内病变的非典型鳞状上皮细胞
4. `lsil` - 低级别鳞状上皮内病变
5. `hsil_scc_omn` - 高级别鳞状上皮内病变/鳞状细胞癌
6. `dysbacteriosis_herpes_act` - 菌群失调/疱疹病毒感染
7. `ec` - 内膜细胞
8. `agc_adenocarcinoma_em` - 不典型腺细胞/腺癌
9. `vaginalis` - 阴道毛滴虫
10. `monilia` - 念珠菌

### 浆液性积液类别
11. `Serous effusion-Diseased cells` - 浆液性积液-病变细胞
12. `Serous effusion-Ovarian cancer` - 浆液性积液-卵巢癌
13. `Serous effusion-Breast cancer` - 浆液性积液-乳腺癌
14. `Serous effusion-adenocarcinoma` - 浆液性积液-腺癌

### 甲状腺类别
15. `Thyroid gland-Suspicious for Malignancy` - 甲状腺-可疑恶性
16. `Thyroid gland-Malignant tumour` - 甲状腺-恶性肿瘤
17. `Thyroid gland-Papillary cancer` - 甲状腺-乳头状癌

### 尿液类别
18. `Urine-SHGUC` - 尿液-可疑高级别尿路上皮癌
19. `Urine-AUC` - 尿液-非典型尿路上皮细胞
20. `Urine-HGUC` - 尿液-高级别尿路上皮癌

### 呼吸道类别
21. `respiratory tract-Diseased cells` - 呼吸道-病变细胞
22. `respiratory tract-Small cell carcinoma` - 呼吸道-小细胞癌
23. `respiratory tract-Squamous cell cinoma` - 呼吸道-鳞状细胞癌
24. `respiratory tract-adenocarcinoma` - 呼吸道-腺癌
25. `respiratory tract-Suspicious for Malignancy` - 呼吸道-可疑恶性

## 对比实验配置矩阵

本目录包含4个配置文件，用于2×2对比实验：

| 配置文件 | 文本编码器训练 | TBS知识库 | 文本路径 | 用途 |
|---------|---------------|----------|----------|------|
| `yolo_world_l.py` | ❌ 冻结 (`frozen_modules=['all']`) | ❌ 基础文本 | `25_classes_name.json` | **基线版本** |
| `yolo_world_l_with_text.py` | ✅ 训练 (`frozen_modules=[]`) | ❌ 基础文本 | `25_classes_name.json` | **验证文本编码器训练效果** |
| `yolo_world_l_with_tbs.py` | ❌ 冻结 (`frozen_modules=['all']`) | ✅ TBS知识库 | `25_classes_llm.json` | **验证TBS知识库效果** |
| `yolo_world_l_with_text_tbs.py` | ✅ 训练 (`frozen_modules=[]`) | ✅ TBS知识库 | `25_classes_llm.json` | **验证两者结合效果** |

### 实验设计说明

1. **文本编码器训练控制**:
   - 冻结版本: `frozen_modules=['all']` - 保持CLIP预训练权重不变
   - 训练版本: `frozen_modules=[]` + `lr_mult=0.01` - 用0.01倍学习率微调文本编码器

2. **知识库版本区分**:
   - 基础文本: 使用简单的类别名称
   - TBS知识库: 使用医学专业术语和详细描述

3. **学习率策略**:
   - 图像骨干网络: 标准学习率 `5e-5`
   - 文本编码器(训练时): 较小学习率 `5e-7` (5e-5 × 0.01)
   - 检测头等新模块: 标准学习率 `5e-5`

## 配置文件详解

### 共同特性

所有配置文件都包含以下优化设置：

- **混合精度训练**: 支持 `--amp` 标志
- **梯度累积**: `accumulative_counts=3` 有效增大批次大小
- **梯度裁剪**: `max_norm=10.0` 防止梯度爆炸
- **EMA权重**: `momentum=0.9999` 提高模型稳定性
- **Cosine学习率调度**: 对resume训练更友好
- **可视化支持**: 同时输出到本地和TensorBoard

### 训练管道优化

- **数据增强**: Mosaic + MixUp + 仿射变换
- **两阶段训练**: 后10轮关闭Mosaic增强
- **多尺度训练**: 支持不同输入分辨率
- **负样本采样**: 平衡正负样本比例

## 使用指南

### 训练命令

```bash
# 基线版本 (冻结文本编码器 + 基础文本)
./tools/dist_train.sh configs/ours/yolo_world_l.py 8 --amp

# 训练文本编码器版本 (训练文本编码器 + 基础文本)
./tools/dist_train.sh configs/ours/yolo_world_l_with_text.py 8 --amp

# TBS知识库版本 (冻结文本编码器 + TBS知识库)
./tools/dist_train.sh configs/ours/yolo_world_l_with_tbs.py 8 --amp

# 完整版本 (训练文本编码器 + TBS知识库)
./tools/dist_train.sh configs/ours/yolo_world_l_with_text_tbs.py 8 --amp
```

### 测试命令

```bash
# 测试模型
./tools/dist_test.sh configs/ours/yolo_world_l.py work_dirs/yolo_world_l_medical/epoch_50.pth 8

# 测试其他版本
./tools/dist_test.sh configs/ours/yolo_world_l_with_text_tbs.py work_dirs/yolo_world_l_medical/epoch_50.pth 8
```

### 推理演示

```bash
# 图像推理
python demo/image_demo.py \
    --config configs/ours/yolo_world_l.py \
    --checkpoint work_dirs/yolo_world_l_medical/epoch_50.pth \
    --image path/to/image.jpg \
    --texts "normal,ascus,asch,lsil,hsil_scc_omn"

# Gradio演示界面
python demo/gradio_demo.py \
    --config configs/ours/yolo_world_l.py \
    --checkpoint work_dirs/yolo_world_l_medical/epoch_50.pth
```

## 消融实验分析

通过4个配置文件的对比实验，可以分析：

### 1. 文本编码器训练的影响
- 对比 `yolo_world_l.py` vs `yolo_world_l_with_text.py`
- 控制变量: TBS知识库 (都使用基础文本)
- 分析变量: 文本编码器是否训练

### 2. TBS知识库的影响  
- 对比 `yolo_world_l.py` vs `yolo_world_l_with_tbs.py`
- 控制变量: 文本编码器训练 (都冻结)
- 分析变量: 是否使用TBS知识库

### 3. 两种改进的交互效果
- 对比 `yolo_world_l_with_text_tbs.py` vs 其他三个版本
- 分析两种改进方案的协同效应

### 4. 最佳配置组合
- 通过4个配置的性能对比确定最优方案
- 考虑精度提升与计算开销的平衡

## 性能监控

### 关键指标

- **mAP50**: COCO风格的平均精度 (IoU=0.5)
- **mAP50:95**: COCO风格的平均精度 (IoU=0.5:0.95)
- **训练损失**: loss_cls + loss_bbox + loss_dfl
- **收敛速度**: 达到最佳性能所需轮数
- **内存使用**: GPU显存占用情况

### 日志分析

训练日志保存在 `work_dirs/yolo_world_l_medical/` 下：
- **权重文件**: `epoch_*.pth`
- **配置备份**: `*.py`
- **训练日志**: `*.log.json`
- **TensorBoard**: `vis_data/`

## 注意事项

### 环境要求
- PyTorch >= 1.11.0
- MMDetection == 3.0.0  
- MMYOLO == 0.6.0
- 推荐GPU: 8×RTX 3090/4090 (至少8GB显存)

### 数据准备
- 确保数据集格式为COCO格式
- 检查标注文件路径: `/root/datasets/all_5/train.json`
- 验证文本描述文件存在且格式正确

### 训练技巧
- 使用 `--amp` 启用混合精度训练节省显存
- 监控梯度范数，如果过大需要调整学习率
- 定期检查验证集性能避免过拟合
- 可通过 `resume=True` 恢复中断的训练

## 故障排除

### 常见问题

1. **内存不足**: 减小batch_size或使用梯度累积
2. **学习率过大**: 降低base_lr或调整lr_mult
3. **收敛缓慢**: 检查数据质量和标注准确性
4. **性能下降**: 验证预训练权重路径是否正确

### 调试建议

- 先用单GPU训练验证配置文件正确性
- 检查数据加载pipeline是否正常
- 确认文本描述与类别数量匹配
- 使用较小数据集验证端到端流程

## 扩展说明

### 自定义修改

如需修改配置：
1. **增加类别**: 更新classes列表和num_classes
2. **调整网络**: 修改backbone和neck参数  
3. **改变数据**: 更新data_root和ann_file路径
4. **优化策略**: 调整optimizer和scheduler设置

### 部署考虑

训练完成后可以：
- 导出ONNX模型用于部署
- 进行模型量化减少内存占用
- 使用TensorRT加速推理
- 集成到生产环境的检测系统