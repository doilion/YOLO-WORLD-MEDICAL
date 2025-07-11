# CLAUDE.md

本文件为Claude Code (claude.ai/code) 在此代码库中工作时提供指导。

## 开发命令

### 训练
```bash
# 分布式训练（推荐）
./tools/dist_train.sh <配置文件> <GPU数量> [额外参数]

# 混合精度训练（更快）
./tools/dist_train.sh <配置文件> <GPU数量> --amp

# 单节点训练示例
./tools/dist_train.sh configs/ours/yolo_world_l.py 8 --amp

# 直接训练（单GPU）
python train.py --config <配置文件> --work-dir <输出目录>
```

### 测试/评估
```bash
# 分布式测试
./tools/dist_test.sh <配置文件> <检查点文件> <GPU数量>

# 单GPU测试
python tools/test.py <配置文件> <检查点文件>
```

### 演示和推理
```bash
# 图像演示
python demo/image_demo.py --config <配置> --checkpoint <检查点> --image <图像路径>

# 视频演示
python demo/video_demo.py --config <配置> --checkpoint <检查点> --video <视频路径>

# Gradio演示
python demo/gradio_demo.py --config <配置> --checkpoint <检查点>
```

### 安装
```bash
# 安装依赖
pip install torch wheel -q
pip install -e .

# 或从requirements安装
pip install -r requirements/basic_requirements.txt
```

### 部署
```bash
# 导出到ONNX
python deploy/export_onnx.py --config <配置> --checkpoint <检查点>

# ONNX推理演示
python deploy/onnx_demo.py --onnx-file <onnx文件> --image <图像路径>
```

## 架构概览

YOLO-World是一个实时开放词汇目标检测框架，结合了视觉和语言理解。架构组成：

### 核心组件

1. **YOLOWorldDetector** (`yolo_world/models/detectors/yolo_world.py`):
   - 扩展YOLODetector的主检测器类
   - 处理图像和文本特征的多模态融合
   - 支持训练和测试的不同类别数量

2. **多模态骨干网络** (`yolo_world/models/backbones/mm_backbone.py`):
   - 结合图像骨干网络与文本编码器
   - 处理两种模态的特征提取

3. **YOLO-World检测头** (`yolo_world/models/dense_heads/yolo_world_head.py`):
   - 带有文本引导分类的检测头
   - 通过文本嵌入支持开放词汇检测

4. **视觉-语言融合颈部** (`yolo_world/models/necks/yolo_world_pafpn.py`):
   - 在多个尺度上融合图像和文本特征
   - 实现跨模态交互的注意力机制

### 关键特性

- **开放词汇检测**: 基于文本提示检测物体
- **多模态融合**: 结合视觉和语言特征
- **重参数化**: 通过嵌入词汇支持高效推理
- **微调支持**: 可在自定义数据集上微调

## 配置系统

配置文件组织在 `configs/` 目录中：

- `configs/pretrain/`: 预训练配置
- `configs/finetune_coco/`: COCO数据集微调
- `configs/ours/`: 特定用例的自定义配置
- `configs/segmentation/`: 分割模型配置

### 自定义配置示例 (`configs/ours/yolo_world_l.py`):
- 定义13个医学细胞类别
- 使用学习率3e-4
- 每GPU批次大小3
- 加载预训练权重

## 数据管道

1. **训练数据**: 
   - 支持多种数据集格式（COCO、LVIS、Objects365）
   - 处理检测和定位数据
   - 训练期间集成文本提示

2. **数据预处理器** (`yolo_world/models/data_preprocessors/data_preprocessor.py`):
   - 处理图像预处理和文本标记化
   - 管理多模态数据对齐

## 模型变体

- **YOLO-World-S/M/L/X**: 不同模型大小
- **YOLO-World-v2**: 改进版本，精度更高
- **YOLO-World-Seg**: 具有分割功能的版本
- **YOLO-World-Image**: 支持图像提示

## 训练流程

1. **预训练**: 在大规模数据集上（Objects365、GoldG）
2. **微调**: 在特定数据集上（COCO、自定义数据集）
3. **提示调优**: 固定骨干网络的微调
4. **重参数化**: 转换为部署就绪格式

## 性能考虑

- 使用 `--amp` 标志进行混合精度训练（更快，更少内存）
- 推荐大模型使用多GPU训练
- 默认每轮保存检查点
- 支持梯度检查点以提高内存效率

## 部署选项

- **ONNX**: 跨平台部署
- **TensorRT**: NVIDIA GPU优化
- **TFLite**: 移动端部署，支持INT8量化
- **重参数化模型**: 特定词汇的更快推理

## 已知依赖

- PyTorch >= 1.11.0
- MMDetection == 3.0.0
- MMYOLO == 0.6.0
- MMEngine >= 0.7.1
- Transformers（用于文本处理）
- OpenCV（用于图像处理）

## 文件结构说明

- `yolo_world/`: 包含模型、数据集、评估的主包
- `third_party/mmyolo/`: 嵌入的MMYOLO框架
- `pretrained_models/`: 预训练模型权重
- `tools/`: 训练和测试脚本
- `demo/`: 推理演示和示例
- `deploy/`: 部署和导出工具