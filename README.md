# YOLO-World Medical Cell Detection

基于YOLO-World的医学细胞检测项目，专门用于医学图像中的细胞识别和分类。

## 项目概述

本项目是YOLO-World在医学领域的应用实例，专注于医学细胞的开放词汇目标检测。支持24种不同类型的医学细胞检测，包括正常细胞、癌细胞、炎症细胞等多种病理状态。

## 特性

- 🔬 **医学细胞检测**: 支持24种医学细胞类型的检测
- 🚀 **实时检测**: 基于YOLO-World的高效检测框架
- 🎯 **开放词汇**: 支持自定义文本提示进行检测
- 📊 **多模态**: 结合图像和文本特征进行检测
- 🛠️ **灵活配置**: 支持冻结/训练文本编码器的不同策略

## 支持的细胞类型

项目支持以下24种医学细胞类型的检测：

- **宫颈细胞**: normal, ascus, asch, lsil, hsil_scc_omn, dysbacteriosis_herpes_act, ec, agc_adenocarcinoma_em (8类)
- **浆膜腔积液**: Serous effusion-Diseased cells, Serous effusion-Ovarian cancer, Serous effusion-Breast cancer, Serous effusion-adenocarcinoma (4类)
- **甲状腺**: Thyroid gland-Suspicious for Malignancy, Thyroid gland-Malignant tumour, Thyroid gland-Papillary cancer (3类)
- **尿液**: Urine-SHGUC, Urine-AUC, Urine-HGUC (3类)
- **呼吸道**: respiratory tract-Diseased cells, respiratory tract-Small cell carcinoma, respiratory tract-Squamous cell cinoma, respiratory tract-adenocarcinoma (4类)
- **其他**: vaginalis, monilia (2类)

## 环境要求

### 标准环境 (CLIP/Qwen 编码器)
- Python >= 3.8
- PyTorch >= 1.11.0
- CUDA >= 11.6
- MMDetection == 3.0.0
- MMYOLO == 0.6.0

### Conch 环境 (病理学编码器)
- **Python >= 3.9** (必需)
- PyTorch >= 2.0.1
- CUDA >= 11.6
- conch-fork >= 0.1.0
- HuggingFace Token

> ⚠️ **重要**: Conch 需要 Python 3.9+，请使用专门的环境。详见[快速开始指南](CONCH_QUICKSTART.md)

## 安装

### 方式 1: 标准安装（CLIP/Qwen）

```bash
# 克隆项目
git clone https://gitee.com/doilion/YOLO-World-Medical.git
cd YOLO-World-Medical

# 安装依赖
pip install torch wheel -q
pip install -e .

# 或者使用requirements安装
pip install -r requirements/basic_requirements.txt
```

### 方式 2: Conch 环境安装

```bash
# 创建 Python 3.9 环境
conda create -n yolo-world-py39 python=3.9 -y
conda activate yolo-world-py39

# 安装 PyTorch 2.0 (cu117)
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    --extra-index-url https://download.pytorch.org/whl/cu117

# 安装 MMCV
pip install mmcv==2.0.0 \
    -f https://download.openmmlab.com/mmcv/dist/cu117/torch2.0/index.html

# 安装项目和依赖
pip install mmdet==3.0.0 transformers>=4.37.0 timm peft conch-fork
cd third_party/mmyolo && pip install -e . && cd ../..
pip install -e .

# 详细说明: CONCH_QUICKSTART.md
```

## 快速开始

### 训练

```bash
# 分布式训练（推荐）
./tools/dist_train.sh configs/ours/yolo_world_l_with_text.py 8 --amp

# 单GPU训练
python tools/train.py --config configs/ours/yolo_world_l_with_text.py --work-dir work_dirs/medical_cells
```

### 测试

```bash
# 分布式测试
./tools/dist_test.sh configs/ours/yolo_world_l_with_text.py work_dirs/medical_cells/latest.pth 8

# 单GPU测试
python tools/test.py configs/ours/yolo_world_l_with_text.py work_dirs/medical_cells/latest.pth
```

### 推理演示

```bash
# 图像推理
python demo/image_demo.py --config configs/ours/yolo_world_l_with_text.py \
                         --checkpoint work_dirs/medical_cells/latest.pth \
                         --image path/to/medical/image.jpg

# Gradio演示界面
python demo/gradio_demo.py --config configs/ours/yolo_world_l_with_text.py \
                          --checkpoint work_dirs/medical_cells/latest.pth
```

## 配置说明

项目提供多种配置选择：

### 1. yolo_world_l.py (CLIP冻结)
- 使用CLIP文本编码器（冻结参数）
- 适用于快速微调场景
- 通用视觉理解能力

### 2. yolo_world_l_with_conch.py (Conch病理学编码器) ⭐ 推荐
- **专为医学细胞检测优化**
- 使用Conch文本编码器（1.17M病理图像预训练）
- 更理解医学术语（如"ascus", "lsil", "nuclear atypia"）
- 需要HuggingFace token
- 详细教程：[docs/CONCH_INTEGRATION.md](docs/CONCH_INTEGRATION.md)

### 3. yolo_world_l_with_text.py (CLIP训练)
- 训练CLIP文本编码器参数
- 适用于需要更好文本理解的场景
- 内存占用更优化

## 数据集格式

数据集应遵循COCO格式，包含以下结构：
```
datasets/
├── train.json
├── test.json
└── images/
    ├── train/
    └── test/
```

## 性能优化

项目包含多项性能优化：
- 混合精度训练 (`--amp`)
- 梯度累积 (accumulative_counts=3)
- 优化器状态管理
- 内存高效的参数冻结策略

## 已知问题与解决方案

### 显存占用问题
我们发现并修复了优化器构造器中的一个问题，该问题导致冻结参数仍被添加到优化器中，造成不必要的显存占用。

### 文本编码器训练策略
提供两种策略：完全冻结vs训练，可根据具体需求选择。

## 贡献

欢迎提交Issue和Pull Request来改进项目。

## 许可证

本项目基于GPL-v3许可证开源。

## 致谢

感谢原始YOLO-World项目的贡献者以及MMDetection、MMYOLO等开源框架的支持。

---

**原始YOLO-World项目**: [AILab-CVC/YOLO-World](https://github.com/AILab-CVC/YOLO-World)
