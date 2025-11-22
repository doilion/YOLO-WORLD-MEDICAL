
# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 快速参考

**项目类型**: 医学细胞检测 (基于YOLO-World)
**支持类别**: 17-24种医学细胞类型
**主分支**: master
**数据集位置**: `/root/datasets/all_5/`
**预训练模型**: `/root/code/YOLO-World/pretrained_models/`

### 最常用命令
```bash
# 基础训练 (17类，冻结文本编码器)
./tools/dist_train.sh configs/ours/yolo_world_l_with_base.py 8 --amp

# 显存优化训练
./tools/dist_train.sh configs/ours/yolo_world_l_with_base_optimized.py 8 --amp

# 测试模型
python tools/test.py configs/ours/yolo_world_l_with_base.py <checkpoint>

# 监控显存
watch -n 0.5 nvidia-smi
```

## 项目状态

**当前分支**: `master` (主分支，包含所有最新特性)

**核心特性**:
- ✅ SAVPE视觉提示编码器 (双输出设计: visual_condition + visual_guidance)
- ✅ Sparsemax稀疏文本聚合 (70-80%稀疏权重，支持多描述选择)
- ✅ Visual-Guided PAFPN (门控融合机制，支持P3单尺度或P3+P4+P5多尺度增强)
- ✅ 多种文本编码器支持 (CLIP, Conch, LLaMA, Qwen)
- ✅ 预计算特征支持 (显存减少2-4GB)
- ✅ 医学细胞检测优化 (24类细胞类型)

**核心文档**:
- [docs/SAVPE_SPARSEMAX_INTEGRATION.md](docs/SAVPE_SPARSEMAX_INTEGRATION.md) - SAVPE和Sparsemax实现
- [docs/FROZEN_MEMORY_ISSUE.md](docs/FROZEN_MEMORY_ISSUE.md) - 显存优化分析
- [docs/MEDICAL_ENHANCEMENT_GUIDE.md](docs/MEDICAL_ENHANCEMENT_GUIDE.md) - 医学增强指南

## 开发命令

### 训练
```bash
# 分布式训练（推荐）
./tools/dist_train.sh <配置文件> <GPU数量> [额外参数]

# 混合精度训练（更快）
./tools/dist_train.sh <配置文件> <GPU数量> --amp

# 单节点训练示例
./tools/dist_train.sh configs/ours/yolo_world_l.py 8 --amp

# SAVPE + Sparsemax训练 (已合并到master)
./tools/dist_train.sh configs_old/ours/yolo_world_l_savpe_sparsemax.py 8 --amp

# SAVPE + Sparsemax多尺度训练 (推荐，适合大目标检测)
./tools/dist_train.sh configs_old/ours/yolo_world_l_savpe_sparsemax_multiscale.py 8 --amp

# 基础17类训练 (新配置)
./tools/dist_train.sh configs/ours/yolo_world_l_with_base.py 8 --amp

# 显存优化版本 (find_unused_parameters=False)
./tools/dist_train.sh configs/ours/yolo_world_l_with_base_optimized.py 8 --amp

# 直接训练（单GPU）
python tools/train.py <配置文件> --work-dir <输出目录>
```

### 测试/评估
```bash
# 分布式测试
./tools/dist_test.sh <配置文件> <检查点文件> <GPU数量>

# 单GPU测试
python tools/test.py <配置文件> <检查点文件>

# 批量评估多个数据集
python tools/batch_evaluate.py --config <配置名> --datasets <数据集名> --gpu-count <GPU数> --output-log <输出文件>

# 快速评估脚本
./tools/quick_eval.sh

# 运行单元测试
pytest
pytest --xdoctest --xdoctest-style=auto
pytest third_party/mmyolo/tests/
```

### 代码检查和格式化
```bash
# 安装并运行pre-commit（推荐）
pip install pre-commit
pre-commit install
pre-commit run --all-files

# 单独运行各个工具
flake8 yolo_world/ --max-line-length=79
isort yolo_world/ --line-length=79 --multi-line-output=0
yapf -r -i yolo_world/
codespell --skip="*.ipynb" --quiet-level=3
docformatter --in-place --wrap-descriptions=79 yolo_world/
pyupgrade --py36-plus yolo_world/**/*.py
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

# TFLite导出（支持INT8量化）
python deploy/export_tflite.py --config <配置> --checkpoint <检查点> --quantize
```

### 预计算文本特征
```bash
# 提取CLIP文本特征（推荐）
python tools/extract_text_features.py \
    --text-path data/texts/24_classes_name.json \
    --output embeddings/medical_features.pth \
    --encoder clip

# 提取Conch文本特征（病理学专用，需Python 3.9）
conda activate yolo-world-py39
export HF_TOKEN='your_huggingface_token'
python tools/extract_text_features.py \
    --text-path data/texts/24_classes_name.json \
    --output embeddings/conch_24_classes.pth \
    --encoder conch \
    --unified-negative

# 为子数据集提取Conch特征（统一negative类别）
mkdir -p embeddings/sub_datasets
for dataset in tct thyroid urine serousy respiratory; do
    python tools/extract_text_features.py \
        --text-path data/texts/$dataset.json \
        --output embeddings/sub_datasets/${dataset}_conch_unified.pth \
        --encoder conch \
        --unified-negative \
        --device cuda:0
done

# 提取Qwen文本特征（中文优化）
python tools/extract_text_features.py \
    --text-path data/texts/24_classes_name.json \
    --output embeddings/qwen_features.pth \
    --encoder qwen \
    --model-name Qwen/Qwen-7B

# 提取LLaMA文本特征
python tools/extract_text_features.py \
    --text-path data/texts/24_classes_name.json \
    --output embeddings/llama_features.pth \
    --encoder llama \
    --model-name meta-llama/Llama-2-7b-hf

# 使用预计算特征训练
./tools/dist_train.sh configs/ours/yolo_world_l_static_features.py 8 --amp
```

## 架构概览

这是一个专门用于医学细胞检测的YOLO-World项目，支持24种医学细胞类型的识别。该项目结合了视觉和语言理解，支持开放词汇目标检测。架构组成：

### 核心组件

1. **YOLOWorldDetector** (`yolo_world/models/detectors/yolo_world.py`):
   - 扩展YOLODetector的主检测器类
   - 处理图像和文本特征的多模态融合
   - 支持训练和测试的不同类别数量（训练24类，测试可变）
   - 动态调整bbox_head的类别数，支持灵活的训练策略

2. **多模态骨干网络** (`yolo_world/models/backbones/mm_backbone.py`):
   - 结合图像骨干网络与文本编码器（支持CLIP、LLaMA、Qwen2、BERT、GPT2、**Conch**）
   - **ConchLanguageBackbone**: 专门的病理学视觉-语言模型 (110M参数，1.17M病理图像训练)
   - HuggingVisionBackbone: 集成HuggingFace预训练视觉模型
   - 支持LoRA适配器进行高效微调，显著减少参数量
   - 处理两种模态的特征提取和融合，包括预计算特征支持

3. **YOLO-World检测头** (`yolo_world/models/dense_heads/yolo_world_head.py`):
   - 带有文本引导分类的检测头
   - 通过文本嵌入支持开放词汇检测
   - 集成医学细胞特定的损失函数
   - 支持动态类别数调整

4. **视觉-语言融合颈部** (`yolo_world/models/necks/yolo_world_pafpn.py`):
   - 在多个尺度上融合图像和文本特征
   - 实现跨模态交互的注意力机制
   - 可选的多模态融合（通过mm_neck参数控制）

5. **预计算特征支持** (`yolo_world/models/backbones/precomputed_backbone.py`):
   - 完全静态的文本特征加载，无需动态计算
   - 显著降低显存占用和训练时间
   - 支持多种编码器的预计算特征
   - **统一negative类别**: 支持将不同数据集的negative类别（normal、NILM、Negative samples）映射到统一的"normal"特征，确保训练和测试时语义一致
   - **class_name_mapping**: 可选的运行时类别名映射机制

6. **SAVPE编码器** (`yolo_world/models/layers/savpe_encoder.py`):
   - 从backbone多尺度特征(P3, P4, P5)提取双输出视觉表示
   - Semantic Branch: 多尺度卷积提取语义特征
   - Activation Branch: 生成16组分组激活权重
   - 输出1: visual_condition [B, 512] - 引导Sparsemax文本聚合
   - 输出2: visual_guidance [B, 512, H/8, W/8] - 增强PAFPN特征
   - 参数量: ~400K (轻量级设计)

7. **Sparsemax文本聚合器** (`yolo_world/models/layers/sparsemax_aggregator.py`):
   - 稀疏文本聚合，选择性激活最相关的描述
   - 支持三种激活函数: Sparsemax (高度稀疏), Entmax-1.5 (中等), Softmax (baseline)
   - 逐类别计算相似度和权重，避免跨类别竞争
   - 支持可变长度描述输入 (通过padding和mask机制)
   - 返回聚合结果和稀疏权重 (用于可视化和分析)

8. **Visual-Guided PAFPN** (`yolo_world/models/necks/visual_guided_pafpn.py`):
   - 继承YOLOWorldPAFPN，增加visual_guidance增强
   - VisualGuidanceAdapter: 门控融合机制 (gate = Sigmoid(Conv(visual_guidance)))
   - 单尺度版本: 仅增强P3 (49K参数)
   - 多尺度版本 (`multi_scale_visual_guided_pafpn.py`): 增强P3+P4+P5 (309K参数，推荐)

### 关键特性

- **医学细胞检测**: 专门针对24种医学细胞类型优化
- **开放词汇检测**: 基于文本提示检测物体
- **多模态融合**: 结合视觉和语言特征
- **多种文本编码器**: 支持CLIP、LLaMA-7B、Qwen2、BERT、**Conch**(病理学专用)
- **Conch集成**: 专门的病理学视觉-语言模型，适合医学细胞检测任务
- **LoRA适配**: 支持高效参数微调
- **预计算文本特征**: 显存减少2-4GB，训练速度提升20-30%
- **重参数化**: 通过嵌入词汇支持高效推理
- **内存优化**: 解决了训练中的内存问题
- **SAVPE视觉提示编码**: 从backbone特征自动提取双输出视觉表示
  - visual_condition: 引导Sparsemax文本聚合
  - visual_guidance: 增强PAFPN中的P3/P4/P5特征
- **Sparsemax稀疏文本聚合**: 从每类别的多个描述中选择性激活最相关的1-2个，产生70-80%稀疏权重

## 配置系统

配置文件组织在 `configs/` 目录中：

- `configs/pretrain/`: 预训练配置
- `configs/finetune_coco/`: COCO数据集微调
- `configs/ours/`: 医学细胞检测的自定义配置（主要配置）
- **`configs/ours_test/`**: ⚠️ **重要：不要删除！** 实验性配置和测试版本，特意保留用于测试
- **`configs/ours_new/`**: ⚠️ **重要：不要删除！** 新版配置，包含图像条件适配器等特性，特意保留
- `configs/segmentation/`: 分割模型配置

### 当前主要配置文件 (configs/ours/):

1. **`yolo_world_l_with_base.py`** (17类基础配置):
   - 支持17种基础医学细胞类型检测
   - 冻结CLIP文本编码器参数，适用于快速微调
   - 使用学习率5e-5，每GPU批次大小3
   - find_unused_parameters=True (占用额外显存)

2. **`yolo_world_l_with_base_optimized.py`** (显存优化版):
   - 与基础配置相同，但优化了显存使用
   - **关键优化**: find_unused_parameters=False
   - 显存减少约500MB，训练速度略有提升
   - 推荐用于显存受限环境

3. **`yolo_world_l_with_base_train_text.py`** (训练文本编码器):
   - 17类配置，同时训练文本编码器
   - 文本编码器学习率: base_lr * 0.01
   - 更好的文本适应性，但需要更多显存

4. **`yolo_world_l_with_tbs.py`** (TBS数据集配置):
   - 专门针对TBS细胞学数据集优化
   - 支持自定义类别映射

### 历史配置文件 (configs_old/ours/):

5. **`yolo_world_l_savpe_sparsemax.py`** (SAVPE + Sparsemax):
   - SAVPE视觉提示编码器 (双输出设计)
   - Sparsemax稀疏文本聚合 (70-80%稀疏权重)
   - Visual-Guided PAFPN仅增强P3特征
   - 需要entmax库: `pip install entmax`

6. **`yolo_world_l_savpe_sparsemax_multiscale.py`** (多尺度版本):
   - SAVPE + Sparsemax的多尺度增强版
   - Visual-Guided PAFPN增强P3+P4+P5所有尺度
   - 适合大目标为主的数据集 (91.7%为大目标)
   - 预期mAP提升: +1.3~3.3%

7. **其他编码器配置**:
   - `yolo_world_l_with_conch.py`: Conch病理学模型 (需Python 3.9)
   - `yolo_world_l_with_qwen_0.5b.py`: Qwen轻量级中文编码器
   - `yolo_world_l_precomputed_*.py`: 各种预计算特征配置

## 支持的医学细胞类型

项目专门针对24种医学细胞类型进行优化：

- **宫颈细胞**: normal, ascus, asch, lsil, hsil_scc_omn, dysbacteriosis_herpes_act, ec, agc_adenocarcinoma_em (8类)
- **浆膜腔积液**: Serous effusion-Diseased cells, Serous effusion-Ovarian cancer, Serous effusion-Breast cancer, Serous effusion-adenocarcinoma (4类)
- **甲状腺**: Thyroid gland-Suspicious for Malignancy, Thyroid gland-Malignant tumour, Thyroid gland-Papillary cancer (3类)
- **尿液**: Urine-SHGUC, Urine-AUC, Urine-HGUC (3类)
- **呼吸道**: respiratory tract-Diseased cells, respiratory tract-Small cell carcinoma, respiratory tract-Squamous cell cinoma, respiratory tract-adenocarcinoma (4类)
  - ⚠️ **注意**: "respiratory tract-Suspicious for Malignancy" 已从24类配置中移除
- **其他**: vaginalis, monilia (2类)

## 数据组织

### 数据集位置
- **训练/测试数据**: `/root/datasets/all_5/`
  - `train_base.json`: 17类基础训练集
  - `test_base.json`: 17类测试集
  - `images/train/`: 训练图像
  - `images/test/`: 测试图像

### 文本定义
- **当前文本定义** (`data/`):
  - `text/base_classes.json`: 17类基础类别
  - `text/novel_classes.json`: 7类新颖类别
  - `tbs/base_classes.json`: TBS数据集基础类别
  - `tbs/novel_classes.json`: TBS数据集新颖类别

### 数据管道
1. **MultiModalDataset**: 多模态数据集包装器
2. **RandomLoadText**: 动态加载文本提示
3. **YOLOv5CocoDataset**: COCO格式数据处理
4. **数据预处理器**: 处理图像预处理和文本标记化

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
- 支持梯度累积用于模拟更大批次大小

## 部署选项

- **ONNX**: 跨平台部署
- **TensorRT**: NVIDIA GPU优化
- **TFLite**: 移动端部署，支持INT8量化
- **重参数化模型**: 特定词汇的更快推理

## 已知依赖

### 主环境 (Python 3.8, conda env: yolo-world)
- Python >= 3.8
- PyTorch >= 1.11.0
- CUDA >= 11.6
- MMDetection == 3.0.0
- MMYOLO == 0.6.0
- MMEngine >= 0.7.1
- MMCV == 2.0.0
- Transformers（用于文本处理，支持LLaMA）
- OpenCV（用于图像处理）
- **entmax**: `pip install entmax` (用于Sparsemax聚合)

### Conch环境 (Python 3.9, conda env: yolo-world-py39)
⚠️ **重要**: 使用Conch配置时必须使用Python 3.9环境
- Python == 3.9.13
- PyTorch == 2.0.1+cu117
- transformers == 4.45.2
- numpy < 2.0 (1.26.4)
- conch-fork == 0.1.0
- peft == 0.17.1

### 安装方式
```bash
# 基本安装 (主环境)
pip install torch wheel -q
pip install -e .

# 或使用requirements文件
pip install -r requirements/basic_requirements.txt

# Conch环境安装
bash setup_py39_env.sh
conda activate yolo-world-py39
```

## 文件结构说明

- `yolo_world/`: 包含模型、数据集、评估的主包
- `third_party/mmyolo/`: 嵌入的MMYOLO框架
- `pretrained_models/`: 预训练模型权重
- `tools/`: 训练和测试脚本
- `demo/`: 推理演示和示例
- `deploy/`: 部署和导出工具
- `data/`: 医学细胞数据集和文本定义文件

### ⚠️ 重要目录 - 不要删除

以下目录包含重要的实验性配置和新特性，**特意保留，不要删除**：

1. **`configs/ours_test/`** (10个测试配置)
   - 实验性配置和测试版本
   - 包含各种编码器和数据集组合的测试配置
   - 用于快速验证新特性和参数组合

2. **`configs/ours_new/`** (3个新版配置)
   - 新版本的配置文件
   - 包含图像条件适配器 (image conditioned adapter) 等新特性
   - `yolo_world_l_img_conditioned.py` - 图像条件检测配置

3. **`configs_old/`**
   - 包含历史配置文件和SAVPE/Sparsemax实现
   - 保留用于参考和兼容性

4. **`data_old/`**
   - 历史数据文件和文本定义
   - 保留用于向后兼容

## 最近改进和优化

### SAVPE + Sparsemax集成 (已合并到master)
- **完整集成SAVPE编码器**: 从backbone特征自动提取双输出视觉表示
  - visual_condition [B, 512]: L2归一化全局条件向量，引导文本聚合
  - visual_guidance [B, 512, H/8, W/8]: 空间语义特征图，增强PAFPN
- **Sparsemax稀疏文本聚合**: 替代简单平均，选择性激活最相关的1-2个描述
  - 零权重比例: 70-80% (高度稀疏)
  - 避免"四不像"问题 (多描述平均导致的语义模糊)
  - 支持可变长度描述输入
- **Visual-Guided PAFPN**: 门控融合机制增强backbone特征
  - 单尺度版本: 仅增强P3 (49K参数)
  - 多尺度版本: 增强P3+P4+P5 (309K参数，推荐用于大目标检测)
- **完整的多模态数据流**: 图像→SAVPE→条件→Sparsemax→聚合→增强→检测
- **新增依赖**: entmax库 (`pip install entmax`)
- **配置文件**:
  - `configs_old/ours/yolo_world_l_savpe_sparsemax.py` (单尺度)
  - `configs_old/ours/yolo_world_l_savpe_sparsemax_multiscale.py` (多尺度，推荐)
- **预期性能**: mAP提升1.3-3.3%
- **详细文档**: [docs/SAVPE_SPARSEMAX_INTEGRATION.md](docs/SAVPE_SPARSEMAX_INTEGRATION.md)

### Conch病理学模型集成
- **完整集成Conch模型**: 专门针对病理学图像的视觉-语言模型
- **ConchLanguageBackbone类**: 实现了完整的Conch文本编码器支持
- **Python 3.9环境**: 创建了独立的Python 3.9环境 (yolo-world-py39)
- **修复了6个关键问题**: 包括tokenizer API、padding、tensor转换等
- **配置文件**: `configs/ours/yolo_world_l_with_conch.py`
- **已验证可用**: 训练成功运行，适合医学细胞检测任务

### 预计算文本特征支持
- 新增统一特征提取工具 `tools/extract_text_features.py`
- 支持多种编码器：CLIP、Qwen、LLaMA、BERT、**Conch**（病理学专用）
- 显存减少2-4GB（25%节省），训练速度提升20-30%
- **统一negative特征** (`--unified-negative`): 所有negative类别（normal、NILM、Negative samples等）自动使用"normal"编码，确保训练和测试时语义一致
- 配置文件：`configs/ours/yolo_world_l_static_features.py`、`configs/ours_test/yolo_world_l_precomputed_conch.py`

### LLaMA-7B文本编码器支持
- 新增LLaMA-7B作为替代文本编码器
- 更强的中文和复杂文本理解能力
- 配置文件：`configs/ours/yolo_world_l_with_llama.py`

### Qwen2文本编码器支持
- 新增Qwen2-0.5B轻量级编码器
- 专门优化中文理解能力
- 内存占用更少，适合资源受限环境

### LoRA适配器支持
- 实现高效参数微调
- 显著减少训练内存占用
- 支持CLIP文本编码器的LoRA适配

### 内存优化
- 解决了优化器构造函数导致的内存问题
- 优化了参数冻结策略
- 支持混合精度训练和梯度累积

### 训练策略改进
- 动态类别数量支持（训练24类，测试可变）
- 文本编码器冻结/训练的灵活配置
- 学习率调度和权重衰减优化

## 开发工作流

### 添加新的文本编码器
1. 在 `yolo_world/models/backbones/mm_backbone.py` 中创建新的Backbone类
2. 继承 `BaseModule` 并实现 `forward()` 方法
3. 在配置文件中使用新的text_model
4. 参考 `ConchLanguageBackbone` 或 `HuggingCLIPLanguageBackbone` 实现

### 调试显存问题
```bash
# 监控显存
watch -n 0.5 nvidia-smi

# 使用更小的batch size
train_batch_size_per_gpu = 1

# 启用混合精度
./tools/dist_train.sh <config> 8 --amp

# 使用梯度累积
accumulative_counts = 4
```

### 评估模型性能
```bash
# 单个检查点评估
python tools/test.py <config> <checkpoint>

# 批量评估
python tools/batch_evaluate.py \
    --config yolo_world_l_with_base \
    --datasets test_base \
    --gpu-count 8 \
    --output-log results.txt
```

## 常见问题和解决方案

### 内存不足
- 使用 `--amp` 混合精度训练
- 降低batch size（LLaMA配置建议batch size=1）
- 冻结文本编码器参数
- 使用预计算文本特征

### 训练不收敛
- 检查学习率设置（LLaMA使用5e-5，CLIP使用2e-3）
- 确保预训练权重正确加载
- 验证数据集格式和类别定义

### 文本编码器选择
- **CLIP（冻结）**: 快速微调，内存占用高
- **CLIP（训练）**: 更好文本理解，内存优化
- **Conch**: 病理学专用，最适合医学细胞检测，需Python 3.9环境
- **LLaMA-7B**: 最强语言能力，内存需求大
- **Qwen2-0.5B**: 轻量级中文优化
- **预计算特征**: 最低内存占用，训练最快

### 预计算特征问题排查
- **KeyError**: 检查类别文本一致性，重新提取特征
- **显存未减少**: 确认使用了静态特征配置文件
- **精度下降**: 验证特征提取时使用的编码器配置一致
- **子数据集negative类别找不到**:
  - 原因：子数据集的negative类别名称（如"Thyroid gland-Negative samples"）与训练时的"normal"不匹配
  - 解决方案1（推荐）：提取特征时使用`--unified-negative`参数，所有negative类别自动映射到"normal"
  - 解决方案2：在配置文件的text_model中添加`class_name_mapping`参数手动映射

## 训练工作流程

### 关键训练路径
1. **特征提取**: YOLOWorldDetector.extract_feat() 同时提取图像和文本特征
2. **多模态融合**: 在neck层融合视觉-语言特征（如启用mm_neck）
3. **动态类别调整**: 训练时设置num_train_classes，测试时使用num_test_classes
4. **损失计算**: bbox_head.loss() 计算检测、分类和文本对齐损失

### 内存优化策略
- **冻结策略**: 通过frozen_modules精确控制哪些模块参数需要训练
- **优化器优化**: 修复了冻结参数被错误添加到优化器的问题
- **梯度累积**: 通过accumulative_counts参数模拟更大batch size
- **混合精度**: --amp标志启用FP16训练，减少50%内存占用
- **预计算特征**: 完全绕过文本编码器前向传播，节省2-4GB显存

## 关键设计决策

### 多编码器架构
- **CLIP**: 默认选择，视觉-文本对齐效果好，通用性强
- **Conch**: 病理学专用，110M参数，1.17M病理图像训练，最适合医学细胞检测
- **LLaMA**: 中文理解更强，但内存需求大（建议batch_size=1）
- **Qwen2**: 轻量级中文优化，平衡性能和资源
- **预计算方式**: 完全静态加载，最优内存效率

### 医学领域适配
- **专用损失函数**: medical_losses.py包含医学检测特定损失
- **增强适配器**: enhanced_medical_adapter.py针对医学图像特征增强
- **类别动态性**: 支持训练时24类固定，推理时任意文本类别
- **Negative类别统一**:
  - 问题：不同数据集的negative类别名称不同（normal、Urine-NILM、Thyroid gland-Negative samples等），导致特征不一致
  - 解决：提取特征时使用`--unified-negative`参数，所有negative类别统一用"normal"编码
  - 效果：训练和测试时negative类别特征完全一致，避免误判
  - 实现位置：`tools/extract_text_features.py` (第456-504行)