# Conch环境迁移指南

本指南说明如何将Conch Python 3.9环境迁移到其他机器。

## 📋 目标机器要求

### 必需条件
- ✅ **操作系统**: Linux (CentOS 7+, Ubuntu 18.04+)
- ✅ **Conda**: Anaconda 或 Miniconda
- ✅ **CUDA**: 11.3+ 或 12.x（推荐11.6+）
- ✅ **GPU**: NVIDIA GPU with compute capability ≥ 7.0
- ✅ **磁盘空间**: 至少5GB可用空间
- ✅ **内存**: 建议16GB+

### 可选条件
- 🔧 **网络**: 能够访问PyPI和HuggingFace（或配置镜像）
- 🔧 **权限**: 有conda环境创建权限（通常不需要root）

---

## 🚀 方法1: 使用自动化脚本（推荐）

### 步骤1: 复制文件到目标机器

将以下文件复制到目标机器的YOLO-World项目根目录：

```bash
# 需要复制的文件
├── setup_py39_env_portable.sh    # 自动化安装脚本（新版）
├── configs/ours/yolo_world_l_with_conch.py    # Conch配置文件
├── yolo_world/models/backbones/mm_backbone.py  # 包含ConchLanguageBackbone
└── requirements/basic_requirements.txt         # 依赖列表
```

### 步骤2: 运行安装脚本

```bash
# 进入项目目录
cd /path/to/YOLO-World

# 添加执行权限
chmod +x setup_py39_env_portable.sh

# 运行脚本
bash setup_py39_env_portable.sh
```

**脚本会自动**：
- ✅ 检测Conda安装路径
- ✅ 检测CUDA版本并选择匹配的PyTorch
- ✅ 检测磁盘空间
- ✅ 创建Python 3.9环境
- ✅ 安装所有依赖
- ✅ 验证安装

### 步骤3: 验证安装

```bash
# 激活环境
conda activate yolo-world-py39

# 测试Conch
python -c "from conch.open_clip_custom import get_tokenizer; print('✅ Conch可用')"

# 测试YOLO-World
python -c "import mmcv, mmdet, mmyolo; print('✅ YOLO-World可用')"
```

---

## 🛠️ 方法2: 手动安装（适用于特殊环境）

### 步骤1: 创建环境

```bash
conda create -n yolo-world-py39 python=3.9 -y
conda activate yolo-world-py39
```

### 步骤2: 安装PyTorch

根据CUDA版本选择：

**CUDA 11.x**:
```bash
pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 torchaudio==2.0.2 \
    --index-url https://download.pytorch.org/whl/cu117
```

**CUDA 12.x**:
```bash
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    --index-url https://download.pytorch.org/whl/cu118
```

### 步骤3: 安装核心依赖

```bash
# 降级numpy
pip install "numpy<2.0"

# 安装MMCV（根据CUDA版本选择）
pip install mmcv==2.0.0 -f https://download.openmmlab.com/mmcv/dist/cu117/torch2.0/index.html

# 安装OpenMMLab组件
pip install mmdet==3.0.0
pip install mmyolo==0.6.0
pip install mmengine>=0.7.1
```

### 步骤4: 安装Conch

```bash
# 降级transformers（兼容性）
pip install "transformers<4.46.0"

# 安装Conch
pip install conch-fork peft
```

### 步骤5: 安装YOLO-World项目

```bash
cd /path/to/YOLO-World
pip install -e .
```

---

## 🔧 环境导出与导入（方法3）

### 在源机器上导出

```bash
# 激活环境
conda activate yolo-world-py39

# 导出完整环境（包含所有依赖版本）
conda env export > yolo-world-py39-env.yml

# 或者只导出pip包列表
pip freeze > yolo-world-py39-requirements.txt
```

### 在目标机器上导入

**使用conda环境文件**（更精确）：
```bash
# 从yml文件创建环境
conda env create -f yolo-world-py39-env.yml

# 激活
conda activate yolo-world-py39
```

**使用pip requirements**（更灵活）：
```bash
# 先创建Python 3.9环境
conda create -n yolo-world-py39 python=3.9 -y
conda activate yolo-world-py39

# 安装依赖
pip install -r yolo-world-py39-requirements.txt
```

⚠️ **注意**: 完整环境导出可能包含系统特定的包，建议使用方法1或方法2。

---

## 🌐 网络受限环境配置

### 配置PyPI镜像（国内机器）

```bash
# 清华镜像
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 阿里镜像
pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/
```

### 离线安装

1. **在有网络的机器上下载所有包**：
```bash
pip download -r requirements.txt -d ./packages/
```

2. **复制packages目录到目标机器**

3. **离线安装**：
```bash
pip install --no-index --find-links=./packages/ -r requirements.txt
```

---

## ✅ 验证清单

安装完成后，运行以下检查：

```bash
# 激活环境
conda activate yolo-world-py39

# 1. 检查Python版本
python --version  # 应该是 3.9.x

# 2. 检查PyTorch和CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}, {torch.version.cuda}')"

# 3. 检查OpenMMLab
python -c "import mmcv; print(f'MMCV: {mmcv.__version__}')"
python -c "import mmdet; print(f'MMDet: {mmdet.__version__}')"
python -c "import mmyolo; print(f'MMYOLO: {mmyolo.__version__}')"

# 4. 检查Conch
python -c "from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer; print('✅ Conch可用')"

# 5. 检查numpy版本（必须<2.0）
python -c "import numpy; print(f'numpy: {numpy.__version__}')"

# 6. 检查transformers版本（必须<4.46）
python -c "import transformers; print(f'transformers: {transformers.__version__}')"
```

### 预期输出

```
Python: 3.9.13
PyTorch: 2.0.1+cu117
CUDA: True, 11.7
MMCV: 2.0.0
MMDet: 3.0.0
MMYOLO: 0.6.0
✅ Conch可用
numpy: 1.26.4
transformers: 4.45.2
```

---

## 🐛 常见问题

### 1. CUDA版本不匹配

**问题**: `RuntimeError: CUDA error: no kernel image is available`

**解决**:
```bash
# 重新安装匹配的PyTorch版本
# 先检查CUDA版本
nvidia-smi

# 然后安装对应版本（参考步骤2）
```

### 2. numpy版本冲突

**问题**: `A module that was compiled using NumPy 1.x cannot be run in NumPy 2.0`

**解决**:
```bash
pip install "numpy<2.0" --force-reinstall
```

### 3. transformers版本冲突

**问题**: `ImportError: BatchEncoding requires PyTorch >= 2.1`

**解决**:
```bash
pip install "transformers<4.46.0" --force-reinstall
```

### 4. MMCV安装失败

**问题**: `No matching distribution found for mmcv==2.0.0`

**解决**:
```bash
# 使用OpenMMLab官方源
pip install mmcv==2.0.0 -f https://download.openmmlab.com/mmcv/dist/cu117/torch2.0/index.html

# 或者从源码编译（较慢）
pip install mmcv==2.0.0
```

### 5. Conch模型下载失败

**问题**: `Connection timeout when downloading from HuggingFace`

**解决**:
```bash
# 设置HuggingFace镜像（国内）
export HF_ENDPOINT=https://hf-mirror.com

# 或手动下载模型后指定路径
```

---

## 📊 机器兼容性表

| 配置项 | 最低要求 | 推荐配置 | 已测试 |
|--------|---------|----------|--------|
| OS | CentOS 7 / Ubuntu 18.04 | CentOS 7+ / Ubuntu 20.04+ | ✅ CentOS 7 |
| Python | 3.9 | 3.9.13 | ✅ 3.9.13 |
| CUDA | 11.3 | 11.6-11.8 | ✅ 11.7 |
| PyTorch | 2.0.1 | 2.0.1 | ✅ 2.0.1+cu117 |
| GPU | Compute 7.0+ | V100/A100/RTX30xx+ | ✅ A100 |
| 内存 | 16GB | 32GB+ | ✅ 32GB |
| 磁盘 | 5GB | 10GB+ | ✅ 充足 |

---

## 📦 完整文件清单

需要迁移的核心文件：

```
YOLO-World/
├── setup_py39_env_portable.sh          # ⭐ 自动化安装脚本
├── MIGRATION_GUIDE.md                  # 📖 本迁移指南
│
├── configs/ours/
│   └── yolo_world_l_with_conch.py     # Conch配置
│
├── yolo_world/models/backbones/
│   └── mm_backbone.py                  # 包含ConchLanguageBackbone实现
│
├── requirements/
│   └── basic_requirements.txt          # 基础依赖
│
├── tools/
│   ├── train.py                        # 训练脚本
│   └── dist_train.sh                   # 分布式训练脚本
│
└── data/texts/
    └── 24_classes_name.json            # 类别文本定义
```

---

## 🎯 快速开始（迁移后）

```bash
# 1. 激活环境
conda activate yolo-world-py39

# 2. 进入项目目录
cd /path/to/YOLO-World

# 3. 开始训练
./tools/dist_train.sh configs/ours/yolo_world_l_with_conch.py 8 --amp

# 4. 如需切换回原环境
conda deactivate
```

---

## 💡 最佳实践

1. **测试环境隔离**: 先在测试机器上验证，再部署到生产环境
2. **版本锁定**: 使用 `pip freeze` 记录确切的包版本
3. **文档记录**: 记录特殊配置和修改
4. **备份配置**: 保存工作环境的配置文件
5. **渐进迁移**: 先迁移依赖，再迁移代码，最后迁移数据

---

## 📞 获取帮助

如遇到问题：
1. 检查本文档的"常见问题"部分
2. 查看 `CLAUDE.md` 中的配置说明
3. 检查环境变量和路径配置
4. 验证CUDA和GPU驱动版本

---

**更新时间**: 2025-10-15
**版本**: 1.0
**适用于**: YOLO-World + Conch集成
