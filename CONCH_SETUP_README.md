# Conch环境快速安装指南

本指南提供最简单的方式在任何兼容机器上安装Conch训练环境。

---

## 🚀 一键安装（推荐）

### 在当前机器安装

```bash
cd /root/code/YOLO-World
bash setup_conch_env.sh
```

**就这么简单！** 脚本会自动：
- ✅ 检测系统环境（Conda、CUDA、磁盘空间）
- ✅ 创建Python 3.9环境
- ✅ 安装所有依赖（版本已锁定并验证）
- ✅ 配置Conch支持
- ✅ 验证安装

**预计时间**: 10-15分钟
**无需交互**: 全自动安装

---

## 📦 迁移到其他机器

### 步骤1: 复制文件

将以下文件复制到目标机器：

```bash
# 核心文件
setup_conch_env.sh                          # ⭐ 自动安装脚本
configs/ours/yolo_world_l_with_conch.py    # Conch配置
yolo_world/models/backbones/mm_backbone.py  # ConchLanguageBackbone
requirements/basic_requirements.txt         # 依赖列表

# 可选文档
CONCH_SETUP_README.md                       # 本文档
MIGRATION_GUIDE.md                          # 详细迁移指南
```

### 步骤2: 运行安装

```bash
# 在目标机器上
cd /path/to/YOLO-World
bash setup_conch_env.sh
```

搞定！

---

## ✅ 验证安装

安装完成后运行：

```bash
# 激活环境
conda activate yolo-world-py39

# 快速验证
python -c "
from conch.open_clip_custom import get_tokenizer
import torch, mmcv, mmdet, mmyolo
print('✅ 所有组件正常')
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
print(f'MMCV: {mmcv.__version__}')
"
```

---

## 🎯 开始训练

```bash
# 激活环境
conda activate yolo-world-py39

# 训练（动态Conch编码）
./tools/dist_train.sh configs/ours/yolo_world_l_with_conch.py 8 --amp

# 或者使用预计算特征（更快，更省显存）
python tools/extract_text_features.py \
    --text-path data/texts/24_classes_name.json \
    --output embeddings/conch_24_classes.pth \
    --encoder conch

./tools/dist_train.sh configs/ours/yolo_world_l_precomputed_conch.py 8 --amp
```

---

## 📊 安装的包版本（已验证）

脚本会安装以下经过验证的版本：

| 包 | 版本 | 说明 |
|----|------|------|
| Python | 3.9.13 | Conch要求 |
| PyTorch | 2.0.1+cu117 | 稳定版 |
| numpy | 1.26.4 | <2.0必需 |
| transformers | 4.45.2 | <4.46必需 |
| MMCV | 2.0.0 | 核心依赖 |
| MMDetection | 3.0.0 | 检测框架 |
| MMYOLO | 0.6.0 | YOLO实现 |
| MMEngine | 0.10.7 | 引擎 |
| peft | 0.17.1 | LoRA支持 |
| conch-fork | latest | Conch模型 |

---

## 🔧 系统要求

### 必需
- Linux (CentOS 7+ / Ubuntu 18.04+)
- Conda (Anaconda/Miniconda)
- CUDA 11.6+ 或 12.x
- 至少5GB磁盘空间

### 推荐
- CUDA 11.7-11.8
- GPU with 24GB+ VRAM
- 16GB+ 系统内存

---

## 🐛 常见问题

### 1. conda: command not found

**解决**:
```bash
# 找到你的conda路径
export PATH="/path/to/anaconda3/bin:$PATH"

# 或者
source /path/to/anaconda3/etc/profile.d/conda.sh
```

### 2. CUDA版本不匹配

脚本会自动检测CUDA版本。如果提示不兼容：
- 确认CUDA 11.6+
- 或使用CPU版本（自动降级）

### 3. 磁盘空间不足

**清理缓存**:
```bash
conda clean -a
pip cache purge
```

### 4. 网络问题（国内）

**配置PyPI镜像**:
```bash
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

然后重新运行脚本。

---

## 📂 相关文件说明

| 文件 | 用途 |
|------|------|
| `setup_conch_env.sh` | ⭐ 自动安装脚本（完全自动化） |
| `setup_py39_env.sh` | 原始版本（需要手动步骤） |
| `setup_py39_env_portable.sh` | 可移植版本（自动检测） |
| `CONCH_SETUP_README.md` | 📖 本快速指南 |
| `MIGRATION_GUIDE.md` | 📖 详细迁移指南 |
| `PROJECT_STATUS.md` | 📖 项目状态总结 |
| `CLAUDE.md` | 📖 完整项目文档 |

**推荐使用**: `setup_conch_env.sh` （最新、最自动化）

---

## 💡 专家提示

### 显存优化

如果显存不足，使用预计算特征：

```bash
# 1. 提取Conch特征（只需一次）
conda activate yolo-world-py39
python tools/extract_text_features.py \
    --text-path data/texts/24_classes_name.json \
    --output embeddings/conch_24_classes.pth \
    --encoder conch

# 2. 使用预计算特征训练（节省2-4GB显存）
./tools/dist_train.sh configs/ours/yolo_world_l_precomputed_conch.py 8 --amp
```

### 多机器管理

如果有多台机器：

1. 在一台机器上运行 `setup_conch_env.sh`
2. 验证环境正常
3. 复制脚本到其他机器
4. 在其他机器上运行相同脚本

所有机器都会得到完全相同的环境！

### 环境导出（高级）

如需手动控制：

```bash
# 导出环境
conda activate yolo-world-py39
conda env export > conch-env.yml

# 在其他机器导入
conda env create -f conch-env.yml
```

---

## 🎓 学习资源

- **配置详解**: 查看 `configs/ours/yolo_world_l_with_conch.py` 的注释
- **架构说明**: 阅读 `CLAUDE.md` 的"架构概览"部分
- **迁移案例**: 参考 `MIGRATION_GUIDE.md` 的完整流程

---

## 📞 获取帮助

如遇问题：

1. 查看脚本输出的错误信息
2. 检查本文档"常见问题"部分
3. 参考 `MIGRATION_GUIDE.md` 的故障排查
4. 验证CUDA和GPU驱动版本

---

## 📝 更新日志

### v2.0 (2025-10-15)
- ✨ 完全自动化安装
- 🔒 版本锁定（所有包版本已验证）
- 🎨 彩色输出和进度提示
- 🛡️ 全面的错误检测
- 📊 安装后验证

### v1.0 (2025-10-14)
- 初始版本

---

**享受使用Conch进行医学细胞检测！** 🔬🤖
