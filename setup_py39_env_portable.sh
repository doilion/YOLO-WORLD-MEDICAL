#!/bin/bash
# Python 3.9 环境自动创建脚本（可移植版本）
# 用于支持 Conch 文本编码器
#
# 使用方法:
#   1. 复制此脚本到目标机器的 YOLO-World 项目根目录
#   2. chmod +x setup_py39_env_portable.sh
#   3. bash setup_py39_env_portable.sh

set -e  # 遇到错误立即退出

echo "======================================================================"
echo "      YOLO-World Python 3.9 环境创建（可移植版本）"
echo "======================================================================"
echo ""
echo "此脚本将创建一个新的 Python 3.9 环境，用于支持 Conch 编码器"
echo "原有的 yolo-world 环境将完全保留"
echo ""
echo "预计时间: 10-15 分钟"
echo "磁盘占用: ~4GB"
echo ""
echo "======================================================================"
echo ""

# ========== 自动检测项目路径 ==========
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="${SCRIPT_DIR}"

echo "📂 检测到项目路径: $PROJECT_DIR"
echo ""

# ========== 检测 conda 安装路径 ==========
if [ -z "$CONDA_PREFIX" ]; then
    echo "🔍 检测 Conda 安装路径..."

    # 尝试常见的 conda 路径
    CONDA_CANDIDATES=(
        "$HOME/anaconda3"
        "$HOME/miniconda3"
        "/opt/anaconda3"
        "/opt/miniconda3"
        "/root/anaconda3"
        "/root/miniconda3"
    )

    CONDA_PATH=""
    for candidate in "${CONDA_CANDIDATES[@]}"; do
        if [ -f "$candidate/etc/profile.d/conda.sh" ]; then
            CONDA_PATH="$candidate"
            echo "✅ 找到 Conda: $CONDA_PATH"
            break
        fi
    done

    if [ -z "$CONDA_PATH" ]; then
        echo "❌ 错误: 未找到 Conda 安装"
        echo "请手动指定 CONDA_PATH，例如:"
        echo "  export CONDA_PATH=/path/to/conda"
        echo "  bash $0"
        exit 1
    fi
else
    CONDA_PATH="${CONDA_PREFIX%/envs/*}"
    echo "✅ 检测到 Conda: $CONDA_PATH"
fi

# ========== 检测 CUDA 版本 ==========
echo ""
echo "🔍 检测 CUDA 版本..."
if command -v nvidia-smi &> /dev/null; then
    CUDA_VERSION=$(nvidia-smi | grep -oP 'CUDA Version: \K[0-9]+\.[0-9]+' | head -1)
    echo "✅ 检测到 CUDA: $CUDA_VERSION"

    # 根据 CUDA 版本选择 PyTorch
    if [[ "$CUDA_VERSION" == 11.* ]]; then
        TORCH_VERSION="2.0.1+cu117"
        TORCH_VISION_VERSION="0.15.2+cu117"
        TORCH_AUDIO_VERSION="2.0.2"
        TORCH_INDEX="https://download.pytorch.org/whl/cu117"
        echo "✅ 将安装 PyTorch 2.0.1 (CUDA 11.7)"
    elif [[ "$CUDA_VERSION" == 12.* ]]; then
        TORCH_VERSION="2.0.1"
        TORCH_VISION_VERSION="0.15.2"
        TORCH_AUDIO_VERSION="2.0.2"
        TORCH_INDEX="https://download.pytorch.org/whl/cu118"
        echo "✅ 将安装 PyTorch 2.0.1 (CUDA 11.8，兼容12.x）"
    else
        echo "⚠️  警告: 未识别的 CUDA 版本，使用默认配置"
        TORCH_VERSION="2.0.1"
        TORCH_VISION_VERSION="0.15.2"
        TORCH_AUDIO_VERSION="2.0.2"
        TORCH_INDEX="https://download.pytorch.org/whl/cu117"
    fi
else
    echo "⚠️  警告: 未检测到 nvidia-smi，将使用 CPU 版本"
    TORCH_VERSION="2.0.1"
    TORCH_VISION_VERSION="0.15.2"
    TORCH_AUDIO_VERSION="2.0.2"
    TORCH_INDEX="https://download.pytorch.org/whl/cpu"
fi

# ========== 检测磁盘空间 ==========
echo ""
echo "🔍 检查磁盘空间..."
available_space=$(df "$CONDA_PATH" | tail -1 | awk '{print $4}')
available_gb=$(($available_space / 1024 / 1024))
echo "可用空间: ${available_gb} GB"

if [ $available_space -lt 5242880 ]; then
    echo "⚠️  警告: 磁盘空间可能不足（需要至少 5GB）"
    echo "建议先清理缓存:"
    echo "  conda clean -a"
    echo "  pip cache purge"
    read -p "是否继续? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# ========== 步骤 1: 创建环境 ==========
echo ""
echo "======================================================================"
echo "步骤 1/5: 创建 Python 3.9 环境"
echo "======================================================================"

# Source conda
source "$CONDA_PATH/etc/profile.d/conda.sh"

# 检查环境是否已存在
if conda env list | grep -q "yolo-world-py39"; then
    echo "⚠️  环境 yolo-world-py39 已存在"
    read -p "是否删除并重建? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        conda env remove -n yolo-world-py39 -y
        echo "✅ 已删除旧环境"
    else
        echo "❌ 取消安装"
        exit 1
    fi
fi

conda create -n yolo-world-py39 python=3.9 -y
echo "✅ 环境创建成功"

# ========== 激活环境 ==========
echo ""
echo "激活新环境..."
conda activate yolo-world-py39
echo "✅ 环境已激活: $(which python)"
python --version

# ========== 步骤 2: 安装 PyTorch ==========
echo ""
echo "======================================================================"
echo "步骤 2/5: 安装 PyTorch $TORCH_VERSION"
echo "======================================================================"
echo "下载大小: ~2GB，请耐心等待..."

pip install torch==${TORCH_VERSION} \
    torchvision==${TORCH_VISION_VERSION} \
    torchaudio==${TORCH_AUDIO_VERSION} \
    --index-url ${TORCH_INDEX}

echo ""
echo "验证 PyTorch 安装..."
python -c "import torch; print(f'✅ PyTorch: {torch.__version__}'); print(f'✅ CUDA available: {torch.cuda.is_available()}'); print(f'✅ CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

# ========== 步骤 3: 降级 numpy ==========
echo ""
echo "======================================================================"
echo "步骤 3/5: 安装兼容的 numpy 版本"
echo "======================================================================"
pip install "numpy<2.0"
echo "✅ numpy 已降级到 1.x"

# ========== 步骤 4: 安装项目依赖 ==========
echo ""
echo "======================================================================"
echo "步骤 4/5: 安装 YOLO-World 项目依赖"
echo "======================================================================"

cd "$PROJECT_DIR"

# 检查 requirements 文件是否存在
if [ -f "requirements/basic_requirements.txt" ]; then
    echo "安装 requirements/basic_requirements.txt..."
    pip install -r requirements/basic_requirements.txt
else
    echo "⚠️  未找到 requirements/basic_requirements.txt"
    echo "安装核心依赖..."
    pip install mmcv==2.0.0 -f https://download.openmmlab.com/mmcv/dist/cu117/torch2.0/index.html
    pip install mmdet==3.0.0
    pip install mmyolo==0.6.0
    pip install mmengine>=0.7.1
fi

# 安装项目（可编辑模式）
if [ -f "setup.py" ]; then
    echo "安装 YOLO-World 项目（可编辑模式）..."
    pip install -e .
else
    echo "⚠️  警告: 未找到 setup.py，跳过项目安装"
fi

echo ""
echo "验证核心包安装..."
python -c "import mmcv; print(f'✅ MMCV: {mmcv.__version__}')" || echo "⚠️  MMCV 未安装"
python -c "import mmdet; print(f'✅ MMDetection: {mmdet.__version__}')" || echo "⚠️  MMDetection 未安装"
python -c "import mmyolo; print(f'✅ MMYOLO: {mmyolo.__version__}')" || echo "⚠️  MMYOLO 未安装"
python -c "import mmengine; print(f'✅ MMEngine: {mmengine.__version__}')" || echo "⚠️  MMEngine 未安装"

# ========== 步骤 5: 安装 Conch ==========
echo ""
echo "======================================================================"
echo "步骤 5/5: 安装 Conch 包"
echo "======================================================================"

# 降级 transformers（兼容 PyTorch 2.0）
pip install "transformers<4.46.0"

# 安装 Conch
pip install conch-fork peft

echo ""
echo "验证 Conch 安装..."
python -c "from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer; print('✅ Conch 包安装成功')"

# ========== 完成 ==========
echo ""
echo "======================================================================"
echo "           ✅ 环境创建完成！"
echo "======================================================================"
echo ""
echo "📋 环境信息:"
python --version
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import mmcv, mmdet, mmyolo; print(f'MMCV: {mmcv.__version__}, MMDet: {mmdet.__version__}, MMYOLO: {mmyolo.__version__}')" || echo "核心包未完整安装"
echo ""
echo "🎯 使用方法:"
echo ""
echo "  # 激活新环境"
echo "  conda activate yolo-world-py39"
echo ""
echo "  # 使用 Conch 训练"
echo "  cd $PROJECT_DIR"
echo "  ./tools/dist_train.sh configs/ours/yolo_world_l_with_conch.py 8 --amp"
echo ""
echo "💡 切换回原环境:"
echo "  conda deactivate"
echo ""
echo "======================================================================"
echo ""
echo "📝 注意事项:"
echo "  1. 需要 HuggingFace token 才能下载 Conch 模型"
echo "  2. 首次训练时会自动下载模型权重（约400MB）"
echo "  3. 如遇到问题，请检查 CUDA 版本和 PyTorch 兼容性"
echo ""
echo "======================================================================"
