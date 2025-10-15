#!/bin/bash
################################################################################
# YOLO-World Conch环境自动化安装脚本
# 版本: 2.0 (完全自动化，版本锁定)
#
# 此脚本将创建一个与已验证环境完全相同的Python 3.9环境
# 所有包版本均已测试可用
#
# 使用方法:
#   bash setup_conch_env.sh
#
# 兼容性:
#   - CUDA 11.6-11.8
#   - CentOS 7+ / Ubuntu 18.04+
#   - 需要conda环境
#
# 更新时间: 2025-10-15
################################################################################

set -e  # 遇到错误立即退出

# ============================================================================
# 颜色定义
# ============================================================================
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# ============================================================================
# 打印函数
# ============================================================================
print_header() {
    echo -e "${BLUE}=====================================================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}=====================================================================${NC}"
}

print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ️  $1${NC}"
}

# ============================================================================
# 环境配置（已验证的版本）
# ============================================================================
ENV_NAME="yolo-world-py39"
PYTHON_VERSION="3.9.13"

# PyTorch (已验证)
TORCH_VERSION="2.0.1"
TORCH_CUDA="cu117"
TORCHVISION_VERSION="0.15.2"
TORCHAUDIO_VERSION="2.0.2"

# Core packages (已验证)
NUMPY_VERSION="1.26.4"
TRANSFORMERS_VERSION="4.45.2"
MMCV_VERSION="2.0.0"
MMDET_VERSION="3.0.0"
MMYOLO_VERSION="0.6.0"
MMENGINE_VERSION="0.10.7"
PEFT_VERSION="0.17.1"

# ============================================================================
# 欢迎信息
# ============================================================================
clear
print_header "YOLO-World Conch 环境自动化安装"
echo ""
echo -e "${GREEN}此脚本将自动创建并配置 Conch 训练环境${NC}"
echo ""
echo "📋 环境配置:"
echo "  - Python: $PYTHON_VERSION"
echo "  - PyTorch: $TORCH_VERSION+$TORCH_CUDA"
echo "  - MMCV: $MMCV_VERSION"
echo "  - Conch: conch-fork"
echo ""
echo "⏱️  预计时间: 10-15 分钟"
echo "💾 磁盘占用: ~4GB"
echo ""
print_warning "原有环境不会受到影响"
echo ""
read -p "按 Enter 继续安装，或 Ctrl+C 取消..."

# ============================================================================
# 步骤 0: 环境检测
# ============================================================================
print_header "步骤 0/6: 环境检测"

# 检测项目路径
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="${SCRIPT_DIR}"
print_info "项目路径: $PROJECT_DIR"

# 检测 Conda
if [ -z "$CONDA_PREFIX" ]; then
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
            break
        fi
    done

    if [ -z "$CONDA_PATH" ]; then
        print_error "未找到 Conda 安装"
        echo "请安装 Anaconda 或 Miniconda"
        exit 1
    fi
else
    CONDA_PATH="${CONDA_PREFIX%/envs/*}"
fi
print_success "Conda 路径: $CONDA_PATH"

# 检测 CUDA
if command -v nvidia-smi &> /dev/null; then
    CUDA_VERSION=$(nvidia-smi | grep -oP 'CUDA Version: \K[0-9]+\.[0-9]+' | head -1)
    print_success "CUDA 版本: $CUDA_VERSION"

    if [[ ! "$CUDA_VERSION" =~ ^11\.[6-9]|^11\.1[0-9]|^12\. ]]; then
        print_warning "CUDA版本 $CUDA_VERSION 可能不完全兼容，推荐 11.6-12.x"
        read -p "是否继续? (y/n) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
    fi
else
    print_warning "未检测到 nvidia-smi，将安装 CPU 版本"
    TORCH_CUDA="cpu"
fi

# 检测磁盘空间
available_space=$(df "$CONDA_PATH" | tail -1 | awk '{print $4}')
available_gb=$(($available_space / 1024 / 1024))
print_info "可用磁盘: ${available_gb} GB"

if [ $available_space -lt 5242880 ]; then
    print_warning "磁盘空间不足 5GB"
    echo "建议运行: conda clean -a && pip cache purge"
    read -p "是否继续? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

print_success "环境检测完成"
echo ""

# ============================================================================
# 步骤 1: 创建 Python 环境
# ============================================================================
print_header "步骤 1/6: 创建 Python $PYTHON_VERSION 环境"

# Source conda
source "$CONDA_PATH/etc/profile.d/conda.sh"

# 检查环境是否已存在
if conda env list | grep -q "^$ENV_NAME "; then
    print_warning "环境 $ENV_NAME 已存在"
    read -p "是否删除并重建? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        conda env remove -n $ENV_NAME -y
        print_success "已删除旧环境"
    else
        print_error "安装取消"
        exit 1
    fi
fi

print_info "创建环境: $ENV_NAME (Python $PYTHON_VERSION)"
conda create -n $ENV_NAME python=$PYTHON_VERSION -y > /dev/null 2>&1
print_success "环境创建成功"

# 激活环境
conda activate $ENV_NAME
print_success "环境已激活: $(which python)"
python --version

echo ""

# ============================================================================
# 步骤 2: 安装 PyTorch
# ============================================================================
print_header "步骤 2/6: 安装 PyTorch $TORCH_VERSION+$TORCH_CUDA"

print_info "下载 PyTorch (~2GB)，请耐心等待..."

if [ "$TORCH_CUDA" = "cpu" ]; then
    pip install torch==${TORCH_VERSION} \
        torchvision==${TORCHVISION_VERSION} \
        torchaudio==${TORCHAUDIO_VERSION} \
        --index-url https://download.pytorch.org/whl/cpu \
        --quiet
else
    pip install torch==${TORCH_VERSION}+${TORCH_CUDA} \
        torchvision==${TORCHVISION_VERSION}+${TORCH_CUDA} \
        torchaudio==${TORCHAUDIO_VERSION} \
        --index-url https://download.pytorch.org/whl/${TORCH_CUDA} \
        --quiet
fi

# 验证安装
print_info "验证 PyTorch 安装..."
python -c "import torch; assert torch.__version__.startswith('$TORCH_VERSION'), 'PyTorch版本不匹配'" && \
python -c "import torch; print(f'  版本: {torch.__version__}')" && \
python -c "import torch; print(f'  CUDA: {torch.cuda.is_available()}')" && \
python -c "import torch; print(f'  设备数: {torch.cuda.device_count() if torch.cuda.is_available() else 0}')" && \
print_success "PyTorch 安装成功"

echo ""

# ============================================================================
# 步骤 3: 安装 numpy 和 transformers
# ============================================================================
print_header "步骤 3/6: 安装 numpy 和 transformers"

print_info "安装 numpy==$NUMPY_VERSION"
pip install numpy==$NUMPY_VERSION --quiet
python -c "import numpy; print(f'  numpy: {numpy.__version__}')"
print_success "numpy 安装成功"

print_info "安装 transformers==$TRANSFORMERS_VERSION"
pip install transformers==$TRANSFORMERS_VERSION --quiet
python -c "import transformers; print(f'  transformers: {transformers.__version__}')"
print_success "transformers 安装成功"

echo ""

# ============================================================================
# 步骤 4: 安装 OpenMMLab 组件
# ============================================================================
print_header "步骤 4/6: 安装 OpenMMLab 组件"

print_info "安装 MMCV $MMCV_VERSION"
if [ "$TORCH_CUDA" = "cpu" ]; then
    pip install mmcv==$MMCV_VERSION --quiet
else
    pip install mmcv==$MMCV_VERSION \
        -f https://download.openmmlab.com/mmcv/dist/${TORCH_CUDA}/torch${TORCH_VERSION}/index.html \
        --quiet
fi
python -c "import mmcv; print(f'  MMCV: {mmcv.__version__}')"
print_success "MMCV 安装成功"

print_info "安装 MMDetection $MMDET_VERSION"
pip install mmdet==$MMDET_VERSION --quiet
python -c "import mmdet; print(f'  MMDetection: {mmdet.__version__}')"
print_success "MMDetection 安装成功"

print_info "安装 MMYOLO $MMYOLO_VERSION"
pip install mmyolo==$MMYOLO_VERSION --quiet
python -c "import mmyolo; print(f'  MMYOLO: {mmyolo.__version__}')"
print_success "MMYOLO 安装成功"

print_info "安装 MMEngine $MMENGINE_VERSION"
pip install mmengine==$MMENGINE_VERSION --quiet
python -c "import mmengine; print(f'  MMEngine: {mmengine.__version__}')"
print_success "MMEngine 安装成功"

echo ""

# ============================================================================
# 步骤 5: 安装 YOLO-World 项目
# ============================================================================
print_header "步骤 5/6: 安装 YOLO-World 项目"

cd "$PROJECT_DIR"

# 安装 requirements
if [ -f "requirements/basic_requirements.txt" ]; then
    print_info "安装项目依赖..."
    pip install -r requirements/basic_requirements.txt --quiet
    print_success "项目依赖安装完成"
fi

# 安装项目
if [ -f "setup.py" ]; then
    print_info "安装 YOLO-World (可编辑模式)..."
    pip install -e . --quiet
    print_success "YOLO-World 安装成功"
else
    print_warning "未找到 setup.py，跳过项目安装"
fi

echo ""

# ============================================================================
# 步骤 6: 安装 Conch
# ============================================================================
print_header "步骤 6/6: 安装 Conch 及相关包"

print_info "安装 peft $PEFT_VERSION"
pip install peft==$PEFT_VERSION --quiet
python -c "import peft; print(f'  peft: {peft.__version__}')"
print_success "peft 安装成功"

print_info "安装 conch-fork"
pip install conch-fork --quiet
python -c "from conch.open_clip_custom import get_tokenizer; print('  conch-fork: 已安装')"
print_success "conch-fork 安装成功"

echo ""

# ============================================================================
# 完成 - 显示总结
# ============================================================================
print_header "安装完成！"

echo ""
echo -e "${GREEN}📋 环境信息:${NC}"
echo "  环境名称: $ENV_NAME"
python --version | sed 's/^/  /'
python -c "import torch; print(f'  PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import numpy; print(f'  numpy: {numpy.__version__}')"
python -c "import transformers; print(f'  transformers: {transformers.__version__}')"
python -c "import mmcv, mmdet, mmyolo, mmengine; print(f'  MMCV: {mmcv.__version__}, MMDet: {mmdet.__version__}, MMYOLO: {mmyolo.__version__}')"
python -c "import peft; print(f'  peft: {peft.__version__}')"
python -c "from conch.open_clip_custom import get_tokenizer; print('  conch-fork: ✓')"

echo ""
echo -e "${GREEN}🎯 使用方法:${NC}"
echo ""
echo "  # 1. 激活环境"
echo "  conda activate $ENV_NAME"
echo ""
echo "  # 2. 训练 (使用 Conch)"
echo "  cd $PROJECT_DIR"
echo "  ./tools/dist_train.sh configs/ours/yolo_world_l_with_conch.py 8 --amp"
echo ""
echo "  # 3. 提取 Conch 特征 (可选，降低显存)"
echo "  python tools/extract_text_features.py \\"
echo "      --text-path data/texts/24_classes_name.json \\"
echo "      --output embeddings/conch_24_classes.pth \\"
echo "      --encoder conch"
echo ""
echo "  # 4. 使用预计算特征训练 (可选)"
echo "  ./tools/dist_train.sh configs/ours/yolo_world_l_precomputed_conch.py 8 --amp"
echo ""
echo -e "${GREEN}💡 其他命令:${NC}"
echo ""
echo "  # 切换回原环境"
echo "  conda deactivate"
echo ""
echo "  # 删除此环境"
echo "  conda env remove -n $ENV_NAME"
echo ""
echo -e "${GREEN}📚 参考文档:${NC}"
echo "  - CLAUDE.md (项目指导)"
echo "  - MIGRATION_GUIDE.md (迁移指南)"
echo "  - PROJECT_STATUS.md (项目状态)"
echo ""
print_success "环境 $ENV_NAME 已就绪！"
echo ""
