#!/bin/bash
# Python 3.9 环境自动创建脚本
# 用于支持 Conch 文本编码器

set -e  # 遇到错误立即退出

echo "======================================================================"
echo "      YOLO-World Python 3.9 环境创建"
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

# 检查磁盘空间
echo "检查磁盘空间..."
available_space=$(df /root/anaconda3 | tail -1 | awk '{print $4}')
echo "可用空间: $(($available_space / 1024 / 1024)) GB"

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

# ============ 步骤 1: 创建环境 ============
echo ""
echo "======================================================================"
echo "步骤 1/5: 创建 Python 3.9 环境"
echo "======================================================================"
conda create -n yolo-world-py39 python=3.9 -y
echo "✅ 环境创建成功"

# 激活环境
echo ""
echo "激活新环境..."
source /root/anaconda3/etc/profile.d/conda.sh
conda activate yolo-world-py39
echo "✅ 环境已激活: $(which python)"
python --version

# ============ 步骤 2: 安装 PyTorch ============
echo ""
echo "======================================================================"
echo "步骤 2/5: 安装 PyTorch 1.12.1 + CUDA 11.6"
echo "======================================================================"
echo "下载大小: ~2GB，请耐心等待..."
pip install torch==1.12.1+cu116 torchvision==0.13.1+cu116 torchaudio==0.12.1+cu116 \
    -f https://download.pytorch.org/whl/torch_stable.html

echo ""
echo "验证 PyTorch 安装..."
python -c "import torch; print(f'✅ PyTorch: {torch.__version__}'); print(f'✅ CUDA available: {torch.cuda.is_available()}'); print(f'✅ CUDA version: {torch.version.cuda}')"

# ============ 步骤 3: 安装基础依赖 ============
echo ""
echo "======================================================================"
echo "步骤 3/5: 安装项目基础依赖"
echo "======================================================================"
cd /root/code/YOLO-World

# 安装基础依赖
echo "安装 requirements/basic_requirements.txt..."
pip install -r requirements/basic_requirements.txt

echo "✅ 基础依赖安装完成"

# ============ 步骤 4: 安装项目 ============
echo ""
echo "======================================================================"
echo "步骤 4/5: 安装 YOLO-World 项目（可编辑模式）"
echo "======================================================================"
pip install -e .

echo ""
echo "验证核心包安装..."
python -c "import mmcv; print(f'✅ MMCV: {mmcv.__version__}')"
python -c "import mmdet; print(f'✅ MMDetection: {mmdet.__version__}')"
python -c "import mmyolo; print(f'✅ MMYOLO: {mmyolo.__version__}')"
python -c "import mmengine; print(f'✅ MMEngine: {mmengine.__version__}')"

# ============ 步骤 5: 安装 Conch ============
echo ""
echo "======================================================================"
echo "步骤 5/5: 安装 Conch 包"
echo "======================================================================"
pip install conch-fork

echo ""
echo "验证 Conch 安装..."
python -c "from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer; print('✅ Conch 包安装成功')"

# ============ 完成 ============
echo ""
echo "======================================================================"
echo "           ✅ 环境创建完成！"
echo "======================================================================"
echo ""
echo "📋 环境信息:"
python --version
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import mmcv, mmdet, mmyolo; print(f'MMCV: {mmcv.__version__}, MMDet: {mmdet.__version__}, MMYOLO: {mmyolo.__version__}')"
echo ""
echo "🎯 使用方法:"
echo ""
echo "  # 激活新环境"
echo "  conda activate yolo-world-py39"
echo ""
echo "  # 测试 Conch（需要 HuggingFace token）"
echo "  export HF_TOKEN='your_token'"
echo "  python test_conch_integration.py"
echo ""
echo "  # 使用 Conch 训练"
echo "  ./tools/dist_train.sh configs/ours/yolo_world_l_with_conch.py 8 --amp"
echo ""
echo "📚 文档:"
echo "  - 集成指南: docs/CONCH_INTEGRATION.md"
echo "  - 环境分析: PYTHON39_UPGRADE_ANALYSIS.md"
echo ""
echo "💡 切换回原环境:"
echo "  conda activate yolo-world"
echo ""
echo "======================================================================"
