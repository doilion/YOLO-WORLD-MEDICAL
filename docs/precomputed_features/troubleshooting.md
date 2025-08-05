# 🔍 问题排查手册 - 快速解决常见问题

> **目标**: 提供全面的问题诊断和解决方案，帮助用户快速排除预计算文本特征使用过程中的各种问题。

## 🚨 快速诊断工具

### ⚡ 一键健康检查

运行以下脚本进行系统自检：

```bash
# 创建健康检查脚本
cat > check_precomputed_features.py << 'EOF'
#!/usr/bin/env python
"""预计算文本特征系统健康检查"""

import os
import torch
import sys
from pathlib import Path

def health_check():
    print("🔍 预计算文本特征系统健康检查")
    print("=" * 50)
    
    issues = []
    
    # 1. 检查环境
    print("1️⃣  环境检查...")
    try:
        import transformers
        print(f"   ✅ Transformers: {transformers.__version__}")
    except ImportError:
        issues.append("❌ 缺少transformers库")
    
    # 2. 检查核心文件
    print("2️⃣  文件检查...")
    critical_files = [
        'tools/extract_text_features.py',
        'data/texts/24_classes_name.json',
        'yolo_world/models/backbones/mm_backbone.py'
    ]
    
    for file_path in critical_files:
        if os.path.exists(file_path):
            print(f"   ✅ {file_path}")
        else:
            issues.append(f"❌ 缺少文件: {file_path}")
    
    # 3. 检查特征文件
    print("3️⃣  特征文件检查...")
    feature_dir = Path('embeddings')
    if feature_dir.exists():
        feature_files = list(feature_dir.glob('*.pth'))
        if feature_files:
            for f in feature_files:
                try:
                    features = torch.load(f, map_location='cpu')
                    print(f"   ✅ {f.name}: {len(features)} 个特征")
                except Exception as e:
                    issues.append(f"❌ 特征文件损坏: {f.name}")
        else:
            issues.append("⚠️  未找到特征文件，请先运行特征提取")
    else:
        issues.append("⚠️  embeddings目录不存在")
    
    # 4. 检查配置文件
    print("4️⃣  配置文件检查...")
    config_file = 'configs/ours/yolo_world_l_static_features.py'
    if os.path.exists(config_file):
        print(f"   ✅ {config_file}")
    else:
        issues.append(f"❌ 配置文件不存在: {config_file}")
    
    # 总结
    print("\n" + "=" * 50)
    if not issues:
        print("🎉 系统健康检查通过！可以正常使用预计算特征。")
        return True
    else:
        print(f"⚠️  发现 {len(issues)} 个问题:")
        for issue in issues:
            print(f"    {issue}")
        return False

if __name__ == '__main__':
    health_check()
EOF

python check_precomputed_features.py
```

---

## 🐛 常见问题分类解决

### 1️⃣ 特征提取阶段问题

#### ❌ 问题: `ModuleNotFoundError: No module named 'transformers'`

**症状**:
```bash
ModuleNotFoundError: No module named 'transformers'
```

**解决方案**:
```bash
# 方案1: 基础安装
pip install transformers torch

# 方案2: 指定版本安装
pip install transformers==4.30.0 torch==2.0.0

# 方案3: 从conda安装
conda install transformers pytorch -c pytorch -c huggingface
```

**验证修复**:
```bash
python -c "import transformers; print('✅ Transformers版本:', transformers.__version__)"
```

---

#### ❌ 问题: `CUDA out of memory`

**症状**:
```bash
RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB
```

**诊断方法**:
```bash
# 查看显存使用
nvidia-smi

# 查看当前显存占用进程
nvidia-smi pmon -i 0
```

**解决方案**:

###### 方案A: 减小批处理大小
```bash
# 大模型使用更小的batch size
python tools/extract_text_features.py \
    --encoder qwen \
    --batch-size 8  # 从默认32减少到8
```

###### 方案B: 使用更轻量的编码器
```bash
# 改用BERT替代大模型
python tools/extract_text_features.py \
    --encoder bert \
    --model-name bert-base-uncased \
    --batch-size 64
```

###### 方案C: 启用混合精度
```bash
# 修改提取脚本使用float16
python tools/extract_text_features.py \
    --encoder qwen \
    --model-name Qwen/Qwen-7B \
    --batch-size 16
```

---

#### ❌ 问题: `KeyError: 'Accessing config attribute failed'`

**症状**:
```bash
KeyError: 'text_encoder'
OSError: Can't load config for 'openai/clip-vit-base-patch32'
```

**解决方案**:

###### 方案A: 检查网络连接
```bash
# 测试HuggingFace连接
curl -I https://huggingface.co/openai/clip-vit-base-patch32

# 设置国内镜像
export HF_ENDPOINT=https://hf-mirror.com
```

###### 方案B: 本地模型使用
```bash
# 下载模型到本地
git lfs clone https://huggingface.co/openai/clip-vit-base-patch32

# 使用本地路径
python tools/extract_text_features.py \
    --encoder clip \
    --model-name ./clip-vit-base-patch32
```

---

### 2️⃣ 训练阶段问题

#### ❌ 问题: `KeyError: 'normal'` (特征查找失败)

**症状**:
```bash
KeyError: 'normal'
  File "yolo_world/models/backbones/mm_backbone.py", line 1021
  text_embeds = torch.stack([text_embed_dict[x.split("/")[0]] for x in text])
```

**诊断方法**:
```python
# 检查特征文件内容
python -c "
import torch
features = torch.load('embeddings/medical_features.pth', map_location='cpu')
print('特征文件中的类别:', list(features.keys())[:10])
"

# 检查类别文本文件
python -c "
import json
with open('data/texts/24_classes_name.json', 'r') as f:
    texts = json.load(f)
    print('类别文本文件中的前5个类别:', [t[0] for t in texts[:5]])
"
```

**解决方案**:

###### 方案A: 重新提取特征确保一致性
```bash
# 确保使用相同的文本文件
python tools/extract_text_features.py \
    --text-path data/texts/24_classes_name.json \
    --output embeddings/medical_features.pth \
    --encoder clip

# 验证特征和文本一致性
python -c "
import torch, json
features = torch.load('embeddings/medical_features.pth', map_location='cpu')
with open('data/texts/24_classes_name.json', 'r') as f:
    texts = json.load(f)

feature_keys = set(features.keys())
text_keys = set([t[0] for t in texts])
missing = text_keys - feature_keys
if missing:
    print('❌ 缺失特征:', missing)
else:
    print('✅ 特征和文本完全匹配')
"
```

###### 方案B: 修复特征文件
```python
# 创建修复脚本
cat > fix_feature_keys.py << 'EOF'
import torch
import json

# 加载现有特征
features = torch.load('embeddings/medical_features.pth', map_location='cpu')

# 加载目标文本
with open('data/texts/24_classes_name.json', 'r') as f:
    texts = json.load(f)

# 修复缺失的键
fixed_features = {}
for i, text_list in enumerate(texts):
    text_key = text_list[0]  # 取第一个文本作为键
    
    # 尝试找到对应的特征
    if text_key in features:
        fixed_features[text_key] = features[text_key]
    else:
        print(f"警告: 未找到 {text_key} 的特征，使用零向量")
        fixed_features[text_key] = torch.zeros(512)

# 保存修复后的特征
torch.save(fixed_features, 'embeddings/medical_features_fixed.pth')
print(f"修复完成，保存了 {len(fixed_features)} 个特征")
EOF

python fix_feature_keys.py
```

---

#### ❌ 问题: 显存使用没有减少

**症状**:
```bash
# 训练时显存仍然很高
nvidia-smi  # 显示16GB占用，而不是预期的12GB
```

**诊断方法**:
```bash
# 检查配置文件是否正确
grep -A 10 -B 5 "text_model" configs/ours/yolo_world_l_static_features.py

# 应该看到:
# text_model=dict(
#     type='PseudoLanguageBackbone',
#     text_embed_path='...'
# )
```

**解决方案**:

###### 方案A: 检查配置文件
```python
# 验证配置是否生效
python -c "
from mmengine.config import Config
cfg = Config.fromfile('configs/ours/yolo_world_l_static_features.py')
text_model = cfg.model.backbone.text_model
print('文本模型类型:', text_model.type)
if text_model.type != 'PseudoLanguageBackbone':
    print('❌ 配置错误，仍在使用原始文本编码器')
else:
    print('✅ 配置正确，使用预计算特征')
"
```

###### 方案B: 强制清理配置
```python
# 编辑配置文件，确保完全替换
# configs/ours/yolo_world_l_static_features.py

# 在文件末尾添加强制覆盖
model = dict(
    backbone=dict(
        text_model=dict(
            _delete_=True,  # 关键：删除继承的配置
            type='PseudoLanguageBackbone',
            text_embed_path='embeddings/medical_features.pth',
        )))
```

---

### 3️⃣ 精度相关问题

#### ❌ 问题: 训练精度显著下降

**症状**:
```bash
# mAP从0.65降到0.45
# 训练loss不收敛
```

**诊断方法**:
```python
# 特征质量检查
python -c "
import torch
features = torch.load('embeddings/medical_features.pth', map_location='cpu')

# 检查特征统计
sample_feat = list(features.values())[0]
print(f'特征维度: {sample_feat.shape}')
print(f'特征范数: {sample_feat.norm():.4f}')
print(f'特征均值: {sample_feat.mean():.4f}')
print(f'特征标准差: {sample_feat.std():.4f}')

# 检查是否有异常值
all_feats = torch.stack(list(features.values()))
print(f'最大值: {all_feats.max():.4f}')
print(f'最小值: {all_feats.min():.4f}')
print(f'是否有NaN: {torch.isnan(all_feats).any()}')
"
```

**解决方案**:

###### 方案A: 特征归一化修复
```python
# 创建特征修复脚本
cat > fix_feature_normalization.py << 'EOF'
import torch

# 加载特征
features = torch.load('embeddings/medical_features.pth', map_location='cpu')

# 修复特征归一化
fixed_features = {}
for key, feat in features.items():
    # 检查并修复异常值
    if torch.isnan(feat).any() or torch.isinf(feat).any():
        print(f"修复异常特征: {key}")
        feat = torch.randn_like(feat) * 0.1
    
    # L2归一化
    feat = feat / feat.norm(p=2)
    fixed_features[key] = feat

# 保存修复后的特征
torch.save(fixed_features, 'embeddings/medical_features_normalized.pth')
print("特征归一化修复完成")
EOF

python fix_feature_normalization.py
```

###### 方案B: 对比原始特征
```python
# 创建特征对比脚本
cat > compare_features.py << 'EOF'
import torch
import sys
sys.path.insert(0, '.')

from yolo_world.models.backbones.mm_backbone import PEFTCLIPLanguageBackbone

# 1. 加载预计算特征
precomputed = torch.load('embeddings/medical_features.pth', map_location='cpu')

# 2. 实时计算特征进行对比
clip_model = PEFTCLIPLanguageBackbone(
    model_name='openai/clip-vit-base-patch32',
    lora_r=8, lora_alpha=16, lora_dropout=0.1,
    lora_target_modules=["q_proj", "v_proj"],
    dropout=0.0, max_length=77
)
clip_model.eval()

# 对比几个关键类别
test_texts = [['normal'], ['ascus'], ['lsil']]
with torch.no_grad():
    realtime_feats = clip_model(test_texts)

# 计算相似度
for i, text_list in enumerate(test_texts):
    text = text_list[0]
    if text in precomputed:
        precomp_feat = precomputed[text]
        realtime_feat = realtime_feats[i, 0]
        
        similarity = torch.cosine_similarity(precomp_feat, realtime_feat, dim=0)
        print(f"{text}: 相似度 {similarity:.4f}")
        
        if similarity < 0.95:
            print(f"  ⚠️  {text} 的特征可能有问题")
EOF

python compare_features.py
```

---

### 4️⃣ 性能优化问题

#### ❌ 问题: 训练速度没有明显提升

**症状**:
```bash
# 预期25%提升，实际只有5%提升
```

**诊断方法**:
```bash
# 检查是否真正使用了预计算特征
python -c "
import torch
from torch.profiler import profile, record_function, ProfilerActivity

# 模拟训练一步的时间分析
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    # 模拟代码
    pass

print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=10))
"
```

**解决方案**:

###### 方案A: IO优化
```bash
# 确保特征文件在SSD上
df -h embeddings/  # 检查存储位置

# 如果在HDD，迁移到SSD
mkdir -p /tmp/embeddings
cp embeddings/*.pth /tmp/embeddings/
# 修改配置文件中的路径
```

###### 方案B: 内存预加载
```python
# 修改PseudoLanguageBackbone，预加载到GPU
class OptimizedPseudoLanguageBackbone(PseudoLanguageBackbone):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 预加载常用特征到GPU
        if torch.cuda.is_available():
            self._gpu_cache = {}
            for key, feat in list(self.text_embed.items())[:10]:  # 预加载前10个
                self._gpu_cache[key] = feat.cuda()
```

---

### 5️⃣ 部署相关问题

#### ❌ 问题: 多GPU训练中特征文件加载失败

**症状**:
```bash
# 分布式训练时部分GPU报错
[ERROR] Failed to load features on GPU:1
```

**解决方案**:

###### 方案A: 统一文件路径
```bash
# 确保所有节点都能访问特征文件
# 使用绝对路径
sed -i 's|embeddings/|/absolute/path/to/embeddings/|g' \
    configs/ours/yolo_world_l_static_features.py
```

###### 方案B: 特征文件复制
```bash
# 在每个GPU节点复制特征文件
for gpu in 0 1 2 3 4 5 6 7; do
    mkdir -p /tmp/gpu${gpu}/embeddings
    cp embeddings/*.pth /tmp/gpu${gpu}/embeddings/
done
```

---

## 🛠️ 高级调试技巧

### 1️⃣ 详细日志诊断

```python
# 启用详细日志
import logging
logging.basicConfig(level=logging.DEBUG)

# 在训练脚本中添加调试信息
def debug_text_features():
    print("🔍 调试文本特征处理...")
    
    # 检查RandomLoadText输出
    print("RandomLoadText输出的文本:", results['texts'][:5])
    
    # 检查PseudoLanguageBackbone输入
    print("PseudoLanguageBackbone输入:", text_input)
    
    # 检查特征查找结果
    print("特征查找结果形状:", text_features.shape)
```

### 2️⃣ 性能Profiling

```python
# 创建性能分析脚本
cat > profile_precomputed_features.py << 'EOF'
import torch
import time
import sys
sys.path.insert(0, '.')

from yolo_world.models.backbones.mm_backbone import PseudoLanguageBackbone

def benchmark_feature_lookup():
    # 加载模型
    model = PseudoLanguageBackbone('embeddings/medical_features.pth')
    
    # 测试数据
    test_texts = [['normal', 'ascus', 'lsil'] * 10]  # 30个类别
    
    # 预热
    for _ in range(10):
        _ = model(test_texts)
    
    # 基准测试
    torch.cuda.synchronize()
    start_time = time.time()
    
    for _ in range(100):
        features = model(test_texts)
    
    torch.cuda.synchronize()
    end_time = time.time()
    
    avg_time = (end_time - start_time) / 100
    print(f"平均查找时间: {avg_time*1000:.2f}ms")
    print(f"吞吐量: {30/avg_time:.1f} texts/second")

if __name__ == '__main__':
    benchmark_feature_lookup()
EOF

python profile_precomputed_features.py
```

### 3️⃣ 内存使用分析

```python
# 内存使用监控
import psutil
import torch

def monitor_memory_usage():
    # 系统内存
    system_mem = psutil.virtual_memory()
    print(f"系统内存使用: {system_mem.percent}%")
    
    # GPU内存
    if torch.cuda.is_available():
        gpu_mem = torch.cuda.memory_allocated() / 1024**3
        gpu_max = torch.cuda.max_memory_allocated() / 1024**3
        print(f"GPU内存使用: {gpu_mem:.2f}GB / 峰值: {gpu_max:.2f}GB")
    
    # 特征文件大小
    import os
    for file in os.listdir('embeddings'):
        if file.endswith('.pth'):
            size = os.path.getsize(f'embeddings/{file}') / 1024**2
            print(f"特征文件 {file}: {size:.2f}MB")
```

---

## 📞 获取帮助

### 🔗 相关文档
- **快速开始**: [🚀 快速开始指南](quickstart.md) - 重新开始配置
- **实施指南**: [🔧 详细实施指南](implementation-guide.md) - 完整配置步骤
- **架构解析**: [🏛️ 技术架构详解](architecture.md) - 深入理解原理

### 💬 社区支持
- **GitHub Issues**: 提交技术问题和bug报告
- **讨论区**: 与其他用户交流使用经验
- **文档反馈**: 如发现文档问题，欢迎指正

### 🔧 专业支持
如果问题仍然无法解决，请提供以下信息：

```bash
# 收集系统信息
cat > system_info.txt << 'EOF'
=== 系统信息 ===
$(uname -a)

=== Python环境 ===
$(python --version)
$(pip list | grep -E "(torch|transformers|mmdet)")

=== CUDA信息 ===
$(nvidia-smi)

=== 错误日志 ===
# 请附上完整的错误堆栈信息

=== 配置文件 ===
# 请附上使用的配置文件内容
EOF
```

---

<div align="center">

**🔍 问题解决了吗？**

如果您的问题已解决，请考虑为文档做出贡献，帮助其他用户！

[📖 返回文档首页](README.md) · [🚀 重新开始](quickstart.md) · [🤖 选择编码器](encoder-options.md)

</div>

---

**💡 预防提示**: 定期运行健康检查脚本，及时发现潜在问题  
**🔄 版本更新**: 保持依赖库版本更新，关注已知问题的修复  
**📊 性能监控**: 使用monitoring工具跟踪训练性能变化