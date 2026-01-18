#!/usr/bin/env python
"""
生成CLIP文本嵌入相似度热力图
比较缩写类名和展开类名的语义相似度
"""

import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import CLIPModel, CLIPTokenizer
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_class_names(json_path):
    """加载类名JSON文件"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return [item[0] for item in data]


def get_clip_embeddings(texts, model, tokenizer, device):
    """获取CLIP文本嵌入"""
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        text_features = model.get_text_features(**inputs)
    # L2归一化
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features.cpu().numpy()


def compute_similarity_matrix(embeddings):
    """计算余弦相似度矩阵"""
    return np.dot(embeddings, embeddings.T)


def plot_similarity_heatmap(similarity_matrix, class_names, title, output_path,
                            short_names=None, figsize=(16, 14)):
    """绘制相似度热力图"""
    fig, ax = plt.subplots(figsize=figsize)

    # 使用短名称作为标签（如果提供）
    labels = short_names if short_names else class_names

    # 绘制热力图
    sns.heatmap(
        similarity_matrix,
        xticklabels=labels,
        yticklabels=labels,
        annot=True,
        fmt='.2f',
        cmap='RdYlBu_r',
        vmin=0,
        vmax=1,
        center=0.5,
        square=True,
        linewidths=0.5,
        annot_kws={'size': 7},
        ax=ax
    )

    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Classes', fontsize=12)
    ax.set_ylabel('Classes', fontsize=12)

    # 旋转x轴标签
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def create_short_labels(class_names, max_len=25):
    """创建简短标签用于显示"""
    short_labels = []
    for name in class_names:
        if len(name) > max_len:
            short_labels.append(name[:max_len-3] + '...')
        else:
            short_labels.append(name)
    return short_labels


def main():
    # 路径配置
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 原始缩写类名
    abbr_base_path = os.path.join(base_dir, 'data/text/tct_ngc_v3_base_classes.json')
    abbr_novel_path = os.path.join(base_dir, 'data/text/tct_ngc_v3_novel_classes.json')

    # 展开类名
    expanded_base_path = os.path.join(base_dir, 'data/text/tct_ngc_v3_expanded_base_classes.json')
    expanded_novel_path = os.path.join(base_dir, 'data/text/tct_ngc_v3_expanded_novel_classes.json')

    # 输出目录
    output_dir = os.path.dirname(os.path.abspath(__file__))

    # 加载类名
    print("Loading class names...")
    abbr_base = load_class_names(abbr_base_path)
    abbr_novel = load_class_names(abbr_novel_path)
    expanded_base = load_class_names(expanded_base_path)
    expanded_novel = load_class_names(expanded_novel_path)

    # 合并 base 和 novel
    abbr_all = abbr_base + abbr_novel
    expanded_all = expanded_base + expanded_novel

    print(f"Abbreviated classes: {len(abbr_all)}")
    print(f"Expanded classes: {len(expanded_all)}")

    # 加载CLIP模型
    print("\nLoading CLIP model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model_name = 'openai/clip-vit-base-patch32'
    model = CLIPModel.from_pretrained(model_name).to(device)
    tokenizer = CLIPTokenizer.from_pretrained(model_name)
    model.eval()

    # 获取嵌入
    print("\nComputing embeddings...")
    abbr_embeddings = get_clip_embeddings(abbr_all, model, tokenizer, device)
    expanded_embeddings = get_clip_embeddings(expanded_all, model, tokenizer, device)

    # 计算相似度矩阵
    print("\nComputing similarity matrices...")
    abbr_similarity = compute_similarity_matrix(abbr_embeddings)
    expanded_similarity = compute_similarity_matrix(expanded_embeddings)

    # 创建简短标签
    abbr_short_labels = create_short_labels(abbr_all, max_len=30)
    expanded_short_labels = create_short_labels(expanded_all, max_len=30)

    # 生成热力图
    print("\nGenerating heatmaps...")

    # 1. 缩写类名热力图
    plot_similarity_heatmap(
        abbr_similarity,
        abbr_all,
        'CLIP Text Embedding Similarity - Abbreviated Class Names\n(TCT_NGC V3: 20 Base + 11 Novel)',
        os.path.join(output_dir, 'clip_similarity_abbreviated.png'),
        short_names=abbr_short_labels,
        figsize=(18, 16)
    )

    # 2. 展开类名热力图
    plot_similarity_heatmap(
        expanded_similarity,
        expanded_all,
        'CLIP Text Embedding Similarity - Expanded Class Names\n(TCT_NGC V3: 20 Base + 11 Novel)',
        os.path.join(output_dir, 'clip_similarity_expanded.png'),
        short_names=expanded_short_labels,
        figsize=(18, 16)
    )

    # 3. 仅 Base 类别热力图
    abbr_base_similarity = compute_similarity_matrix(abbr_embeddings[:20])
    expanded_base_similarity = compute_similarity_matrix(expanded_embeddings[:20])

    plot_similarity_heatmap(
        abbr_base_similarity,
        abbr_base,
        'CLIP Text Embedding Similarity - Abbreviated Base Classes\n(TCT_NGC V3: 20 Base)',
        os.path.join(output_dir, 'clip_similarity_abbreviated_base.png'),
        short_names=create_short_labels(abbr_base, max_len=30),
        figsize=(16, 14)
    )

    plot_similarity_heatmap(
        expanded_base_similarity,
        expanded_base,
        'CLIP Text Embedding Similarity - Expanded Base Classes\n(TCT_NGC V3: 20 Base)',
        os.path.join(output_dir, 'clip_similarity_expanded_base.png'),
        short_names=create_short_labels(expanded_base, max_len=30),
        figsize=(16, 14)
    )

    # 4. 仅 Novel 类别热力图
    abbr_novel_similarity = compute_similarity_matrix(abbr_embeddings[20:])
    expanded_novel_similarity = compute_similarity_matrix(expanded_embeddings[20:])

    plot_similarity_heatmap(
        abbr_novel_similarity,
        abbr_novel,
        'CLIP Text Embedding Similarity - Abbreviated Novel Classes\n(TCT_NGC V3: 11 Novel)',
        os.path.join(output_dir, 'clip_similarity_abbreviated_novel.png'),
        short_names=create_short_labels(abbr_novel, max_len=30),
        figsize=(12, 10)
    )

    plot_similarity_heatmap(
        expanded_novel_similarity,
        expanded_novel,
        'CLIP Text Embedding Similarity - Expanded Novel Classes\n(TCT_NGC V3: 11 Novel)',
        os.path.join(output_dir, 'clip_similarity_expanded_novel.png'),
        short_names=create_short_labels(expanded_novel, max_len=30),
        figsize=(12, 10)
    )

    # 5. 跨类型相似度（缩写 vs 展开）
    cross_similarity = np.dot(abbr_embeddings, expanded_embeddings.T)

    fig, ax = plt.subplots(figsize=(18, 16))
    sns.heatmap(
        cross_similarity,
        xticklabels=expanded_short_labels,
        yticklabels=abbr_short_labels,
        annot=True,
        fmt='.2f',
        cmap='RdYlBu_r',
        vmin=0,
        vmax=1,
        center=0.5,
        square=True,
        linewidths=0.5,
        annot_kws={'size': 6},
        ax=ax
    )
    ax.set_title('CLIP Similarity: Abbreviated vs Expanded Class Names\n(TCT_NGC V3: 31 Classes)',
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Expanded Class Names', fontsize=12)
    ax.set_ylabel('Abbreviated Class Names', fontsize=12)
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    cross_output_path = os.path.join(output_dir, 'clip_similarity_cross_comparison.png')
    plt.savefig(cross_output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {cross_output_path}")

    # 打印统计信息
    print("\n" + "="*60)
    print("Similarity Statistics")
    print("="*60)

    # 排除对角线的相似度统计
    def get_off_diagonal_stats(matrix):
        n = matrix.shape[0]
        off_diag = matrix[~np.eye(n, dtype=bool)]
        return {
            'mean': np.mean(off_diag),
            'std': np.std(off_diag),
            'min': np.min(off_diag),
            'max': np.max(off_diag)
        }

    abbr_stats = get_off_diagonal_stats(abbr_similarity)
    expanded_stats = get_off_diagonal_stats(expanded_similarity)

    print(f"\nAbbreviated class names (off-diagonal):")
    print(f"  Mean: {abbr_stats['mean']:.4f}, Std: {abbr_stats['std']:.4f}")
    print(f"  Min: {abbr_stats['min']:.4f}, Max: {abbr_stats['max']:.4f}")

    print(f"\nExpanded class names (off-diagonal):")
    print(f"  Mean: {expanded_stats['mean']:.4f}, Std: {expanded_stats['std']:.4f}")
    print(f"  Min: {expanded_stats['min']:.4f}, Max: {expanded_stats['max']:.4f}")

    # 对角线相似度（缩写 vs 展开同一类别）
    diag_similarity = np.diag(cross_similarity)
    print(f"\nDiagonal similarity (same class, abbr vs expanded):")
    print(f"  Mean: {np.mean(diag_similarity):.4f}, Std: {np.std(diag_similarity):.4f}")
    print(f"  Min: {np.min(diag_similarity):.4f}, Max: {np.max(diag_similarity):.4f}")

    print("\n" + "="*60)
    print("Generated heatmaps:")
    print("="*60)
    print("1. clip_similarity_abbreviated.png - All 31 abbreviated classes")
    print("2. clip_similarity_expanded.png - All 31 expanded classes")
    print("3. clip_similarity_abbreviated_base.png - 20 base abbreviated")
    print("4. clip_similarity_expanded_base.png - 20 base expanded")
    print("5. clip_similarity_abbreviated_novel.png - 11 novel abbreviated")
    print("6. clip_similarity_expanded_novel.png - 11 novel expanded")
    print("7. clip_similarity_cross_comparison.png - Abbreviated vs Expanded")


if __name__ == '__main__':
    main()
