#!/usr/bin/env python
"""生成 BiomedCLIP 文本嵌入相似度热力图"""

import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import open_clip
import os

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_class_names(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    return [item[0] for item in data]

def get_biomedclip_embeddings(texts, model, tokenizer, device):
    """获取 BiomedCLIP 文本嵌入"""
    tokens = tokenizer(texts).to(device)
    with torch.no_grad():
        text_features = model.encode_text(tokens)
    # L2归一化
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features.cpu().numpy()

def create_short_labels(class_names, max_len=35):
    return [name[:max_len-3] + '...' if len(name) > max_len else name for name in class_names]

def plot_cross_heatmap(abbr_emb, expanded_emb, abbr_names, expanded_names, title, output_path, figsize):
    cross_sim = np.dot(abbr_emb, expanded_emb.T)

    # 科研风格配色
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cross_sim,
        xticklabels=create_short_labels(expanded_names),
        yticklabels=create_short_labels(abbr_names),
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        vmin=0.5,
        vmax=1.0,
        square=True,
        linewidths=0.3,
        linecolor='white',
        annot_kws={'size': 8, 'fontweight': 'medium'},
        cbar_kws={'label': 'Cosine Similarity', 'shrink': 0.8},
        ax=ax
    )
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Expanded Class Names', fontsize=11)
    ax.set_ylabel('Abbreviated Class Names', fontsize=11)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()

    diag = np.diag(cross_sim)
    print(f"Saved: {output_path}")
    print(f"  Diagonal: mean={np.mean(diag):.4f}, min={np.min(diag):.4f}, max={np.max(diag):.4f}\n")

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'biomedclip')
    os.makedirs(output_dir, exist_ok=True)

    # 加载类名
    abbr_base = load_class_names(os.path.join(base_dir, 'data/text/tct_ngc_v3_base_classes.json'))
    abbr_novel = load_class_names(os.path.join(base_dir, 'data/text/tct_ngc_v3_novel_classes.json'))
    expanded_base = load_class_names(os.path.join(base_dir, 'data/text/tct_ngc_v3_expanded_base_classes.json'))
    expanded_novel = load_class_names(os.path.join(base_dir, 'data/text/tct_ngc_v3_expanded_novel_classes.json'))

    abbr_all = abbr_base + abbr_novel
    expanded_all = expanded_base + expanded_novel

    print(f"Base: {len(abbr_base)} classes, Novel: {len(abbr_novel)} classes")

    # 加载 BiomedCLIP 模型
    print(f"\nLoading BiomedCLIP model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model, _, preprocess = open_clip.create_model_and_transforms(
        'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
    )
    tokenizer = open_clip.get_tokenizer('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    model = model.to(device)
    model.eval()

    print("Computing embeddings...\n")

    # 计算所有嵌入
    abbr_base_emb = get_biomedclip_embeddings(abbr_base, model, tokenizer, device)
    abbr_novel_emb = get_biomedclip_embeddings(abbr_novel, model, tokenizer, device)
    expanded_base_emb = get_biomedclip_embeddings(expanded_base, model, tokenizer, device)
    expanded_novel_emb = get_biomedclip_embeddings(expanded_novel, model, tokenizer, device)

    abbr_all_emb = np.vstack([abbr_base_emb, abbr_novel_emb])
    expanded_all_emb = np.vstack([expanded_base_emb, expanded_novel_emb])

    # 1. 全部31类交叉对比
    plot_cross_heatmap(
        abbr_all_emb, expanded_all_emb,
        abbr_all, expanded_all,
        'BiomedCLIP Similarity: Abbreviated vs Expanded - All Classes (31)',
        os.path.join(output_dir, 'biomedclip_similarity_abbr_vs_expanded.png'),
        figsize=(20, 18)
    )

    # 2. Base 20类交叉对比
    plot_cross_heatmap(
        abbr_base_emb, expanded_base_emb,
        abbr_base, expanded_base,
        'BiomedCLIP Similarity: Abbreviated vs Expanded - Base Classes (20)',
        os.path.join(output_dir, 'biomedclip_similarity_base_abbr_vs_expanded.png'),
        figsize=(16, 14)
    )

    # 3. Novel 11类交叉对比
    plot_cross_heatmap(
        abbr_novel_emb, expanded_novel_emb,
        abbr_novel, expanded_novel,
        'BiomedCLIP Similarity: Abbreviated vs Expanded - Novel Classes (11)',
        os.path.join(output_dir, 'biomedclip_similarity_novel_abbr_vs_expanded.png'),
        figsize=(12, 10)
    )

    print("Done!")

if __name__ == '__main__':
    main()
