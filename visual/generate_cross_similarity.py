#!/usr/bin/env python
"""生成缩写 vs 展开类名的交叉相似度热力图"""

import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import CLIPModel, CLIPTokenizer
import os

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_class_names(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    return [item[0] for item in data]

def get_clip_embeddings(texts, model, tokenizer, device):
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        text_features = model.get_text_features(**inputs)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features.cpu().numpy()

def create_short_labels(class_names, max_len=30):
    return [name[:max_len-3] + '...' if len(name) > max_len else name for name in class_names]

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.dirname(os.path.abspath(__file__))

    # 加载类名
    abbr_base = load_class_names(os.path.join(base_dir, 'data/text/tct_ngc_v3_base_classes.json'))
    abbr_novel = load_class_names(os.path.join(base_dir, 'data/text/tct_ngc_v3_novel_classes.json'))
    expanded_base = load_class_names(os.path.join(base_dir, 'data/text/tct_ngc_v3_expanded_base_classes.json'))
    expanded_novel = load_class_names(os.path.join(base_dir, 'data/text/tct_ngc_v3_expanded_novel_classes.json'))

    abbr_all = abbr_base + abbr_novel
    expanded_all = expanded_base + expanded_novel

    print(f"Loading CLIP model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(device)
    tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
    model.eval()

    print("Computing embeddings...")
    abbr_embeddings = get_clip_embeddings(abbr_all, model, tokenizer, device)
    expanded_embeddings = get_clip_embeddings(expanded_all, model, tokenizer, device)

    # 交叉相似度矩阵
    cross_similarity = np.dot(abbr_embeddings, expanded_embeddings.T)

    # 绘制热力图
    fig, ax = plt.subplots(figsize=(20, 18))
    sns.heatmap(
        cross_similarity,
        xticklabels=create_short_labels(expanded_all),
        yticklabels=create_short_labels(abbr_all),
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
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Expanded Class Names', fontsize=14)
    ax.set_ylabel('Abbreviated Class Names', fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    output_path = os.path.join(output_dir, 'clip_similarity_abbr_vs_expanded.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")

    # 打印对角线相似度（同一类别的缩写vs展开）
    diag = np.diag(cross_similarity)
    print(f"\nDiagonal similarity (same class): mean={np.mean(diag):.4f}, min={np.min(diag):.4f}, max={np.max(diag):.4f}")

if __name__ == '__main__':
    main()
