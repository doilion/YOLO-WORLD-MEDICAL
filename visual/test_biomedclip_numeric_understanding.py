#!/usr/bin/env python
"""测试 BiomedCLIP 对数值的理解能力"""

import torch
import numpy as np
import open_clip

def get_embeddings(texts, model, tokenizer, device):
    """获取文本嵌入"""
    tokens = tokenizer(texts).to(device)
    with torch.no_grad():
        text_features = model.encode_text(tokens)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features.cpu().numpy()

def compute_similarity(emb1, emb2):
    """计算余弦相似度"""
    return np.dot(emb1, emb2.T)

def main():
    print("=" * 60)
    print("BiomedCLIP 数值理解能力测试")
    print("=" * 60)

    # 加载模型
    print("\n加载 BiomedCLIP 模型...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")

    model, _, _ = open_clip.create_model_and_transforms(
        'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
    )
    tokenizer = open_clip.get_tokenizer(
        'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
    )
    model = model.to(device)
    model.eval()

    # ========== 测试1: 细胞大小数值 vs 自然语言 ==========
    print("\n" + "=" * 60)
    print("测试1: 细胞大小 - 数值 vs 自然语言")
    print("=" * 60)

    size_numeric = [
        "cells measuring 15um",
        "cells measuring 30um",
        "cells measuring 40um",
        "cells measuring 60um",
    ]
    size_natural = [
        "very small cells",
        "small cells",
        "medium cells",
        "large cells",
    ]

    num_emb = get_embeddings(size_numeric, model, tokenizer, device)
    nat_emb = get_embeddings(size_natural, model, tokenizer, device)

    print("\n数值描述之间的相似度:")
    sim_num = compute_similarity(num_emb, num_emb)
    for i, t1 in enumerate(size_numeric):
        for j, t2 in enumerate(size_numeric):
            if i < j:
                print(f"  '{t1}' vs '{t2}': {sim_num[i,j]:.4f}")

    print("\n自然语言描述之间的相似度:")
    sim_nat = compute_similarity(nat_emb, nat_emb)
    for i, t1 in enumerate(size_natural):
        for j, t2 in enumerate(size_natural):
            if i < j:
                print(f"  '{t1}' vs '{t2}': {sim_nat[i,j]:.4f}")

    print("\n数值 vs 自然语言 交叉相似度:")
    cross_sim = compute_similarity(num_emb, nat_emb)
    for i, num in enumerate(size_numeric):
        best_j = np.argmax(cross_sim[i])
        print(f"  '{num}' 最匹配: '{size_natural[best_j]}' ({cross_sim[i, best_j]:.4f})")

    # ========== 测试2: N/C ratio 数值 vs 自然语言 ==========
    print("\n" + "=" * 60)
    print("测试2: N/C ratio - 数值 vs 自然语言")
    print("=" * 60)

    nc_numeric = [
        "N/C ratio 0.3",
        "N/C ratio 0.5",
        "N/C ratio 0.7",
        "N/C ratio 0.9",
    ]
    nc_natural = [
        "very low N/C ratio",
        "low N/C ratio",
        "high N/C ratio",
        "very high N/C ratio",
    ]

    nc_num_emb = get_embeddings(nc_numeric, model, tokenizer, device)
    nc_nat_emb = get_embeddings(nc_natural, model, tokenizer, device)

    print("\n数值描述之间的相似度:")
    sim_nc_num = compute_similarity(nc_num_emb, nc_num_emb)
    for i, t1 in enumerate(nc_numeric):
        for j, t2 in enumerate(nc_numeric):
            if i < j:
                print(f"  '{t1}' vs '{t2}': {sim_nc_num[i,j]:.4f}")

    print("\n自然语言描述之间的相似度:")
    sim_nc_nat = compute_similarity(nc_nat_emb, nc_nat_emb)
    for i, t1 in enumerate(nc_natural):
        for j, t2 in enumerate(nc_natural):
            if i < j:
                print(f"  '{t1}' vs '{t2}': {sim_nc_nat[i,j]:.4f}")

    print("\n数值 vs 自然语言 交叉相似度:")
    cross_nc = compute_similarity(nc_num_emb, nc_nat_emb)
    for i, num in enumerate(nc_numeric):
        best_j = np.argmax(cross_nc[i])
        print(f"  '{num}' 最匹配: '{nc_natural[best_j]}' ({cross_nc[i, best_j]:.4f})")

    # ========== 测试3: 核增大倍数 ==========
    print("\n" + "=" * 60)
    print("测试3: 核增大 - 数值 vs 自然语言")
    print("=" * 60)

    enlarge_numeric = [
        "nucleus 1.5x enlarged",
        "nucleus 2x enlarged",
        "nucleus 3x enlarged",
        "nucleus 4x enlarged",
    ]
    enlarge_natural = [
        "mildly enlarged nucleus",
        "moderately enlarged nucleus",
        "markedly enlarged nucleus",
        "severely enlarged nucleus",
    ]

    enl_num_emb = get_embeddings(enlarge_numeric, model, tokenizer, device)
    enl_nat_emb = get_embeddings(enlarge_natural, model, tokenizer, device)

    print("\n数值描述之间的相似度:")
    sim_enl_num = compute_similarity(enl_num_emb, enl_num_emb)
    for i, t1 in enumerate(enlarge_numeric):
        for j, t2 in enumerate(enlarge_numeric):
            if i < j:
                print(f"  '{t1}' vs '{t2}': {sim_enl_num[i,j]:.4f}")

    print("\n自然语言描述之间的相似度:")
    sim_enl_nat = compute_similarity(enl_nat_emb, enl_nat_emb)
    for i, t1 in enumerate(enlarge_natural):
        for j, t2 in enumerate(enlarge_natural):
            if i < j:
                print(f"  '{t1}' vs '{t2}': {sim_enl_nat[i,j]:.4f}")

    print("\n数值 vs 自然语言 交叉相似度:")
    cross_enl = compute_similarity(enl_num_emb, enl_nat_emb)
    for i, num in enumerate(enlarge_numeric):
        best_j = np.argmax(cross_enl[i])
        print(f"  '{num}' 最匹配: '{enlarge_natural[best_j]}' ({cross_enl[i, best_j]:.4f})")

    # ========== 测试4: 关键发现 - 区分度测试 ==========
    print("\n" + "=" * 60)
    print("测试4: 区分度分析")
    print("=" * 60)

    # 测试相邻数值的区分度
    print("\n相邻数值的区分度 (理想情况: 相邻值相似度应逐渐降低):")

    print("\n  细胞大小 (15um → 60um):")
    for i in range(len(size_numeric) - 1):
        print(f"    {size_numeric[i]} vs {size_numeric[i+1]}: {sim_num[i, i+1]:.4f}")

    print("\n  N/C ratio (0.3 → 0.9):")
    for i in range(len(nc_numeric) - 1):
        print(f"    {nc_numeric[i]} vs {nc_numeric[i+1]}: {sim_nc_num[i, i+1]:.4f}")

    print("\n  自然语言 N/C (very low → very high):")
    for i in range(len(nc_natural) - 1):
        print(f"    {nc_natural[i]} vs {nc_natural[i+1]}: {sim_nc_nat[i, i+1]:.4f}")

    # ========== 总结 ==========
    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)

    # 计算数值组内方差 vs 自然语言组内方差
    def variance_of_similarities(sim_matrix):
        """计算相似度矩阵上三角的方差"""
        upper = sim_matrix[np.triu_indices_from(sim_matrix, k=1)]
        return np.var(upper), np.mean(upper)

    var_num_size, mean_num_size = variance_of_similarities(sim_num)
    var_nat_size, mean_nat_size = variance_of_similarities(sim_nat)
    var_num_nc, mean_num_nc = variance_of_similarities(sim_nc_num)
    var_nat_nc, mean_nat_nc = variance_of_similarities(sim_nc_nat)

    print("\n组内相似度统计 (方差越大，区分度越好):")
    print(f"  细胞大小-数值:    mean={mean_num_size:.4f}, var={var_num_size:.6f}")
    print(f"  细胞大小-自然语言: mean={mean_nat_size:.4f}, var={var_nat_size:.6f}")
    print(f"  N/C ratio-数值:   mean={mean_num_nc:.4f}, var={var_num_nc:.6f}")
    print(f"  N/C ratio-自然语言: mean={mean_nat_nc:.4f}, var={var_nat_nc:.6f}")

    print("\n结论:")
    if var_nat_nc > var_num_nc:
        print("  ✓ 自然语言描述的N/C ratio区分度更好")
    else:
        print("  ✗ 数值描述的N/C ratio区分度更好")

    if var_nat_size > var_num_size:
        print("  ✓ 自然语言描述的细胞大小区分度更好")
    else:
        print("  ✗ 数值描述的细胞大小区分度更好")

if __name__ == '__main__':
    main()
