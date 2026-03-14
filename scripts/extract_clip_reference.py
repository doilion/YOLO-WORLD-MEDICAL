#!/usr/bin/env python3
"""提取 BiomedCLIP 文本特征作为对齐参考目标.

对 31 个类的 expanded text 编码 → [31, 512] L2 归一化
保存到 data/embeddings/biomedclip_expanded_512.npy
"""
import json
import numpy as np
import torch
import torch.nn.functional as F
import open_clip


def main():
    # 加载 class_info
    with open('data/embeddings/class_info.json', 'r') as f:
        class_info = json.load(f)

    classes = sorted(class_info['classes'], key=lambda c: c['index'])
    expanded_texts = [c['expanded'] for c in classes]
    print(f'Loaded {len(expanded_texts)} classes')
    for i, (c, t) in enumerate(zip(classes, expanded_texts)):
        print(f'  [{i}] {c["classname"]}: "{t}"')

    # 加载 BiomedCLIP
    model_name = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
    print(f'\nLoading BiomedCLIP: {model_name}')
    model, _ = open_clip.create_model_from_pretrained(model_name)
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()

    # 编码文本
    with torch.no_grad():
        tokens = tokenizer(expanded_texts)
        text_features = model.encode_text(tokens)
        text_features = F.normalize(text_features, p=2, dim=-1)

    feats = text_features.cpu().numpy()  # [31, 512]
    print(f'\nBiomedCLIP features shape: {feats.shape}')
    print(f'L2 norms (should be ~1.0): {np.linalg.norm(feats, axis=1)[:5]}')

    # 保存
    out_path = 'data/embeddings/biomedclip_expanded_512.npy'
    np.save(out_path, feats)
    print(f'Saved to {out_path}')

    # 打印类间相似度矩阵摘要
    sim = feats @ feats.T
    print(f'\nSimilarity matrix stats:')
    print(f'  Mean: {sim.mean():.4f}')
    print(f'  Min: {sim.min():.4f}')
    print(f'  Max (off-diag): {(sim - np.eye(len(sim)) * 2).max():.4f}')

    # 打印一些类间相似度
    print(f'\nSample similarities:')
    pairs = [(1, 2), (1, 3), (0, 1), (9, 10), (11, 13)]
    for i, j in pairs:
        if i < len(classes) and j < len(classes):
            print(f'  {classes[i]["classname"]} vs {classes[j]["classname"]}: {sim[i, j]:.4f}')


if __name__ == '__main__':
    main()
