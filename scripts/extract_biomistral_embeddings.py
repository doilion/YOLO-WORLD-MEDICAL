"""
Phase 1: BioMistral-7B 离线 Embedding 提取

提取两种格式的文本嵌入:
  1. expanded:      [31, 1, 4096] — 每类1条扩展描述
  2. hierarchical:  [31, 4, 4096] — 每类4条属性描述
     (morphology, nuclear, cytoplasm, key_features)

运行环境：1× RTX 3090 24GB (FP16)
预计耗时：~2 分钟

用法:
    python scripts/extract_biomistral_embeddings.py
    python scripts/extract_biomistral_embeddings.py --use-4bit

输出:
    data/embeddings/biomistral_expanded_4096.npy      — [31, 1, 4096]
    data/embeddings/biomistral_hierarchical_4096.npy   — [31, 4, 4096]
    data/embeddings/class_info.json                    — 类别元信息
"""
import argparse
import json
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


# ============================================================
# 配置
# ============================================================
DATA_DIR = Path('data/text')
OUTPUT_DIR = Path('data/embeddings')

BASE_EXPANDED_FILE = DATA_DIR / 'tct_ngc_v3_expanded_base_classes.json'
NOVEL_EXPANDED_FILE = DATA_DIR / 'tct_ngc_v3_expanded_novel_classes.json'

BASE_CLASSNAME_FILE = DATA_DIR / 'tct_ngc_v3_base_classes.json'
NOVEL_CLASSNAME_FILE = DATA_DIR / 'tct_ngc_v3_novel_classes.json'

BASE_HIER_FILE = DATA_DIR / 'tct_ngc_v3_hierarchical_v2_base_classes.json'
NOVEL_HIER_FILE = DATA_DIR / 'tct_ngc_v3_hierarchical_v2_novel_classes.json'

ATTR_NAMES = ['morphology', 'nuclear', 'cytoplasm', 'key_features']

NUM_BASE = 20
NUM_NOVEL = 11


# ============================================================
# 数据加载
# ============================================================
def load_texts(base_file, novel_file):
    """加载文本，返回 list[list[str]]"""
    with open(base_file) as f:
        base = json.load(f)
    with open(novel_file) as f:
        novel = json.load(f)
    return base + novel


# ============================================================
# BioMistral 加载与编码
# ============================================================
def load_biomistral(device='cuda', use_4bit=False):
    """加载 BioMistral-7B"""
    from transformers import AutoModel, AutoTokenizer
    model_name = 'BioMistral/BioMistral-7B'
    print(f'加载 {model_name} ({"INT4" if use_4bit else "FP16"}) ...')

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if use_4bit:
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModel.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map='auto')
    else:
        model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.float16).to(device)

    model.eval()

    # 去掉 causal mask，启用双向注意力
    def _no_causal_mask(self_inner, *args, **kwargs):
        return None
    model._update_causal_mask = types.MethodType(
        _no_causal_mask, model)

    return model, tokenizer


def encode_texts(model, tokenizer, texts, device='cuda',
                 max_length=256):
    """BioMistral 编码: mean pooling + L2归一化
    输入 list[str]，输出 [N, 4096] numpy
    """
    inputs = tokenizer(
        texts, padding=True, truncation=True,
        max_length=max_length, return_tensors='pt')
    model_device = next(model.parameters()).device
    inputs = {k: v.to(model_device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
    hidden = outputs.last_hidden_state  # [N, seq_len, 4096]

    # Attention mask 加权 mean pooling
    mask = inputs['attention_mask'].unsqueeze(-1).float()
    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    normed = F.normalize(pooled.float(), p=2, dim=-1)
    return normed.cpu().numpy()


# ============================================================
# 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='Phase 1: BioMistral 离线 Embedding 提取')
    parser.add_argument(
        '--use-4bit', action='store_true',
        help='BioMistral 使用 INT4 量化')
    parser.add_argument(
        '--device', type=str, default='cuda',
        help='设备 (cuda/cpu)')
    parser.add_argument(
        '--output-dir', type=str,
        default=str(OUTPUT_DIR),
        help='输出目录')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载文本
    print('加载文本数据 ...')
    expanded_texts = load_texts(
        BASE_EXPANDED_FILE, NOVEL_EXPANDED_FILE)
    classnames = load_texts(
        BASE_CLASSNAME_FILE, NOVEL_CLASSNAME_FILE)
    hier_texts = load_texts(
        BASE_HIER_FILE, NOVEL_HIER_FILE)

    n_classes = len(expanded_texts)
    assert n_classes == NUM_BASE + NUM_NOVEL, \
        f'Expected {NUM_BASE + NUM_NOVEL} classes, got {n_classes}'
    assert len(hier_texts) == n_classes
    assert all(len(h) == 4 for h in hier_texts), \
        'Each class must have exactly 4 hierarchical attributes'

    print(f'  共 {n_classes} 类 ({NUM_BASE} base + {NUM_NOVEL} novel)')
    print(f'  Expanded: 每类 1 条描述')
    print(f'  Hierarchical: 每类 4 条属性 '
          f'({", ".join(ATTR_NAMES)})')

    # 加载 BioMistral
    model, tokenizer = load_biomistral(args.device, args.use_4bit)

    # ========================================
    # 1. 提取 expanded embeddings [31, 1, 4096]
    # ========================================
    print(f'\n--- 提取 expanded embeddings ---')
    expanded_embs = []
    for i, descs in enumerate(expanded_texts):
        emb = encode_texts(
            model, tokenizer, descs, args.device)
        expanded_embs.append(emb)  # [1, 4096]
        if (i + 1) % 10 == 0 or i == 0:
            print(f'  [{i+1}/{n_classes}] {classnames[i][0]}')

    # [31, 1, 4096]
    dim = expanded_embs[0].shape[1]
    expanded_arr = np.stack(
        [e[0] for e in expanded_embs])[:, np.newaxis, :]
    print(f'  Shape: {expanded_arr.shape}')

    # ========================================
    # 2. 提取 hierarchical embeddings [31, 4, 4096]
    # ========================================
    print(f'\n--- 提取 hierarchical embeddings ---')
    hier_embs = np.zeros(
        (n_classes, 4, dim), dtype=np.float32)

    for i, attrs in enumerate(hier_texts):
        # attrs = [morphology_text, nuclear_text,
        #          cytoplasm_text, key_features_text]
        emb = encode_texts(
            model, tokenizer, attrs, args.device)
        # emb: [4, 4096]
        hier_embs[i] = emb
        if (i + 1) % 10 == 0 or i == 0:
            print(f'  [{i+1}/{n_classes}] {classnames[i][0]}: '
                  f'{emb.shape}')

    print(f'  Shape: {hier_embs.shape}')

    # ========================================
    # 保存
    # ========================================
    # Expanded
    exp_path = output_dir / 'biomistral_expanded_4096.npy'
    np.save(exp_path, expanded_arr)
    print(f'\nExpanded embeddings 已保存: {exp_path}')
    print(f'  Shape: {expanded_arr.shape}, '
          f'Size: {expanded_arr.nbytes / 1024:.1f} KB')

    # Hierarchical
    hier_path = output_dir / 'biomistral_hierarchical_4096.npy'
    np.save(hier_path, hier_embs)
    print(f'Hierarchical embeddings 已保存: {hier_path}')
    print(f'  Shape: {hier_embs.shape}, '
          f'Size: {hier_embs.nbytes / 1024:.1f} KB')

    # Class info
    class_info = {
        'num_base': NUM_BASE,
        'num_novel': NUM_NOVEL,
        'num_total': n_classes,
        'embedding_dim': dim,
        'encoder': 'BioMistral-7B',
        'pooling': 'mean_pooling',
        'normalized': True,
        'attr_names': ATTR_NAMES,
        'files': {
            'expanded': str(exp_path),
            'hierarchical': str(hier_path),
        },
        'classes': [],
    }
    for i in range(n_classes):
        split = 'base' if i < NUM_BASE else 'novel'
        class_info['classes'].append({
            'index': i,
            'classname': classnames[i][0],
            'expanded': expanded_texts[i][0],
            'split': split,
        })

    info_path = output_dir / 'class_info.json'
    with open(info_path, 'w') as f:
        json.dump(class_info, f, indent=2, ensure_ascii=False)
    print(f'类别信息已保存: {info_path}')

    # ========================================
    # 验证
    # ========================================
    print('\n--- 验证 ---')

    # L2 范数检查
    for name, arr in [('expanded', expanded_arr[:, 0, :]),
                      ('hier_morph', hier_embs[:, 0, :]),
                      ('hier_nuclear', hier_embs[:, 1, :]),
                      ('hier_cyto', hier_embs[:, 2, :]),
                      ('hier_keyf', hier_embs[:, 3, :])]:
        norms = np.linalg.norm(arr, axis=1)
        print(f'  {name:15s} L2范数: '
              f'[{norms.min():.4f}, {norms.max():.4f}]')

    # Expanded 语义检查
    print('\n  Expanded 语义对:')
    exp_sim = expanded_arr[:, 0, :] @ expanded_arr[:, 0, :].T
    pairs = [
        (15, 28, 'SHGUC vs HGUC (同高级别)'),
        (15, 14, 'SHGUC vs Neg (恶性vs正常)'),
        (3, 20, 'LSIL vs HSIL (同宫颈SIL)'),
        (0, 20, 'Normal vs HSIL (正常vs恶性)'),
    ]
    for i, j, desc in pairs:
        print(f'    {classnames[i][0][:25]:25s} <-> '
              f'{classnames[j][0][:25]:25s}: '
              f'{exp_sim[i, j]:.4f}  ({desc})')

    # Hierarchical 逐属性语义检查
    print('\n  Hierarchical 逐属性 (Normal vs HSIL):')
    for attr_idx, attr_name in enumerate(ATTR_NAMES):
        attr_sim = (hier_embs[:, attr_idx, :]
                    @ hier_embs[:, attr_idx, :].T)
        print(f'    {attr_name:15s}: {attr_sim[0, 20]:.4f}')

    print('\n' + '=' * 50)
    print('Phase 1 完成!')
    print(f'输出文件:')
    print(f'  {exp_path}  ({expanded_arr.shape})')
    print(f'  {hier_path}  ({hier_embs.shape})')
    print(f'  {info_path}')
    print('=' * 50)


if __name__ == '__main__':
    main()
