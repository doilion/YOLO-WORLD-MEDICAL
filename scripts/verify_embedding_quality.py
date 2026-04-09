"""
Phase 0: CLIP vs BiomedCLIP vs BioMistral 语义结构验证实验

验证核心假设：BioMistral 对医学病理术语的语义编码是否优于 CLIP 和 BiomedCLIP。
通过比较三个编码器对 V3 全部 31 类的余弦相似度结构来判断。

运行环境：1× RTX 3090 24GB (FP16)
预计耗时：~5-10 分钟

用法:
    python scripts/verify_embedding_quality.py
    python scripts/verify_embedding_quality.py --use-4bit  # 2080 Ti 11GB 用 INT4
    python scripts/verify_embedding_quality.py --output-dir analysis_results/phase0

输出:
    analysis_results/phase0/similarity_heatmaps_classname.png
    analysis_results/phase0/similarity_heatmaps_hierarchical.png
    analysis_results/phase0/semantic_pairs_comparison.txt
    analysis_results/phase0/statistics_summary.txt
"""
import argparse
import gc
import json
import itertools
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# ============================================================
# 配置
# ============================================================
DATA_DIR = Path('data/text')

# V3 简单类名
BASE_CLASSNAME_FILE = DATA_DIR / 'tct_ngc_v3_base_classes.json'
NOVEL_CLASSNAME_FILE = DATA_DIR / 'tct_ngc_v3_novel_classes.json'

# Expanded 类名描述
BASE_EXPANDED_FILE = DATA_DIR / 'tct_ngc_v3_expanded_base_classes.json'
NOVEL_EXPANDED_FILE = DATA_DIR / 'tct_ngc_v3_expanded_novel_classes.json'

# V2 层次化 4属性 TBS 描述
BASE_HIER_FILE = DATA_DIR / 'tct_ngc_v3_hierarchical_v2_base_classes.json'
NOVEL_HIER_FILE = DATA_DIR / 'tct_ngc_v3_hierarchical_v2_novel_classes.json'

# 类别域分组 (用于域内/域间分析)
DOMAIN_GROUPS = {
    'cervical': list(range(0, 8)) + [8],   # base 0-7 + novel 0 (hsil)
    'serous': [8, 9, 10, 11, 12],          # base 8-10 + novel 2-3
    'thyroid': [11, 12, 13, 14, 15, 16, 17],
    'urine': [14, 15, 16, 18],
    'respiratory': [17, 18, 19, 20, 21],
}

# 关键语义对 (base_idx, novel_idx 在合并后的31类列表中的位置)
# 需要在加载数据后根据实际类名确定
SEMANTIC_PAIRS_SPEC = [
    # (类名关键词1, 类名关键词2, 医学预期)
    ('Urine-SHGUC', 'Urine-HGUC', '高(同为高级别尿路上皮)'),
    ('Urine-SHGUC', 'Urine-Negative', '低(恶性vs正常)'),
    ('lsil', 'hsil_scc_omn', '中高(同为宫颈SIL)'),
    ('normal', 'hsil_scc_omn', '低(正常vs恶性)'),
    ('respiratory tract-adenocarcinoma',
     'respiratory tract-Squamous cell cinoma', '中(同为肺癌不同类型)'),
    ('Thyroid gland-Papillary cancer',
     'Thyroid gland-Malignant tumour', '高(同为甲状腺恶性)'),
    ('Thyroid gland-Negative samples',
     'Thyroid gland-Malignant tumour', '低(正常vs恶性)'),
    ('Serous effusion-Breast cancer',
     'Serous effusion-Ovarian cancer', '中(同为浆膜腔转移癌)'),
    ('Serous effusion-Negative samples',
     'Serous effusion-adenocarcinoma', '低(正常vs恶性)'),
    ('ascus', 'asch', '中高(同为ASC亚型)'),
]


# ============================================================
# 数据加载
# ============================================================
def load_class_names():
    """加载简单类名，返回 31 个类名的列表"""
    with open(BASE_CLASSNAME_FILE) as f:
        base = json.load(f)
    with open(NOVEL_CLASSNAME_FILE) as f:
        novel = json.load(f)
    # 每个元素是 ["class_name"]，取第一个
    names = [c[0] for c in base] + [c[0] for c in novel]
    return names


def load_expanded_names():
    """加载 expanded 类名描述，返回 31 个描述的列表"""
    with open(BASE_EXPANDED_FILE) as f:
        base = json.load(f)
    with open(NOVEL_EXPANDED_FILE) as f:
        novel = json.load(f)
    names = [c[0] for c in base] + [c[0] for c in novel]
    return names


def load_hierarchical_texts():
    """加载 V2 层次化描述，返回 31 个类的 4 属性列表"""
    with open(BASE_HIER_FILE) as f:
        base = json.load(f)
    with open(NOVEL_HIER_FILE) as f:
        novel = json.load(f)
    # 每个元素是 [morph, nuclear, cyto, key_features]
    return base + novel


def find_class_index(class_names, keyword):
    """根据关键词找到类名在列表中的索引"""
    keyword_lower = keyword.lower()
    for i, name in enumerate(class_names):
        if keyword_lower == name.lower():
            return i
    # 模糊匹配
    for i, name in enumerate(class_names):
        if keyword_lower in name.lower():
            return i
    return None


# ============================================================
# 编码器加载与编码
# ============================================================
def load_clip(device='cuda'):
    """加载 CLIP ViT-B/32 文本编码器"""
    from transformers import (CLIPTextModelWithProjection,
                              CLIPTokenizer)
    model_name = 'openai/clip-vit-base-patch32'
    print(f'  加载 {model_name} ...')
    tokenizer = CLIPTokenizer.from_pretrained(model_name)
    model = CLIPTextModelWithProjection.from_pretrained(model_name)
    model.eval().to(device)
    return model, tokenizer


def encode_clip(model, tokenizer, texts, device='cuda'):
    """CLIP 编码，输入字符串列表，输出 [N, 512] L2归一化"""
    inputs = tokenizer(
        texts, padding=True, truncation=True,
        max_length=77, return_tensors='pt').to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    emb = outputs.text_embeds
    return F.normalize(emb, p=2, dim=-1).cpu()


def load_biomedclip(device='cuda'):
    """加载 BiomedCLIP 文本编码器"""
    import open_clip
    model_name = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
    print(f'  加载 {model_name} ...')
    model, _, _ = open_clip.create_model_and_transforms(model_name)
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval().to(device)
    return model, tokenizer


def encode_biomedclip(model, tokenizer, texts, device='cuda'):
    """BiomedCLIP 编码，输出 [N, 512] L2归一化"""
    tokens = tokenizer(texts).to(device)
    with torch.no_grad():
        txt_feats = model.encode_text(tokens)
    return F.normalize(txt_feats, p=2, dim=-1).cpu()


def load_biomistral(device='cuda', use_4bit=False):
    """加载 BioMistral-7B，可选 INT4 量化"""
    from transformers import AutoModel, AutoTokenizer
    model_name = 'BioMistral/BioMistral-7B'
    print(f'  加载 {model_name} ({"INT4" if use_4bit else "FP16"}) ...')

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


def encode_biomistral(model, tokenizer, texts,
                      device='cuda', max_length=512):
    """BioMistral 编码: mean pooling + L2归一化，输出 [N, 4096]"""
    inputs = tokenizer(
        texts, padding=True, truncation=True,
        max_length=max_length, return_tensors='pt')
    # 处理 device_map='auto' 的情况
    model_device = next(model.parameters()).device
    inputs = {k: v.to(model_device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
    hidden = outputs.last_hidden_state  # [N, seq_len, 4096]

    # Attention mask 加权 mean pooling
    mask = inputs['attention_mask'].unsqueeze(-1).float()
    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    return F.normalize(pooled.float(), p=2, dim=-1).cpu()


def free_model(model, tokenizer):
    """释放模型显存"""
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# 编码全部 31 类
# ============================================================
def encode_all_classnames(encoder_name, model, tokenizer,
                          class_names, device='cuda'):
    """用简单类名编码全部 31 类"""
    if encoder_name == 'clip':
        return encode_clip(model, tokenizer, class_names, device)
    elif encoder_name == 'biomedclip':
        return encode_biomedclip(
            model, tokenizer, class_names, device)
    elif encoder_name == 'biomistral':
        return encode_biomistral(
            model, tokenizer, class_names, device)


def encode_all_hierarchical(encoder_name, model, tokenizer,
                            hier_texts, device='cuda'):
    """用层次化文本编码全部 31 类

    CLIP/BiomedCLIP: 分别编码 4 条属性，取 mean
    BioMistral: 拼接 4 条为一段长文本，整体编码
    """
    all_embs = []
    for class_attrs in hier_texts:
        if encoder_name in ('clip', 'biomedclip'):
            # 分别编码 4 条属性，取 mean
            if encoder_name == 'clip':
                attr_embs = encode_clip(
                    model, tokenizer, class_attrs, device)
            else:
                attr_embs = encode_biomedclip(
                    model, tokenizer, class_attrs, device)
            # mean over 4 attributes, re-normalize
            mean_emb = attr_embs.mean(dim=0, keepdim=True)
            mean_emb = F.normalize(mean_emb, p=2, dim=-1)
            all_embs.append(mean_emb)
        elif encoder_name == 'biomistral':
            # 拼接 4 条为一段，整体编码
            combined = ' '.join(class_attrs)
            emb = encode_biomistral(
                model, tokenizer, [combined], device)
            all_embs.append(emb)

    return torch.cat(all_embs, dim=0)  # [31, D]


ATTR_NAMES = ['morphology', 'nuclear', 'cytoplasm', 'key_features']


def encode_per_attribute(encoder_name, model, tokenizer,
                         hier_texts, device='cuda'):
    """逐属性编码全部 31 类，返回 dict{attr_name: [31, D]}"""
    n_attrs = len(ATTR_NAMES)
    per_attr_embs = {name: [] for name in ATTR_NAMES}

    for class_attrs in hier_texts:
        for attr_idx, attr_name in enumerate(ATTR_NAMES):
            text = class_attrs[attr_idx]
            if encoder_name == 'clip':
                emb = encode_clip(
                    model, tokenizer, [text], device)
            elif encoder_name == 'biomedclip':
                emb = encode_biomedclip(
                    model, tokenizer, [text], device)
            elif encoder_name == 'biomistral':
                emb = encode_biomistral(
                    model, tokenizer, [text], device)
            per_attr_embs[attr_name].append(emb)

    # Stack: [31, D] per attribute
    for attr_name in ATTR_NAMES:
        per_attr_embs[attr_name] = torch.cat(
            per_attr_embs[attr_name], dim=0)

    return per_attr_embs


# ============================================================
# 分析
# ============================================================
def compute_similarity_matrix(embeddings):
    """计算余弦相似度矩阵 [N, N]"""
    # embeddings 已 L2 归一化
    return (embeddings @ embeddings.T).numpy()


def analyze_semantic_pairs(sim_matrix, class_names, pairs_spec):
    """分析关键语义对的相似度"""
    results = []
    for kw1, kw2, expected in pairs_spec:
        idx1 = find_class_index(class_names, kw1)
        idx2 = find_class_index(class_names, kw2)
        if idx1 is not None and idx2 is not None:
            sim = sim_matrix[idx1, idx2]
            results.append({
                'class1': class_names[idx1],
                'class2': class_names[idx2],
                'similarity': sim,
                'expected': expected,
            })
        else:
            missing = kw1 if idx1 is None else kw2
            print(f'  警告: 未找到类 "{missing}"')
    return results


def compute_statistics(sim_matrix, class_names):
    """计算统计量化指标"""
    n = len(class_names)
    # 非对角线元素
    mask = ~np.eye(n, dtype=bool)
    offdiag = sim_matrix[mask]

    stats = {
        'offdiag_mean': float(offdiag.mean()),
        'offdiag_std': float(offdiag.std()),
        'offdiag_min': float(offdiag.min()),
        'offdiag_max': float(offdiag.max()),
    }

    # 域内 vs 域间分析
    # 根据类名前缀划分域
    domain_map = {}
    for i, name in enumerate(class_names):
        name_lower = name.lower()
        if name_lower.startswith('serous'):
            domain_map[i] = 'serous'
        elif name_lower.startswith('thyroid'):
            domain_map[i] = 'thyroid'
        elif name_lower.startswith('urine'):
            domain_map[i] = 'urine'
        elif name_lower.startswith('respiratory'):
            domain_map[i] = 'respiratory'
        else:
            domain_map[i] = 'cervical'

    intra_sims = []
    inter_sims = []
    for i in range(n):
        for j in range(i + 1, n):
            sim = sim_matrix[i, j]
            if domain_map[i] == domain_map[j]:
                intra_sims.append(sim)
            else:
                inter_sims.append(sim)

    if intra_sims:
        stats['intra_domain_mean'] = float(np.mean(intra_sims))
        stats['intra_domain_std'] = float(np.std(intra_sims))
    if inter_sims:
        stats['inter_domain_mean'] = float(np.mean(inter_sims))
        stats['inter_domain_std'] = float(np.std(inter_sims))

    return stats


# ============================================================
# 可视化
# ============================================================
def plot_heatmaps(sim_matrices, encoder_names, class_names,
                  title_suffix, save_path):
    """绘制并排热力图"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns

    n_encoders = len(encoder_names)
    fig, axes = plt.subplots(
        1, n_encoders,
        figsize=(8 * n_encoders, 7))
    if n_encoders == 1:
        axes = [axes]

    # 缩短类名用于显示
    short_names = []
    for name in class_names:
        if len(name) > 25:
            name = name[:22] + '...'
        short_names.append(name)

    for ax, sim, enc_name in zip(axes, sim_matrices, encoder_names):
        sns.heatmap(
            sim,
            xticklabels=short_names,
            yticklabels=short_names,
            annot=False,
            cmap='RdYlBu_r',
            vmin=-0.1, vmax=1.0,
            square=True,
            ax=ax,
            cbar_kws={'shrink': 0.8})
        ax.set_title(
            f'{enc_name}\n({title_suffix})',
            fontsize=13, fontweight='bold')
        ax.tick_params(
            axis='x', rotation=90, labelsize=6)
        ax.tick_params(
            axis='y', rotation=0, labelsize=6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  热力图已保存: {save_path}')


# ============================================================
# 主流程
# ============================================================
def run_single_encoder(encoder_name, class_names, expanded_names,
                       hier_texts, device, use_4bit=False):
    """加载一个编码器，编码三种格式，释放显存"""
    print(f'\n{"="*50}')
    print(f'编码器: {encoder_name.upper()}')
    print(f'{"="*50}')

    # 加载
    if encoder_name == 'clip':
        model, tokenizer = load_clip(device)
    elif encoder_name == 'biomedclip':
        model, tokenizer = load_biomedclip(device)
    elif encoder_name == 'biomistral':
        model, tokenizer = load_biomistral(device, use_4bit)

    # 编码简单类名
    print('  编码简单类名 ...')
    emb_classname = encode_all_classnames(
        encoder_name, model, tokenizer, class_names, device)
    print(f'  类名嵌入 shape: {emb_classname.shape}')

    # 编码 expanded 类名
    print('  编码 expanded 类名 ...')
    emb_expanded = encode_all_classnames(
        encoder_name, model, tokenizer, expanded_names, device)
    print(f'  expanded 嵌入 shape: {emb_expanded.shape}')

    # 编码层次化描述
    print('  编码层次化描述 (V2, 4属性) ...')
    emb_hier = encode_all_hierarchical(
        encoder_name, model, tokenizer, hier_texts, device)
    print(f'  层次化嵌入 shape: {emb_hier.shape}')

    # 逐属性编码
    print('  逐属性编码 (morphology/nuclear/cytoplasm/key_features) ...')
    per_attr_embs = encode_per_attribute(
        encoder_name, model, tokenizer, hier_texts, device)
    for attr_name, emb in per_attr_embs.items():
        print(f'    {attr_name}: {emb.shape}')

    # 释放
    free_model(model, tokenizer)

    return emb_classname, emb_expanded, emb_hier, per_attr_embs


def format_report(all_results, class_names, output_dir):
    """生成文本报告"""
    # 检测实际使用的编码器
    encoder_names = [e for e in ['clip', 'biomedclip', 'biomistral']
                     if e in all_results]
    text_modes = ['classname', 'expanded', 'hierarchical']

    # 语义对对比表
    report_pairs = []
    report_pairs.append('=' * 120)
    report_pairs.append(
        'Phase 0: 关键语义对对比表')
    report_pairs.append('=' * 120)

    header = (
        f'{"类别对":<55} {"预期":<20} '
        f'{"CLIP(名)":<10} {"CLIP(exp)":<10} {"CLIP(V2)":<10} '
        f'{"BmCLIP(名)":<11} {"BmCLIP(exp)":<12} {"BmCLIP(V2)":<11} '
        f'{"BioM(名)":<10} {"BioM(exp)":<11} {"BioM(V2)":<10}')
    report_pairs.append(header)
    report_pairs.append('-' * 140)

    for pair_spec in SEMANTIC_PAIRS_SPEC:
        kw1, kw2, expected = pair_spec
        idx1 = find_class_index(class_names, kw1)
        idx2 = find_class_index(class_names, kw2)
        if idx1 is None or idx2 is None:
            continue

        pair_label = (
            f'{class_names[idx1][:25]} <-> '
            f'{class_names[idx2][:25]}')
        values = []
        for enc in encoder_names:
            for mode in text_modes:
                sim = all_results[enc][mode]['sim_matrix']
                values.append(f'{sim[idx1, idx2]:.4f}')

        line = (
            f'{pair_label:<55} {expected:<20} '
            f'{values[0]:<10} {values[1]:<10} {values[2]:<10} '
            f'{values[3]:<11} {values[4]:<12} {values[5]:<11} '
            f'{values[6]:<10} {values[7]:<11} {values[8]:<10}')
        report_pairs.append(line)

    pairs_path = output_dir / 'semantic_pairs_comparison.txt'
    with open(pairs_path, 'w') as f:
        f.write('\n'.join(report_pairs))
    print(f'\n语义对对比表已保存: {pairs_path}')

    # 统计摘要
    report_stats = []
    report_stats.append('=' * 80)
    report_stats.append('Phase 0: 统计量化指标')
    report_stats.append('=' * 80)

    for enc in encoder_names:
        for mode in text_modes:
            stats = all_results[enc][mode]['stats']
            report_stats.append(
                f'\n--- {enc.upper()} ({mode}) ---')
            report_stats.append(
                f'  非对角线相似度: '
                f'mean={stats["offdiag_mean"]:.4f}, '
                f'std={stats["offdiag_std"]:.4f}, '
                f'range=[{stats["offdiag_min"]:.4f}, '
                f'{stats["offdiag_max"]:.4f}]')
            if 'intra_domain_mean' in stats:
                report_stats.append(
                    f'  域内类间相似度: '
                    f'mean={stats["intra_domain_mean"]:.4f}, '
                    f'std={stats["intra_domain_std"]:.4f}')
            if 'inter_domain_mean' in stats:
                report_stats.append(
                    f'  域间类间相似度: '
                    f'mean={stats["inter_domain_mean"]:.4f}, '
                    f'std={stats["inter_domain_std"]:.4f}')
            if ('intra_domain_mean' in stats
                    and 'inter_domain_mean' in stats):
                gap = (stats['intra_domain_mean']
                       - stats['inter_domain_mean'])
                report_stats.append(
                    f'  域内-域间差距: {gap:+.4f} '
                    f'(正值=域内更相似, 好)')

    # ============================================================
    # 逐属性区分度分析
    # ============================================================
    report_stats.append('\n' + '=' * 80)
    report_stats.append(
        'Phase 0: 逐属性区分度分析 (Per-Attribute Discriminability)')
    report_stats.append('=' * 80)

    # 收集排名数据
    ranking_data = []  # (encoder, attr, std, gap)

    for enc in encoder_names:
        report_stats.append(f'\n  *** {enc.upper()} ***')
        for attr_name in ATTR_NAMES:
            key = f'attr_{attr_name}'
            stats = all_results[enc][key]['stats']
            gap = (stats.get('intra_domain_mean', 0)
                   - stats.get('inter_domain_mean', 0))
            report_stats.append(
                f'\n  [{attr_name}]')
            report_stats.append(
                f'    非对角线: '
                f'mean={stats["offdiag_mean"]:.4f}, '
                f'std={stats["offdiag_std"]:.4f}, '
                f'range=[{stats["offdiag_min"]:.4f}, '
                f'{stats["offdiag_max"]:.4f}]')
            if 'intra_domain_mean' in stats:
                report_stats.append(
                    f'    域内: {stats["intra_domain_mean"]:.4f}, '
                    f'域间: {stats["inter_domain_mean"]:.4f}, '
                    f'差距: {gap:+.4f}')
            ranking_data.append((
                enc, attr_name,
                stats['offdiag_std'], gap))

    # 区分度排名表 (按 std 排序 — std 越大区分度越好)
    report_stats.append('\n' + '-' * 80)
    report_stats.append(
        '逐属性区分度排名 (按 offdiag_std 降序, std越大=类间差异越大)')
    report_stats.append('-' * 80)
    report_stats.append(
        f'  {"排名":<5} {"编码器":<12} {"属性":<16} '
        f'{"std":<10} {"域内-域间差距":<15}')
    report_stats.append('  ' + '-' * 55)

    ranking_data.sort(key=lambda x: x[2], reverse=True)
    for rank, (enc, attr, std, gap) in enumerate(ranking_data, 1):
        marker = ' <-- BEST' if rank == 1 else ''
        report_stats.append(
            f'  {rank:<5} {enc:<12} {attr:<16} '
            f'{std:.4f}     {gap:+.4f}{marker}')

    # 逐属性语义对对比
    report_stats.append('\n' + '=' * 80)
    report_stats.append(
        'Phase 0: 逐属性关键语义对对比')
    report_stats.append('=' * 80)

    for attr_name in ATTR_NAMES:
        key = f'attr_{attr_name}'
        report_stats.append(
            f'\n--- Attribute: {attr_name} ---')
        report_stats.append(
            f'  {"类别对":<55} {"预期":<20} '
            + '  '.join(f'{e:<10}' for e in encoder_names))
        report_stats.append('  ' + '-' * 100)

        for pair_spec in SEMANTIC_PAIRS_SPEC:
            kw1, kw2, expected = pair_spec
            idx1 = find_class_index(class_names, kw1)
            idx2 = find_class_index(class_names, kw2)
            if idx1 is None or idx2 is None:
                continue
            pair_label = (
                f'{class_names[idx1][:25]} <-> '
                f'{class_names[idx2][:25]}')
            vals = []
            for enc in encoder_names:
                sim = all_results[enc][key]['sim_matrix']
                vals.append(f'{sim[idx1, idx2]:.4f}')
            report_stats.append(
                f'  {pair_label:<55} {expected:<20} '
                + '  '.join(f'{v:<10}' for v in vals))

    # Go/No-Go 判断
    report_stats.append('\n' + '=' * 80)
    report_stats.append('Go/No-Go 判断')
    report_stats.append('=' * 80)
    report_stats.append(
        '判断标准:')
    report_stats.append(
        '  Go: BioMistral 域内-域间差距 > CLIP 域内-域间差距')
    report_stats.append(
        '  Go: BioMistral 非对角线 std > CLIP 非对角线 std '
        '(区分度更好)')
    report_stats.append(
        '  Go: 关键语义对方向符合医学预期')

    # 自动判断 (用层次化文本结果)
    if 'biomistral' in all_results:
        clip_stats = all_results['clip']['hierarchical']['stats']
        bio_stats = (
            all_results['biomistral']['hierarchical']['stats'])

        std_better = (
            bio_stats['offdiag_std'] > clip_stats['offdiag_std'])
        clip_gap = (clip_stats.get('intra_domain_mean', 0)
                    - clip_stats.get('inter_domain_mean', 0))
        bio_gap = (bio_stats.get('intra_domain_mean', 0)
                   - bio_stats.get('inter_domain_mean', 0))
        gap_better = bio_gap > clip_gap

        report_stats.append(
            f'\n  BioMistral std ({bio_stats["offdiag_std"]:.4f}) '
            f'vs CLIP std ({clip_stats["offdiag_std"]:.4f}): '
            f'{"PASS" if std_better else "FAIL"}')
        report_stats.append(
            f'  BioMistral 域内-域间差距 ({bio_gap:+.4f}) '
            f'vs CLIP ({clip_gap:+.4f}): '
            f'{"PASS" if gap_better else "FAIL"}')

        if std_better and gap_better:
            report_stats.append(
                '\n  >>> 结论: GO - BioMistral 语义结构优于 CLIP，'
                '建议继续 Phase 1 <<<')
        elif std_better or gap_better:
            report_stats.append(
                '\n  >>> 结论: CONDITIONAL GO - '
                'BioMistral 部分指标优于 CLIP，'
                '需要结合语义对分析综合判断 <<<')
        else:
            report_stats.append(
                '\n  >>> 结论: NO-GO - '
                'BioMistral 语义结构未显著优于 CLIP <<<')

    stats_path = output_dir / 'statistics_summary.txt'
    with open(stats_path, 'w') as f:
        f.write('\n'.join(report_stats))
    print(f'统计摘要已保存: {stats_path}')

    # 打印到控制台
    print('\n'.join(report_stats))


def main():
    parser = argparse.ArgumentParser(
        description='Phase 0: 文本编码器语义结构验证')
    parser.add_argument(
        '--use-4bit', action='store_true',
        help='BioMistral 使用 INT4 量化 (2080 Ti 11GB)')
    parser.add_argument(
        '--output-dir', type=str,
        default='analysis_results/phase0',
        help='输出目录')
    parser.add_argument(
        '--device', type=str, default='cuda',
        help='设备 (cuda/cpu)')
    parser.add_argument(
        '--skip-biomistral', action='store_true',
        help='跳过 BioMistral (仅对比 CLIP vs BiomedCLIP)')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载文本数据
    print('加载文本数据 ...')
    class_names = load_class_names()
    expanded_names = load_expanded_names()
    hier_texts = load_hierarchical_texts()
    print(f'  共 {len(class_names)} 类 '
          f'(20 base + 11 novel)')
    print(f'  简单类名示例: {class_names[:3]}')
    print(f'  expanded 示例: {expanded_names[:2]}')
    print(f'  层次化描述: 每类 {len(hier_texts[0])} 条属性')

    # 依次加载编码器，编码，释放
    encoder_names = ['clip', 'biomedclip']
    if not args.skip_biomistral:
        encoder_names.append('biomistral')

    all_results = {}

    for enc_name in encoder_names:
        emb_cn, emb_exp, emb_hier, per_attr_embs = run_single_encoder(
            enc_name, class_names, expanded_names, hier_texts,
            args.device, args.use_4bit)

        sim_cn = compute_similarity_matrix(emb_cn)
        sim_exp = compute_similarity_matrix(emb_exp)
        sim_hier = compute_similarity_matrix(emb_hier)

        all_results[enc_name] = {
            'classname': {
                'embeddings': emb_cn,
                'sim_matrix': sim_cn,
                'stats': compute_statistics(sim_cn, class_names),
                'pairs': analyze_semantic_pairs(
                    sim_cn, class_names, SEMANTIC_PAIRS_SPEC),
            },
            'expanded': {
                'embeddings': emb_exp,
                'sim_matrix': sim_exp,
                'stats': compute_statistics(sim_exp, class_names),
                'pairs': analyze_semantic_pairs(
                    sim_exp, class_names, SEMANTIC_PAIRS_SPEC),
            },
            'hierarchical': {
                'embeddings': emb_hier,
                'sim_matrix': sim_hier,
                'stats': compute_statistics(
                    sim_hier, class_names),
                'pairs': analyze_semantic_pairs(
                    sim_hier, class_names, SEMANTIC_PAIRS_SPEC),
            },
        }

        # 逐属性结果
        for attr_name in ATTR_NAMES:
            sim_attr = compute_similarity_matrix(
                per_attr_embs[attr_name])
            all_results[enc_name][f'attr_{attr_name}'] = {
                'embeddings': per_attr_embs[attr_name],
                'sim_matrix': sim_attr,
                'stats': compute_statistics(sim_attr, class_names),
                'pairs': analyze_semantic_pairs(
                    sim_attr, class_names, SEMANTIC_PAIRS_SPEC),
            }

    # 绘制热力图
    print('\n生成可视化 ...')

    for mode, title in [('classname', 'Class Name'),
                        ('expanded', 'Expanded Description'),
                        ('hierarchical', 'V2 Hierarchical 4-Attr')]:
        sims = [all_results[e][mode]['sim_matrix']
                for e in encoder_names]
        plot_heatmaps(
            sims, encoder_names, class_names,
            title,
            output_dir / f'similarity_heatmaps_{mode}.png')

    # 逐属性热力图 (每个属性一张，3 个编码器并排)
    for attr_name in ATTR_NAMES:
        key = f'attr_{attr_name}'
        sims = [all_results[e][key]['sim_matrix']
                for e in encoder_names]
        plot_heatmaps(
            sims, encoder_names, class_names,
            f'Attribute: {attr_name}',
            output_dir / f'similarity_heatmaps_attr_{attr_name}.png')

    # 生成报告
    format_report(all_results, class_names, output_dir)

    # 保存原始数据 (方便后续分析)
    save_dict = {}
    for e in encoder_names:
        for m in ['classname', 'expanded', 'hierarchical']:
            save_dict[f'{e}_{m}'] = all_results[e][m]['sim_matrix']
        for attr_name in ATTR_NAMES:
            key = f'attr_{attr_name}'
            save_dict[f'{e}_{key}'] = all_results[e][key]['sim_matrix']
    np.savez(output_dir / 'raw_similarities.npz', **save_dict)
    print(f'\n原始数据已保存: {output_dir}/raw_similarities.npz')

    print('\n' + '=' * 50)
    print('Phase 0 验证实验完成!')
    print(f'所有结果保存在: {output_dir}/')
    print('=' * 50)


if __name__ == '__main__':
    main()
