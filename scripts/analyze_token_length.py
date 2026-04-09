#!/usr/bin/env python
"""
分析层次化文本描述的 CLIP token 长度
验证是否超过 77 tokens 限制
"""

import json
import argparse
from pathlib import Path

# 尝试导入不同的 tokenizer
try:
    from transformers import CLIPTokenizer
    TOKENIZER_TYPE = "transformers"
except ImportError:
    try:
        import clip
        TOKENIZER_TYPE = "openai_clip"
    except ImportError:
        TOKENIZER_TYPE = None


def load_tokenizer():
    """加载 CLIP tokenizer"""
    if TOKENIZER_TYPE == "transformers":
        tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        return tokenizer, lambda text: len(tokenizer.encode(text))
    elif TOKENIZER_TYPE == "openai_clip":
        return None, lambda text: len(clip.tokenize(text, truncate=False)[0])
    else:
        # 简单估算：约 4 字符 = 1 token
        print("Warning: No CLIP tokenizer found, using estimation (4 chars ≈ 1 token)")
        return None, lambda text: len(text) // 4


def analyze_file(json_path: str, max_tokens: int = 77):
    """分析 JSON 文件中所有文本的 token 长度"""

    tokenizer, count_tokens = load_tokenizer()

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"\n{'='*80}")
    print(f"文件: {Path(json_path).name}")
    print(f"Token 限制: {max_tokens}")
    print(f"Tokenizer: {TOKENIZER_TYPE or 'estimation'}")
    print(f"{'='*80}\n")

    results = []
    total_count = 0
    exceed_count = 0

    for class_idx, class_attrs in enumerate(data):
        class_name = class_attrs[0].split('-')[0] if class_attrs else f"class_{class_idx}"

        for attr_text in class_attrs:
            total_count += 1

            # 提取属性名
            if '-' in attr_text:
                attr_name = attr_text.split(':')[0]
            else:
                attr_name = f"attr_{total_count}"

            # 计算 token 数
            try:
                token_count = count_tokens(attr_text)
            except Exception as e:
                token_count = len(attr_text) // 4  # fallback

            char_count = len(attr_text)
            exceeds = token_count > max_tokens

            if exceeds:
                exceed_count += 1

            results.append({
                'class': class_name,
                'attr': attr_name,
                'tokens': token_count,
                'chars': char_count,
                'exceeds': exceeds,
                'text_preview': attr_text[:80] + '...' if len(attr_text) > 80 else attr_text
            })

    # 打印结果
    print(f"{'类别':<35} {'属性':<25} {'Tokens':>8} {'字符':>8} {'状态':>8}")
    print("-" * 90)

    for r in results:
        status = "❌ 超限" if r['exceeds'] else "✅ 安全"
        print(f"{r['class']:<35} {r['attr'].split('-')[-1] if '-' in r['attr'] else r['attr']:<25} "
              f"{r['tokens']:>8} {r['chars']:>8} {status:>8}")

    # 统计摘要
    print(f"\n{'='*80}")
    print(f"统计摘要")
    print(f"{'='*80}")
    print(f"总描述数: {total_count}")
    print(f"超限数量: {exceed_count} ({exceed_count/total_count*100:.1f}%)")
    print(f"安全数量: {total_count - exceed_count} ({(total_count-exceed_count)/total_count*100:.1f}%)")

    # 按属性类型统计
    attr_stats = {}
    for r in results:
        attr_type = r['attr'].split('-')[-1] if '-' in r['attr'] else 'unknown'
        if attr_type not in attr_stats:
            attr_stats[attr_type] = {'total': 0, 'exceed': 0, 'tokens': []}
        attr_stats[attr_type]['total'] += 1
        attr_stats[attr_type]['tokens'].append(r['tokens'])
        if r['exceeds']:
            attr_stats[attr_type]['exceed'] += 1

    print(f"\n按属性类型统计:")
    print(f"{'属性类型':<20} {'总数':>8} {'超限':>8} {'超限率':>10} {'平均Tokens':>12} {'最大Tokens':>12}")
    print("-" * 75)
    for attr_type, stats in sorted(attr_stats.items()):
        avg_tokens = sum(stats['tokens']) / len(stats['tokens'])
        max_tokens_val = max(stats['tokens'])
        exceed_rate = stats['exceed'] / stats['total'] * 100
        print(f"{attr_type:<20} {stats['total']:>8} {stats['exceed']:>8} {exceed_rate:>9.1f}% {avg_tokens:>12.1f} {max_tokens_val:>12}")

    return results


def main():
    parser = argparse.ArgumentParser(description='分析 CLIP token 长度')
    parser.add_argument('--file', '-f', type=str,
                        default='data/text/tct_ngc_v3_hierarchical_base_classes.json',
                        help='JSON 文件路径')
    parser.add_argument('--max-tokens', '-m', type=int, default=77,
                        help='最大 token 数限制 (默认: 77)')
    parser.add_argument('--compare', '-c', action='store_true',
                        help='对比多个文件')

    args = parser.parse_args()

    if args.compare:
        # 对比多个版本
        files = [
            'data/text/tct_ngc_v3_hierarchical_base_classes.json',
            'data/text/tct_ngc_v3_hierarchical_v2_base_classes.json',
        ]
        for f in files:
            if Path(f).exists():
                analyze_file(f, args.max_tokens)
    else:
        analyze_file(args.file, args.max_tokens)


if __name__ == '__main__':
    main()
