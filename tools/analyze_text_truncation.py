#!/usr/bin/env python3
"""
分析CLIP文本截断问题

该脚本用于分析TBS文本在CLIP tokenizer处理时的截断情况。
"""

import json
import argparse
from typing import List, Dict, Tuple


def analyze_text_truncation(text_path: str) -> Dict:
    """分析文本截断情况"""
    # 加载文本
    with open(text_path, 'r') as f:
        texts = json.load(f)
    
    # 定义类别名称
    class_names = [
        "normal",
        "ascus",
        "asch",
        "lsil",
        "hsil_scc_omn",
        "dysbacteriosis_herpes_act",
        "ec",
        "Serous effusion-Diseased cells",
        "Serous effusion-Ovarian cancer",
        "Thyroid gland-Suspicious for Malignancy",
        "Thyroid gland-Malignant tumour",
        "Urine-SHGUC",
        "respiratory tract-Diseased cells",
        "agc_adenocarcinoma_em",
        "vaginalis",
        "monilia",
        "Serous effusion-Breast cancer",
        "Serous effusion-adenocarcinoma",
        "Thyroid gland-Papillary cancer",
        "Urine-AUC",
        "Urine-HGUC",
        "respiratory tract-Small cell carcinoma",
        "respiratory tract-Squamous cell cinoma",
        "respiratory tract-adenocarcinoma",
        "respiratory tract-Suspicious for Malignancy"
    ]
    
    results = {
        'total_classes': len(texts),
        'analysis': []
    }
    
    # CLIP的大致字符限制（77 tokens ≈ 300-350 characters）
    CLIP_CHAR_LIMIT = 350
    
    print(f"\n{'='*80}")
    print(f"TBS文本截断分析报告")
    print(f"{'='*80}\n")
    
    print(f"总类别数: {len(texts)}")
    print(f"CLIP字符限制（估计）: ~{CLIP_CHAR_LIMIT} 字符\n")
    
    # 分析每个类别
    truncated_count = 0
    for i, text_list in enumerate(texts):
        if i < len(class_names) and text_list:
            class_name = class_names[i]
            text = text_list[0]
            text_len = len(text)
            
            is_truncated = text_len > CLIP_CHAR_LIMIT
            if is_truncated:
                truncated_count += 1
            
            analysis = {
                'class_id': i,
                'class_name': class_name,
                'text_length': text_len,
                'is_truncated': is_truncated,
                'text_preview': text[:100] + '...' if text_len > 100 else text
            }
            results['analysis'].append(analysis)
            
            if is_truncated:
                print(f"⚠️  类别 {i}: {class_name}")
                print(f"   长度: {text_len} 字符 (将被截断)")
                print(f"   预览: {text[:80]}...")
                print()
    
    results['truncated_count'] = truncated_count
    results['truncation_rate'] = truncated_count / len(texts) * 100
    
    print(f"\n{'='*60}")
    print(f"总结:")
    print(f"- 将被截断的类别数: {truncated_count}/{len(texts)} ({results['truncation_rate']:.1f}%)")
    print(f"- 受影响的主要是详细的医学描述")
    print(f"{'='*60}\n")
    
    # 找出最长的描述
    longest = max(results['analysis'], key=lambda x: x['text_length'])
    print(f"最长的描述:")
    print(f"- 类别: {longest['class_name']}")
    print(f"- 长度: {longest['text_length']} 字符")
    
    return results


def suggest_solutions():
    """提供解决方案建议"""
    print(f"\n{'='*80}")
    print(f"解决方案建议")
    print(f"{'='*80}\n")
    
    solutions = [
        {
            'title': '1. 使用更长上下文的文本编码器',
            'description': '替换CLIP为支持更长文本的编码器，如：',
            'options': [
                '- Qwen系列（max_length=512）',
                '- LLaMA系列（max_length=512）',
                '- BERT类模型（max_length=512）'
            ],
            'pros': '保留完整的医学描述信息',
            'cons': '可能需要重新训练或微调'
        },
        {
            'title': '2. 文本摘要/关键信息提取',
            'description': '对长文本进行智能摘要，保留关键诊断特征：',
            'options': [
                '- 提取关键医学术语',
                '- 使用医学领域的摘要模型',
                '- 人工精简描述，保留核心特征'
            ],
            'pros': '兼容现有CLIP模型',
            'cons': '可能丢失部分细节信息'
        },
        {
            'title': '3. 分层文本编码',
            'description': '将长文本分段处理：',
            'options': [
                '- 将文本分成多个片段分别编码',
                '- 使用注意力机制聚合多个片段的特征',
                '- 实现滑动窗口编码'
            ],
            'pros': '保留较完整的信息',
            'cons': '增加计算复杂度'
        },
        {
            'title': '4. 混合方案',
            'description': '结合多种策略：',
            'options': [
                '- 短文本使用CLIP，长文本使用其他编码器',
                '- 主要特征用CLIP，详细描述用辅助编码器',
                '- 预计算长文本特征，训练时直接使用'
            ],
            'pros': '灵活性高，可以逐步优化',
            'cons': '实现相对复杂'
        }
    ]
    
    for solution in solutions:
        print(f"\n{solution['title']}")
        print(f"{solution['description']}")
        for option in solution['options']:
            print(f"  {option}")
        print(f"  ✅ 优点: {solution['pros']}")
        print(f"  ❌ 缺点: {solution['cons']}")
    
    print(f"\n{'='*80}")
    print(f"推荐方案：")
    print(f"{'='*80}")
    print(f"""
对于医学细胞检测这个特定场景，建议采用以下方案：

1. 短期方案（快速实施）:
   - 优化现有TBS文本描述，提取关键诊断特征
   - 确保在350字符内包含最重要的信息
   - 可以为每个类别准备多个不同角度的简短描述

2. 中期方案（性能提升）:
   - 切换到Qwen或LLaMA等支持更长文本的编码器
   - 这些模型已在配置文件中有实现，可以直接使用
   - 支持512 tokens，足够容纳完整的医学描述

3. 长期方案（最优性能）:
   - 训练专门的医学文本编码器
   - 结合医学知识库，增强文本理解能力
   - 实现多模态融合，充分利用图像和文本信息
""")


def main():
    parser = argparse.ArgumentParser(description='分析TBS文本截断问题')
    parser.add_argument(
        '--text-path',
        type=str,
        default='data/tbs/all_24.json',
        help='TBS文本文件路径'
    )
    parser.add_argument(
        '--show-solutions',
        action='store_true',
        help='显示解决方案建议'
    )
    
    args = parser.parse_args()
    
    # 分析文本截断
    results = analyze_text_truncation(args.text_path)
    
    # 显示解决方案
    if args.show_solutions:
        suggest_solutions()
    
    # 保存分析结果
    output_path = args.text_path.replace('.json', '_truncation_analysis.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n分析结果已保存至: {output_path}")


if __name__ == '__main__':
    main()