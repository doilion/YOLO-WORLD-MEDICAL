#!/usr/bin/env python3
"""
医学细胞数据集类别分布分析工具
分析不同类别的样本个数、比例、分布特征等
"""

import json
import numpy as np
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

class ClassDistributionAnalyzer:
    def __init__(self, freq_file: str = 'data/class_frequency_train.json'):
        """初始化分析器

        Args:
            freq_file: 类别频率统计文件路径
        """
        self.freq_file = freq_file
        self.class_freq = self._load_frequency_data()
        self.sorted_classes = sorted(self.class_freq.items(), key=lambda x: x[1], reverse=True)
        self.total_samples = sum(self.class_freq.values())
        self.num_classes = len(self.class_freq)

    def _load_frequency_data(self) -> Dict[str, int]:
        """加载类别频率数据"""
        try:
            with open(self.freq_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"错误: 找不到文件 {self.freq_file}")
            return {}
        except json.JSONDecodeError:
            print(f"错误: {self.freq_file} 不是有效的JSON文件")
            return {}

    def get_basic_statistics(self) -> Dict:
        """获取基本统计信息"""
        frequencies = [freq for _, freq in self.sorted_classes]

        stats = {
            'total_samples': self.total_samples,
            'num_classes': self.num_classes,
            'mean_freq': np.mean(frequencies),
            'median_freq': np.median(frequencies),
            'std_freq': np.std(frequencies),
            'min_freq': min(frequencies),
            'max_freq': max(frequencies),
            'imbalance_ratio': max(frequencies) / min(frequencies) if min(frequencies) > 0 else float('inf')
        }
        return stats

    def categorize_classes(self) -> Dict[str, List[Tuple[str, int]]]:
        """按样本数量对类别进行分层"""
        stats = self.get_basic_statistics()
        mean_freq = stats['mean_freq']

        # 定义分层阈值
        thresholds = {
            'head': mean_freq,           # 头部: 高于平均值
            'upper_medium': mean_freq * 0.5,  # 中上部: 平均值50%以上
            'lower_medium': mean_freq * 0.1,  # 中下部: 平均值10%以上
            'tail': mean_freq * 0.01,         # 尾部: 平均值1%以上
            # 极端尾部: 平均值1%以下
        }

        categories = {
            'head': [],           # 头部类别
            'upper_medium': [],   # 中上部类别
            'lower_medium': [],   # 中下部类别
            'tail': [],           # 尾部类别
            'extreme_tail': []    # 极端尾部类别
        }

        for name, freq in self.sorted_classes:
            if freq >= thresholds['head']:
                categories['head'].append((name, freq))
            elif freq >= thresholds['upper_medium']:
                categories['upper_medium'].append((name, freq))
            elif freq >= thresholds['lower_medium']:
                categories['lower_medium'].append((name, freq))
            elif freq >= thresholds['tail']:
                categories['tail'].append((name, freq))
            else:
                categories['extreme_tail'].append((name, freq))

        return categories, thresholds

    def analyze_medical_categories(self) -> Dict[str, List[Tuple[str, int]]]:
        """按医学重要性分类"""
        medical_categories = {
            'malignant': [],      # 恶性肿瘤
            'suspicious': [],     # 可疑病变
            'abnormal': [],       # 异常细胞
            'inflammatory': [],   # 炎症感染
            'normal': []          # 正常细胞
        }

        # 医学关键词映射
        keywords = {
            'malignant': ['malignant', 'cancer', 'carcinoma', 'scc', 'adenocarcinoma', 'hguc'],
            'suspicious': ['suspicious', 'hsil', 'auc'],
            'abnormal': ['diseased', 'ascus', 'asch', 'lsil', 'shguc', 'agc'],
            'inflammatory': ['dysbacteriosis', 'herpes', 'vaginalis', 'monilia', 'ec'],
            'normal': ['normal']
        }

        for name, freq in self.sorted_classes:
            name_lower = name.lower()
            categorized = False

            for category, keyword_list in keywords.items():
                if any(keyword in name_lower for keyword in keyword_list):
                    medical_categories[category].append((name, freq))
                    categorized = True
                    break

            if not categorized:
                medical_categories['abnormal'].append((name, freq))  # 默认分类

        return medical_categories

    def print_detailed_analysis(self):
        """打印详细分析报告"""
        print("=" * 100)
        print("🔬 医学细胞数据集类别分布详细分析报告")
        print("=" * 100)

        # 1. 基本统计信息
        stats = self.get_basic_statistics()
        print(f"\n📊 基本统计信息:")
        print(f"{'总样本数:':<20} {stats['total_samples']:>10,}")
        print(f"{'类别数量:':<20} {stats['num_classes']:>10}")
        print(f"{'平均频率:':<20} {stats['mean_freq']:>10.1f}")
        print(f"{'中位频率:':<20} {stats['median_freq']:>10.1f}")
        print(f"{'标准差:':<20} {stats['std_freq']:>10.1f}")
        print(f"{'最大频率:':<20} {stats['max_freq']:>10,}")
        print(f"{'最小频率:':<20} {stats['min_freq']:>10,}")
        print(f"{'不平衡比例:':<20} {stats['imbalance_ratio']:>10.1f}:1")

        # 2. 详细类别列表
        print(f"\n📋 所有类别详细信息 (按样本数排序):")
        print("-" * 100)
        print(f"{'排名':<4} {'类别名称':<45} {'样本数':<10} {'比例':<8} {'累积比例':<10} {'分层'}")
        print("-" * 100)

        categories, thresholds = self.categorize_classes()
        cumulative_ratio = 0

        for i, (name, freq) in enumerate(self.sorted_classes, 1):
            ratio = freq / self.total_samples * 100
            cumulative_ratio += ratio

            # 确定分层
            if freq >= thresholds['head']:
                tier = "头部"
            elif freq >= thresholds['upper_medium']:
                tier = "中上"
            elif freq >= thresholds['lower_medium']:
                tier = "中下"
            elif freq >= thresholds['tail']:
                tier = "尾部"
            else:
                tier = "极端尾部"

            print(f"{i:<4} {name:<45} {freq:<10,} {ratio:<7.2f}% {cumulative_ratio:<9.2f}% {tier}")

        # 3. 分层统计
        print(f"\n🏷️ 分层统计:")
        print("-" * 60)
        tier_names = {
            'head': '头部类别',
            'upper_medium': '中上部类别',
            'lower_medium': '中下部类别',
            'tail': '尾部类别',
            'extreme_tail': '极端尾部类别'
        }

        for tier, classes in categories.items():
            if classes:
                tier_samples = sum(freq for _, freq in classes)
                tier_ratio = tier_samples / self.total_samples * 100
                print(f"{tier_names[tier]:<12}: {len(classes):>2}个类别, {tier_samples:>8,}样本 ({tier_ratio:>5.1f}%)")

        # 4. 医学分类统计
        medical_categories = self.analyze_medical_categories()
        print(f"\n🏥 医学重要性分类:")
        print("-" * 80)
        medical_names = {
            'malignant': '恶性肿瘤',
            'suspicious': '可疑病变',
            'abnormal': '异常细胞',
            'inflammatory': '炎症感染',
            'normal': '正常细胞'
        }

        for category, classes in medical_categories.items():
            if classes:
                category_samples = sum(freq for _, freq in classes)
                category_ratio = category_samples / self.total_samples * 100
                print(f"\n{medical_names[category]} ({len(classes)}个类别, {category_samples:,}样本, {category_ratio:.1f}%):")

                for name, freq in classes:
                    ratio = freq / self.total_samples * 100
                    print(f"  {name:<45} {freq:>6,} ({ratio:>5.2f}%)")

        # 5. 关键发现
        print(f"\n🔍 关键发现和建议:")
        print("-" * 50)

        # 头部类别分析
        head_samples = sum(freq for _, freq in categories['head'])
        head_ratio = head_samples / self.total_samples * 100
        print(f"1. 头部类别主导: {len(categories['head'])}个类别占{head_ratio:.1f}%的数据")

        # 长尾类别分析
        tail_and_extreme = categories['tail'] + categories['extreme_tail']
        tail_samples = sum(freq for _, freq in tail_and_extreme)
        tail_ratio = tail_samples / self.total_samples * 100
        print(f"2. 长尾问题严重: {len(tail_and_extreme)}个尾部类别仅占{tail_ratio:.2f}%的数据")

        # 医学重要性分析
        malignant_samples = sum(freq for _, freq in medical_categories['malignant'])
        malignant_ratio = malignant_samples / self.total_samples * 100
        print(f"3. 恶性肿瘤类别: {len(medical_categories['malignant'])}个类别, 占{malignant_ratio:.1f}%")

        # 不平衡程度
        if stats['imbalance_ratio'] > 1000:
            print(f"4. 极度不平衡: 最大最小比例达{stats['imbalance_ratio']:.0f}:1")
        elif stats['imbalance_ratio'] > 100:
            print(f"4. 严重不平衡: 最大最小比例达{stats['imbalance_ratio']:.0f}:1")

        print(f"\n💡 训练建议:")
        print("- 对尾部类别(特别是恶性肿瘤)使用过采样或合成数据")
        print("- 对头部类别(如normal)进行适当下采样")
        print("- 使用类别权重平衡损失函数")
        print("- 重点关注医学关键类别的召回率而非整体准确率")

    def generate_weight_recommendations(self) -> Dict[str, List[float]]:
        """生成权重建议"""
        frequencies = [freq for _, freq in self.sorted_classes]
        class_names = [name for name, _ in self.sorted_classes]

        # 方法1: 反比例权重
        inv_weights = [1.0 / freq for freq in frequencies]
        inv_weights_norm = [w / max(inv_weights) for w in inv_weights]

        # 方法2: 平方根反比例权重
        sqrt_inv_weights = [1.0 / np.sqrt(freq) for freq in frequencies]
        sqrt_inv_weights_norm = [w / max(sqrt_inv_weights) for w in sqrt_inv_weights]

        # 方法3: 对数权重
        log_weights = [1.0 / np.log(freq + 1) for freq in frequencies]
        log_weights_norm = [w / max(log_weights) for w in log_weights]

        # 方法4: 医学优先级权重
        medical_categories = self.analyze_medical_categories()
        medical_weights = []

        for name, freq in self.sorted_classes:
            if any(name in cat for cat in [medical_categories['malignant']]):
                weight = 5.0  # 恶性肿瘤最高权重
            elif any(name in cat for cat in [medical_categories['suspicious']]):
                weight = 3.0  # 可疑病变高权重
            elif any(name in cat for cat in [medical_categories['abnormal']]):
                weight = 2.0  # 异常细胞中权重
            elif any(name in cat for cat in [medical_categories['normal']]):
                weight = 0.1  # 正常细胞低权重
            else:
                weight = 1.0  # 其他标准权重
            medical_weights.append(weight)

        return {
            'inverse': inv_weights_norm,
            'sqrt_inverse': sqrt_inv_weights_norm,
            'log_inverse': log_weights_norm,
            'medical_priority': medical_weights,
            'class_names': class_names
        }

    def print_weight_recommendations(self):
        """打印权重建议"""
        weights = self.generate_weight_recommendations()

        print(f"\n⚖️ 类别权重建议:")
        print("=" * 80)

        methods = {
            'inverse': '反比例权重 (1/freq)',
            'sqrt_inverse': '平方根反比例权重 (1/sqrt(freq)) [推荐]',
            'log_inverse': '对数权重 (1/log(freq+1))',
            'medical_priority': '医学优先级权重'
        }

        for method, description in methods.items():
            print(f"\n{description}:")
            print("-" * 60)

            method_weights = weights[method]
            for i, (name, freq) in enumerate(self.sorted_classes):
                ratio = freq / self.total_samples * 100
                weight = method_weights[i]
                print(f"{name:<45} {weight:>6.3f} (样本:{freq:>6,}, {ratio:>5.2f}%)")

        # 生成配置文件格式的权重
        print(f"\n📝 配置文件格式 (推荐使用平方根反比例权重):")
        print("-" * 60)
        print("class_weight = [")
        for i, weight in enumerate(weights['sqrt_inverse']):
            name = weights['class_names'][i]
            print(f"    {weight:.3f},  # {name}")
        print("]")

    def save_to_csv(self, output_file: str = 'class_distribution_analysis.csv'):
        """保存分析结果到CSV文件"""
        if not HAS_PANDAS:
            print("⚠️  pandas未安装，跳过CSV保存")
            return

        data = []
        weights = self.generate_weight_recommendations()
        categories, _ = self.categorize_classes()
        medical_categories = self.analyze_medical_categories()

        # 确定每个类别的分层和医学分类
        tier_mapping = {}
        for tier, classes in categories.items():
            for name, _ in classes:
                tier_mapping[name] = tier

        medical_mapping = {}
        for med_cat, classes in medical_categories.items():
            for name, _ in classes:
                medical_mapping[name] = med_cat

        for i, (name, freq) in enumerate(self.sorted_classes):
            ratio = freq / self.total_samples * 100
            data.append({
                'rank': i + 1,
                'class_name': name,
                'sample_count': freq,
                'percentage': ratio,
                'tier': tier_mapping.get(name, 'unknown'),
                'medical_category': medical_mapping.get(name, 'unknown'),
                'inverse_weight': weights['inverse'][i],
                'sqrt_inverse_weight': weights['sqrt_inverse'][i],
                'log_inverse_weight': weights['log_inverse'][i],
                'medical_priority_weight': weights['medical_priority'][i]
            })

        df = pd.DataFrame(data)
        df.to_csv(output_file, index=False, encoding='utf-8')
        print(f"\n💾 分析结果已保存到: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='医学细胞数据集类别分布分析工具')
    parser.add_argument('--freq-file', default='data/class_frequency_train.json',
                       help='类别频率统计文件路径')
    parser.add_argument('--output-csv', default='class_distribution_analysis.csv',
                       help='输出CSV文件路径')
    parser.add_argument('--weights-only', action='store_true',
                       help='只输出权重建议')

    args = parser.parse_args()

    # 创建分析器
    analyzer = ClassDistributionAnalyzer(args.freq_file)

    if not analyzer.class_freq:
        print("错误: 无法加载类别频率数据")
        return

    if args.weights_only:
        analyzer.print_weight_recommendations()
    else:
        # 完整分析
        analyzer.print_detailed_analysis()
        analyzer.print_weight_recommendations()
        analyzer.save_to_csv(args.output_csv)


if __name__ == "__main__":
    main()