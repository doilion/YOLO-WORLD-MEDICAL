#!/usr/bin/env python3
"""
YOLO-World 阈值优化工具
基于实际检测结果分析最佳score_thr和nms_iou参数
适用于 yolo-world 环境
"""

import os
import sys
import json
import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from pathlib import Path

# 添加项目路径
sys.path.append('/root/code/YOLO-World')

def analyze_detection_results(result_file):
    """分析检测结果中的置信度分布"""
    
    print(f"分析检测结果文件: {result_file}")
    
    # 加载检测结果
    try:
        with open(result_file, 'rb') as f:
            results = pickle.load(f)
    except Exception as e:
        print(f"加载结果文件失败: {e}")
        return None
    
    all_scores = []
    class_scores = defaultdict(list)
    
    # 遍历所有图片的检测结果
    for img_result in results:
        if hasattr(img_result, 'scores') and hasattr(img_result, 'labels'):
            scores = img_result.scores.cpu().numpy()
            labels = img_result.labels.cpu().numpy()
            
            all_scores.extend(scores)
            
            for score, label in zip(scores, labels):
                class_scores[int(label)].append(float(score))
    
    if not all_scores:
        print("没有找到有效的检测结果")
        return None
    
    all_scores = np.array(all_scores)
    
    # 统计分析
    analysis = {
        'total_detections': len(all_scores),
        'score_statistics': {
            'min': float(np.min(all_scores)),
            'max': float(np.max(all_scores)),
            'mean': float(np.mean(all_scores)),
            'median': float(np.median(all_scores)),
            'std': float(np.std(all_scores)),
            'percentiles': {
                '5%': float(np.percentile(all_scores, 5)),
                '10%': float(np.percentile(all_scores, 10)),
                '25%': float(np.percentile(all_scores, 25)),
                '75%': float(np.percentile(all_scores, 75)),
                '90%': float(np.percentile(all_scores, 90)),
                '95%': float(np.percentile(all_scores, 95)),
                '99%': float(np.percentile(all_scores, 99))
            }
        },
        'threshold_analysis': {},
        'class_wise_scores': {}
    }
    
    # 分析不同阈值下的保留率
    thresholds = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
    
    for thr in thresholds:
        kept_count = np.sum(all_scores >= thr)
        kept_ratio = kept_count / len(all_scores)
        analysis['threshold_analysis'][str(thr)] = {
            'kept_count': int(kept_count),
            'kept_ratio': float(kept_ratio),
            'filtered_count': int(len(all_scores) - kept_count)
        }
    
    # 按类别分析
    for class_id, scores in class_scores.items():
        if scores:
            scores_array = np.array(scores)
            analysis['class_wise_scores'][str(class_id)] = {
                'count': len(scores),
                'mean_score': float(np.mean(scores_array)),
                'min_score': float(np.min(scores_array)),
                'max_score': float(np.max(scores_array)),
                'median_score': float(np.median(scores_array))
            }
    
    return analysis, all_scores, class_scores

def visualize_score_distribution(all_scores, class_scores, output_dir='./score_analysis'):
    """可视化置信度分布"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 整体分数分布直方图
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.hist(all_scores, bins=50, alpha=0.7, color='blue', edgecolor='black')
    plt.xlabel('置信度分数')
    plt.ylabel('检测框数量')
    plt.title('整体置信度分布')
    plt.grid(True, alpha=0.3)
    
    # 2. 对数尺度分布
    plt.subplot(2, 2, 2)
    plt.hist(all_scores, bins=50, alpha=0.7, color='green', edgecolor='black')
    plt.xlabel('置信度分数')
    plt.ylabel('检测框数量 (对数尺度)')
    plt.title('置信度分布 (对数尺度)')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    # 3. 累积分布
    plt.subplot(2, 2, 3)
    sorted_scores = np.sort(all_scores)
    cumulative = np.arange(1, len(sorted_scores) + 1) / len(sorted_scores)
    plt.plot(sorted_scores, cumulative, linewidth=2)
    plt.xlabel('置信度分数')
    plt.ylabel('累积比例')
    plt.title('置信度累积分布')
    plt.grid(True, alpha=0.3)
    
    # 4. 关键阈值线
    plt.subplot(2, 2, 4)
    plt.hist(all_scores, bins=100, alpha=0.7, color='red', edgecolor='black')
    
    # 添加关键阈值线
    thresholds = [0.001, 0.01, 0.1]
    colors = ['green', 'orange', 'red']
    for thr, color in zip(thresholds, colors):
        plt.axvline(x=thr, color=color, linestyle='--', linewidth=2, 
                   label=f'threshold={thr}')
    
    plt.xlabel('置信度分数')
    plt.ylabel('检测框数量')
    plt.title('关键阈值对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'score_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. 按类别的置信度分布
    if class_scores:
        plt.figure(figsize=(15, 10))
        
        # 计算需要的子图数量
        n_classes = len(class_scores)
        cols = min(4, n_classes)
        rows = (n_classes + cols - 1) // cols
        
        for i, (class_id, scores) in enumerate(class_scores.items()):
            if len(scores) > 0:
                plt.subplot(rows, cols, i + 1)
                plt.hist(scores, bins=30, alpha=0.7, edgecolor='black')
                plt.xlabel('置信度分数')
                plt.ylabel('数量')
                plt.title(f'类别 {class_id}')
                plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'class_wise_distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()

def generate_recommendations(analysis):
    """基于分析结果生成推荐的阈值设置"""
    
    recommendations = []
    
    stats = analysis['score_statistics']
    threshold_analysis = analysis['threshold_analysis']
    
    # 基于统计信息的推荐
    recommendations.append("=== 基于统计分析的推荐 ===")
    recommendations.append(f"置信度范围: {stats['min']:.4f} - {stats['max']:.4f}")
    recommendations.append(f"平均置信度: {stats['mean']:.4f}")
    recommendations.append(f"中位数置信度: {stats['median']:.4f}")
    
    # 推荐score_thr
    recommendations.append("\\n=== score_thr 推荐 ===")
    
    # 找到保留90%检测框的阈值
    for thr, info in threshold_analysis.items():
        if info['kept_ratio'] >= 0.9:
            recommendations.append(f"保留90%检测框: score_thr <= {thr}")
            break
    
    # 找到保留80%检测框的阈值  
    for thr, info in threshold_analysis.items():
        if info['kept_ratio'] >= 0.8:
            recommendations.append(f"保留80%检测框: score_thr <= {thr}")
            break
    
    # 基于分位数的推荐
    p10 = stats['percentiles']['10%']
    p25 = stats['percentiles']['25%']
    
    recommendations.append(f"\\n=== 具体建议 ===")
    recommendations.append(f"1. 高召回率模式: score_thr = {p10:.4f} (保留90%检测)")
    recommendations.append(f"2. 平衡模式: score_thr = {p25:.4f} (保留75%检测)")
    recommendations.append(f"3. 高精度模式: score_thr = {stats['median']:.4f} (保留50%检测)")
    
    # 基于你的实验结果
    recommendations.append(f"\\n=== 基于你的实验发现 ===")
    recommendations.append(f"你发现 0.01 → 0.001 效果变好，说明：")
    recommendations.append(f"1. 模型输出的真正有效检测置信度较低")
    recommendations.append(f"2. 建议继续测试更低阈值: 0.0005, 0.0001")
    recommendations.append(f"3. 当前 0.001 可能仍不是最优值")
    
    return recommendations

def quick_threshold_test(config_path, checkpoint_path):
    """快速测试不同阈值组合"""
    
    # 基于用户发现：0.01→0.001效果变好，重点测试低阈值
    test_combinations = [
        (0.001, 0.7, "当前最佳"),
        (0.0005, 0.7, "更低置信度"),
        (0.0001, 0.7, "极低置信度"),
        (0.001, 0.5, "当前置信度+严格NMS"),
        (0.001, 0.6, "当前置信度+中等NMS"),
        (0.001, 0.8, "当前置信度+宽松NMS"),
        (0.0005, 0.6, "低置信度+中等NMS"),
    ]
    
    print("="*60)
    print("快速阈值测试")
    print("="*60)
    
    results = []
    
    for i, (score_thr, nms_iou, desc) in enumerate(test_combinations):
        print(f"\n[{i+1}/{len(test_combinations)}] 测试: {desc}")
        print(f"参数: score_thr={score_thr}, nms_iou={nms_iou}")
        
        # 创建临时配置
        temp_config = f"temp_test_config_{i}.py"
        config_content = f"""
_base_ = '{config_path}'

model = dict(
    test_cfg=dict(
        score_thr={score_thr},
        nms=dict(type='nms', iou_threshold={nms_iou}),
        max_per_img=300,
        multi_label=True
    )
)
"""
        with open(temp_config, 'w') as f:
            f.write(config_content)
        
        # 运行测试
        cmd = f"python tools/test.py {temp_config} {checkpoint_path} --out temp_result_{i}.pkl"
        print(f"运行: {cmd}")
        
        exit_code = os.system(cmd)
        
        if exit_code == 0:
            print(f"✓ {desc} - 成功")
            results.append({
                'score_thr': score_thr,
                'nms_iou': nms_iou,
                'description': desc,
                'status': 'success',
                'result_file': f'temp_result_{i}.pkl'
            })
        else:
            print(f"✗ {desc} - 失败")
        
        # 清理临时配置
        if os.path.exists(temp_config):
            os.remove(temp_config)
    
    return results

def main():
    """主函数"""
    
    parser = argparse.ArgumentParser(description='YOLO-World阈值优化工具')
    parser.add_argument('--config', default='configs/ours/yolo_world_l_with_text.py', 
                       help='配置文件路径')
    parser.add_argument('--checkpoint', required=True, help='模型权重文件路径')
    parser.add_argument('--mode', choices=['analyze', 'test'], default='analyze',
                       help='运行模式: analyze(分析已有结果) 或 test(快速测试)')
    parser.add_argument('--result-file', help='检测结果文件路径(analyze模式需要)')
    
    args = parser.parse_args()
    
    if args.mode == 'test':
        # 快速测试模式
        if not os.path.exists(args.checkpoint):
            print(f"模型权重文件不存在: {args.checkpoint}")
            return
            
        print("开始快速阈值测试...")
        results = quick_threshold_test(args.config, args.checkpoint)
        
        print("\n" + "="*60)
        print("测试总结")
        print("="*60)
        
        successful_tests = [r for r in results if r['status'] == 'success']
        print(f"成功测试: {len(successful_tests)}/{len(results)}")
        
        if successful_tests:
            print("\n推荐配置（基于你的发现 0.01→0.001 效果变好）:")
            for i, result in enumerate(successful_tests[:3]):
                print(f"{i+1}. {result['description']}: "
                     f"score_thr={result['score_thr']}, nms_iou={result['nms_iou']}")
        
        # 清理临时文件
        for i in range(len(results)):
            temp_file = f'temp_result_{i}.pkl'
            if os.path.exists(temp_file):
                os.remove(temp_file)
        
        return
    
    # 分析模式
    result_file = args.result_file or "detection_results.pkl"
    
    if not os.path.exists(result_file):
        print(f"检测结果文件不存在: {result_file}")
        print("请先运行以下命令生成检测结果:")
        print(f"python tools/test.py {args.config} {args.checkpoint} --out detection_results.pkl")
        print("\n或者使用快速测试模式:")
        print(f"python {__file__} --mode test --checkpoint {args.checkpoint}")
        return
    
    # 分析结果
    print("开始分析检测结果...")
    result = analyze_detection_results(result_file)
    
    if result is None:
        return
    
    analysis, all_scores, class_scores = result
    
    # 保存分析结果
    output_dir = "./score_analysis"
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存JSON分析报告
    with open(os.path.join(output_dir, 'score_analysis.json'), 'w') as f:
        json.dump(analysis, f, indent=2)
    
    # 生成可视化
    print("生成可视化图表...")
    visualize_score_distribution(all_scores, class_scores, output_dir)
    
    # 生成推荐
    recommendations = generate_recommendations(analysis)
    
    # 保存推荐报告
    with open(os.path.join(output_dir, 'recommendations.txt'), 'w', encoding='utf-8') as f:
        for rec in recommendations:
            f.write(rec + '\\n')
    
    # 打印关键信息
    print("\\n" + "="*60)
    print("置信度分析报告")
    print("="*60)
    
    stats = analysis['score_statistics']
    print(f"总检测框数: {analysis['total_detections']}")
    print(f"置信度范围: {stats['min']:.4f} - {stats['max']:.4f}")
    print(f"平均值: {stats['mean']:.4f}")
    print(f"中位数: {stats['median']:.4f}")
    print(f"标准差: {stats['std']:.4f}")
    
    print("\\n分位数分析:")
    for percentile, value in stats['percentiles'].items():
        print(f"  {percentile}: {value:.4f}")
    
    print("\\n不同阈值的保留率:")
    for thr, info in analysis['threshold_analysis'].items():
        if float(thr) <= 0.1:  # 只显示相关的低阈值
            print(f"  score_thr={thr}: 保留 {info['kept_ratio']:.1%} ({info['kept_count']}个)")
    
    print("\\n" + "\\n".join(recommendations))
    
    print(f"\\n详细分析结果已保存到: {output_dir}/")
    print(f"- score_analysis.json: 完整数值分析")
    print(f"- score_distribution.png: 分布可视化") 
    print(f"- class_wise_distribution.png: 按类别分布")
    print(f"- recommendations.txt: 优化建议")

if __name__ == '__main__':
    main()