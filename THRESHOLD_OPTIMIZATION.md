# YOLO-World 阈值优化指南

## 背景
你发现 `score_thr` 从 0.01 改为 0.001 效果变好，说明模型输出的有效检测置信度较低。

## 快速使用

### 1. 激活环境
```bash
conda activate yolo-world
cd /root/code/YOLO-World
```

### 2. 快速测试最佳阈值
```bash
# 替换为你的实际checkpoint路径
python tools/analyze_detection_scores.py \
    --mode test \
    --checkpoint /path/to/your/checkpoint.pth \
    --config configs/ours/yolo_world_l_with_text.py
```

### 3. 分析具体数值（可选）
```bash
# 先生成检测结果
python tools/test.py configs/ours/yolo_world_l_with_text.py \
    /path/to/your/checkpoint.pth \
    --out detection_results.pkl

# 分析置信度分布
python tools/analyze_detection_scores.py \
    --mode analyze \
    --result-file detection_results.pkl
```

## 测试的参数组合

基于你的发现（0.01→0.001效果好），脚本会测试：

| 配置 | score_thr | nms_iou | 说明 |
|------|-----------|---------|------|
| 当前最佳 | 0.001 | 0.7 | 你当前的设置 |
| 更低置信度 | 0.0005 | 0.7 | 测试更低阈值 |
| 极低置信度 | 0.0001 | 0.7 | 极端低阈值 |
| 严格NMS | 0.001 | 0.5 | 当前置信度+严格NMS |
| 中等NMS | 0.001 | 0.6 | 当前置信度+中等NMS |
| 宽松NMS | 0.001 | 0.8 | 当前置信度+宽松NMS |
| 组合优化 | 0.0005 | 0.6 | 低置信度+中等NMS |

## 参数解释

### score_thr (置信度阈值)
- **作用**: 只保留置信度 > score_thr 的检测框
- **你的发现**: 0.01→0.001 效果变好 = 模型输出置信度偏低
- **建议**: 继续测试更低值，如 0.0005, 0.0001

### nms_iou_threshold (NMS阈值)  
- **作用**: 去除重叠度 > nms_iou 的重复检测框
- **医学细胞特点**: 可能密集分布，需要平衡去重和保留
- **建议**: 
  - 0.5-0.6: 严格去重，适合密集场景
  - 0.7: 平衡设置（当前）
  - 0.8-0.9: 宽松去重，保留更多框

## 根据结果调整配置

测试完成后，根据效果最好的参数组合，修改你的配置文件：

```python
# 在 configs/ours/yolo_world_l_with_text.py 中修改
model = dict(
    test_cfg=dict(
        score_thr=0.0005,  # 根据测试结果调整
        nms=dict(type='nms', iou_threshold=0.6),  # 根据测试结果调整
        max_per_img=300,
        multi_label=True
    )
)
```

## 预期结果

由于你的模型置信度输出偏低，预期会发现：
1. 更低的 score_thr (如 0.0005) 可能效果更好
2. NMS阈值的影响相对较小
3. 需要在精度和召回率之间找平衡

记住：最终选择要基于验证集的实际指标（mAP）决定！