# 第 3 组：关键诊断

## 概述

第 3 组用于判断当前主瓶颈属于哪一类：

- 视觉判别瓶颈
- 文本对齐瓶颈
- 定位/检测瓶颈

当前组别状态：`未开始`

## 目标与成功标准

目标：

- 通过 `31 类 oracle` 与 `GT-crop classifier`
  把瓶颈类型判断清楚

成功标准：

- 输出 11 个 novel 类别的分桶诊断
- 为第 5 组提供明确方向，而不是盲目建模

## 实验矩阵

| 实验 | 输入 | 核心产出 | 推荐执行位 | 当前状态 |
|------|------|---------|-----------|---------|
| 31 类 closed-set oracle | 全类别标注与训练配置 | 11 novel per-class AP + Oracle Gap | 3090 family | 未开始 |
| GT-crop classifier | GT crop 数据集 | confusion matrix + novel F1 | 3090 family | 未开始 |

## 结果口径

必须产出：

- 11 novel per-class AP
- Oracle Gap
- confusion matrix
- 正常 / 极少样本 / 分布异常 分桶

## 当前结论

- 当前尚未进入执行阶段
- 第 2 组至少需要再补齐 official 结果，才能把第 3 组输入稳定下来

## 下一步

- 确认第 2 组锚点基线
- 启动 `31 类 oracle`
- 启动 `GT-crop classifier`
