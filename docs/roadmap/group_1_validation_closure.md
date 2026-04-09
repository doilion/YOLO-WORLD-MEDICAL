# 第 1 组：验证闭环

## 概述

第 1 组负责把 pseudo-novel 验证闭环搭起来，包括：

- pseudo split 标注生成
- 文本文件准备
- 训练/评估配置补齐
- sanity check
- smoke test

当前组别状态：`已完成`

## 目标与成功标准

目标：

- 确保 pseudo-novel 划分、文本文件、配置和基本训练/评估链路全通
- 为第 2 组锚点基线提供可直接复用的 pseudo split 训练入口

成功标准：

- `train_pseudo_base.json` / `test_pseudo_base.json` /
  `test_pseudo_novel.json` 已生成
- 4 个 sanity check 通过
- pseudo CLIP 和 pseudo BiomedCLIP V2 至少完成 1 轮 smoke
- 正式训练前不再需要为 pseudo split 额外补脚本或补配置

## 已验证完成项

### 配置与数据闭环

来自总表 [ROADMAP.md](/home/25_liwenjie/code/YOLO-World-Medical/docs/ROADMAP.md)
已确认的完成项：

- `create_pseudo_novel_split.py` 已建立 pseudo split
- 4 个文本 JSON 已建立
- 2 个训练配置 + 4 个评估配置已建立
- 4/4 sanity check 通过

当前可直接使用的核心文件：

- 训练配置：
  `configs/ours/yolo_world_l_tct_ngc_v3_pseudo_base.py`
- 训练配置：
  `configs/ours/yolo_world_l_tct_ngc_v3_pseudo_biomedclip.py`
- 评估配置：
  `configs/eval/yolo_world_l_tct_ngc_v3_pseudo_base_eval.py`
- 评估配置：
  `configs/eval/yolo_world_l_tct_ngc_v3_pseudo_novel_eval.py`
- 评估配置：
  `configs/eval/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_base_eval.py`
- 评估配置：
  `configs/eval/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_novel_eval.py`

### Smoke 记录

| 项目 | family | 推荐执行位 | 当前验证执行位 | 状态 | 证据 |
|------|--------|-----------|----------------|------|------|
| pseudo CLIP smoke train | 3090 family | 3090 family | 3090 family | 已完成 | `work_dirs/pseudo_base_smoke_test/20260326_050135/20260326_050135.log` |
| pseudo CLIP smoke val | 2080 official family | 2080 official worker A | 2080 official worker A | 已完成 | `work_dirs/smoke_yolo_world_l_tct_ngc_v3_pseudo_base_2080/20260328_160859/20260328_160859.log` |
| pseudo BiomedCLIP V2 smoke val | 2080 official family | 2080 official worker A | 2080 official worker A | 已完成 | `work_dirs/smoke_yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2_pseudo_2080/20260328_163055/20260328_163055.log` |

已验证 smoke 指标：

- pseudo CLIP smoke val：
  `bbox_mAP_copypaste = 0.096 0.154 0.104 0.000 0.003 0.097`
- pseudo BiomedCLIP V2 smoke val：
  `bbox_mAP_copypaste = 0.076 0.121 0.080 0.000 0.001 0.076`

> 注：上述 BiomedCLIP V2 smoke 基于已废弃的
> `biomedclip_hierarchical_v2_pseudo` config（2026-04-06 之后
> 锚点方案改为 Plain BiomedCLIP + expanded text，见 ROADMAP.md）。
> 新 Plain BiomedCLIP 的 smoke 未单独记录，由 2026-04-07 起的
> seed3407 / seed42 训练首 epoch 顺带验证（`work_dirs/
> yolo_world_l_tct_ngc_v3_pseudo_biomedclip_seed3407_v2/`）。

说明：

- 上述 smoke 结果只用于验证链路可跑通，不参与正式 2-seed 汇总
- smoke 的 base mAP 不能与第 2 组的正式 best checkpoint 结果直接比较

## 服务器归属

| 任务 | 默认归属 |
|------|---------|
| 脚本/配置修改 | 3090 family |
| smoke train / smoke eval | 3090 family 或 2080 official worker A |
| 正式汇总结果 | 不属于本组 |

## 当前结论

- 第 1 组的目标已经完成
- pseudo split、文本文件、训练配置、评估配置和 smoke 闭环已经建立
- 第 2 组可以直接进入锚点基线的正式训练与评估，不需要再补基础设施

## 下一步

- 第 2 组继续推进 `CLIP baseline × 2 seed`
- 第 2 组继续推进 `BiomedCLIP V2 × 2 seed`
- 第 1 组不再新增实验，只保留为闭环验证记录
