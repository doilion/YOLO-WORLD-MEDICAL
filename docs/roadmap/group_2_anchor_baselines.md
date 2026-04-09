# 第 2 组：锚点基线

## 概述

第 2 组负责建立 pseudo split 上的锚点基线，对比两条主线：

- `CLIP baseline × 2 seed（max_epochs=70）`
- `Plain BiomedCLIP + expanded text × 2 seed（max_epochs=80）`

> **v2.2 变更 (2026-04-06)**：BiomedCLIP 锚点从 HierarchicalBiomedCLIP V2
> (4-attr 融合) 改为 Plain BiomedCLIP + expanded text。
> 理由：锚点应隔离编码器质量差异，不引入额外融合模块。
> Hierarchical V2 移至第 5 组作为建模改进验证。

当前组别状态：`进行中`

## 目标与成功标准

目标：

- 在 pseudo split 上建立可复现的基线结果
- 为第 3 组诊断和第 5 组低风险建模提供对照锚点

成功标准：

- 至少得到 2 seed 的可比较结果
- 每个 seed 均包含：
  - `pseudo-base mAP`（排除 negative）
  - `pseudo-novel macro_4`
  - `pseudo_novel_macro_3`
- 结果必须按 family 标注，不能混合

## 结果口径

必须统一记录：

- `family`
- `seed`
- `best epoch`
- `checkpoint path`
- `pseudo-base mAP`
- `pseudo-novel macro_4`
- `pseudo_novel_macro_3`
- `Urine-SHGUC AP`

口径说明：

- CLIP 的 `pseudo-base mAP` 来自
  `configs/eval/yolo_world_l_tct_ngc_v3_pseudo_base_eval.py`
- CLIP 的 `pseudo-novel` 来自
  `configs/eval/yolo_world_l_tct_ngc_v3_pseudo_novel_eval.py`
- BiomedCLIP 的 `pseudo-base mAP` 来自
  `configs/eval/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_base_eval.py`
- BiomedCLIP 的 `pseudo-novel` 来自
  `configs/eval/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_novel_eval.py`
- `pseudo_novel_macro_3` 为主指标，仅平均：
  - `asch`
  - `Serous effusion-Breast cancer`
  - `respiratory tract-Diseased cells`
- `Urine-SHGUC` 单独记录，但不作为主模型选择指标

## 实验矩阵

### CLIP baseline

| 实验 | 配置 | seed | max_epochs | family | 状态 | work_dir | best ckpt | 备注 |
|------|------|------|------------|--------|------|----------|-----------|------|
| CLIP seed3407 | `pseudo_base.py` | 3407 | 70 | 3090 family | 已完成（support） | `work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed3407/` | `best_coco_bbox_mAP_epoch_41.pth` | 唯一已评估 seed |
| CLIP seed2 | `pseudo_base.py` | 待定 | 70 | 2080 official | 待启动 | 待定 | 待定 | 双卡 2080 official |

### Plain BiomedCLIP + expanded

| 实验 | 配置 | seed | max_epochs | family | 状态 | work_dir | best ckpt | 备注 |
|------|------|------|------------|--------|------|----------|-----------|------|
| BiomedCLIP seed3407 | `pseudo_biomedclip.py` | 3407 | 80 | 3090 family | 待启动 | `work_dirs/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_seed3407/` | 待定 | 3090 双卡 |
| BiomedCLIP seed2 | `pseudo_biomedclip.py` | 待定 | 80 | 2080 official | 未开始 | 待定 | 待定 | 双卡 2080 official |

## 已验证结果

### CLIP baseline seed3407

| 字段 | 值 |
|------|-----|
| family | `3090 family` |
| seed | `3407` |
| best epoch | `41` |
| checkpoint | `work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed3407/best_coco_bbox_mAP_epoch_41.pth` |
| pseudo-base mAP | `0.328` |
| pseudo-novel macro_4 | `0.086` |
| pseudo_novel_macro_3 | `0.0723` |
| Urine-SHGUC AP | `0.127` |

novel 逐类 AP：

| 类别 | AP |
|------|-----|
| asch | `0.058` |
| Serous effusion-Breast cancer | `0.003` |
| Urine-SHGUC | `0.127` |
| respiratory tract-Diseased cells | `0.156` |

说明：该结果是 `3090 family` 支持性结果，不与 `2080 official` 混做 `mean±std`。

## 训练命令模板

### BiomedCLIP（3090 双卡，batch=24）

```bash
CUDA_VISIBLE_DEVICES=0,1 MASTER_PORT=29502 \
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_pseudo_biomedclip.py 2 --amp \
  --work-dir work_dirs/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_seed<SEED> \
  --cfg-options randomness.seed=<SEED> \
    train_dataloader.batch_size=24 \
    train_dataloader.num_workers=24 \
    optim_wrapper.accumulative_counts=3 \
    optim_wrapper.optimizer.batch_size_per_gpu=24
```

有效 batch = 2×24×3 = 144，显存约 15-16GB（plain BiomedCLIP 与 CLIP 接近）。

### BiomedCLIP eval

```bash
# pseudo-base
CUDA_VISIBLE_DEVICES=0,1 PORT=29503 \
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_base_eval.py \
  work_dirs/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_seed<SEED>/best_coco_bbox_mAP_epoch_XX.pth 2 \
  --work-dir work_dirs/eval_biomedclip_seed<SEED>_pseudo_base

# pseudo-novel
CUDA_VISIBLE_DEVICES=0,1 PORT=29504 \
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_novel_eval.py \
  work_dirs/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_seed<SEED>/best_coco_bbox_mAP_epoch_XX.pth 2 \
  --work-dir work_dirs/eval_biomedclip_seed<SEED>_pseudo_novel
```

### CLIP（双卡，batch=24，不变）

```bash
CUDA_VISIBLE_DEVICES=0,1 MASTER_PORT=29502 \
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_pseudo_base.py 2 --amp \
  --work-dir work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed<SEED>_2080 \
  --cfg-options randomness.seed=<SEED>
```

## CLIP seed3407 训练参数参考

来自实际训练日志 (`20260326_190816.log`)：

| 参数 | 值 |
|------|-----|
| GPU | 2× 3090 |
| batch_size | 24 |
| num_workers | 12 |
| accumulative_counts | 3 |
| 有效 batch | 2×24×3 = 144 |
| iters/epoch | 1102 |
| iter 时间 (稳定) | ~1.7-1.9s |
| 显存 | ~15.4GB |
| 总耗时 | ~2 天 10 小时 |

## 下一步

1. 在 `3090 family` 启动 `Plain BiomedCLIP` seed3407
2. 完成后与 CLIP seed3407 对比，确认 BiomedCLIP 编码器增益
3. 在 `2080 official` 启动两组 official 2-seed
4. 对同一 family 内的结果做 `mean±std`
5. 进入第 3 组诊断
