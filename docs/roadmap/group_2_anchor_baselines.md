# 第 2 组：锚点基线

## 概述

第 2 组负责建立 pseudo split 上的锚点基线，对比两条主线：

- `CLIP baseline × 2 seed（max_epochs=70）`
- `Plain BiomedCLIP + expanded text × 2 seed（max_epochs=80）`

> **v2.2 变更 (2026-04-06)**：BiomedCLIP 锚点从 HierarchicalBiomedCLIP V2
> (4-attr 融合) 改为 Plain BiomedCLIP + expanded text。
> 理由：锚点应隔离编码器质量差异，不引入额外融合模块。
> Hierarchical V2 移至第 5 组作为建模改进验证。

当前组别状态：`已完成`（2026-04-13）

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

## 汇总结果

### 核心指标对比

| 编码器 | Seed | Best Epoch | Base mAP | macro_3 | macro_4 |
|--------|------|-----------|----------|---------|---------|
| CLIP | 3407 | 41 | 32.8% | **7.23%** | 8.60% |
| CLIP | 42 | 42 | 32.5% | **7.23%** | 7.38% |
| BiomedCLIP | 3407 | 32 | 32.8% | **1.17%** | 2.83% |
| BiomedCLIP | 42 | 27 | 33.7% | **1.37%** | 6.55% |

### 均值 ± 标准差（3090 family）

| 编码器 | Base mAP | macro_3 | 结论 |
|--------|----------|---------|------|
| CLIP | 32.65 ± 0.15% | **7.23 ± 0.00%** | 零样本稳定 |
| BiomedCLIP | 33.25 ± 0.45% | **1.27 ± 0.10%** | 零样本极差 |

### Pseudo-Novel 逐类 AP

| 类别 | CLIP s3407 | CLIP s42 | BiomedCLIP s3407 | BiomedCLIP s42 |
|------|-----------|---------|-----------------|---------------|
| asch | 5.8 | 5.5 | 3.2 | 4.0 |
| SE-Breast cancer | 0.3 | 0.9 | 0.0 | 0.0 |
| Urine-SHGUC | 12.7 | 7.8 | 7.8 | **22.1** |
| RT-Diseased cells | **15.6** | **15.3** | 0.3 | 0.1 |

### 关键发现

1. **BiomedCLIP base 略高 (+0.6%)**：BiomedCLIP 在 base 检测上与
   CLIP 持平或略好（33.25% vs 32.65%），说明编码器质量差异在
   闭集上不大

2. **BiomedCLIP pseudo-novel 远低于 CLIP**：macro_3 仅 1.27% vs
   7.23%，差距 5.7x。主要瓶颈在 `respiratory tract-Diseased cells`
   （CLIP 15.5% vs BiomedCLIP 0.2%）

3. **Urine-SHGUC 是噪声指标**：BiomedCLIP s42 高达 22.1%，但仅
   137 样本，方差极大。ROADMAP 排除该类作为主指标是正确的

4. **Serous effusion-Breast cancer 两个编码器都近零**：该类对
   两种编码器都是极难的零样本类别

5. **CLIP 零样本泛化更强的假说**：CLIP 在更大规模自然图像上
   预训练，可能保留了更好的通用视觉-文本对齐能力。BiomedCLIP
   的医学领域特化反而可能导致对未见类别的泛化能力下降

## 已验证实验详情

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

### CLIP baseline seed42

| 字段 | 值 |
|------|-----|
| family | `3090 family` |
| seed | `42` |
| best epoch | `42` |
| checkpoint | `work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed42_3090/best_coco_bbox_mAP_epoch_42.pth` |
| pseudo-base mAP | `0.325` |
| pseudo-novel macro_4 | `0.074` |
| pseudo_novel_macro_3 | `0.0723` |
| Urine-SHGUC AP | `0.078` |

novel 逐类 AP：

| 类别 | AP |
|------|-----|
| asch | `0.055` |
| Serous effusion-Breast cancer | `0.009` |
| Urine-SHGUC | `0.078` |
| respiratory tract-Diseased cells | `0.153` |

### BiomedCLIP seed3407 (v2)

| 字段 | 值 |
|------|-----|
| family | `3090 family` |
| seed | `3407` |
| best epoch | `32` |
| checkpoint | `work_dirs/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_seed3407_v2/best_coco_bbox_mAP_epoch_32.pth` |
| pseudo-base mAP | `0.328` |
| pseudo-novel macro_4 | `0.028` |
| pseudo_novel_macro_3 | `0.0117` |
| Urine-SHGUC AP | `0.078` |

novel 逐类 AP：

| 类别 | AP |
|------|-----|
| asch | `0.032` |
| Serous effusion-Breast cancer | `0.000` |
| Urine-SHGUC | `0.078` |
| respiratory tract-Diseased cells | `0.003` |

### BiomedCLIP seed42

| 字段 | 值 |
|------|-----|
| family | `3090 family` |
| seed | `42` |
| best epoch | `27` |
| checkpoint | `work_dirs/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_seed42/best_coco_bbox_mAP_epoch_27.pth` |
| pseudo-base mAP | `0.337` |
| pseudo-novel macro_4 | `0.066` |
| pseudo_novel_macro_3 | `0.0137` |
| Urine-SHGUC AP | `0.221` |

novel 逐类 AP：

| 类别 | AP |
|------|-----|
| asch | `0.040` |
| Serous effusion-Breast cancer | `0.000` |
| Urine-SHGUC | `0.221` |
| respiratory tract-Diseased cells | `0.001` |

## 训练配置参考

### 共同参数

| 参数 | CLIP | BiomedCLIP |
|------|------|------------|
| GPU | 2× 3090 | 2× 3090 |
| batch_size | 24 | 24 |
| accumulative_counts | 3 | 3 |
| 有效 batch | 144 | 144 |
| max_epochs | 70 | 80 |
| 训练配置 | `pseudo_base.py` | `pseudo_biomedclip.py` |
| 文本 | 类名 | expanded |

### 训练命令

BiomedCLIP（3090 双卡，batch=24）：

```bash
CUDA_VISIBLE_DEVICES=0,1 MASTER_PORT=29502 \
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_pseudo_biomedclip.py 2 --amp \
  --work-dir work_dirs/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_seed<SEED> \
  --cfg-options randomness.seed=<SEED> \
    train_dataloader.batch_size=24 \
    train_dataloader.num_workers=4 \
    train_dataloader.pin_memory=False \
    val_dataloader.num_workers=2 \
    val_dataloader.pin_memory=False \
    optim_wrapper.accumulative_counts=3 \
    optim_wrapper.optimizer.batch_size_per_gpu=24
```

CLIP（3090 双卡）：

```bash
CUDA_VISIBLE_DEVICES=0,1 MASTER_PORT=29502 \
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_pseudo_base.py 2 --amp \
  --work-dir work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed<SEED> \
  --cfg-options randomness.seed=<SEED>
```

### Eval 命令

```bash
# pseudo-novel
CUDA_VISIBLE_DEVICES=<GPU> \
python tools/test.py configs/eval/yolo_world_l_tct_ngc_v3_pseudo_<encoder>_novel_eval.py \
  work_dirs/<work_dir>/best_coco_bbox_mAP_epoch_XX.pth \
  --work-dir work_dirs/eval_<encoder>_seed<SEED>_pseudo_novel
```

## 对第 3 组的影响

1. **BiomedCLIP 零样本退化需诊断**：是 BiomedCLIP 文本空间问题，
   还是 expanded text 格式问题？第 3 组的 closed-set oracle 和
   GT-crop classifier 可以帮助定位

2. **CLIP macro_3 = 7.23% 为诊断基线**：第 3 组 oracle 如果
   给出 macro_3 >> 7.23%，说明文本对齐是瓶颈；如果接近，
   说明视觉判别本身就困难

3. **respiratory tract-Diseased cells 是关键区分类**：CLIP 15.5%
   vs BiomedCLIP 0.2%，值得在第 4 组做详细错误分析

---

*完成日期: 2026-04-13*
*所有实验均在 3090 family 上运行*
