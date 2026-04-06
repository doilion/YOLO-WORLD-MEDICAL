# 第 2 组：锚点基线

## 概述

第 2 组负责建立 pseudo split 上的锚点基线，对比两条主线：

- `CLIP baseline × 2 seed（当前配置实际 max_epochs=70）`
- `BiomedCLIP V2 × 2 seed（max_epochs=80）`

当前组别状态：`进行中（已有 1 条 3090 support seed，待启动 2080 official 第二个 seed）`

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

- `pseudo-base mAP` 来自
`configs/eval/yolo_world_l_tct_ngc_v3_pseudo_base_eval.py`
的去 negative 结果
- `pseudo-novel macro_4` 来自
`configs/eval/yolo_world_l_tct_ngc_v3_pseudo_novel_eval.py`
的 `bbox_mAP_copypaste`
- `pseudo_novel_macro_3` 为主指标，仅平均：
  - `asch`
  - `Serous effusion-Breast cancer`
  - `respiratory tract-Diseased cells`
- `Urine-SHGUC` 单独记录，但不作为主模型选择指标

## 实验矩阵

### CLIP baseline


| 实验                     | 配置                                                    | seed | max_epochs | family               | 推荐执行位                  | 当前验证执行位     | 状态                | work_dir                                                  | best checkpoint                   | 备注                   |
| ---------------------- | ----------------------------------------------------- | ---- | ---------- | -------------------- | ---------------------- | ----------- | ----------------- | --------------------------------------------------------- | --------------------------------- | -------------------- |
| CLIP baseline seed3407 | `configs/ours/yolo_world_l_tct_ngc_v3_pseudo_base.py` | 3407 | 70         | 3090 family          | 2080 official worker B | 3090 family | 已完成（support only） | `work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed3407/` | `best_coco_bbox_mAP_epoch_41.pth` | 当前唯一已完成且已评估的 seed    |
| CLIP baseline seed2    | `configs/ours/yolo_world_l_tct_ngc_v3_pseudo_base.py` | 待定   | 70         | 2080 official family | 2080 official worker B | 待人工确认       | 待启动               | `work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed<SEED>_2080/` | 待定                                | 作为 official 第二个 seed，建议双卡启动 |


### BiomedCLIP V2


| 实验                  | 配置                                                                          | seed | max_epochs | family               | 推荐执行位                  | 当前验证执行位                | 状态        | work_dir | best checkpoint | 备注                                 |
| ------------------- | --------------------------------------------------------------------------- | ---- | ---------- | -------------------- | ---------------------- | ---------------------- | --------- | -------- | --------------- | ---------------------------------- |
| BiomedCLIP V2 seed1 | `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2_pseudo.py` | 待定   | 80         | 2080 official family | 2080 official worker A | 2080 official worker A | smoke 已通过 | 待定       | 待定              | 已有 smoke 验证，无正式 best checkpoint 记录 |
| BiomedCLIP V2 seed2 | `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2_pseudo.py` | 待定   | 80         | 2080 official family | 2080 official worker B | 待人工确认                  | 未开始       | 待定       | 待定              | 作为 official 第二个 seed               |


## 已验证结果

### CLIP baseline seed3407


| 字段                   | 值                                                                                        |
| -------------------- | ---------------------------------------------------------------------------------------- |
| family               | `3090 family`                                                                            |
| seed                 | `3407`                                                                                   |
| best epoch           | `41`                                                                                     |
| checkpoint           | `work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed3407/best_coco_bbox_mAP_epoch_41.pth` |
| pseudo-base mAP      | `0.328`                                                                                  |
| pseudo-novel macro_4 | `0.086`                                                                                  |
| pseudo_novel_macro_3 | `0.0723`                                                                                 |
| Urine-SHGUC AP       | `0.127`                                                                                  |


base 评估日志：

- `work_dirs/bridge_eval_3090_clip_seed1_pseudo_base_dist3/20260329_232417/20260329_232417.log`

novel 评估日志：

- `work_dirs/bridge_eval_3090_clip_seed1_pseudo_novel/20260329_230958/20260329_230958.log`

novel 逐类 AP：


| 类别                               | AP      |
| -------------------------------- | ------- |
| asch                             | `0.058` |
| Serous effusion-Breast cancer    | `0.003` |
| Urine-SHGUC                      | `0.127` |
| respiratory tract-Diseased cells | `0.156` |


说明：

- 该结果是 `3090 family` 支持性结果
- 不与后续 `2080 official family` 结果混做 `mean±std`
- 可以作为第 2 组的当前参考锚点

## 当前待启动命令

目标：

- 在 `2080 official worker B` 上启动 `CLIP baseline` 的第 2 个 official seed
- 保持和 `seed3407` 同配置，只替换 seed 与 `work_dir`
- 这次按双卡执行，不额外复制配置文件

训练命令模板：

```bash
CUDA_VISIBLE_DEVICES=0,1 MASTER_PORT=29502 \
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_pseudo_base.py 2 --amp \
  --work-dir work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed<SEED>_2080 \
  --cfg-options randomness.seed=<SEED>
```

base eval：

```bash
CUDA_VISIBLE_DEVICES=0,1 PORT=29503 \
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_pseudo_base_eval.py \
  work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed<SEED>_2080/best_coco_bbox_mAP_epoch_XX.pth 2 \
  --work-dir work_dirs/eval_clip_seed<SEED>_pseudo_base
```

pseudo-novel eval：

```bash
CUDA_VISIBLE_DEVICES=0,1 PORT=29504 \
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_pseudo_novel_eval.py \
  work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed<SEED>_2080/best_coco_bbox_mAP_epoch_XX.pth 2 \
  --work-dir work_dirs/eval_clip_seed<SEED>_pseudo_novel
```

补充口径：

- 当前仓库配置文件的 `max_epochs` 为 `70`
- 已完成的 `seed3407` 展开配置同样是 `70`
- 因此后续 official seed 继续按 `70 epoch` 口径记录

### 已验证 smoke 现状


| 项目                         | family               | 当前验证执行位                | 状态        | 证据                                                                                                                   |
| -------------------------- | -------------------- | ---------------------- | --------- | -------------------------------------------------------------------------------------------------------------------- |
| CLIP pseudo smoke          | 2080 official family | 2080 official worker A | smoke 已通过 | `work_dirs/smoke_yolo_world_l_tct_ngc_v3_pseudo_base_2080/20260328_160859/20260328_160859.log`                       |
| BiomedCLIP V2 pseudo smoke | 2080 official family | 2080 official worker A | smoke 已通过 | `work_dirs/smoke_yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2_pseudo_2080/20260328_163055/20260328_163055.log` |


## 运行服务器与归属

当前建议：

- `3090 family`
  - 用于支持性结果、bridge eval、快速复核
- `2080 official worker A`
  - 优先承接 BiomedCLIP V2 official seed
- `2080 official worker B`
  - 优先承接 CLIP baseline official seed

## 当前结论

- 第 2 组目前已经有 1 条可用的支持性基线：
`CLIP baseline / seed3407 / 3090 family`
- 该条结果可作为后续对照锚点，但还不能替代
`2080 official family` 的正式 2-seed 汇总
- `BiomedCLIP V2` 目前只有 smoke 通过，没有正式结果

## 下一步

- 先在 `2080 official worker B` 启动 `CLIP baseline` 的双卡 official 第二个 seed
- 完成 `CLIP baseline` 的 official 2-seed
- 完成 `BiomedCLIP V2` 的 official 2-seed
- 对同一 family 内的结果做 `mean±std`
- 之后再进入第 3 组诊断
