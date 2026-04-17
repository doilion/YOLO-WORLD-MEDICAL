# ROADMAP: 下一阶段实施路线图 v2.2

> 状态：**已批准，准备执行**
> 创建时间：2026-03-26
> 更新时间：2026-04-06
> 核心思路：先诊断瓶颈（视觉判别 / 检测定位 / 文本对齐），再只进入对应分支做最小代价建模

---

## 执行顺序总览

```
第 1 组：验证闭环 ✅ 已完成（2026-03-26）
  └─ create_pseudo_novel_split.py + 文本文件 + 配置 + smoke test
     - 标注: train_pseudo_base(52892图/244327标注), test_pseudo_base, test_pseudo_novel(4056图/8220标注)
     - 文本: 4个JSON (pseudo base/novel × 类名/层次化)
     - 配置: 2个训练 + 4个评估, 全部语法验证通过
     - Sanity check: 4/4 PASSED
     - Smoke test (2×3090, batch=8, 300 iter):
       数据加载✅ Loss收敛✅ 显存6.3GB/24GB✅ 速度~1s/iter✅
       注: 评估流程未验证(中断), 正式训练首epoch需确认eval输出

第 2 组：锚点基线 ✅ 已完成（2026-04-13）
  ├─ CLIP baseline × 2 seed: Base 32.65±0.15%, macro_3 7.23±0.00%
  └─ Plain BiomedCLIP + expanded × 2 seed: Base 33.25±0.45%, macro_3 1.27±0.10%

第 3 组：关键诊断 🔄 进行中（2026-04-17）
  ├─ GT-crop classifier ✅ Novel F1 = 89.32% → 排除视觉判别瓶颈
  └─ 31 类 closed-set oracle ⏸️ 待启动（需计算 Oracle Gap）

第 4 组：错误分析
  └─ 详细错误分析 + 文本相似度

第 5 组：低风险建模（按诊断结果选择性进入）
  ├─ 5-slot 多描述聚合（文本对齐瓶颈时）
  ├─ Domain calibration（域异质性关键时）
  └─ HierarchicalBiomedCLIP V2 4-attr 融合（如 plain 锚点确认编码器有增益）
```

## 分组细化文档

| 组别 | 状态 | 细化文档 |
|------|------|---------|
| 第 1 组：验证闭环 | 已完成 | `docs/roadmap/group_1_validation_closure.md` |
| 第 2 组：锚点基线 | 已完成 | `docs/roadmap/group_2_anchor_baselines.md` |
| 第 3 组：关键诊断 | 进行中 | `docs/roadmap/group_3_diagnostics.md` |
| 第 4 组：错误分析 | 未开始 | `docs/roadmap/group_4_error_analysis.md` |
| 第 5 组：低风险建模 | 未开始 | `docs/roadmap/group_5_low_risk_modeling.md` |

说明：

- 分组文档统一使用逻辑服务器标签：`3090 family`、
  `2080 official worker A`、`2080 official worker B`
- 只有已被仓库、日志、checkpoint 证实的完成项会写成
  `已完成`
- 口头同步但尚未核实的状态一律写为 `待人工确认`

---

## 第 2 组最终结果（2026-04-13）

### 汇总

| 编码器 | Seed | Best Epoch | Base mAP | macro_3 | macro_4 |
|--------|------|-----------|----------|---------|---------|
| CLIP | 3407 | 41 | 32.8% | **7.23%** | 8.60% |
| CLIP | 42 | 42 | 32.5% | **7.23%** | 7.38% |
| BiomedCLIP | 3407 | 32 | 32.8% | **1.17%** | 2.83% |
| BiomedCLIP | 42 | 27 | 33.7% | **1.37%** | 6.55% |

均值 ± 标准差（3090 family）：

| 编码器 | Base mAP | macro_3 |
|--------|----------|---------|
| CLIP | 32.65 ± 0.15% | **7.23 ± 0.00%** |
| BiomedCLIP | 33.25 ± 0.45% | **1.27 ± 0.10%** |

**关键发现**：BiomedCLIP base 略高 (+0.6%)，但 pseudo-novel macro_3
远低于 CLIP (1.27% vs 7.23%)。主要瓶颈在 respiratory tract-Diseased
cells (CLIP 15.5% vs BiomedCLIP 0.2%)。

详细结果见 `docs/roadmap/group_2_anchor_baselines.md`。

### 下一步

第 2 组已完成，进入第 3 组诊断阶段。

---

## 第 3 组当前状态（2026-04-17）

### GT-Crop Classifier 结果

| 指标 | 数值 | 说明 |
|------|------|------|
| **Novel F1 (4类)** | **89.32%** | 4个pseudo-novel类的平均F1 |
| **Novel F1 (3类)** | **91.03%** | 排除Urine-SHGUC后的macro_3 |
| Base F1 (16类) | 84.72% | Base类的平均F1 |
| Overall F1 (20类) | 85.64% | 全部类别平均F1 |

**逐类 F1**：
- asch: 77.0%
- SE-Breast cancer: 99.5%
- RT-Diseased cells: 96.6%
- Urine-SHGUC: 84.2%

**关键发现**：Novel F1 = 89.32% >> 65% 门槛，说明：
- ✅ 视觉判别能力很强（给定 GT crops，ResNet-50 能以 89% F1 区分）
- ❌ **不是视觉判别瓶颈**
- 🔍 需要 Oracle Gap 进一步区分是文本对齐还是定位/检测瓶颈

### Oracle 实验

**状态**：待启动（用户暂时不需要训练）

**配置**：`configs/ours/yolo_world_l_tct_ngc_v3_31class_oracle.py`（31 类，50 epochs）

**预期产出**：Oracle Gap = Oracle macro_3 - 7.23%

详细结果见 `docs/roadmap/group_3_diagnostics.md`。

### 下一步

等待 Oracle 训练完成后，根据 Oracle Gap 判断：
- Oracle Gap ≥ 15 → 文本对齐瓶颈 → 第 5 组（多描述、domain cal）
- Oracle Gap 小 → 定位/检测瓶颈 → 第 5 组（tiling、P2、ICMF）

---

### 配置说明

- BiomedCLIP 锚点方案已调整：
  从 HierarchicalBiomedCLIP V2 (4-attr 融合) 改为 **Plain BiomedCLIP + expanded text**
  理由：锚点基线应隔离编码器质量差异，不引入额外融合模块；
  Hierarchical V2 属建模改进，移至第 5 组
- 执行口径：
  使用 `configs/ours/yolo_world_l_tct_ngc_v3_pseudo_biomedclip.py`，
  通过 `--cfg-options randomness.seed=<SEED>` 注入 seed，
  通过独立 `work_dir` 避免覆盖已有结果

双卡 BiomedCLIP 启动模板：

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

训练完成后的 eval：

```bash
CUDA_VISIBLE_DEVICES=0,1 PORT=29503 \
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_base_eval.py \
  work_dirs/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_seed<SEED>/best_coco_bbox_mAP_epoch_XX.pth 2 \
  --work-dir work_dirs/eval_biomedclip_seed<SEED>_pseudo_base

CUDA_VISIBLE_DEVICES=0,1 PORT=29504 \
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_novel_eval.py \
  work_dirs/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_seed<SEED>/best_coco_bbox_mAP_epoch_XX.pth 2 \
  --work-dir work_dirs/eval_biomedclip_seed<SEED>_pseudo_novel
```

CLIP 双卡 official seed 启动模板（不变）：

```bash
CUDA_VISIBLE_DEVICES=0,1 MASTER_PORT=29502 \
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_pseudo_base.py 2 --amp \
  --work-dir work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed<SEED>_2080 \
  --cfg-options randomness.seed=<SEED>
```

CLIP eval（不变）：

```bash
CUDA_VISIBLE_DEVICES=0,1 PORT=29503 \
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_pseudo_base_eval.py \
  work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed<SEED>_2080/best_coco_bbox_mAP_epoch_XX.pth 2 \
  --work-dir work_dirs/eval_clip_seed<SEED>_pseudo_base

CUDA_VISIBLE_DEVICES=0,1 PORT=29504 \
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_pseudo_novel_eval.py \
  work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed<SEED>_2080/best_coco_bbox_mAP_epoch_XX.pth 2 \
  --work-dir work_dirs/eval_clip_seed<SEED>_pseudo_novel
```

---

## 关键约束（必须遵守）

1. **`create_pseudo_novel_split.py` 只读 `*_base_v2.json`**，禁止对 `train.json/test.json` 操作
2. **一律按类名匹配**，不用裸 category_id（两套 JSON 的 ID 不同）
3. **`pseudo_novel_macro_3` 为模型选择主指标**（去掉 Urine-SHGUC），macro_4 仅参考
4. **锚点基线先在 pseudo split 上跑**，true novel 只做历史对照，不参与调参
5. **Oracle 报告必须分桶**（正常/极少样本/分布异常）
6. **Domain calibration 先做 GT-domain 离线分析**，有收益再上线推理
7. **任何改动至少 2 seed 复现**，0.5-1.0 AP 的单次提升不算通过

---

## Pseudo-Novel 验证集

| 类名 | 域 | 测试标注 | 角色 |
|------|-----|---------|------|
| `asch` | 宫颈 | 2,517 | macro_3 主指标 |
| `Serous effusion-Breast cancer` | 浆膜腔 | 1,548 | macro_3 主指标 |
| `respiratory tract-Diseased cells` | 呼吸道 | 4,018 | macro_3 主指标 |
| `Urine-SHGUC` | 尿液 | 137 ⚠️ | macro_4 参考 |

**Eval 方式**：沿用现有 novel eval 模式（独立 annotation + 标准 CocoMetric），不需要 IncludeClassCocoMetric

**4 个 sanity check**：
- [x] `train_pseudo_base.json` 不含任何 pseudo-novel 类标注
- [x] 含 pseudo-novel 标注的训练图整图移除（16,698 张）
- [x] category_id 连续重映射（[1,16] 和 [1,4]）
- [x] 文本文件长度 == num_classes

---

## 决策门槛（Phase 1 诊断后）

| GT-Crop 11 Novel F1 | Oracle Gap | 结论 | 后续方向 |
|:---:|:---:|------|---------|
| < 50% | — | 视觉判别瓶颈 | 1280分辨率 → tiling → P2 → two-stage |
| ≥ 65% | ≥ 15 | 文本对齐瓶颈 | 5-slot多描述 → domain cal → ROI prototype |
| ≥ 65% | 小 | 定位/检测瓶颈 | 1280 → tiling → P2 → 最后ICMF |

---

## 验收标准

- [x] Pseudo-novel split 通过 4 个 sanity check
- [x] 基线重训在 pseudo split 上给出 macro_3 的 mean±std
- [ ] Closed-set oracle 给出 11 novel per-class AP + 样本量/分布异常分桶
- [ ] GT-crop classifier 给出 11 novel confusion matrix
- [ ] True novel 不再参与任何调参
- [ ] 任何改动至少 2 seed 复现
- [ ] 5-slot 多描述：pseudo-novel (macro_3) +1.0 AP，pseudo-base 不降 1.5 AP
- [ ] Domain cal：先 GT-domain 离线分析；pseudo-novel (macro_3) +0.5 AP

---

## 完整文件清单

### 必建文件（19 个）

**脚本（5）**
1. `tools/create_pseudo_novel_split.py`
2. `tools/create_gt_crop_dataset.py`
3. `tools/train_crop_classifier.py`
4. `tools/detailed_error_analysis.py`
5. `tools/compute_text_similarity.py`

**标注文件（3，自动生成）**
6. `annotations/train_pseudo_base.json`
7. `annotations/test_pseudo_base.json`
8. `annotations/test_pseudo_novel.json`

**文本文件（6）**
9. `data/text/tct_ngc_v3_pseudo_base_classes.json`
10. `data/text/tct_ngc_v3_pseudo_novel_classes.json`
11. `data/text/tct_ngc_v3_expanded_pseudo_base_classes.json`
12. `data/text/tct_ngc_v3_expanded_pseudo_novel_classes.json`
13. `data/text/tct_ngc_v3_hierarchical_v2_pseudo_base_classes.json`
14. `data/text/tct_ngc_v3_hierarchical_v2_pseudo_novel_classes.json`

**训练配置（3）**
15. `configs/ours/yolov8_l_tct_ngc_31class_oracle.py`
16. `configs/ours/yolo_world_l_tct_ngc_v3_pseudo_base.py`
17. `configs/ours/yolo_world_l_tct_ngc_v3_pseudo_biomedclip.py`

**评估配置（4）**
18. `configs/eval/yolo_world_l_tct_ngc_v3_pseudo_base_eval.py`
19. `configs/eval/yolo_world_l_tct_ngc_v3_pseudo_novel_eval.py`
20. `configs/eval/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_base_eval.py`
21. `configs/eval/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_novel_eval.py`

### 条件文件（Phase 3，诊断后选择性创建）
20. `tools/domain_calibration.py`
21. 5-slot 文本 JSON + 配置

---

## 详细计划

完整技术细节见 [计划文件](/.claude/plans/recursive-churning-zebra.md)（含数据集统计、ID 体系警告、配置代码示例等）。
