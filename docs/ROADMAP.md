# ROADMAP: 下一阶段实施路线图 v2.1

> 状态：**已批准，准备执行**
> 创建时间：2026-03-26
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

第 2 组：锚点基线 ← 当前阶段
  ├─ [并行] CLIP baseline × 2 seed（max_epochs=100）
  └─ [并行] BiomedCLIP V2 × 2 seed（max_epochs=80）

第 3 组：关键诊断（判断主瓶颈）
  ├─ [并行] 31 类 closed-set oracle
  └─ [并行] GT-crop classifier

第 4 组：错误分析
  └─ 详细错误分析 + 文本相似度

第 5 组：低风险建模（按诊断结果选择性进入）
  ├─ 5-slot 多描述聚合（文本对齐瓶颈时）
  └─ Domain calibration（域异质性关键时）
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
- [ ] 基线重训在 pseudo split 上给出 macro_3 的 mean±std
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

**文本文件（4）**
9. `data/text/tct_ngc_v3_pseudo_base_classes.json`
10. `data/text/tct_ngc_v3_pseudo_novel_classes.json`
11. `data/text/tct_ngc_v3_hierarchical_v2_pseudo_base_classes.json`
12. `data/text/tct_ngc_v3_hierarchical_v2_pseudo_novel_classes.json`

**训练配置（3）**
13. `configs/ours/yolov8_l_tct_ngc_31class_oracle.py`
14. `configs/ours/yolo_world_l_tct_ngc_v3_pseudo_base.py`
15. `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2_pseudo.py`

**评估配置（4）**
16. `configs/eval/yolo_world_l_tct_ngc_v3_pseudo_base_eval.py`
17. `configs/eval/yolo_world_l_tct_ngc_v3_pseudo_novel_eval.py`
18. `configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2_pseudo_base_eval.py`
19. `configs/eval/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2_pseudo_novel_eval.py`

### 条件文件（Phase 3，诊断后选择性创建）
20. `tools/domain_calibration.py`
21. 5-slot 文本 JSON + 配置

---

## 详细计划

完整技术细节见 [计划文件](/.claude/plans/recursive-churning-zebra.md)（含数据集统计、ID 体系警告、配置代码示例等）。
