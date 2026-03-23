# ========== TCT_NGC V3 BioMistral Expanded V2 Base 评估配置 ==========
"""
用于评估 V3 BioMistral Expanded V2 模型在 Base 类别 (20类) 上的检测性能
排除 5 个 negative 类别 (normal, *-Negative samples)
"""
_base_ = '../ours/yolo_world_l_tct_ngc_v3_biomistral_expanded_v2.py'

# 覆盖 classwise 为 True 以获取 per-class AP
val_evaluator = dict(classwise=True)
test_evaluator = dict(classwise=True)
