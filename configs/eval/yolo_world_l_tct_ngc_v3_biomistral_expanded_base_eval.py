# ========== TCT_NGC V3 BioMistral Expanded Base 评估配置 ==========
"""
用于评估 V3 BioMistral Expanded 模型在 Base 类别 (20类) 上的检测性能
排除 5 个 negative 类别 (normal, *-Negative samples)
"""
_base_ = '../ours/yolo_world_l_tct_ngc_v3_biomistral_expanded.py'

# 使用训练配置中的 base 类别和评估设置，无需额外修改
# Base 评估直接复用训练配置的 val_evaluator
