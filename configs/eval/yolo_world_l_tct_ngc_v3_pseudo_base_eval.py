# ========== TCT_NGC V3 Pseudo-Base 评估配置 (CLIP) ==========
"""评估 CLIP 基线在 Pseudo-Base 16 类上的性能"""
_base_ = '../ours/yolo_world_l_tct_ngc_v3_pseudo_base.py'

# 继承训练配置的所有设置，评估配置完全一致
# ExcludeClassCocoMetric 已在 base 配置中设置
