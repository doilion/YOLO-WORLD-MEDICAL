# ========== TCT_NGC V3 Pseudo-Base 评估配置 (BiomedCLIP) ==========
"""评估 Plain BiomedCLIP + expanded text 在 Pseudo-Base 16 类上的性能"""
_base_ = '../ours/yolo_world_l_tct_ngc_v3_pseudo_biomedclip.py'

# 继承训练配置的所有设置，评估配置完全一致
# ExcludeClassCocoMetric 已在 base 配置中设置
