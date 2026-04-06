# ========== 4-GPU Bridge 配置 ==========
"""Pseudo BiomedCLIP V2 bridge config for 4x3090."""

_base_ = 'yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2_pseudo.py'

train_batch_size_per_gpu = 8

train_dataloader = dict(batch_size=train_batch_size_per_gpu)

optim_wrapper = dict(
    accumulative_counts=4,
    optimizer=dict(batch_size_per_gpu=train_batch_size_per_gpu))

work_dir = _base_.WORK_DIR_4GPU_BRIDGE
