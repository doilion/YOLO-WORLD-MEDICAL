# ========== 2-GPU Bridge 配置 ==========
"""Pseudo CLIP expanded baseline bridge config for 2x3090.

This bridge config is only for 3090-family support runs.
It increases the per-GPU batch to better use 24GB VRAM, while keeping the
effective batch close to the 8-GPU official reference and linearly scaling
the learning rate by the effective-batch ratio.
"""

_base_ = 'yolo_world_l_tct_ngc_v3_pseudo_base.py'

support_world_size = 2
train_batch_size_per_gpu = 24
train_num_workers = 20
train_prefetch_factor = 4
accumulative_counts = 3

support_effective_batch = (
    support_world_size * train_batch_size_per_gpu * accumulative_counts)
lr_scale_factor = (
    support_effective_batch / _base_.official_reference_effective_batch)
base_lr = _base_.base_lr * lr_scale_factor

train_dataloader = dict(
    batch_size=train_batch_size_per_gpu,
    num_workers=train_num_workers,
    prefetch_factor=train_prefetch_factor,
    persistent_workers=True)

optim_wrapper = dict(
    accumulative_counts=accumulative_counts,
    optimizer=dict(
        lr=base_lr,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        base_total_batch_size=_base_.official_reference_effective_batch,
        custom_keys={
            'backbone.text_model': dict(lr_mult=0),
            'logit_scale': dict(weight_decay=0.0)
        }))

work_dir = _base_.WORK_DIR_2GPU_BRIDGE
