"""
原始CLIP配置 - batch_size=4版本
用于公平对比
"""
_base_ = 'yolo_world_l.py'

# 修改为batch_size=4
train_batch_size_per_gpu = 4

train_dataloader = dict(
    batch_size=train_batch_size_per_gpu)

# 更新优化器配置
optim_wrapper = dict(
    optimizer=dict(
        batch_size_per_gpu=train_batch_size_per_gpu))

work_dir = './work_dirs/yolo_world_l_bs4'