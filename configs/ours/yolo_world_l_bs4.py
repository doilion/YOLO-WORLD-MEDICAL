# ========== 基础配置 ==========
"""
原始CLIP配置 - batch_size=4版本
用于公平对比
"""
_base_ = 'yolo_world_l.py'

# ========== 训练参数 ==========

# 修改为batch_size=4（原始为16）
train_batch_size_per_gpu = 4

# ========== 数据集配置 ==========
train_dataloader = dict(
    batch_size=train_batch_size_per_gpu)

# ========== 优化器配置 ==========
# 更新优化器配置以适应新的batch size
optim_wrapper = dict(
    optimizer=dict(
        batch_size_per_gpu=train_batch_size_per_gpu))

# ========== 运行时配置 ==========
work_dir = './work_dirs/yolo_world_l_bs4'