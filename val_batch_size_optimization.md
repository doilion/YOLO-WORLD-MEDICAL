# 验证Batch Size优化指南

## 已完成的优化

### 1. yolo_world_l_zero_alloc.py
- **验证 batch_size**: 1 → 32
- **预期加速**: ~30倍（理论上）
- **适用场景**: 内存充足，推理速度优先

### 2. yolo_world_l_ultra_lightweight.py  
- **验证 batch_size**: 1 → 24
- **预期加速**: ~20倍
- **适用场景**: 内存优化版本

## 性能影响

### 优势
1. **验证速度大幅提升**
   - 原本每张图片单独推理
   - 现在批量处理，GPU利用率更高
   - 每个epoch的验证时间显著缩短

2. **不影响检测精度**
   - 验证是纯推理过程
   - 增大batch_size不影响mAP等指标
   - 结果应该完全一致

3. **训练效率提升**
   - 更快的验证 = 更快的训练周期
   - 可以更频繁地验证（如每个epoch）

### 注意事项

1. **显存占用**
   ```
   验证显存 ≈ batch_size × 单张图片显存
   ```
   - ZeroAlloc版本：~32 × 0.3GB = ~10GB
   - UltraLightweight版本：~24 × 0.3GB = ~7GB

2. **调整建议**
   - 如果OOM，逐步降低batch_size
   - 建议值：32 → 24 → 16 → 8
   - 最低不要低于4（否则提升有限）

3. **其他可调参数**
   ```python
   val_dataloader = dict(
       batch_size=32,
       num_workers=8,      # CPU核心数的一半
       pin_memory=True,    # 加速CPU-GPU传输
       persistent_workers=True
   )
   ```

## 测试命令

验证配置是否正常：
```bash
# 只运行验证，不训练
python tools/test.py \
    configs/ours/yolo_world_l_zero_alloc.py \
    work_dirs/yolo_world_l_zero_alloc/best_coco_bbox_mAP_epoch_XX.pth \
    --gpu-id 0
```

## 监控验证速度

训练日志中会显示：
```
2024/01/20 10:00:00 - INFO - Evaluating bbox...
2024/01/20 10:02:30 - INFO - bbox_mAP: 0.450
```

验证时间：2分30秒 → 预期可降至10秒以内

## 进一步优化

如果显存充足，可以尝试：
- batch_size = 48 或 64
- 使用混合精度验证（--fp16）
- 开启 cudnn.benchmark