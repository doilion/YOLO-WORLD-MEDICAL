#!/usr/bin/env python
"""
Test training with memory growth limit
"""
import os
import torch

# Set environment variables
os.environ['CUDA_VISIBLE_DEVICES'] = '2'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

print("Testing with memory limit...")

# Test GPU availability
if torch.cuda.is_available():
    print(f"GPU available: {torch.cuda.get_device_name(0)}")
    
    # Set memory fraction
    torch.cuda.set_per_process_memory_fraction(0.8)  # Use only 80% of GPU memory
    
    # Test memory allocation
    try:
        # Allocate small tensors
        x = torch.randn(1000, 1000, device='cuda:0')
        print(f"Allocated 1000x1000 tensor")
        
        # Test model loading with reduced memory
        from yolo_world.models.backbones.mm_backbone import QwenPromptLearningBackbone
        
        model = QwenPromptLearningBackbone(
            model_name='Qwen/Qwen2-0.5B',
            embed_dims=512,
            prompt_length=5,  # Reduced
            prompt_init='random',
            prompt_dropout=0.1,
            frozen_modules=['all']
        )
        
        # Load with FP16 to save memory
        model = model.half().cuda()
        print("Model loaded in FP16")
        
        # Test forward pass
        dummy_text = [["test"]]
        with torch.cuda.amp.autocast():
            with torch.no_grad():
                output = model(dummy_text)
        
        print(f"Forward pass successful! Output shape: {output.shape}")
        
        # Check memory usage
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"Memory: Allocated={allocated:.2f}GB, Reserved={reserved:.2f}GB")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
else:
    print("GPU not available")