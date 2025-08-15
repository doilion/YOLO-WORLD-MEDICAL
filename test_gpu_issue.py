#!/usr/bin/env python
"""
Diagnose GPU memory issue step by step
"""

import torch
import gc
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_gpu_basic():
    """Test basic GPU functionality"""
    print("=" * 70)
    print("GPU Basic Test")
    print("=" * 70)
    
    for i in range(torch.cuda.device_count()):
        print(f"\nGPU {i}: {torch.cuda.get_device_name(i)}")
        torch.cuda.set_device(i)
        
        # Test small allocation
        try:
            x = torch.randn(1000, 1000, device=f'cuda:{i}')
            print(f"  ✓ Small allocation (1000x1000) successful")
            del x
        except Exception as e:
            print(f"  ✗ Small allocation failed: {e}")
        
        # Test medium allocation
        try:
            x = torch.randn(5000, 5000, device=f'cuda:{i}')
            print(f"  ✓ Medium allocation (5000x5000) successful")
            del x
        except Exception as e:
            print(f"  ✗ Medium allocation failed: {e}")
        
        torch.cuda.empty_cache()
        gc.collect()
        
        # Print memory status
        total = torch.cuda.get_device_properties(i).total_memory / 1024**3
        allocated = torch.cuda.memory_allocated(i) / 1024**3
        reserved = torch.cuda.memory_reserved(i) / 1024**3
        free = total - reserved
        
        print(f"  Memory: Total={total:.1f}GB, Allocated={allocated:.1f}GB, Reserved={reserved:.1f}GB, Free={free:.1f}GB")


def test_model_loading():
    """Test model loading step by step"""
    print("\n" + "=" * 70)
    print("Model Loading Test")
    print("=" * 70)
    
    # Choose GPU with most free memory
    device_id = 2  # Use GPU 2 as suggested
    device = torch.device(f'cuda:{device_id}')
    torch.cuda.set_device(device_id)
    
    print(f"\nUsing GPU {device_id}")
    
    # Clear memory
    torch.cuda.empty_cache()
    gc.collect()
    
    # Memory before
    mem_before = torch.cuda.memory_allocated(device) / 1024**3
    print(f"Memory before loading: {mem_before:.2f} GB")
    
    try:
        # First try loading just the tokenizer
        print("\n1. Loading tokenizer...")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2-0.5B')
        mem_after_tokenizer = torch.cuda.memory_allocated(device) / 1024**3
        print(f"   Memory after tokenizer: {mem_after_tokenizer:.2f} GB (+{mem_after_tokenizer - mem_before:.2f} GB)")
        
        # Load model in CPU first
        print("\n2. Loading model to CPU...")
        from transformers import AutoModel
        model = AutoModel.from_pretrained('Qwen/Qwen2-0.5B', torch_dtype=torch.float16)
        print(f"   Model loaded to CPU")
        
        # Move to GPU
        print("\n3. Moving model to GPU...")
        model = model.to(device)
        mem_after_model = torch.cuda.memory_allocated(device) / 1024**3
        print(f"   Memory after model: {mem_after_model:.2f} GB (+{mem_after_model - mem_after_tokenizer:.2f} GB)")
        
        # Test forward pass
        print("\n4. Testing forward pass...")
        dummy_input = torch.randint(0, 1000, (1, 10), device=device)
        with torch.no_grad():
            output = model(dummy_input)
        mem_after_forward = torch.cuda.memory_allocated(device) / 1024**3
        print(f"   Memory after forward: {mem_after_forward:.2f} GB (+{mem_after_forward - mem_after_model:.2f} GB)")
        
        print("\n✓ Model test successful!")
        
    except Exception as e:
        print(f"\n✗ Model test failed: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Cleanup
        torch.cuda.empty_cache()
        gc.collect()


def test_prompt_learning_model():
    """Test the actual prompt learning model"""
    print("\n" + "=" * 70)
    print("Prompt Learning Model Test")
    print("=" * 70)
    
    device_id = 2
    device = torch.device(f'cuda:{device_id}')
    torch.cuda.set_device(device_id)
    
    # Clear memory
    torch.cuda.empty_cache()
    gc.collect()
    
    print(f"\nUsing GPU {device_id}")
    mem_start = torch.cuda.memory_allocated(device) / 1024**3
    print(f"Starting memory: {mem_start:.2f} GB")
    
    try:
        print("\nLoading QwenPromptLearningBackbone...")
        from yolo_world.models.backbones.mm_backbone import QwenPromptLearningBackbone
        
        # Use smaller settings
        model = QwenPromptLearningBackbone(
            model_name='Qwen/Qwen2-0.5B',
            embed_dims=512,
            prompt_length=5,  # Reduced from 10
            prompt_init='random',
            prompt_dropout=0.1,
            frozen_modules=['all']  # Freeze all modules
        )
        
        mem_after_init = torch.cuda.memory_allocated(device) / 1024**3
        print(f"Memory after init: {mem_after_init:.2f} GB (+{mem_after_init - mem_start:.2f} GB)")
        
        print("Moving to GPU...")
        model = model.to(device)
        model.eval()  # Use eval mode to save memory
        
        mem_after_gpu = torch.cuda.memory_allocated(device) / 1024**3
        print(f"Memory after GPU: {mem_after_gpu:.2f} GB (+{mem_after_gpu - mem_after_init:.2f} GB)")
        
        # Test with minimal input
        print("\nTesting forward pass with batch_size=1...")
        dummy_text = [["test_class"]]
        
        with torch.no_grad():
            with torch.cuda.amp.autocast():
                output = model(dummy_text)
        
        print(f"Output shape: {output.shape}")
        mem_after_forward = torch.cuda.memory_allocated(device) / 1024**3
        print(f"Memory after forward: {mem_after_forward:.2f} GB (+{mem_after_forward - mem_after_gpu:.2f} GB)")
        
        print("\n✓ Prompt learning model test successful!")
        
    except Exception as e:
        print(f"\n✗ Prompt learning model test failed: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        torch.cuda.empty_cache()
        gc.collect()


if __name__ == "__main__":
    # Run tests
    test_gpu_basic()
    test_model_loading()
    test_prompt_learning_model()
    
    print("\n" + "=" * 70)
    print("All tests completed!")
    print("=" * 70)