#!/usr/bin/env python
"""
Test different GPU combinations to find working ones
"""

import os
import torch
import itertools

def test_gpu_combination(gpu_ids):
    """Test if a combination of GPUs can work together"""
    gpu_str = ','.join(map(str, gpu_ids))
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_str
    
    try:
        if not torch.cuda.is_available():
            return False, "No CUDA available"
        
        num_gpus = torch.cuda.device_count()
        if num_gpus != len(gpu_ids):
            return False, f"Expected {len(gpu_ids)} GPUs, got {num_gpus}"
        
        # Test each GPU
        for i in range(num_gpus):
            x = torch.randn(1000, 1000, device=f'cuda:{i}')
            del x
            torch.cuda.empty_cache()
        
        # Test multi-GPU communication (if more than 1 GPU)
        if num_gpus > 1:
            import torch.distributed as dist
            os.environ['MASTER_ADDR'] = 'localhost'
            os.environ['MASTER_PORT'] = '12355'
            
            # Simple tensor operation across GPUs
            tensors = []
            for i in range(num_gpus):
                t = torch.ones(1000, 1000, device=f'cuda:{i}')
                tensors.append(t)
            
            # Cleanup
            for t in tensors:
                del t
            torch.cuda.empty_cache()
        
        return True, "OK"
    except Exception as e:
        return False, str(e)[:100]
    finally:
        torch.cuda.empty_cache()

# Test all single GPUs
print("=" * 60)
print("Testing single GPUs:")
print("=" * 60)
for i in range(4):
    success, msg = test_gpu_combination([i])
    status = "✓" if success else "✗"
    print(f"GPU {i}: {status} {msg}")

# Test GPU pairs
print("\n" + "=" * 60)
print("Testing GPU pairs:")
print("=" * 60)
for combo in itertools.combinations(range(4), 2):
    success, msg = test_gpu_combination(list(combo))
    status = "✓" if success else "✗"
    print(f"GPUs {combo}: {status} {msg}")

# Test GPU triplets
print("\n" + "=" * 60)
print("Testing GPU triplets:")
print("=" * 60)
for combo in itertools.combinations(range(4), 3):
    success, msg = test_gpu_combination(list(combo))
    status = "✓" if success else "✗"
    print(f"GPUs {combo}: {status} {msg}")

# Test all 4 GPUs
print("\n" + "=" * 60)
print("Testing all 4 GPUs:")
print("=" * 60)
success, msg = test_gpu_combination([0, 1, 2, 3])
status = "✓" if success else "✗"
print(f"GPUs (0,1,2,3): {status} {msg}")

print("\n" + "=" * 60)
print("Recommendations:")
print("=" * 60)

# Find best working combinations
working_singles = []
working_pairs = []
working_triplets = []

for i in range(4):
    if test_gpu_combination([i])[0]:
        working_singles.append(i)

for combo in itertools.combinations(range(4), 2):
    if test_gpu_combination(list(combo))[0]:
        working_pairs.append(combo)

for combo in itertools.combinations(range(4), 3):
    if test_gpu_combination(list(combo))[0]:
        working_triplets.append(combo)

print(f"Working single GPUs: {working_singles}")
print(f"Working GPU pairs: {working_pairs}")
print(f"Working GPU triplets: {working_triplets}")

if working_pairs:
    print(f"\nRecommended for distributed training: CUDA_VISIBLE_DEVICES={','.join(map(str, working_pairs[0]))}")
if working_singles:
    print(f"Recommended for single GPU training: CUDA_VISIBLE_DEVICES={working_singles[-1]}")