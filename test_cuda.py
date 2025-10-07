#!/usr/bin/env python3
"""
Quick CUDA test script to check GPU availability and functionality
"""

import torch
import os

print("=== CUDA Test Results ===")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")

    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  Memory allocated: {torch.cuda.memory_allocated(i) / 1024**3:.2f} GB")
        print(f"  Memory cached: {torch.cuda.memory_reserved(i) / 1024**3:.2f} GB")
        print(f"  Total memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")

    # Test GPU computation
    print("\n=== GPU Computation Test ===")
    device = torch.device('cuda:1' if torch.cuda.device_count() > 1 else 'cuda:0')
    print(f"Using device: {device}")

    # Create test tensors on GPU
    x = torch.randn(1000, 1000, device=device)
    y = torch.randn(1000, 1000, device=device)

    # Time matrix multiplication
    import time
    start_time = time.time()
    result = torch.matmul(x, y)
    torch.cuda.synchronize()  # Wait for GPU computation to finish
    gpu_time = time.time() - start_time

    print(f"GPU matrix multiplication (1000x1000): {gpu_time:.4f} seconds")
    print(f"Result shape: {result.shape}")
    print(f"Result device: {result.device}")

    # Compare with CPU
    x_cpu = x.cpu()
    y_cpu = y.cpu()

    start_time = time.time()
    result_cpu = torch.matmul(x_cpu, y_cpu)
    cpu_time = time.time() - start_time

    print(f"CPU matrix multiplication (1000x1000): {cpu_time:.4f} seconds")
    print(f"GPU speedup: {cpu_time / gpu_time:.2f}x")

else:
    print("CUDA not available - training will run on CPU")
    print("Possible reasons:")
    print("1. No GPU available")
    print("2. PyTorch not compiled with CUDA support")
    print("3. CUDA drivers not installed")

print("\n=== Environment Variables ===")
print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set')}")

# Test if we can create a simple model on GPU
if torch.cuda.is_available():
    print("\n=== Model GPU Test ===")
    try:
        import torch.nn as nn
        model = nn.Linear(100, 50).to(device)
        test_input = torch.randn(32, 100, device=device)
        output = model(test_input)
        print(f"Model test successful! Output shape: {output.shape}, device: {output.device}")
    except Exception as e:
        print(f"Model test failed: {e}")