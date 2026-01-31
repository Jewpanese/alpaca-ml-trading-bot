#!/usr/bin/env python
# test_gpu.py - Quick GPU test for PyTorch

import torch
import sys

print("="*80)
print("PYTORCH GPU TEST")
print("="*80)

# Basic info
print(f"\nPyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")
    print(f"GPU Count: {torch.cuda.device_count()}")

    # Memory info
    total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU Memory: {total_mem:.2f} GB")

    # Quick tensor test
    print("\n[TEST] Creating tensor on GPU...")
    x = torch.randn(1000, 1000).cuda()
    y = torch.randn(1000, 1000).cuda()
    z = torch.matmul(x, y)
    print(f"[PASS] Matrix multiplication successful!")
    print(f"[PASS] Result tensor on device: {z.device}")

    # Cleanup
    del x, y, z
    torch.cuda.empty_cache()

    print("\n" + "="*80)
    print("✅ GPU IS WORKING!")
    print("="*80)
    sys.exit(0)
else:
    print("\n" + "="*80)
    print("❌ CUDA NOT AVAILABLE")
    print("="*80)
    print("\nPossible issues:")
    print("1. PyTorch installed without CUDA support")
    print("2. NVIDIA drivers not installed")
    print("3. CUDA toolkit version mismatch")
    print("\nReinstall PyTorch with CUDA:")
    print("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    sys.exit(1)
