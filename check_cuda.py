#!/usr/bin/env python3
"""
Check CUDA capabilities and optimizations available.
"""

import torch
import sys

def check_cuda_setup():
    """Check CUDA setup and available optimizations."""
    
    print("🔍 CUDA Setup Check")
    print("=" * 50)
    
    # Basic CUDA info
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"cuDNN version: {torch.backends.cudnn.version()}")
        print(f"GPU count: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"GPU {i}: {props.name}")
            print(f"  Memory: {props.total_memory / 1024**3:.1f} GB")
            print(f"  Compute capability: {props.major}.{props.minor}")
        
        # Check optimization features
        print("\n🚀 Optimization Features:")
        print(f"  TF32 support: {torch.backends.cuda.matmul.allow_tf32}")
        print(f"  cuDNN benchmark: {torch.backends.cudnn.benchmark}")
        print(f"  Mixed precision available: {torch.cuda.is_available()}")
        
        # Check torch.compile
        try:
            # Test torch.compile with a simple model
            test_model = torch.nn.Linear(10, 1).cuda()
            compiled_model = torch.compile(test_model)
            test_input = torch.randn(1, 10).cuda()
            _ = compiled_model(test_input)
            print(f"  torch.compile: ✅ Working")
        except Exception as e:
            print(f"  torch.compile: ❌ Error - {e}")
        
        # Memory info
        print(f"\n💾 Current GPU Memory:")
        print(f"  Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"  Cached: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
        
    else:
        print("❌ CUDA not available - training will use CPU")
        print("For faster training, ensure you have:")
        print("  1. NVIDIA GPU with CUDA support")
        print("  2. CUDA toolkit installed")
        print("  3. PyTorch with CUDA support")
    
    print("\n" + "=" * 50)

if __name__ == "__main__":
    check_cuda_setup()