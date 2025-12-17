import torch

print("=" * 60)
print("CUDA KONTROL")
print("=" * 60)
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"cuDNN Version: {torch.backends.cudnn.version()}")
    print(f"GPU Count: {torch.cuda.device_count()}")
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Basit test
    x = torch.rand(3, 3).cuda()
    print(f"\nTest Tensor Device: {x.device}")
    print("✅ GPU başarıyla çalışıyor!")
else:
    print("❌ CUDA kullanılamıyor!")
