import torch
import numpy as np
import time

def test_gpu():
    """NVIDIA GPU test ve bilgi"""
    
    print("=" * 60)
    print("GPU TEST - NVIDIA RTX 4050")
    print("=" * 60)
    
    # CUDA durumu kontrol
    print(f"\n1. CUDA Kullanılabilir mi?: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        # GPU bilgileri
        print(f"2. CUDA Versiyonu: {torch.version.cuda}")
        print(f"3. GPU Sayısı: {torch.cuda.device_count()}")
        print(f"4. Aktif GPU: {torch.cuda.current_device()}")
        print(f"5. GPU Adı: {torch.cuda.get_device_name(0)}")
        
        # Bellek bilgileri
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"6. Toplam GPU Bellek: {total_memory:.2f} GB")
        
        allocated = torch.cuda.memory_allocated(0) / 1e9
        reserved = torch.cuda.memory_reserved(0) / 1e9
        print(f"7. Kullanılan Bellek: {allocated:.2f} GB")
        print(f"8. Ayrılmış Bellek: {reserved:.2f} GB")
        
        print("\n" + "=" * 60)
        print("PERFORMANS TESTİ")
        print("=" * 60)
        
        # Matris çarpım testi
        size = 5000
        
        # CPU testi
        print(f"\n{size}x{size} matris çarpımı...")
        
        cpu_tensor1 = torch.randn(size, size)
        cpu_tensor2 = torch.randn(size, size)
        
        start = time.time()
        cpu_result = torch.matmul(cpu_tensor1, cpu_tensor2)
        cpu_time = time.time() - start
        print(f"CPU Süresi: {cpu_time:.4f} saniye")
        
        # GPU testi
        gpu_tensor1 = torch.randn(size, size).cuda()
        gpu_tensor2 = torch.randn(size, size).cuda()
        
        # Warm-up
        _ = torch.matmul(gpu_tensor1, gpu_tensor2)
        torch.cuda.synchronize()
        
        start = time.time()
        gpu_result = torch.matmul(gpu_tensor1, gpu_tensor2)
        torch.cuda.synchronize()
        gpu_time = time.time() - start
        print(f"GPU Süresi: {gpu_time:.4f} saniye")
        
        speedup = cpu_time / gpu_time
        print(f"\nHızlanma Oranı: {speedup:.2f}x")
        
        # Tensor işlemleri testi
        print("\n" + "=" * 60)
        print("TENSOR İŞLEMLERİ TESTİ")
        print("=" * 60)
        
        # Büyük tensor oluştur
        print("\nBüyük tensor oluşturuluyor...")
        large_tensor = torch.randn(10000, 10000).cuda()
        print(f"Tensor boyutu: {large_tensor.shape}")
        print(f"Tensor device: {large_tensor.device}")
        
        # İşlemler
        print("\nGPU üzerinde işlemler yapılıyor...")
        result = large_tensor * 2
        result = torch.sigmoid(result)
        result = torch.mean(result)
        
        print(f"Sonuç: {result.item():.6f}")
        
        # Bellek kullanımı
        allocated = torch.cuda.memory_allocated(0) / 1e9
        print(f"\nŞu an kullanılan GPU bellek: {allocated:.2f} GB")
        
        # Temizlik
        del large_tensor, gpu_tensor1, gpu_tensor2, gpu_result
        torch.cuda.empty_cache()
        
        print("\n" + "=" * 60)
        print("GPU TESTİ BAŞARIYLA TAMAMLANDI!")
        print("=" * 60)
        
    else:
        print("\n⚠️ CUDA kullanılamıyor!")
        print("Olası sebepler:")
        print("1. NVIDIA GPU driver yüklü değil")
        print("2. CUDA toolkit yüklü değil")
        print("3. PyTorch CUDA versiyonu ile yüklenmemiş")
        print("\nÇözüm: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")

if __name__ == "__main__":
    test_gpu()
