"""
Whisper Large-v3 ile Mikrofondan Gerçek Zamanlı Konuşma Tanıma
Mikrofonu dinler ve belirli aralıklarla konuşmayı metne çevirir
"""

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import sounddevice as sd
import numpy as np
import queue
import threading
import time

# Ses kayıt parametreleri
SAMPLE_RATE = 16000  # Whisper 16kHz ile çalışır
CHANNELS = 1
CHUNK_DURATION = 5  # Her 5 saniyede bir işle
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

# Ses verisi için kuyruk
audio_queue = queue.Queue()
is_recording = True

def audio_callback(indata, frames, time_info, status):
    """Mikrofondan gelen ses verisini kuyruğa ekler"""
    if status:
        print(f"Ses kaydı durumu: {status}")
    audio_queue.put(indata.copy())

def record_audio():
    """Mikrofonu sürekli dinler"""
    global is_recording
    print("\n🎤 Mikrofon dinleniyor... Konuşmaya başlayın!")
    print("Çıkmak için Ctrl+C'ye basın\n")
    
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        callback=audio_callback,
        blocksize=CHUNK_SIZE
    ):
        while is_recording:
            time.sleep(0.1)

def main():
    global is_recording
    
    print("🚀 Whisper Large-v3 Model yükleniyor...")
    
    # CUDA kontrolü
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    
    if device == "cuda:0":
        print(f"✅ GPU kullanılıyor: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ CPU kullanılıyor (yavaş olabilir)")
    
    # Model yükleme
    model_id = "openai/whisper-large-v3"
    
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True
    )
    model.to(device)
    
    processor = AutoProcessor.from_pretrained(model_id)
    
    # Pipeline oluştur
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch_dtype,
        device=device,
    )
    
    print("✅ Model hazır!\n")
    
    # Kayıt thread'i başlat
    record_thread = threading.Thread(target=record_audio, daemon=True)
    record_thread.start()
    
    audio_buffer = []
    
    try:
        while True:
            # Kuyruktan ses verisi al
            if not audio_queue.empty():
                chunk = audio_queue.get()
                audio_buffer.append(chunk)
                
                # Yeterli ses biriktiğinde işle (yaklaşık 5 saniye)
                if len(audio_buffer) >= 1:
                    # Ses verisini birleştir ve düzleştir
                    audio_data = np.concatenate(audio_buffer, axis=0)
                    audio_data = audio_data.flatten()
                    
                    # Ses düzeyini kontrol et (sessizlik tespiti)
                    volume = np.abs(audio_data).mean()
                    max_volume = np.abs(audio_data).max()
                    
                    print(f"🔊 Ses seviyesi - Ortalama: {volume:.4f}, Maksimum: {max_volume:.4f}")
                    
                    if volume > 0.001:  # Sessizlik eşiği düşürüldü (0.01 -> 0.001)
                        print("🔄 İşleniyor...")
                        
                        # Whisper ile transkripsiyona gönder
                        result = pipe(
                            {"sampling_rate": SAMPLE_RATE, "raw": audio_data},
                            generate_kwargs={"language": "turkish", "task": "transcribe"}
                        )
                        
                        transcript = result["text"].strip()
                        
                        if transcript:
                            print(f"📝 Metin: {transcript}\n")
                        else:
                            print("🔇 Sessizlik veya anlaşılmayan ses\n")
                    else:
                        print(f"🔇 Sessizlik tespit edildi (eşik: 0.001)\n")
                    
                    # Buffer'ı temizle
                    audio_buffer = []
            else:
                time.sleep(0.1)
                
    except KeyboardInterrupt:
        print("\n\n🛑 Kayıt durduruluyor...")
        is_recording = False
        record_thread.join(timeout=1)
        print("✅ Program sonlandı")

if __name__ == "__main__":
    main()
