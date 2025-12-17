"""
terminalden fastapi ile etkileşim kurmak için kullanılan istemci kodu.
"""

import requests # http istekleri için kullanılır

# api adresi tanımlama
API_URL = "http://localhost:8000/chat"

name = input("Lütfen isminizi girin: ")
age = input("Lütfen yaşınızı girin: ")

print("\nDoktor Asistanı Chatbot'a hoş geldiniz!")
print("Çıkmak için 'çıkış' yazın.\n")   

while True:
    user_message = input("Siz: ")
    if user_message.lower() == "çıkış":
        print("Görüşmek üzere!")
        break
    
    # İstek verisi
    payload = {
        "name": name,
        "age": age,
        "message": user_message
    }
    
    try:
        # API'ye POST isteği gönderme
        response = requests.post(API_URL, json=payload)
        response.raise_for_status()  # Hata varsa istisna fırlat
        
        # Yanıtı işleme
        data = response.json()
        print(f"Doktor Asistanı: {data['response']}\n")
        
    except requests.exceptions.RequestException as e:
        print(f"API isteğinde hata oluştu: {e}\n")