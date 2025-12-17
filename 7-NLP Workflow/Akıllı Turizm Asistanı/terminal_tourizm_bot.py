"""
Docstring for Doktor Asistanı.Akıllı Turizm Asistanı.terminal_tourizm_bot

problemin tanımı: kullanıcıların terminal üzerinden turizm asistanı ile etkileşim kurmasını sağlamak.
    -akıllı turizm asistanı, kullanıcılara seyahat önerileri, destinasyon bilgileri ve genel turizm tavsiyeleri verir.
    -Türkiye özelinde turistik yerler, kültürel bilgiler ve seyahat ipuçları sunar.
    -llama 3.2 3B parametreli model kullanarak streamlit üzerinden gerçek zamanlı olarak görselleştireceğiz.

model tanımı: llama (Large Language Model Meta AI) 3.2
    -Açık kaynaklı büyük dil modeli. Akademik ve ticari kullanımlar için uygundur.
    -verimli: daha az kaynak kullanarak yüksek performans sağlar.
    -modüler: 1B, 3B, 8B 70B parametreli versiyonları vardır.
    -local olarak çalıştırılabilir: kendi donanımınızda barındırabilirsiniz.
    -İngilizcede iyi çalışırken türçede sıkıntılar yaşayabiliriz. 

    modeli indirmek için: https://ollama.com/download
    modeli çalıştırmak için: ollama run llama3.2:3b

"""

# imports   

from langchain_ollama import ChatOllama # llama llm arayüzü
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.chat_message_histories import ChatMessageHistory # konuşma geçmişi için basit bir hafıza


# llm model
llm= ChatOllama(
    model="llama3.2:3b", # llama 3.2 3B parametreli model
    temperature=0.7 # cevapların çeşitliliği
)

# hafıza ekleme, basit konuşma geçmişi
memory= ChatMessageHistory() # konuşma geçmişini tutacak


# wellcome mesajı
print("Akıllı Turizm Asistanı'na hoş geldiniz!")
print("Türkiye'deki turistik yerler, kültürel bilgiler ve seyahat ipuçları hakkında sorular sorabilirsiniz.")


# terminal üzerinden llama ile etkileşim

while True: 
    user_input= input("Siz: ")
    if user_input.lower() in ["çıkış", "exit", "quit"]:
        print("Görüşmek üzere!")
        break
    
    # kullanıcı mesajını hafızaya ekle
    memory.add_message(HumanMessage(content=user_input))
    
    # sistem mesajı - turizm asistanı rolü
    system_message= SystemMessage(content="Sen yardımsever bir turizm asistanısın. Türkiye'deki turistik yerler, kültürel bilgiler ve seyahat ipuçları hakkında bilgi veriyorsun.")
    
    # llm ile cevap oluşturma
    response= llm.invoke(
        [system_message] + memory.messages # sistem mesajı + konuşma geçmişi
    )
    
    # asistanın cevabını hafızaya ekle
    memory.add_message(response)
    
    # cevabı yazdırma
    print(f"Turizm Asistanı: {response.content}\n")



