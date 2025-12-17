"""
problem tanımı: kullanıcının sağlıkla ilgili problerini anlayan ve 
yanıtlayan bir gpt tabanlı doktor asistanı chatbotu oluşturmak.
Bu chatbot, kullanıcıların sağlık sorunlarını anlamak,
    -kullanıcının "yaşını" ve "cinsiyetini" dikkate alarak,
    -mesaj geçmişini hatırlayarak, diyaloğu ona göre sürdürmeli, "memory"

    -langchain ve openai GPT kullanarak,
    -ilk olarak terminalde çalışan bir sürümünü yapalım. Sonrasında fastapi ile web service versiyonunu haline getirebiliriz.
    -client tarafını yazıp test edelim.




# veri seti: yok. onun yerine hazır bir gpt modelini kullarak. prompt ayarlaması yapacağız

#model: openai gpt-3.5-turbo 
    # openai api kullanarak gerçek zamanlı sohbet gerçekleştireceğiz.

#Langchain : büyük dil modelleri ve llm'ler için kullanılan açık kaynaklı bir framework.
    # -prompt yönetimi yapabiliriz.
    # -kullanıcı mesaj geçmişini tutabiliriz. (memory)
    # -tool kullanımı yapabiliriz. yani ai agens'lar için tool kullanıcı (şimdilik kullanmayacağız)
    # -chain'ler oluşturabiliriz: Çok adımlı konuşmaları zincir halinde yönetebiliriz.


# api tanımlamaları:
    - fastapi: webapi geliştirmek için bir kütüphane (asenkron).
    - uvicorn: fastapi uygulamalarını çalıştırmak için kullanılan bir asenkron sunucu.
    - python-dotenv: .env dosyalarından ortam değişkenlerini yüklemek için kullanılır.

"""

import os
from dotenv import load_dotenv   
from langchain_openai import ChatOpenAI
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()

# Kullanıcı bilgileri
name = input("Lütfen isminizi girin: ")
age = input("Lütfen yaşınızı girin: ")

# LLM + Memory (LangChain v1.x)
llm = ChatOpenAI(
    model="gpt-3.5-turbo", 
    api_key=os.getenv("OPENAI_API_KEY"), 
    temperature=0.7
)

# Memory store
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# Prompt setup
prompt = ChatPromptTemplate.from_messages([
    ("system", f"""Sen yardımsever bir doktor asistanısın. Kullanıcı: {name}, Yaş: {age}. 
    Sağlık sorunlarını anlayıp genel sağlık tavsiyeleri veriyorsun. Kullanıcının yaşını 
    dikkate alarak kişiselleştirilmiş cevaplar ver. Tıbbi acil durumlar için her zaman 
    bir doktora başvurmalarını öner."""),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

# Conversation chain
conversation = RunnableWithMessageHistory(
    prompt | llm,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)

if __name__ == "__main__":
    print("\nDoktor Asistanı Chatbot'a hoş geldiniz!")
    print("Çıkmak için 'çıkış' yazın.\n")
    
    session_id = "user_session"
    
    while True:
        user_input = input("Siz: ")
        
        if user_input.lower() in ['çıkış', 'cikis', 'exit', 'quit']:
            print("Görüşmek üzere! Sağlıklı günler dilerim.")
            break
            
        if not user_input.strip():
            continue
            
        try:
            response = conversation.invoke(
                {"input": user_input},
                config={"configurable": {"session_id": session_id}}
            )
            print(f"\nDoktor Asistanı: {response.content}\n")
        except Exception as e:
            print(f"Hata: {e}\n")