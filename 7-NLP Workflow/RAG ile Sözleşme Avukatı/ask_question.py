"""
Docstring for RAG ile Sözleşme Avukatı.ask_question

Problem Tanımı: Sözleşme asistanı, kullanıcıların sözleşme hukuku ile ilgili sorularını yanıtlar ve onlara rehberlik eder.
    -amacımız, kullanıcının yüklediği bir sözleşmeden içerik çıkarmak ve kullanıcının sorularını bu içerik temelinde yanıtlamaktır.
    -bu içeriği vektörel oalrak temsil edeceğiz yani embeding yapacağız.
    -faiss kullanarak hızlı arama yapabilen bir vektör veritabanı oluşturacağız.
    -sözleşmenin ilgili kısımlarına dayalı olarak soruları yanıtlamak için bir RAG (Retrieval-Augmented Generation) sistemi kuracağız.
    -kullanıcı sorularını al, sonra git db'den bilgileri getir ve gpt 3.5-turbo ile cevap oluştur.

Kullanılan Teknolojiler:
    - embeding için OpenAI Embeddings
    - FAISS : hızlı benzerlik araması için vektör veritabanı
    - dil modeli için GPT-3.5-turbo

RAG: Retrieval-Augmented Generation: fil modellerine bilgi desteği sağlayan bir tekniktir.
    -kulanıcu sorularını al, sonra git db'den bilgileri getir ve gpt 3.5-turbo ile cevap oluştur.
    1. kullanıcı sorusu embeding'e dönüştürülür.
    2. bu embedding kullanılarak vektör veritabanında (faiss database) benzer içerikler (chunks) aranır.
    3. Augmentation (Zenginleştirme): bulunan içerikler dil modeline (gpt-3.5-turbo) ek bilgi olarak verilir.
    4. Generation (Üretim): dil modeli, kullanıcı sorusunu ve ek bilgileri kullanarak cevap üretir.


Plan/Program:
    1. Örnek Sözleşme belgesinin hazılanması.
    2. Metin çıkarma ve parçalama (chunking).
    3. Embeding oluşturma ve FAISS veritabanı oluşturma.
    4. Soru cevap sistemi oluşturma.

İnstalling Libraries:
    Faiss: pip install faiss-cpu
"""

# import necessary libraries
import os
import pickle # pickle dosyasını okumak için
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from pathlib import Path

from openai import OpenAI

# Get the directory where this script is located
SCRIPT_DIR = Path(__file__).parent.absolute()

# .ENV dosyasından API anahtarını yükleyelim
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key=api_key)

# sentence transformer :embedding modeli
model= SentenceTransformer('all-MiniLM-L6-v2')

# FAISS veritabanını yükleyelim
index=faiss.read_index("contract_index.faiss")

# chunklanmış metin verisini yükleyelim
with open("contract_chunks.pkl", "rb") as f:
    chunks = pickle.load(f)



# kullanıcıdan soru alalım
while True:
    # kullanıcıdan soru alalım
    user_question = input("Sorunuz (çıkmak için 'exit' yazın): ")
    if user_question.lower() == 'exit':
        print("Programdan çıkılıyor..")
        break   

    # soruyu embedding'e dönüştürelim
    question_embedding = model.encode([user_question])

    # FAISS veritabanında en benzer 3 chunk'ı bulalım
    k = 3  # en benzer 3 chunk
    distances, indices = index.search(np.array(question_embedding), k)

    # bulunan chunk'ları birleştirerek bağlam yani context oluşturalım
    retreived_chunks = [chunks[i] for i in indices[0]]
    context_text = "\n ---- \n".join(retreived_chunks)


    # llm'e gödnerilecek bir sistem prompt'u oluşturalım
    system_prompt = f"""
        Sen bir sözleşme hukuku asistanısın. Kullanıcının sorularını yanıtla.
        Aşağıda sana verilen sözleşme metninden yararlanabilirsin: {context_text}    

        Soru: {user_question}

        Cevap:

    """

    # OpenAI gpt-4.1-mini modelini kullanarak cevap oluşturalım
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": system_prompt}
        ],
        max_tokens=1000,
        temperature=0.2, # daha kesin cevaplar için düşük sıcaklık
    )

    print("AI asistan cevabı: \n", response.choices[0].message.content.strip())

