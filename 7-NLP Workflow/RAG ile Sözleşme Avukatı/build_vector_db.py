"""
Docstring for RAG ile Sözleşme Avukatı.build_vector_db
Vector Veritabanı Oluşturma

"""

# importing necessary libraries
import os
import pandas as pd
import faiss # vektör veritabanı için

from sentence_transformers import SentenceTransformer  # embeding için
import numpy as np
import pickle # veritabanını kaydetmek için


# program için .pdf dosyası yükleyelim.
# .pdf'den metin dönüşümü yapmamız gerekiyor.

def extract_text_from_txt(pdf_path):
    with open(pdf_path, encoding='utf-8') as file:
        my_data = file.read()
    return my_data



# uzun metni daha küçük parçalara bölelim.

def chunk_text(text, max_length=500):
    """
    Metni belirtilen karakter uzunluğunda parçalara böler.
    """
    cunks = []
    current=""
    for line in text.splitlines():
        if len(current) + len(line) + 1 <= max_length:
            current += " " + line
        else:
            cunks.append(current.strip())
            current = line.strip()
    if current:
        cunks.append(current.strip())
    return cunks



# setence transformer modeli ile embedding oluşturalım.
model = SentenceTransformer('all-MiniLM-L6-v2')

txt=extract_text_from_txt(r"Sozlesme.txt")

#cunks = chunk_text(txt, max_length=500)
chunks = chunk_text(txt, max_length=500) 

#her chunk için embedding oluşturalım.
embeddings = model.encode(chunks)

print (f"Embedding shape: {embeddings.shape}") # (chunk sayısı, embedding boyutu)
# Embedding shape: (18, 384)


#faiss index oluşturma
dimension = embeddings.shape[1]  # embedding (vektör) boyutu
index = faiss.IndexFlatL2(dimension)  # L2 öklidan mesafesi kullanarak benzerlik arama
index.add(np.array(embeddings))  # embeddingleri indexe ekleme

# faiss indexi diske ve chunks'ları pickle ile kaydetme
faiss.write_index(index, "contract_index.faiss")
with open("contract_chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

print ("faiss index ve chunks kaydedildi.")