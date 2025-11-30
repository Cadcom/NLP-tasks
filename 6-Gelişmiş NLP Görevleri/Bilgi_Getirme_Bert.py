# import libraries
from transformers import BertTokenizer, BertModel
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


#tokenizer and model creation
model_name="bert-base-uncased" # küçük boyutlu büyük küçük harf duyarsız bert modeli

bt=BertTokenizer.from_pretrained(model_name)
model=BertModel.from_pretrained(model_name)


# veri oluştur: karşılaştırılacak belgeleri ve sorgu cümlemizi oluştur.

documents=[
    "Machine learning is a field of artificial intelligence",
    "Natural language processing involves understanding human language",
    "Artificial intelligence encompasses machine learning and natural language processing",
    "Deeplearning is a subset of machine learning"
    "Data science combines statistics and analysis and machine learning",
    "I go to shop"
    ]

query="What is deep learning?"

def get_embedding(text):
    inputs=bt(text,return_tensors="pt", truncation=True,padding=True)
    
    # modeli çalıştır    
    outputs=model(**inputs)
    
    # son gizli katmanı al
    last_hidden_state=outputs.last_hidden_state
    
    # metin temsili oluştur
    embedding=last_hidden_state.mean(dim=1)
    
    #vektoru numpy olarak return et
    
    return embedding.detach().numpy()


# belgeler ve sorgu için embeding vektorlerini alalım

document_embedings=np.vstack([get_embedding(doc) for doc in documents])
query_embedding=get_embedding(query)

# kosinus benzerliği ile belgeler arasındaki yakınlığı hesaplayalım
similarities=cosine_similarity(query_embedding,document_embedings)

# her belgenin benzerlik skoru
for i,score in enumerate(similarities[0]):
    print(f"Document : {documents[i]}\n {score}")
    
"""
Document : Machine learning is a field of artificial intelligence
 0.6348219513893127
Document : Natural language processing involves understanding human language
 0.6269391775131226
Document : Artificial intelligence encompasses machine learning and natural language processing
 0.5796159505844116
Document : Deeplearning is a subset of machine learningData science combines statistics and analysis and machine learning
 0.555402398109436
Document : I go to shop
 0.5354946851730347
"""

most_similar_index=similarities.argmax()

print (f"Bulunan sonuç : {documents[most_similar_index]}")