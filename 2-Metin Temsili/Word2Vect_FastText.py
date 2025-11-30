"""
vord2vect: (google)
fasttext: (meta)
"""

#imports
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA # Verideki boyutları azaltarak boyun indirgemesi yapılır
from gensim.models import Word2Vec,FastText
from gensim.utils import simple_preprocess # Convert a document into a list of lowercase tokens


# örnek veriseti oluştur
sentences=[
    "Köpek çok tatlı bir hayvandır.",
    "Köpek evcil hayvandır.",
    "Kediler genellikle bağımsız hareket etmeyi sever",
    "Köpekler sadık ve dost canlısı hayvanlardır.",
    "Hayvanlar insanlar için iyi arkadaşlardır."
    ]

tokenized_sentences=[simple_preprocess(sentence) for sentence in sentences]



# word2vec 
word2vec_model=Word2Vec(sentences=tokenized_sentences, vector_size=50,window=5, min_count=1,sg=0) # Sg: Training algorithm: 1 for skip-gram; otherwise CBOW.

# fasttext
fast_text_model=FastText(sentences=tokenized_sentences,vector_size=50,window=5,min_count=1,sg=0)

# sayısallaşan metinleri görselleştireme

def plot_word_embedding(model,title):
    
    word_vector=model.wv
    
    words=list(word_vector.index_to_key)[:1000]
    
    vectors=[ word_vector[word] for word in words]
    
    #PCA
    pca=PCA(n_components=3)
    reduced_vectors= pca.fit_transform(vectors)
    
    fig=plt.figure(figsize=(8,6))
    ax= fig.add_subplot(111,projection="3d")
    
    # vektörleri çiz
    ax.scatter(reduced_vectors[:,0],reduced_vectors[:,1],reduced_vectors[:,2])
    
    # kelimeleri etiketle
    
    for i,word in enumerate(words):
        ax.text(reduced_vectors[i,0],reduced_vectors[i,1],reduced_vectors[i,2],word,fontsize=12)
        
    ax.set_title(title)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.set_zlabel("Component 3")
    
    plt.show()


plot_word_embedding(word2vec_model, "Word2Vector")
plot_word_embedding(fast_text_model, "Fasttext")