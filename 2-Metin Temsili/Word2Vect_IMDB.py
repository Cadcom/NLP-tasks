# import

import pandas as pd
import matplotlib.pyplot as plt
import re

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from nltk.corpus import stopwords

from gensim.models import Word2Vec
from gensim.utils import simple_preprocess

# veriseti yükleme

df= pd.read_csv("IMDB Dataset.csv")
# ingilizce stop_words analizi with nltk library
english_stop_words=set(stopwords.words("english"))

documents=df["review"]
cleaned_document= [word for word in documents if word.lower() not in english_stop_words]

#metin temizleme

def clean_text(text):
    text=text.lower()
    
    text=re.sub(r"^d+","",text) # rakamları temizle
    text=re.sub(r"[^\w\s]","",text) # özel karakterleri temizle
    word_list=text.split()
    word_list = [word for word in word_list if word not in english_stop_words]
    
    
    text= " ".join([word for word in word_list if len(word)>2])
    
    return text

    
cleaned_document= [clean_text(doc) for doc in documents]
# metin tekenization

tokinezed_documents= [simple_preprocess(doc) for doc in cleaned_document]

# %%

# vord2vect modeli tanımla
model=Word2Vec(sentences=tokinezed_documents , vector_size=100, window=5, min_count=1,sg=0 )
word_vectors=model.wv

words=list(word_vectors.index_to_key)[:5000]
vectors= [word_vectors[word] for word in words]

# Kmenas 2 clustering
kmeans=KMeans(n_clusters=2)
kmeans.fit(vectors)
clusters=kmeans.labels_

# PCA50=>2 
pca=PCA(n_components=2)

reduced_vectors=pca.fit_transform(vectors)

# %%
# 2 boyutlu görselleştirme
plt.figure()
plt.scatter(reduced_vectors[:,0] , reduced_vectors[:,1], c=clusters, cmap="viridis")

centers=pca.transform(kmeans.cluster_centers_)
plt.scatter(centers[:,0], centers[:,1],color="red", marker="x",s=150, label="center")
plt.legend()


# %%  figüre izerine kelimelerin eklenmesin

for i ,word in enumerate(words):
    plt.text(reduced_vectors[i,0], reduced_vectors[i,1], word , fontsize=7)
    
plt.title("Word2Vect")

