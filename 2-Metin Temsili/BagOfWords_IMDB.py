# %% import liraries
import nltk

from nltk.corpus import stopwords

nltk.download("stopwords") # farklı dillerde en çok kullanılan stop_words veriseti

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import re

from collections import Counter


# %% verisetinin içeriye aktarılması
df=pd.read_csv("IMDB Dataset.csv")
# ingilizce stop_words analizi with nltk library
english_stop_words=set(stopwords.words("english"))

documents=df["review"]
sentiments=df["sentiment"] # y alanı(pozitif veya negatif)



# %% text_cleaning 

def clean_text(text):
    
    # büyük küçük harf çevrimi
    
    text=text.lower()
    
    # rakamları temizleme
    
    text=re.sub(r"\d+", "", text)
    
    #özel karakterlerin kaldırılması
    
    text=re.sub(r"[^\w\s]","",text)
    
    # kısa kelimeleri temizleme
    text= " ".join([word for word in text.split() if len(word)>2])
    
    word_list=text.split()
    
    text= [word for word in word_list if word.lower() not in english_stop_words]
    
    return " ".join(text) # temizlenmiş text

# metinleri temizle,

cleaned_document=[clean_text(row) for row in documents]


# %% bow

# vektorizer tanımla

vectorizer=CountVectorizer()



# metinleri saysal hale getir.
x= vectorizer.fit_transform(cleaned_document[:75])

# %% test

# kelime kümesi göster.
feature_names=vectorizer.get_feature_names_out()


# vektör temisilini göster
vektor_temnsili=x.toarray()
print (f"vektor temsili : {vektor_temnsili}")

# kelime frekanslarını göster
df_bow=pd.DataFrame(vektor_temnsili,columns=feature_names)

word_counts=x.sum(axis=0).A1

word_freq=dict(zip(feature_names, map(int, word_counts)))


# %% print

most_common_5_word=Counter(word_freq).most_common(5)
