# imports

import nltk
from nltk.corpus import stopwords
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer


# %% Veri seti yükle
dataset = pd.read_csv("spam.csv",encoding="latin1")
nltk.download("stopwords") # farklı dillerde en çok kullanılan stop_words veriseti
english_stop_words=set(stopwords.words("english"))


def clean_text(text):
    text=text.lower()
    
    # rakamları temizleme
    
    text=re.sub(r"\d+", "", text)
    
    #özel karakterlerin kaldırılması
    
    text=re.sub(r"[^\w\s]","",text)
    
    word_list=text.split()
    
    text= [word for word in word_list if word not in english_stop_words]
    
    return " ".join(text)



# %% veri temizleme

message_list=dataset["v2"]

message_list= [clean_text(message) for message in message_list]

# %% tfidf

vectorizer=TfidfVectorizer()
x=vectorizer.fit_transform(message_list) # message

x_array=x.toarray()

# kelime kümesini incele
feature_names=vectorizer.get_feature_names_out()
tf_idf_score=x.mean(axis=0).A1

# tfidf skorlarını içeren bir df oluştur.
df_tf_idf= pd.DataFrame({"word":feature_names, "score": tf_idf_score})

# skorları sırala ve sonuçları incele
df_tf_idf_soted=df_tf_idf.sort_values(by="score",ascending=False)
