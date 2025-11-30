# imports libraries
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer




# %% örnek belge oluştur.
documets= [
    "Köpek çok tatlı bir hayvandır",
    "Köpek ve kuşlar çok tatlı hayvanlardır",
    "inekler süt üretirler"
    ]


# %% vektorizer tanımla

vectorizer=TfidfVectorizer()



# %% metinleri sayısal hale çevir.
x= vectorizer.fit_transform(documets)



# kelime kümesini imncel
feature_names=vectorizer.get_feature_names_out()



# %% vektör temsilini incele

vektor_temsili=x.toarray()

df_tf_idf=pd.DataFrame(vektor_temsili,columns=feature_names)

# %% ortalama tf-idf değerlerine bakalım
tf_idf=df_tf_idf.mean(axis=0)
