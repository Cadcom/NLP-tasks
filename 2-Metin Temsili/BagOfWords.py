from sklearn.feature_extraction.text import CountVectorizer


# %% Veri seti oluştur.

documents= [
    "kedi bahçede",
    "kedi evde"
    ]


# %% vectoreizer tanımla
vectorizer=CountVectorizer()

# %% metni saysal vektörlere çevir.
x= vectorizer.fit_transform(documents)


# %% Kelime kümesi oluşturma ["bahçede,"evde","kedi"]
feature_names=vectorizer.get_feature_names_out() # kelime kümesini  oluşturma

# %% vektör temisili
vektor_temsili=x.toarray()

print (f"kelime kümesi : {feature_names}")

"""
kelime kümesi : ['bahçede' 'evde' 'kedi']

vektor_temsili=  [[1, 0, 1],
                  [0, 1, 1]]

"""