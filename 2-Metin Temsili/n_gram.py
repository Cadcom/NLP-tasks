# imports
from sklearn.feature_extraction.text import CountVectorizer


# örnek metin
documents= [
        "Bu çalışma ngram çalışmasıdır.",
        "Bu çalışma doğal dil işleme çalışmasıdır."
    ]


# unigram , bigram, trigram 3 farklı n değerine sağım gram modelleri
uni_gram_vectorizer=CountVectorizer(ngram_range=(1,1))
bi_gram_vectorizer=CountVectorizer(ngram_range=(2,2))
tri_gram_vectorizer=CountVectorizer(ngram_range=(3,3))


# unigram
x_unigram=uni_gram_vectorizer.fit_transform(documents)
unigram_features=uni_gram_vectorizer.get_feature_names_out()

# bigram
x_bigram=bi_gram_vectorizer.fit_transform(documents)
bigram_features=bi_gram_vectorizer.get_feature_names_out()

#trigram

x_trigram=tri_gram_vectorizer.fit_transform(documents)
trigram_features=tri_gram_vectorizer.get_feature_names_out()

# sonuçları incele
print(f"unigram features : {unigram_features}")
print(f"bigram features : {bigram_features}")
print(f"trigram features : {trigram_features}")
