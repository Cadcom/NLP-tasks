# import libraries

import nltk # nature language toolkit.
from nltk.util import ngrams
from nltk.tokenize import word_tokenize

from collections import Counter




"""
problemin tanımı
    dil modeli yapmak istiyoruz. Amaç verilen kelimeden sonraki kelimeyi tahmit etmek.
    metin türetmek, metin oluşturmak
    bunun için ngram dil modelini kullanacağız.
    örn: I ... (love) ....(apple)
"""


# örnek veriseti

corpus=[
        "I love apple",
        "I love him",
        "I love NLP",
        "You love me",
        "He loves apple",
        "They love apple",
        "I love you and you love me"]


# verileri token haline getir.

tokens=[word_tokenize(word.lower())  for word in corpus ]


# bigram kelime grupları oluştur.
bigrams=[]
for tokenlist in tokens:
    bigrams.extend(ngrams(tokenlist, 2))

bigram_freq=Counter(bigrams)

# trigram kelime grupları oluştur.
trigrams=[]

for tokenlist in tokens:
    trigrams.extend(ngrams(tokenlist, 3))
    
trigram_freq=Counter(trigrams)



# model testing.


# I love bigramından sonra "you" veya "apple" kelimelerinin gelme olasılıklarını hesaplayalım

bigram={"i","love"} # hedef bigram

# i love you olma olasılığı
prob_you=trigram_freq["i","love","you"] / bigram_freq["i", "love"]

print (f"You kelimesinin olma olasılığı {prob_you}")

# i love apple olma olasılığı

prob_apple= trigram_freq["i", "love","apple"]/bigram_freq["i","love"]
print (f"Apple kelimesinin olma olasılığı {prob_apple}")


