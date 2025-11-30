import nltk

nltk.download("wordnet") #lemmatization işlemi için gerekli veritabanı

from nltk import PorterStemmer # steamming için gerekli fonksiyon

# PorterSteammer nesnesi oluştur

stemmer=PorterStemmer()

words = [
    "go",
    "come",
    "see",
    "take",
    "give",
    "run",
    "write",
    "eat",
    "drink",
    "begin",
    "break",
    "choose",
    "drive",
    "fall",
    "fly",
    "forget",
    "freeze",
    "get",
    "hide",
    "know",
    "ride",
    "ring",
    "rise",
    "shake",
    "sing",
    "speak",
    "steal",
    "swim",
    "throw",
    "build"
]


stems=[stemmer.stem(w) for w in words] # stemlerini buluyoruz

print (f"Stem result {stems}")


# %% lematization

from nltk.stem import WordNetLemmatizer

lemmatizer=WordNetLemmatizer()

lemmas=[lemmatizer.lemmatize(w, pos="v") for w in words] # pos="v" verbs (fiil) anlamına geliyor

print(f"lemmas : {lemmas}")
