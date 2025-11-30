import nltk
from nltk.wsd import lesk # kelimenin anlamını bulabilmek için çevredeki kelimeleri inceleyerek anlamaya çalışır

nltk.download("wordnet")
nltk.download("own-1.4")
nltk.download("punkt")


s1="I go to the bank to deposite money"
w1="bank"


sense1=lesk(nltk.word_tokenize(s1),w1)
print (f"cümlemiz: {s1}")
print (f"kelimemiz: {w1}")
print (f"Sense: {sense1.definition()}")

"""
cümlemiz: I go to the bank to deposite money
kelimemiz: bank
Sense: a container (usually with a slot in the top) for keeping money at home
"""

s2="The river bank is flooded after the heavy rain"
w2="bank"

sense2=lesk(nltk.word_tokenize(s2),w2)
print (f"cümlemiz: {s2}")
print (f"kelimemiz: {w2}")
print (f"Sense: {sense2.definition()}")

"""
cümlemiz: The river bank is flooded after the heavy rain
kelimemiz: bank
Sense: a slope in the turn of a road or track; the outside is higher than the inside in order to reduce the effects of centrifugal force
"""
