"""

"""

#import

import spacy

nlp=spacy.load("en_core_web_sm")

#incelenecek olan kelimeler

word="I go to schools 123"

# kelimeyi nlp işleminden geçir
doc=nlp(word)

for token in doc:
    print(f"Text : {token.text}") #kelimenin kendisi
    print(f"Lemma : {token.lemma_}") #kelimenin kök hali
    print(f"POS : {token.pos_}") #kelimenin dil bilgisel özelliği
    print(f"Tag : {token.tag_}") #kelimenin detaylı dil bilgisel özelliği()
    print(f"Dependency : {token.dep_}") #kelimenin rolü
    print(f"Shape : {token.shape_}") #kelimenin karakter yapısı
    print(f"Is Alpha : {token.is_alpha}") #kelimenin yalnızca alfabetik karakterlerden mi oluşuyor
    print(f"Is StopWords : {token.is_stop}") #kelimenin stop words olup olmadığı
    print(f"Morfoloji : {token.morph}") #kelimenin morfolojik özelliklerini verir
    print(f"Is Plural : {'Number=Plur' in token.morph}") #kelimenin çoğul olup olmadığını verir
    print()