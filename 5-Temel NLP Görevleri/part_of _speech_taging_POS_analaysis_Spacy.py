#import

import spacy

nlp=spacy.load("en_core_web_sm")

#incelenecek olan kelimeler

word="What is the whether like today or tomorrow"

# kelimeyi nlp işleminden geçir
doc=nlp(word)

for token in doc:
    print (token.text,token.pos_)
    
"""
What PRON
is AUX
the DET
whether SCONJ
like INTJ
today NOUN
or CCONJ
tomorrow NOUN
"""