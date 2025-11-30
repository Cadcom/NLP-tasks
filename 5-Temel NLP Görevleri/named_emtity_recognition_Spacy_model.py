"""
Varlık ismi tanıma: metin tanımla ve içinde bulunan varlık isimlerini tanımla (Spacy Model)

"""

#import libraries
import pandas as pd

import spacy


# Spacy modeli ile varlık ismi tanımlama
nlp=spacy.load("en_core_web_sm")  # spacy kütüphanesi ingilizce dil modeli

content=("Alis works at Amazon and lives in London. She visited the British Museum last weekend.")

doc=nlp(content) # bu işlem metindeki varlıkları (entities) analiz eder.

for ent in doc.ents:
    #ent.text: Varlık ismi (Alice , Amazon)
    #ent.start_char: Varlığın metindeki başlangıç karakteri
    #ent.end_char: Varlığın metindeki bitiş karakteri
    #ent.label_: Varlığın türü (Alice:kişi, Amazon: Organizasyon)
    #print(ent.text,ent.start_char, ent.end_char, ent.label_)
    print(ent.text, ent.label_)
    

# entitiy lemma: varlığın kök hali
entities=[(ent.text,ent.label_,ent.lemma_) for ent in doc.ents]
            
# varlık isimlerini df'ye çevir

df=pd.DataFrame(entities,columns=["text","type","lemma"])