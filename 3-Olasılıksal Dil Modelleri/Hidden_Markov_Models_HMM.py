"""
Part of Speech POS: kelimelerin uygun sözcük türünü bulma çalışması 

Yani kelimelerin türünü bulmaya çalışır
I(zamir) am a teacher (isim)

"""

#import
import nltk
from nltk.tag import hmm




# örnek trainin data 
train_data=[
    [("I","PRP"), ("am","VBP") , ("a","DT"), ("teacher","NN")],
    [("You","PRP"), ("are","VBP") , ("a","DT"), ("student","NN")]
    
    ]
# tain hmm

trainer=hmm.HiddenMarkovModelTrainer()

hmm_tagger_model= trainer.train(train_data)

# cümle oluştur ve her bir sözcüğün türünü HMM ile tespit et etiketle

test_sentence="I am a student".split()

tags_result=hmm_tagger_model.tag(test_sentence)

print (f"Yeni cümle : {tags_result}")

"""
Yeni cümle : [('I', 'PRP'), ('am', 'VBP'), ('a', 'DT'), ('student', 'NN')]
"""


test_sentence="He is a driver".split()

tags_result=hmm_tagger_model.tag(test_sentence)

print (f"Yeni cümle : {tags_result}")

"""
Yeni cümle : [('He', 'PRP'), ('is', 'PRP'), ('a', 'PRP'), ('driver', 'PRP')]
"""