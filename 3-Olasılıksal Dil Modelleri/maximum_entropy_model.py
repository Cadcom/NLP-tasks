"""
kelime sınıflandırma. Duygu analizi (pozitif/negatif) classification
"""

#import libraries
import nltk
from nltk.classify import MaxentClassifier



# veriseti tanımlama
train_data=[
    ({"love":True, "amazing":True, "happy":True, "terrible":False},"Positive"),
    ({"hate":True, "terrible":True },"negative"),
    ({"joy":True, "happy":True, "hate":False},"Positive"),
    ({"sad":True, "depressed":True, "love":False},"Negative")
    ]


# train maximum entropy classifier
classifier=MaxentClassifier.train(train_data, max_iter=10)


# yeni cümle ile test

test_sentence="I love this movie"
features={word: (word in test_sentence.lower().split()) for word in ["love","amazing","terrible","happy","joy","hate","depressed"]}

label=classifier.classify(features)

print(f"Result : {label}")

# Result : Positive