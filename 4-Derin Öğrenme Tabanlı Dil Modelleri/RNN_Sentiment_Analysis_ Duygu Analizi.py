"""
RNN ile Classification
Duygu analizi, Bir cümlenin olumlu mu olumsuz mu olduğunu etiketlemek
restoran yorumları değerlendirme
"""
#import libraries
import numpy as np
import pandas as pd

from gensim.models import Word2Vec # metin temsili
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from keras.models import Sequential
from keras.layers import SimpleRNN,Dense,Embedding

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder



# create dataset

df=pd.read_csv("restaurant_400.csv")



# %% metin temizleme tokenizetion, padding , label encoding, train test split

#tokenization 

tokenizer=Tokenizer()
tokenizer.fit_on_texts(df["text"])
sequences=tokenizer.texts_to_sequences(df["text"])
word_index=tokenizer.word_index

# padding process:  kelime sayılarını eşitleme
maxlen=max(len(seq) for seq in sequences)
x=pad_sequences(sequences, maxlen)
print(x.shape)    

#label encoding

label_encoder= LabelEncoder()
y=label_encoder.fit_transform(df["label"])  # pozitif ve negatifler nümeric olarak gösterildi

# train test split
xtrain, xtext , ytrain,ytest= train_test_split(x, y,test_size=.2,random_state=42)


# %% metin temsili Verd2Vec ile metin temsili

sentences= [text.split() for text in df["text"]]
word2vec_model=Word2Vec(sentences, vector_size=70, window=5,min_count=1 )

embeding_dim=70
embeding_matris=np.zeros((len(word_index)+1,embeding_dim))

for word,i in word_index.items():
    if word in word2vec_model.wv:
        embeding_matris[i]=word2vec_model.wv[word]
    

# %% RNN model oluşturma build, train ,test


model=Sequential()

#embedding
model.add(Embedding(input_dim=len(word_index)+1 , output_dim=embeding_dim, weights=[embeding_matris], input_length=maxlen, trainable=False))

# rnn layer
model.add(SimpleRNN(50, return_sequences=False))

# output layer
model.add(Dense(1,activation="sigmoid"))

# compile model
model.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy"])

# train model
model.fit(xtrain,ytrain,epochs=20,batch_size=2,validation_data=(xtext,ytest))

# %% evaluation

test_loss ,test_accuracy= model.evaluate(xtext,ytest)

print (f"test accuracy : {test_accuracy}")
print (f"test loss : {test_loss}")


# %% cümle sınıflandırma çalışması 

def classifySentence(text):
    seq=tokenizer.texts_to_sequences([text])
    padded_seq=pad_sequences(seq,maxlen)
    
    predicted=model.predict(padded_seq)
    
    predicted_class=(predicted> .5).astype(int) 
    
    label="positive" if predicted_class[0][0]==1 else "negative"
    
    return label, predicted[0][0]


sentence="HEti beğenmedim"

label, predicted_value = classifySentence(sentence)

print (f"Label: {label}")
print (f"Predicted Value: {predicted_value:.4f}")
