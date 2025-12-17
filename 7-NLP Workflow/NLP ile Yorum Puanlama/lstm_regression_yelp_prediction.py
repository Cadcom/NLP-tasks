"""
Docstring for 7-NLP Workflow.lstm_regression_yelp prediction
bir yorum yazalım ve modelimizin ne puan(tahmin) verdiğine bakalım.
"""

sample="Ben bir doktora gittim ve doktoru çok sevdim."



import numpy as np
import pickle     
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences




#compile=False: model compile parametrelerinin hiçbir önemi yok, yani ben bu modeli  fine tuning yapmayacağım demek.
model= load_model("lstm_regression_yelp.h5",compile=False) 

with open("lstm_tokenizer.pkl", "rb") as f:
    tokenizer= pickle.load(f)


texts=[
    "We went on a weeknight. Place was not busy waited over 20 minutes for drinks and to have our order taken. We ordered an app and it came out with the meals and that was another 20 minutes or so. Food was luke warm at best. I would not go back.",
    "Yay, I'm a fan of the white pizza. Had take out. \n\nThe bar was jumping when I picked up our order.\n\nThe white pizza is so delicious...with garlic, spinach, feta, and added some veggies. Tried the Roman Style calamari, very good better than the fried calamari we had last time.",
    "best experience ever!",
    "worst experience ever!"
]

# preprocessing
#TOKENİZER'
" 0 1 2 3 4 5 6 7 8" # tokenizer'daki kelimelerin indexleri (örnek sonucu)
# ancak model 100 tane sayı (giriş) bekliyor.
# bu yüzden sample'ı tokenize edip padding yapmamız gerekiyor.

# padding
" 0 1 2 3 4 5 6 7 8 0 0 0 0 .... 0" # toplamda 100 sayı olacak şekilde padding yapıldı.


sequances= tokenizer.texts_to_sequences(texts)
padded= pad_sequences(sequances, maxlen=100, padding="post")

# LSTM modeline tahmin yaptır
predictions= model.predict(padded)

prediction_scaled= predictions * 5.0  # puanlar zaten 1-5 arası olduğu için skaler uygulamıyoruz.

# post-processing
for i, text in enumerate(texts):
    print(f"Yorum: {text}")
    print(f"Tahmin edilen puan: {prediction_scaled[i][0]:.2f}")
    print()