"""
Docstring for 7-NLP Workflow.lstm_regression

Tanım : Yorumlardan puan tahmini yapmak için LSTM tabanlı bir regresyon modeli uygular.
puanlar (1-5 arası). 

- cok iyi çok memnun kaldım -> 4.5-5
- kötü berbat -> 1-1.5

#VeriSeti: yelp dataseti, huggingface datasets kütüphanesinden yüklenecek.
    -text: yorum metni
    -label: puan (1-4 arası) ama biz 1-5 arası yapacağız.
    - toplamda 650 civarında yorum var.
    - url: https://huggingface.co/datasets/Yelp/yelp_review_full


#LSTM Modeli: bir yorumu baştan sona okur ve ardından bir puan tahmini yapar. (1-5 arasında)
"""



#import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle #tokenizer disek kaydetmek için

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler # normalizasyon için kullanılacak

from tensorflow.keras.preprocessing.text import Tokenizer # Tokenizer için
from tensorflow.keras.preprocessing.sequence import pad_sequences # padding işlemi için
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.losses import MeanSquaredError
from tensorflow.keras.metrics import MeanAbsoluteError

# load yeld dataset from huggingface datasets

splits = {'train': 'yelp_review_full/train-00000-of-00001.parquet', 'test': 'yelp_review_full/test-00000-of-00001.parquet'}
df = pd.read_parquet("hf://datasets/Yelp/yelp_review_full/" + splits["train"])
print(df.head())

df["label"]= df["label"] + 1  # puanları 1-5 arası yapmak için 1 ekleme



# data processing
texts=df["text"].values # yorum metinleri
labels=df["label"].values # puanlar 1-5 arası 

#num_words: en çok geçen ilk 10000 kelime
#oov_token: bilinmeyen kelimeleri bu etiketle göster
tokenizer= Tokenizer(num_words=10000, oov_token="<OOV>")

# metni sayılara dönüştür
tokenizer.fit_on_texts(texts)

# tokenizer'ı diske kaydet
with open("lstm_tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

# yorumları dizi haline getir
sequences= tokenizer.texts_to_sequences(texts)

# tüm dizileri aynı uzunlukta yapmak için padding işlemi (kısa olanları 0 ile doldur)
pedded_sequences= pad_sequences(sequences, maxlen=100, padding="post", truncating="post")

#etiketler 1-5 arası olduğu için normalizasyon ile 0-1 arasına çekiyoruz. çünkü regrasyon problemleri daha stabil bir öğrenme sağlıyor.
scaler= MinMaxScaler()
labels_scaled= scaler.fit_transform(labels.reshape(-1,1) )

# eğitim ve test setlerine ayır

x_train, x_test, y_train, y_test= train_test_split(pedded_sequences, labels_scaled, test_size=0.2, random_state=42)
print(f"x_train shape: {x_train.shape}")
print(f"x_train : {x_train[:2]}")

print(f"y_train shape: {y_train.shape}")
print(f"y_train: {y_train[:2]}")


# lstm tabanlı regression modeli oluşturma

model= Sequential()

#embedding katmanı: kelime indexlerini vektör uzayına dönüştürür.
#input_dim=10000 -> tokenizerdeki kelime sayısı
#output_dim=128 -> her bir kelime 128 boyutlu vektörlerle temsil edileceği anlamına gelir.
#input_length=100 -> her bir yorumun maksimum uzunluğu 100 kelime olacak şekilde ayarlanmıştır.
model.add(Embedding(input_dim=10000, output_dim=128, input_length=100)) # embedding katmanı


# lstm katmanı: sıralı verilerdeki bağlamı yakalamak için kullanılır.
model.add(LSTM(128)) #128 nöronlu (hücre) LSTM katmanı

#tam bağlı (Dense) (hidden) katman: tek bir nöron, çünkü regresyon problemi var.
model.add(Dense(64, activation="relu")) # relu aktivasyon fonksiyonu

# model compile and train
model.add(Dense(1, activation="linear")) # relu, tanh, sigmoid, softmax ve linear aktivasyon fonksiyonları

# relu, tanh : gennel olarak gizli katmanlarda kullanılır.
# sigmoid, softmax : genellikle sınıflandırma problemlerinde çıktı katmanında kullanılır.
# sigmoid : 0-1 arası çıktı verir, binary classification için kullanılır.
# softmax : çoklu sınıflandırma problemlerinde kullanılır, çıktı olasılık dağılımı verir.
# linear : regresyon problemlerinde çıktı katmanında kullanılır, sürekli değerler üretir.


# model compile
model.compile(
    optimizer="adam", #adaptif öğrenme oranı ile çalışan popüler bir optimizasyon algoritması. 
    loss=MeanSquaredError(), # mse: regresyon problemlerinde yaygın olarak kullanılır.
    metrics=[MeanAbsoluteError()] # mae: regresyon problemlerinde yaygın olarak kullanılır. Modelin hata ortalamasını verir.
    )

history= model.fit(
    x_train, 
    y_train, 
    epochs=3, # toplam eğitim döngüsü sayısı
    batch_size=64, # her iterasyonda kaç örnek ile model güncellenecek. 64 örnek bir arada işlenir, her adımda işleyeceği örnek sayısı.
    validation_split=0.2 # eğitim verisinin %20'si doğrulama için ayrıldı.
    )

# eğitim kayıp grafiğini görselleştir ve kaydet
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Eğitim süresi loss MeanSquaredError")
plt.xlabel("Epochs")
plt.ylabel("Loss MSE")
plt.legend()
plt.show()

model.save("lstm_regression_yelp.h5")
