
import nltk

from nltk.corpus import stopwords

nltk.download("stopwords") # farklı dillerde en çok kullanılan stop_words veriseti

# %%
# ingilizce stop_words analizi with nltk library
english_stop_words=set(stopwords.words("english"))

# örnek ingilizce metin
text="There are some example of handling stop words from some text."
text_list=text.split()

# eğer kelime ingilizce stop words listesinde yoksa filtered_words içine ekliyoruz
filtered_words= [word for word in text_list if word.lower() not in english_stop_words]  

print (f"filtered_words : {filtered_words}")

# %%
# türkçe stop_words analizi

stop_words_turkce=set(stopwords.words("turkish"))
text_turkish="Merhaba arkadaşlar çok güzel bir ders işliyoruz. Bu ders faydalı mı?"
text_list_tr=text_turkish.split()


filtered_words_tr=[word for word in text_list_tr if word.lower() not in stop_words_turkce]
print(f"filtered_words_tr : {filtered_words_tr}")


# %% kütüphanesiz stop_words çıkarımı

# stop words listesi oluştur

custom_stop_words=["için","bu","ile","mu","özel"]

custom_text="Bu bir denemedir. Amacımız bu metinde bulunan özel karakterleri elemek mi acaba?"

filtered_custom_words=[word for word in custom_text.split() if word.lower() not in custom_stop_words]

print(f"filtered_custom_words : {filtered_custom_words}")