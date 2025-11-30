"""
Metin üretimi gerçekleştiriceğiz. LSTM train width data
data: gpt ile oluştur
"""

#import libraries
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM,Dense, Embedding
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


# türkçe cümlelerden oluşan bir eğitim verisi oluştur. 

texts = [
    "Bugün hava çok güzel ve dışarı çıkmak istiyorum",
    "Havalar çok soğudu",
    "Okula gitmek için erkenden kalktım",
    "Kahvaltıda yumurta ve peynir yedim",
    "Arkadaşlarımla parkta buluştuk",
    "Dün akşam sinemaya gittik",
    "Film çok heyecanlı ve etkileyiciydi",
    "Yarın önemli bir sınavım var",
    "Bu yüzden ders çalışmam gerekiyor",
    "Kütüphanede saatlerce kitap okudum",
    "Annem akşam yemeği için lezzetli yemekler pişirdi",
    "Babam işten eve geç geldi",
    "Kardeşim odada ödevini yapıyor",
    "Pencereden dışarıya bakıyorum",
    "Yağmur yağmaya başladı",
    "Şemsiyemi almayı unuttum",
    "Marketten ekmek ve süt aldım",
    "Komşumuz çok nazik bir insandır",
    "Öğretmenimiz bugün yeni konu anlattı",
    "Matematik dersini çok seviyorum",
    "Spor salonunda egzersiz yaptım",
    "Yorgun ama mutlu hissediyorum",
    "Akşam erkenden yatacağım",
    "Sabah erken kalkmayı planlıyorum",
    "Deniz kenarında yürüyüş yaptık",
    "Güneş çok parlak ve sıcak",
    "Plajda kumdan kale yaptık",
    "Dondurma yemek çok keyifli",
    "Tatil planları yapıyoruz",
    "İstanbul'a gitmek istiyorum",
    "Ankara çok büyük bir şehir",
    "İzmir'de deniz harika",
    "Bursa'da kebap yedik",
    "Antalya'da tatil yaptık",
    "Otobüse yetişmek için koştum",
    "Tren istasyonu çok kalabalık",
    "Uçak gecikmeli kalktı",
    "Havaalanında uzun süre bekledik",
    "Bavulumu kaybettim",
    "Pasaportumu bulamıyorum",
    "Otelde konforlu bir oda var",
    "Restoranda lezzetli yemekler var",
    "Garson çok kibar ve güler yüzlü",
    "Hesabı ödemek için kredi kartı kullandım",
    "Alışveriş merkezinde dolaştık",
    "Yeni ayakkabı aldım",
    "Kıyafetler çok pahalı",
    "İndirimli ürünler buldum",
    "Mağaza çok kalabalıktı",
    "Müzede tarihi eserler gördük",
    "Tablolar çok etkileyici",
    "Rehber ilginç bilgiler anlattı",
    "Fotoğraf çekmek yasaktı",
    "Bilet kuyruğu çok uzundu",
    "Konsere gitmek istiyorum",
    "Müzik dinlemek ruhumu dinlendiriyor",
    "Piyanoda şarkı çalıyorum",
    "Gitar dersleri alıyorum",
    "Koro çalışmalarına katılıyorum",
    "Sahne performansı harikaydı",
    "Seyirciler alkışladı",
    "Tiyatro oyunu çok komikti",
    "Aktörler rollerini çok iyi oynadılar",
    "Senaryo akıcı ve ilginçti",
    "Sahne dekoru muhteşemdi",
    "Işıklandırma çok profesyoneldi",
    "Kostümler renkli ve gösterişliydi",
    "Makyaj sanatçısı harika iş çıkardı",
    "Prova saatleri yorucuydu",
    "Son temsil duygusal geçti",
    "Kitap okumayı çok seviyorum",
    "Kütüphaneden roman ödünç aldım",
    "Yazar çok ünlü bir isim",
    "Hikaye gerçek olaylara dayanıyor",
    "Karakterler çok gerçekçi",
    "Son bölüm çok heyecanlıydı",
    "Kitabın devamını merak ediyorum",
    "Serinin yeni kitabı çıktı",
    "Eleştirmenler olumlu yorumlar yaptı",
    "Best seller listesinde birinci",
    "Yazarla imza günü var",
    "Söyleşiye katılmak istiyorum",
    "Kitap fuarı gelecek hafta",
    "Yayınevi standında indirim var",
    "Çok sayıda kitap aldım",
    "Okuma listem çok uzun",
    "Her gün en az bir saat okuyorum",
    "Bilim kurgu romanları favorim",
    "Fantastik kitaplar hayal gücümü geliştiriyor",
    "Polisiye romanlar gerilim dolu",
    "Romantik hikayeler duygusal",
    "Biyografi okumak ilham verici",
    "Tarih kitapları bilgilendirici",
    "Felsefe kitapları düşündürücü",
    "Şiir kitapları lirik ve estetik",
    "Çocuk kitapları renkli ve eğlenceli",
    "Ders kitapları öğretici",
    "Ansiklopedi bilgi dolu",
    "Sözlük her zaman yanımda",
    "Dilbilgisi kurallarını öğreniyorum",
    "Kelime dağarcığımı geliştiriyorum",
    "Yabancı dil öğrenmek zor ama keyifli",
    "İngilizce konuşma pratiği yapıyorum",
    "Almanca dersleri alıyorum",
    "Fransızca öğrenmek istiyorum",
    "İspanyolca melodisi güzel",
    "Japonca karakterleri ilginç",
    "Çince tonlaması zor",
    "Rusça alfabesi farklı",
    "Arapça sağdan sola yazılıyor",
    "Yunanca antik bir dil",
    "Latince ölü dil sayılıyor",
    "Dil öğrenmek beyin gelişimine katkı sağlıyor",
    "Çeviri yapmak zor bir iş",
    "Tercüman olmak istiyorum",
    "Sözlü çeviri simultane yapılıyor",
    "Yazılı çeviri detaylı inceleme gerektiriyor",
    "Teknik terimler zor çevriliyor",
    "Edebi metinler özel yetenek istiyor",
    "Şiir çevirisi en zoru",
    "Kültürel farklar dikkate alınmalı",
    "Deyimler birebir çevrilemiyor",
    "Atasözleri her dilde farklı",
    "Bilgisayar programlama öğreniyorum",
    "Python dili başlangıç için uygun",
    "Java nesne yönelimli bir dil",
    "JavaScript web geliştirmede kullanılıyor",
    "HTML sayfa yapısını oluşturuyor",
    "CSS stil ve tasarım için",
    "SQL veritabanı sorguları için",
    "Algoritma kurmak mantık gerektiriyor",
    "Debugging hata bulmak demek",
    "Kod yazmak yaratıcılık istiyor",
    "Proje geliştirmek takım çalışması gerektiriyor",
    "Yazılım mühendisi olmak istiyorum",
    "Teknoloji hızla gelişiyor",
    "Yapay zeka geleceğin teknolojisi",
    "Makine öğrenmesi verilerle çalışıyor",
    "Derin öğrenme sinir ağları kullanıyor",
    "Robot teknolojisi ilerliyor",
    "Otonom araçlar geliştirilıyor",
    "Drone kullanımı yaygınlaşıyor",
    "Sanal gerçeklik deneyimi etkileyici",
    "Artırılmış gerçeklik uygulamaları var",
    "Akıllı telefon hayatımızı kolaylaştırıyor",
    "Tablet bilgisayar taşınabilir",
    "Dizüstü bilgisayar hafif ve kullanışlı",
    "Masaüstü bilgisayar güçlü donanıma sahip",
    "Oyun konsolu eğlenceli",
    "Kulaklık müzik kalitesini artırıyor",
    "Hoparlör ses yayıyor",
    "Mikrofon ses kaydediyor",
    "Kamera fotoğraf çekiyor",
    "Video kamera hareket kaydediyor",
    "Projektör büyük ekrana yansıtıyor",
    "Yazıcı belge basıyor",
    "Tarayıcı doküman dijitalleştiriyor",
    "Fotokopi makinesi çoğaltıyor",
    "Faks gönderiyor",
    "Telefon iletişim sağlıyor",
    "İnternet bilgiye erişim sunuyor",
    "E-posta mesaj gönderiyor",
    "Sosyal medya insanları birleştiriyor",
    "Blog yazıları paylaşılıyor",
    "Vlog video içerik üretiyor",
    "Podcast dinleyici buluyor",
    "Streaming canlı yayın yapıyor",
    "Online alışveriş popüler",
    "Dijital ödeme güvenli",
    "Kripto para tartışmalı",
    "Blockchain teknolojisi yenilikçi",
    "Bulut depolama kullanışlı",
    "Siber güvenlik önemli",
    "Şifre güçlü olmalı",
    "İki faktörlü doğrulama güvenliği artırıyor",
    "Virüs yazılım zarar veriyor",
    "Antivirüs programı koruyor",
    "Güvenlik duvarı engelliyor",
    "Yedekleme veri kaybını önlüyor",
    "Şifreleme gizlilik sağlıyor",
    "Gizlilik politikası okunmalı",
    "Kişisel veriler korunmalı",
    "Dijital ayak izi izleniyor",
    "Online mahremiyet önemli",
    "Çerez kullanımı bildirilmeli",
    "Reklam engelleme kullanıcı tercih ediyor",
    "Spam mesajlar rahatsız ediyor",
    "Phishing dolandırıcılık yöntemi",
    "Sahte web siteleri tehlikeli",
    "Güvenilir kaynak kullanılmalı",
    "Bilgi kirliliği sorun",
    "Medya okuryazarlığı gerekli",
    "Eleştirel düşünme önemli",
    "Kaynak doğrulama yapılmalı",
    "Objektif bakış açısı kazanılmalı",
    "Önyargılar fark edilmeli",
    "Çok yönlü düşünmek gerekli",
    "Empati kurmak önemli",
    "Aktif dinleme becerisi geliştirilmeli",
    "İletişim kurma sosyal beceri",
    "Beden dili anlamlı",
    "Göz teması önemli",
    "Ses tonu etkili",
    "Mimikler duygu yansıtıyor",
    "Jestler mesaj veriyor",
    "Duruş özgüven gösteriyor",
    "Giyim tarzı izlenim bırakıyor",
    "Kişisel bakım önemli",
    "Hijyen sağlık için gerekli",
    "Düzenli banyo yapılmalı",
    "Diş fırçalama günde iki kez",
    "El yıkama hastalık önlüyor",
    "Tırnak bakımı yapılmalı",
    "Saç temizliği önemli",
    "Cilt bakımı gerekli",
    "Güneş kremi kullanılmalı",
    "Nemlendirici cilde iyi geliyor",
    "Makyaj hafif olmalı",
    "Parfüm az sürülmeli",
    "Deodorant kullanılmalı",
    "Kıyafetler temiz olmalı",
    "Ütü düzgün görünüm sağlıyor",
    "Ayakkabı rahat olmalı",
    "Aksesuar tamamlayıcı",
    "Takı gösterişli olabilir",
    "Saat kullanışlı",
    "Çanta gerekli eşyalar taşıyor",
    "Şapka güneşten koruyor",
    "Gözlük görüşü netleştiriyor",
    "Eşarp soğuktan koruyor",
    "Eldiven elleri ısıtıyor",
    "Bot kışın kullanışlı",
    "Sandalet yazın rahat",
    "Spor ayakkabı aktif yaşam için",
    "Terlik evde giyiliyor",
    "Pijama uyurken giyiliyor",
    "Gecelik rahat",
    "Bornoz banyodan sonra",
    "Havlu kurulama için",
    "Nevresim temizlik için değiştirilmeli",
    "Yastık konforlu uyku sağlıyor",
    "Yorgan sıcak tutuyor",
    "Battaniye ekstra ısı veriyor",
    "Çarşaf düzenli değiştirilmeli",
    "Yatak temiz olmalı",
    "Oda havalandırılmalı",
    "Pencere açılmalı",
    "Perde güneşi engelliyor",
    "Stor kullanışlı",
    "Jaluzi ayarlanabilir",
    "Tül dekoratif",
    "Duvar kağıdı renk katıyor",
    "Boya taze görünüm sağlıyor",
    "Tablo sanatsal",
    "Ayna mekan genişletiyor",
    "Çerçeve anıları sergiliyor",
    "Poster gençlik temsil ediyor",
    "Poster dekoratif",
    "Raf düzen sağlıyor",
    "Dolap eşya saklıyor",
    "Çekmece küçük şeyler için",
    "Kütüphane kitapları barındırıyor",
    "Vitrin değerli eşyalar için",
    "Koltuk oturmak için rahat",
    "Kanepe misafir ağırlıyor",
    "Sehpa ortada duruyor",
    "Yemek masası aile toplanıyor",
    "Sandalye masa ile uyumlu",
    "Tabure yardımcı oturma",
    "Puf dekoratif ve işlevsel",
    "Lamba ışık sağlıyor",
    "Avize tavan aydınlatması",
    "Abajur gece lambası",
    "Led ampul tasarruflu",
    "Akkor ampul eski teknoloji",
    "Floresan tüp aydınlatıyor",
    "Spot lamba bölgesel aydınlatma",
    "Şerit led dekoratif amaçlı",
    "Priz elektrik bağlantısı",
    "Elektrik tesisatı profesyonel yapılmalı",
    "Sigorta güvenlik sağlıyor",
    "Jeneratör kesintide devreye giriyor",
    "Güneş paneli enerji üretiyor",
    "Rüzgar türbini temiz enerji",
    "Hidroelektrik su gücü kullanıyor",
    "Nükleer enerji tartışmalı",
    "Fosil yakıtlar kirletici",
    "Kömür geleneksel yakıt",
    "Petrol dünyayı şekillendiriyor",
    "Doğalgaz ev ısıtıyor",
    "Elektrik modern yaşam",
    "Enerji tasarrufu önemli",
    "Geri dönüşüm çevreyi koruyor",
    "Atık ayrımı yapılmalı",
    "Plastik kullanımı azaltılmalı",
    "Bez çanta çevre dostu",
    "Cam şişe tekrar kullanılabilir",
    "Metal ambalaj dayanıklı",
    "Karton geri dönüştürülebilir",
    "Kağıt tasarruflu kullanılmalı",
    "Ağaç dikmek gerekli",
    "Orman yangını felaket",
    "Su tasarrufu yapılmalı",
    "Musluk damlaması israf",
    "Duş kısa tutulmalı",
    "Bulaşık makinesi ekonomik",
    "Çamaşır makinesi tam dolmalı",
    "Enerji sınıfı A tercih edilmeli",
    "Beyaz eşya dayanıklı olmalı",
    "Elektronik cihaz garanti kapsamında",
    "Tamir etmek atmaktan iyidir",
    "İkinci el kullanım ekonomik",
    "Eskiyen eşya bağışlanabilir",
    "Hayır kurumu yardım topluyor",
    "Gönüllü çalışma değerli",
    "Sosyal sorumluluk bilinç gerektiriyor",
    "Yardımlaşma toplumu güçlendiriyor",
    "Dayanışma kriz anında önemli",
    "Deprem hazırlığı yapılmalı",
    "Acil durum çantası hazır olmalı",
    "İlk yardım bilgisi hayat kurtarır",
    "Acil servis numarası bilinmeli",
    "İtfaiye yangına müdahale ediyor",
    "Polis güvenlik sağlıyor",
    "Ambulans hasta taşıyor",
    "Sağlık sistemi önemli",
    "Doktor muayene ediyor",
    "Hemşire bakım veriyor",
    "Eczacı ilaç hazırlıyor",
    "Reçete yazılıyor",
    "İlaç dozajı önemli",
    "Yan etki olabilir",
    "Alerji testi yapılmalı",
    "Aşı hastalık önlüyor",
    "Grip salgın olabiliyor",
    "Maske koruma sağlıyor",
    "Mesafe sosyal koruma",
    "Hijyen kuralları uygulanmalı",
    "Karantina gerekli olabilir",
    "Test sonucu bekleniyor",
    "Pozitif vaka izole edilmeli",
    "Negatif sonuç rahatlatıyor",
    "Laboratuvar analiz yapıyor",
    "Röntgen kemikleri gösteriyor",
    "Ultrason iç organları inceliyor",
    "Tomografi detaylı görüntü veriyor",
    "MR manyetik rezonans kullanıyor",
    "Ameliyat ciddi müdahale",
    "Anestezi uyuşturma sağlıyor",
    "Cerrahi ekip tecrübeli olmalı",
    "Ameliyathane steril olmalı",
    "İyileşme süreci takip edilmeli",
    "Pansuman düzenli yapılmalı",
    "Dikiş çıkarma vakti geldi",
    "Yara izi kalabilir",
    "Fizik tedavi rehabilitasyon sağlıyor",
    "Egzersiz düzenli yapılmalı",
    "Diyet sağlıklı beslenme",
    "Kalori sayımı kilo kontrolü",
    "Protein kas yapıyor",
    "Karbonhidrat enerji veriyor",
    "Yağ dengeli tüketilmeli",
    "Vitamin bağışıklık güçlendiriyor",
    "Mineral kemiklere iyi geliyor",
    "Su bol tüketilmeli",
    "Meyve sebze lif içeriyor",
    "Kepek sindirime yardım ediyor",
    "Şeker sınırlı tüketilmeli",
    "Tuz kan basıncını etkiliyor",
    "Kafein uyarıcı etki yapıyor",
    "Alkol karaciğere zarar veriyor",
    "Sigara akciğer kanserine yol açıyor",
    "Bağımlılık tehlikeli",
    "Sağlıklı yaşam bilinçli seçimler gerektiriyor",
    "Mutluluk içten gelir",
    "Hayat güzeldir",
    "Yarın yeni bir gündür",
    "Umut her zaman vardır",
    "Sevgi dünyayı değiştirir",
    "Dostluk değerlidir",
    "Aile en önemli",
    "Çocuklar geleceğimiz",
    "Yaşlılar deneyimli",
    "Gençler enerjik",
    "Herkes eşittir",
    "Adalet temeldir",
    "Özgürlük haktır",
    "Barış hedefimiz",
    "Eğitim gereklidir",
    "Okumak zenginleştirir",
    "Öğrenmek asla bitmez",
    "Başarı çalışma gerektirir",
    "Sabır önemlidir",
    "Azim yol gösterir",
    "Cesaret güç verir",
    "İnanç motivasyon sağlar",
    "Hayal kurmak güzeldir",
    "Hedef belirlemek gerekir",
    "Plan yapmak önemlidir",
    "Disiplin başarı getirir",
    "Zaman değerlidir",
    "An yaşanmalıdır",
    "Geçmiş geride kalmalıdır",
    "Gelecek umut verir",
    "Bugün hediyedir"
]



# %% Metin temizleme ve preprocessin 

# tokinization
tokenizer=Tokenizer()
tokenizer.fit_on_texts(texts) # metinler üzerindeki kelime frekansını öğren 
total_words=len(tokenizer.word_index)+1 # toplam kelime sayısı


# ngram dizileri oluştur ve padding uygula

input_seuquance=[]
for text in texts:
    # metinleri kelime indexlerine çevir
    token_list=tokenizer.texts_to_sequences([text])[0]
    
    # her bir metin için en gram dizisi oluştur.
    for i in range(1, len (token_list)):
        ngram_sequance=token_list[:i+1]
        input_seuquance.append(ngram_sequance)
        
# en uzun diziyi bulalım ve tüm dizinleri aynı uzunluğa getirelim

max_Sequance_len=max(len(x) for x in input_seuquance)

#dizilere padding işlemi uygula. Böylece hepsini aynı uzunlukta olmasını sağla
input_seuquance=pad_sequences(input_seuquance,maxlen=max_Sequance_len-1, padding="pre")

#x ve y değerlerini oluşturalım

x=input_seuquance[:,:-1]
y=input_seuquance[:,-1]

y= tf.keras.utils.to_categorical(y,num_classes=total_words) # one hot encoding

# label encoding


# %% lstm modeli oluştur.

model=Sequential()

#Embedding
model.add(Embedding(total_words,50, input_length=x.shape[1] ))

# LSTM
model.add(LSTM(100, return_sequences=False))

# oputput layer
model.add(Dense(total_words,activation="softmax" ))

# model compile
model.compile(optimizer="adam" ,loss="categorical_crossentropy",metrics=["accuracy"])

#train
model.fit(x,y,epochs=100 , verbose=1)


#evaluate


# %% model prediction test

def generate_text(seed_text, next_word):
    
    for _ in range(next_word):
        # girdi metinlerini sayısal verilere dönüştür.
        token_list=tokenizer.texts_to_sequences(seed_text)[0]
        
        #padding
        token_list=pad_sequences([token_list],maxlen=max_Sequance_len-1,padding="pre")
        
        #prediction
        
        predicted_probabilities=model.predict(token_list, verbose=0)
        
        # en yüksek olasılığa sahip kelimenin indeksi
        predicted_word_index= np.argmax(predicted_probabilities,axis=-1)
        
        # tokinizer ile kelime indeksinden asıl kelimeyi bul
        
        predicted_word=tokenizer.index_word[predicted_word_index[0]]
        
        # tahmin edilen kelimeyi seed_text'e ekle
        
        seed_text= seed_text + " " + predicted_word
        
    return seed_text

seed_text="Bu hafta sonu"

print (generate_text(seed_text, 3))
