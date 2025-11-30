# NLP Tasks - Doğal Dil İşleme Projeleri

Bu proje, Doğal Dil İşleme (Natural Language Processing - NLP) alanında temel ve gelişmiş teknikleri içeren kapsamlı bir Python uygulama koleksiyonudur.

## 📋 Proje İçeriği

### 1️⃣ Text PreProcessing (Metin Ön İşleme)
Metin verilerinin analiz için hazırlanması süreçlerini içerir:
- **Tokenization**: Metni kelimelere veya cümlelere ayırma
- **Lemmatization & Stemming**: Kelimeleri kök formlarına indirgeme
- **Stop Words**: Anlam taşımayan kelimelerin filtrelenmesi
- **Text Cleaning**: Metin temizleme ve normalizasyon işlemleri

### 2️⃣ Metin Temsili (Text Representation)
Metinlerin sayısal vektörlere dönüştürülmesi yöntemleri:
- **Bag of Words (BoW)**: Kelime çantası modeli
- **TF-IDF**: Terim frekansı - Ters doküman frekansı
- **N-Gram**: Kelime dizilimi modelleri
- **Word2Vec & FastText**: Kelime gömme (word embedding) teknikleri
- **BERT Transformers**: Modern transformer tabanlı temsiller
- **IMDB ve SMS Spam veri setleri** üzerinde uygulamalar

![Metin Temsili Yöntemlerinin Karşılaştırılması](Metin%20Temsili%20Y%C3%B6ntemlerinin%20Kar%C5%9F%C4%B1la%C5%9Ft%C4%B1r%C4%B1lmas%C4%B1.png)

### 3️⃣ Olasılıksal Dil Modelleri (Probabilistic Language Models)
İstatistiksel yaklaşımlarla dil modelleme:
- **N-Gram Models**: N-gram tabanlı dil modelleri
- **Hidden Markov Models (HMM)**: Gizli Markov modelleri
- **Maximum Entropy Model**: Maksimum entropi modeli

### 4️⃣ Derin Öğrenme Tabanlı Dil Modelleri
Neural network yaklaşımları ile dil modelleme:
- **RNN Sentiment Analysis**: Tekrarlayan sinir ağları ile duygu analizi
- **LSTM Text Generation**: LSTM ile metin üretimi
- **GPT & LLaMA**: Modern büyük dil modelleri ile metin üretimi
- Restaurant ve cümle veri setleri ile pratik uygulamalar

### 5️⃣ Temel NLP Görevleri (Core NLP Tasks)
Temel doğal dil işleme görevleri:
- **Sentiment Analysis**: Duygu analizi (Amazon yorumları)
- **Text Classification**: Metin sınıflandırma (Decision Tree)
- **Part-of-Speech (POS) Tagging**: Kelime türü etiketleme
- **Named Entity Recognition (NER)**: Varlık tanıma
- **Morphological Analysis**: Morfolojik analiz
- **Word Sense Disambiguation (WSD)**: Kelime anlam belirsizliği giderme (Lesk algoritması)

### 6️⃣ Gelişmiş NLP Görevleri (Advanced NLP Tasks)
İleri seviye NLP uygulamaları:
- **Question Answering**: Soru-cevap sistemleri (BERT ve GPT)
- **Chatbots**: Sohbet botları (GPT-3.5 Turbo ve HuggingFace)
- **Machine Translation**: Metin çevirisi (MarianMT)
- **Text Summarization**: Metin özetleme
- **Information Retrieval**: Bilgi getirme (BERT)
- **Recommendation Systems**: Öneri sistemleri (Machine Learning ve Deep Learning)

![Transformers Modellerinin Karşılaştırılması](Transformers%20Modellerinin%20Kar%C5%9F%C4%B1la%C5%9Ft%C4%B1r%C4%B1lmas%C4%B1.png)

## 🛠️ Kullanılan Teknolojiler

- **Python**: Ana programlama dili
- **NLTK**: Doğal dil işleme araç kiti
- **spaCy**: Modern NLP kütüphanesi
- **Transformers (HuggingFace)**: BERT, GPT gibi transformer modelleri
- **TensorFlow/Keras**: Derin öğrenme framework'ü
- **scikit-learn**: Makine öğrenmesi kütüphanesi
- **Gensim**: Word2Vec ve FastText implementasyonu

## 📊 Veri Setleri

Projede kullanılan veri setleri:
- IMDB Dataset (Film yorumları - duygu analizi)
- SMS Spam Dataset (Spam tespiti)
- Amazon Reviews (E-ticaret yorumları)
- Restaurant Reviews (Restoran yorumları)
- LSTM Sentences Dataset (Metin üretimi)

## 🚀 Başlangıç

### Gereksinimler
```bash
pip install nltk spacy transformers tensorflow scikit-learn gensim pandas numpy
python -m spacy download en_core_web_sm
python -m spacy download tr_core_news_sm
```

### Kullanım
Her bir Python dosyası bağımsız olarak çalıştırılabilir:
```bash
python "1-Text-PreProcess/Tokenization.py"
python "2-Metin Temsili/BagOfWords.py"
python "5-Temel NLP Görevleri/duygu_analizi.py"
```

## 📝 Lisans

Bu proje eğitim amaçlı oluşturulmuştur.

## 👨‍💻 Geliştirici

**Cadcom**

---

⭐ Bu projeyi faydalı bulduysanız yıldız vermeyi unutmayın!
