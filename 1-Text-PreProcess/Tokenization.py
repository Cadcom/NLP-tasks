import nltk # natural language toolkit

nltk.download("punkt") # metni kelime ve cümle bazında token'lara ayırabilmek için gerekli bir kütüphane

text="Hello, World! How are you? Hello, hi ..."

# kelime tokenizasyonu : word_tokenize : metni kelimelere ayırır , noktalama işaretleri 
# ve boluklar ayrı birer token olarak edlde edilecektir.
word_tokens= nltk.wordpunct_tokenize(text)


#cümle tokenizasyonu: sentence tokenize : her bir cümle birer token olur.
sentence_tokens=nltk.sent_tokenize(text)

