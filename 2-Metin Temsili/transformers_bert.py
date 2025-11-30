#import
from transformers import AutoTokenizer, AutoModel
import torch



# model ve tokinizier yüklse
modelName="bert-base-uncased"
tokenizer=AutoTokenizer.from_pretrained(modelName)
model=AutoModel.from_pretrained(modelName)


# imput text tanımla (metin)
text="Transformers can be used for naturel language processing."

# metni tokenlara çevir. 
inputs=tokenizer(text,return_tensors="pt") # çıktı pytorch tensörü olarak return edilir.

# modeli kullanarak metin temsili oluştur
with torch.no_grad(): # gradyanların hesaplanması durdurulur böylece belleği daha verimli kullanırız.
    outputs=model(**inputs)

# modelin çıkışından son gizli durumu al
last_hidden_state=outputs.last_hidden_state # tüm tokenlar için çıktıları almak için

# ilk token'ın embedingini al ve yazdır.
first_token_embeding=last_hidden_state[0,0,:].numpy()

print (first_token_embeding)