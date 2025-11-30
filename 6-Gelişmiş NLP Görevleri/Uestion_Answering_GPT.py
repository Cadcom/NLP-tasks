from transformers import GPT2Tokenizer,GPT2LMHeadModel
import torch

import warnings
warnings.filterwarnings("ignore")

model_name="gpt2"

tokenizer=GPT2Tokenizer.from_pretrained(model_name)

model=GPT2LMHeadModel.from_pretrained(model_name)

# cevapları tahmin eden fonksiyon
def predict_answer(context,question):
    
    """
     context: metin
     question: soru
     amaç : metin içinden sorunun cevabını bulmak
     
     1) tokenize
     2) metin içinde soruyu ara
     3) metin içinde sorunun cevaının nerelerde olabileceğinin skorlarını return et
     4) en yüksek skorlu tokenları bul
     5) okunabilir olması için tokenlardan stringe çevir.
    """
    
    input_text=f"context: '{context}' and the question is: '{question}' Please give me short answer according to context."
    
    # metni ve soruyu tokenlara ayırıp modele uygun hale getir.
    inputs=tokenizer.encode(  input_text  , return_tensors="pt")
    
    
    # modeli çalıştır ve skorları hesapla
    
    with torch.no_grad():
        outputs=model.generate(
            inputs, 
            max_length=inputs.shape[1] + 30,  # Sadece 30 token ekle
            max_new_tokens=30,                 # Maksimum yeni token
            num_beams=5,                       # Beam search kullan
            no_repeat_ngram_size=2,            # 2-gram tekrarını engelle
            early_stopping=True,               # Erken dur
            temperature=0.7,                   # Daha az rastgelelik
            do_sample=True,                    # Sampling kullan
            top_p=0.9,                         # Nucleus sampling
            pad_token_id=tokenizer.eos_token_id
        )
        
    
    # token id lerini kullanarak cevap metnini elde edelim
    
    answer=tokenizer.decode(outputs[0],skip_special_tokens=True)
    
    # tokenlaerı birleştir ve okunabilir hale getir.
    answer=answer.split("Answer:")[-1].strip()
    
    return answer

question ="What is the capital city of France"
context="France, officially the French republic, is a county whose capital is paris"

answer=predict_answer(context,question)

print (f"Verilen yanıt : {answer}")



