from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Ücretsiz alternatif: DialoGPT veya GPT-2
model_name = "microsoft/DialoGPT-medium"  # veya "gpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

def chat_with_model(prompt, history_ids=None):
    # Kullanıcı girdisini tokenize et
    new_input_ids = tokenizer.encode(prompt + tokenizer.eos_token, return_tensors='pt')
    
    # Geçmiş varsa birleştir
    if history_ids is not None:
        bot_input_ids = torch.cat([history_ids, new_input_ids], dim=-1)
    else:
        bot_input_ids = new_input_ids
    
    # Yanıt üret
    chat_history_ids = model.generate(
        bot_input_ids,
        max_length=1000,
        pad_token_id=tokenizer.eos_token_id,
        temperature=0.7,
        top_p=0.9,
        do_sample=True
    )
    
    # Sadece yeni yanıtı decode et
    response = tokenizer.decode(
        chat_history_ids[:, bot_input_ids.shape[-1]:][0],
        skip_special_tokens=True
    )
    
    return response, chat_history_ids

if __name__ == "__main__":
    print("ChatBot başlatıldı! (Çıkmak için 'q' yazın)")
    chat_history_ids = None
    
    while True:
        user_input = input("Sen: ")
        if user_input.lower() in ["q", "exit", "çık"]:
            print("Konuşma sonlandı")
            break
        
        response, chat_history_ids = chat_with_model(user_input, chat_history_ids)
        print(f"Bot: {response}")
