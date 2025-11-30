"""
metin üretimi

GPT2 : kullanarak metin üretimi
llama:
"""

# import libraries
from transformers import GPT2LMHeadModel,GPT2Tokenizer
from transformers import AutoTokenizer, AutoModelForCausalLM # llama

# modelin tanımlanması
gpt2_model_name="gpt2"
llama_model_name="huggyllama/llama-7b"



# tokenizer tanımlama ve model oluşturma,
tokenizer_gpt=GPT2Tokenizer.from_pretrained(gpt2_model_name)
tokenizer_llama=AutoTokenizer.from_pretrained(llama_model_name)

model_gpt=GPT2LMHeadModel.from_pretrained(gpt2_model_name)
model_llama=AutoModelForCausalLM.from_pretrained(llama_model_name)


# Metin üretimi için gerekli olan başlangıç metni

text="Afternoon,"
max_lenght=55

# tokenization
inputs_gpt= tokenizer_gpt.encode(text, return_tensors="pt")
inputs_llama= tokenizer_llama.encode(text, return_tensors="pt")

# metin üretimi gerçekleştirme
outputs_gpt= model_gpt.generate(inputs_gpt,max_length=max_lenght) # inputs = modelin başlangıç noktası. max_length: maximum sözcük sayısı
outputs_llama= model_llama.generate(inputs_llama.input_ids,max_length=max_lenght) # llama

# modelin ürettiği token'ları okunabilir hale getirmek gerekiyor
result=tokenizer_gpt.decode(outputs_gpt[0],skip_special_tokens=True) # başlangıç ve bitiş özel tokenlarını cümleden çıkar.
result=tokenizer_llama.decode(outputs_llama[0],skip_special_tokens=True) # başlangıç ve bitiş özel tokenlarını cümleden çıkar.

print(f"sonuç : {result}")

"""
sonuç : Afternoon, the police arrived at the scene and found the body of a man who had been shot in the head.

The man was taken to the hospital where he was pronounced dead.

The man's family said he had been a member of the community for
"""