from transformers import MarianMTModel,MarianTokenizer

model_name="Helsinki-NLP/opus-mt-en-fr"

tokenizer=MarianTokenizer.from_pretrained(model_name)
model=MarianMTModel.from_pretrained(model_name)

text="Hello, What is your name"

#encoding

translated_text=model.generate(**tokenizer(text, return_tensors="pt",padding=True))

#translated_text metne dönüştürülür

translated_text=tokenizer.decode(translated_text[0],skip_special_tokens=True)

print (f"Translated text : {translated_text}")

# %% ingilizceden tükçeye

from transformers import pipeline
pipe = pipeline("translation", model="Helsinki-NLP/opus-mt-tc-big-en-tr")
print(pipe("I know Tom didn't want to eat that."))