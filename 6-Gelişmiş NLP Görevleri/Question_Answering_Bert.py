from transformers import BertTokenizer, BertForQuestionAnswering
import torch

import warnings
warnings.filterwarnings("ignore")

# squad veriseti üzerinde ince ayar yapılmış veriseti
model_name="Bert-Large-uncased-whole-word-masking-finetuned-squad"

# bert tokenizer

tokenizer=BertTokenizer.from_pretrained(model_name)

# soru cevaplama görevi için ince ayar yapılmış bert modeli

model=BertForQuestionAnswering.from_pretrained(model_name)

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
    
    # metni ve soruyu tokenlara ayırıp modele uygun hale getir.
    encoding=tokenizer.encode_plus(question,context, return_tensors="pt", max_length=512, truncation=True)
    
    # giriş tensorlarını hazırla
    input_ids=encoding["input_ids"] # token'ların id'si
    atteniton_mask=encoding["attention_mask"] # hangi tokenların dikkate alınacağını belirtir.
    
    # modeli çalıştır ve skorları hesapla
    
    with torch.no_grad():
        start_scores,end_scores=model(input_ids, attention_mask= atteniton_mask,return_dict=False)
        
    # en yüüksek olasılığa sahip start ve end indexlerini hesapla
    start_index=torch.argmax(start_scores, dim=1).item() # başlangıç indexi
    end_index=torch.argmax(end_scores, dim=1).item() # bitiş indexi
    
    # token id lerini kullanarak cevap metnini elde edelim
    
    answer_tokens=tokenizer.convert_ids_to_tokens(input_ids[0][start_index:end_index+1])
    
    # tokenlaerı birleştir ve okunabilir hale getir.
    answer=tokenizer.convert_tokens_to_string(answer_tokens)
    
    return answer
    

question ="What is the capital city of France"
context="France, officially the French republic, is a county whose capital is paris"

answer=predict_answer(context,question)

print (f"Verilen yanıt : {answer}")



question ="What is machine learning (ML)?"
context='''Machine learning is the subset of artificial intelligence (AI) focused on algorithms that can “learn” the patterns of training data and, subsequently, make accurate inferences about new data. This pattern recognition ability enables machine learning models to make decisions or predictions without explicit, hard-coded instructions.

Machine learning has come to dominate the field of AI: it provides the backbone of most modern AI systems, from forecasting models to autonomous vehicles to large language models (LLMs) and other generative AI tools.

The central premise of machine learning (ML) is that if you optimize a model’s performance on a dataset of tasks that adequately resemble the real-world problems it will be used for—through a process called model training—the model can make accurate predictions on the new data it sees in its ultimate use case.

Training itself is simply a means to an end: generalization, the translation of strong performance on training data to useful results in real-world scenarios, is the fundamental goal of machine learning. In essence, a trained model is applying patterns it learned from training data to infer the correct output for a real-world task: the deployment of an AI model is therefore called AI inference.

Deep learning, the subset of machine learning driven by large—or rather, “deep”—artificial neural networks, has emerged over the past few decades as the state-of-the-art AI model architecture across nearly every domain in which AI is used. In contrast to the explicitly defined algorithms of traditional machine learning, deep learning relies on distributed “networks” of mathematical operations that provide an unparalleled ability to learn the intricate nuances of very complex data. Because deep learning requires very large amounts of data and computational resources, its advent has coincided with the escalated importance “big data” and graphics processing units (GPUs).   

The discipline of machine learning is closely intertwined with that of data science. In a sense, machine learning can be understood as a collection of algorithms and techniques to automate data analysis and (more importantly) apply learnings from that analysis to the autonomous execution of relevant tasks.

The origin of the term (albeit not the core concept itself) is often attributed to Arthur L. Samuel’s 1959 article in IBM Journal, “Some Studies in Machine Learning Using the Game of Checkers.” In the paper’s introduction, Samuel neatly articulates machine learning’s ideal outcome: “a computer can be programmed so that it will learn to play a better game of checkers than can be played by the person who wrote the program.”1'''

answer=predict_answer(context,question)

print (f"Verilen yanıt : {answer}")
        
        