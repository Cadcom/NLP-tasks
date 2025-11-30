from openai import OpenAI
import os

# API anahtarınızı environment variable olarak ayarlayın: 
# set OPENAI_API_KEY=your-api-key
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def chat_with_gpt(prompt, history_list):
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role":"user","content":f"Bu bizim mesajımız : {prompt}. Konuşma geçmişi: {history_list}"}]
    )
    
    return response.choices[0].message.content.strip()

if __name__=="__main__":
    history_list=[]
    
    while True:
        user_input=input("Kullanıcı tarafından girilen mesaj: ")
        if user_input.lower() in ["q", "exit"]:
            print("Konuşma sonladı")
            break
        
        history_list.append(user_input)
        response = chat_with_gpt(user_input,history_list)
        
        print (f"ChatBot response: {response}")
        
        
# https://platform.openai.com/settings/organization/api-keys