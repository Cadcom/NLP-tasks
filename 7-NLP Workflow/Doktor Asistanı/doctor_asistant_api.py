import os
from typing import Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()

# fast api uygulamasını başlat
app = FastAPI(title="Doktor Asistanı API")

class ChatRequest(BaseModel): # chat mesajı için istek modeli
    name: str
    age: int
    message: str

class ChatResponse(BaseModel): # chat mesajı için cevap modeli
    response: str

# LLM setup
llm = ChatOpenAI(
    model="gpt-3.5-turbo", 
    api_key=os.getenv("OPENAI_API_KEY"), 
    temperature=0.7
)

# Memory store - her kullanıcı için ayrı session
store: Dict[str, InMemoryChatMessageHistory] = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# sohbet endpointi
@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        # Her kullanıcı için unique session id oluştur (isim+yaş kombinasyonu)
        session_id = f"{request.name}_{request.age}"
        
        # Prompt setup - kullanıcı bilgilerini içeren
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"""Sen yardımsever bir doktor asistanısın. Kullanıcı: {request.name}, Yaş: {request.age}. 
            Sağlık sorunlarını anlayıp genel sağlık tavsiyeleri veriyorsun. Kullanıcının yaşını 
            dikkate alarak kişiselleştirilmiş cevaplar ver. Tıbbi acil durumlar için her zaman 
            bir doktora başvurmalarını öner."""),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}")
        ])
        
        # Conversation chain
        conversation = RunnableWithMessageHistory(
            prompt | llm,
            get_session_history,
            input_messages_key="input",
            history_messages_key="history"
        )
        
        # Mesajı işle ve yanıt al
        response = conversation.invoke(
            {"input": request.message},
            config={"configurable": {"session_id": session_id}}
        )
        
        return ChatResponse(response=response.content)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Hata oluştu: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    print("Doktor Asistanı API başlatılıyor...")
    print("API Documentation: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
