import streamlit as st # web arayüzü oluşturmak kütüphanesi

from langchain_ollama import ChatOllama # llama llm arayüzü
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.callbacks import StreamingStdOutCallbackHandler # streaming çıktı için callback
from langchain_core.callbacks.base import BaseCallbackHandler # streaming çıktı için temel callback
from langchain_community.chat_message_histories import ChatMessageHistory # konuşma geçmişi için basit bir hafıza

from typing import Any # callback için tür ipuçları

class StreamlitCallbackHandler(BaseCallbackHandler):
    """Streamlit için özel callback handler."""
    
    def __init__(self, container: Any):
        self.container = container # streamlit mesaj kutusu
        self.final_text = "" # tamamlanan metin

    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        """Yeni token geldiğinde çağrılır."""
        self.final_text += token # token'ları birleştir
        self.container.markdown(self.final_text + " ") # güncellenen metni göster


st.set_page_config(page_title="Akıllı Turizm Asistanı", page_icon="🌍")
st.title("🌍 Akıllı Turizm Asistanı (streaming modu)")

st.markdown("Türkiye'deki turistik yerler, kültürel bilgiler ve seyahat ipuçları hakkında sorular sorabilirsiniz.")

# session state (streamlit 'deki kullanıcı geçmişini tutmak için)
if "memory" not in st.session_state:
    st.session_state.memory = ChatMessageHistory(return_messages=True) # konuşma geçmişini tutacak


# mesaj kutusu
user_input = st.chat_input("Siz: ")



# sohbet geçmişini ara yüzeyde gösterme
if st.session_state.memory.messages:    
    for msg in st.session_state.memory.messages:
        if isinstance(msg, HumanMessage):
            st.chat_message("user").write(msg.content)
        elif isinstance(msg, SystemMessage):
            continue # sistem mesajlarını gösterme
        else:
            st.chat_message("assistant").write(msg.content)




if user_input:
    # kullanıcı mesajını hafızaya ekle
    st.session_state.memory.add_message(HumanMessage(content=user_input))
    
    with st.chat_message("Kullanıcı"):
        st.markdown(user_input)

    with st.chat_message("Akıllı rehber"):
        response_container = st.empty() # boş mesaj kutusu oluştur
        streamlit_handler = StreamlitCallbackHandler(response_container) # özel callback handler
        # llm model
        llm= ChatOllama(
            model="llama3.2:3b", # llama 3.2 3B parametreli model
            temperature=0.7, # cevapların çeşitliliği
            streaming=True, # streaming modu etkinleştir
            callbacks=[streamlit_handler] # özel callback ekle
        )
    
        # sistem mesajı - turizm asistanı rolü
        system_message= SystemMessage(content="Sen yardımsever bir turizm asistanısın. Türkiye'deki turistik yerler, kültürel bilgiler ve seyahat ipuçları hakkında bilgi veriyorsun.")
        
        # llm ile cevap oluşturma
        response= llm.invoke(
            [system_message] + st.session_state.memory.messages # sistem mesajı + konuşma geçmişi
        )
    
        # asistanın cevabını hafızaya ekle
        st.session_state.memory.add_message(response)
    




