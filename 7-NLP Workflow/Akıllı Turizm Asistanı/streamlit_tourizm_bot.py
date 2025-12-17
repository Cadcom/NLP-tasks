import streamlit as st # web arayüzü oluşturmak kütüphanesi

from langchain_ollama import ChatOllama # llama llm arayüzü
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.chat_message_histories import ChatMessageHistory # konuşma geçmişi için basit bir hafıza

st.set_page_config(page_title="Akıllı Turizm Asistanı", page_icon="🌍")
st.title("🌍 Akıllı Turizm Asistanı")

st.markdown("Türkiye'deki turistik yerler, kültürel bilgiler ve seyahat ipuçları hakkında sorular sorabilirsiniz.")

# session state (streamlit 'deki kullanıcı geçmişini tutmak için)
if "memory" not in st.session_state:
    st.session_state.memory = ChatMessageHistory(return_messages=True) # konuşma geçmişini tutacak

# llm model
llm= ChatOllama(
    model="llama3.2:3b", # llama 3.2 3B parametreli model
    temperature=0.7 # cevapların çeşitliliği
)

# mesaj kutusu
user_input = st.chat_input("Siz: ")

if user_input:
    # kullanıcı mesajını hafızaya ekle
    st.session_state.memory.add_message(HumanMessage(content=user_input))
    
    # sistem mesajı - turizm asistanı rolü
    system_message= SystemMessage(content="Sen yardımsever bir turizm asistanısın. Türkiye'deki turistik yerler, kültürel bilgiler ve seyahat ipuçları hakkında bilgi veriyorsun.")
    
    # llm ile cevap oluşturma
    response= llm.invoke(
        [system_message] + st.session_state.memory.messages # sistem mesajı + konuşma geçmişi
    )
    
    # asistanın cevabını hafızaya ekle
    st.session_state.memory.add_message(response)
    
    # sohbet balonlarını gösterme
    st.chat_message("user").write(user_input)
    st.chat_message("assistant").write(response.content)

# sohbet geçmişini ara yüzeyde gösterme
if st.session_state.memory.messages:    
    for msg in st.session_state.memory.messages:
        if isinstance(msg, HumanMessage):
            st.chat_message("user").write(msg.content)
        elif isinstance(msg, SystemMessage):
            continue # sistem mesajlarını gösterme
        else:
            st.chat_message("assistant").write(msg.content)

