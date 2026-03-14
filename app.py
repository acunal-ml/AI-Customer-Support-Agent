import streamlit as st
import requests

st.set_page_config(page_title="AI Müşteri Merkezi", page_icon="🌐", layout="wide")

st.title("🌐 Akıllı Satış ve Destek Merkezi")
st.markdown("---")


islem_turu = st.selectbox(
    "Lütfen yapmak istediğiniz işlemi seçin:",
    ["Seçiniz...", "🛠️ Teknik Servis", "📱 Ürün Tanıtımı", "⚖️ Ürün Karşılaştırma"]
)


show_chat = False
marka = ""
model = ""

if islem_turu == "⚖️ Ürün Karşılaştırma":
    
    marka = "Çoklu Marka"
    model = "Karşılaştırma"
    st.info("💡 Karşılaştırmak istediğiniz cihazları doğrudan aşağıya yazabilirsiniz. (Örn: iPhone 15 Pro ile S24 Ultra'yı karşılaştır)")
    show_chat = True

elif islem_turu in ["🛠️ Teknik Servis", "📱 Ürün Tanıtımı"]:
    marka = st.selectbox("İlgilendiğiniz Markayı Seçiniz:", ["Seçiniz...", "Apple", "Samsung"])
    if marka != "Seçiniz...":
        model_label = f"{marka} cihazınızın modelini yazınız:"
        model_placeholder = f"Örn: {marka} S24"
        model = st.text_input(model_label, placeholder=model_placeholder)
        if model:
            show_chat = True


if show_chat:
    st.success("✅ Sistem hazır. Lütfen aşağıdan asistan ile görüşmeye başlayın.")
    st.markdown("---")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Mesajınızı yazın..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("İşleminiz gerçekleştiriliyor..."):
                try:
                    response = requests.post(
                        "http://localhost:8000/analyze_and_respond",
                        json={
                            "message": prompt,
                            "islem_turu": islem_turu, 
                            "device_type": marka,     
                            "brand_model": model,
                            "history": st.session_state.messages[:-1]
                        }
                    )
                    full_response = response.json()["agent_response"]
                    st.markdown(full_response)
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                except Exception as e:
                    st.error(f"Bağlantı Hatası: {str(e)}")