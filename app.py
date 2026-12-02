import streamlit as st
from medbot import ChatEngine

st.set_page_config(page_title="MediBot - Medical Chatbot", page_icon="🩺")
st.title("🩺 MediBot - Medical Chatbot")
st.caption("NLP-based preliminary health guidance. Not a substitute for a doctor.")

if "bot" not in st.session_state:
    st.session_state.bot = ChatEngine()
    st.session_state.history = [("assistant", "Hello! I'm MediBot. Describe your symptoms or ask a health question.")]

with st.sidebar:
    st.header("About")
    st.write("Pipeline: tokenization → stop-word removal → stemming → TF-IDF → Logistic Regression intent classifier, plus rule-based emergency detection and symptom checker.")
    st.warning("Emergency? Call 108 / 112 immediately.")
    show_debug = st.checkbox("Show intent & confidence")
    if st.button("New conversation"):
        st.session_state.bot.reset()
        st.session_state.history = [("assistant", "Conversation reset. How can I help?")]
        st.rerun()

for role, msg in st.session_state.history:
    with st.chat_message(role):
        st.markdown(msg)

if prompt := st.chat_input("e.g. I have fever and headache"):
    st.session_state.history.append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)
    r = st.session_state.bot.reply(prompt)
    out = r["text"]
    if show_debug:
        out += f"\n\n`intent: {r['intent']} | confidence: {r['confidence']:.2f}`"
    st.session_state.history.append(("assistant", out))
    with st.chat_message("assistant"):
        (st.error if r["emergency"] else st.markdown)(out)
