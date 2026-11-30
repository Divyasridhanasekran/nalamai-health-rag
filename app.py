"""NalamAI - Trusted Health Information Assistant (Streamlit app)."""
import os

import streamlit as st

from llm import ask_gemini
from rag import MIN_SCORE, Retriever, build_index, index_exists

EMERGENCY_TERMS = ["chest pain", "can't breathe", "cannot breathe", "difficulty breathing",
                   "stroke", "unconscious", "heavy bleeding", "suicide", "kill myself",
                   "end my life", "overdose"]
EMERGENCY_MSG = ("This may be an emergency. Please call **112** (India emergency number) or go to the "
                 "nearest hospital now. If you are feeling hopeless or thinking of harming yourself, "
                 "please call Tele-MANAS at **14416** or talk to someone you trust right away.")

st.set_page_config(page_title="NalamAI", page_icon="🩺")
st.title("🩺 NalamAI")
st.caption("Answers health questions only from trusted documents and shows the source. "
           "General information, not medical advice.")


@st.cache_resource(show_spinner="Loading knowledge base...")
def load_retriever():
    if not index_exists():
        build_index()  # first run: build the index from docs/
    return Retriever()


def get_api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        key = None
    return key or os.getenv("GEMINI_API_KEY") or st.sidebar.text_input("Gemini API key", type="password")


with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Passages to retrieve (k)", 1, 8, 4)
    min_score = st.slider("Minimum similarity", 0.0, 0.9, MIN_SCORE, 0.05)
    api_key = get_api_key()
    st.markdown("Sources: WHO fact sheets (CC BY-NC-SA 3.0 IGO). Non-commercial portfolio project.")

retriever = load_retriever()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a health question, e.g. What are the symptoms of diabetes?")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if any(term in question.lower() for term in EMERGENCY_TERMS):
            answer, hits = EMERGENCY_MSG, []
        else:
            hits = retriever.search(question, top_k)
            if not hits or hits[0]["score"] < min_score:
                answer = ("I couldn't find this in my documents. "
                          "Please ask a doctor or check an official health website.")
                hits = []
            elif not api_key:
                answer, hits = "Please enter your Gemini API key in the sidebar.", []
            else:
                try:
                    answer = ask_gemini(question, hits, api_key)
                except Exception as error:  # rate limit, wrong model name, no internet...
                    answer, hits = f"Sorry, the AI service returned an error: {error}", []
        st.markdown(answer)
        if hits:
            with st.expander("Sources used"):
                for i, h in enumerate(hits, start=1):
                    st.markdown(f"**[{i}] {h['source']}, page {h['page']}** (similarity {h['score']:.2f})")
                    st.write(h["text"][:600] + "...")
    st.session_state.messages.append({"role": "assistant", "content": answer})
