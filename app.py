import os
import streamlit as st
from utils import load_embedding_model, load_knowledge_base, build_faiss_index, retrieve_similar_docs
import ollama  # 🟢 New import

# --- Page Config ---
st.set_page_config(page_title="TeleNet AI Support", page_icon="📡", layout="centered")

# --- Custom CSS ---
st.markdown("""
<style>
    .chat-container {background-color: #f7f9fc; padding: 1rem; border-radius: 1rem; margin-bottom: 1rem;}
    .user-bubble {background-color: #DCF8C6; padding: 10px 15px; border-radius: 15px; margin-bottom: 5px;
                  text-align: right; max-width: 75%; margin-left: auto; box-shadow: 0px 1px 2px rgba(0,0,0,0.1);}
    .bot-bubble {background-color: #E4E6EB; padding: 10px 15px; border-radius: 15px; margin-bottom: 5px;
                 text-align: left; max-width: 75%; margin-right: auto; box-shadow: 0px 1px 2px rgba(0,0,0,0.1);}
    .header {text-align: center; margin-bottom: 2rem;}
    .header h1 {color: #1E88E5;}
    .header img {width: 60px; margin-bottom: 10px;}
</style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown("""
<div class="header">
    <img src="https://cdn-icons-png.flaticon.com/512/1041/1041916.png" alt="TeleNet AI Logo">
    <h1>TeleNet AI Support Assistant</h1>
    <p>📡 Always here to help — powered by Llama 3 (via Ollama) and FAISS RAG</p>
</div>
""", unsafe_allow_html=True)

# --- Load Embedding Model and Data ---
@st.cache_resource
def setup():
    model = load_embedding_model()
    docs = load_knowledge_base()
    index, _ = build_faiss_index(docs, model)
    return model, docs, index

model, docs, index = setup()

# --- Initialize Chat History ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- Input Section ---
st.subheader("💬 Chat with TeleNet AI")
query = st.text_input("Type your question below:", placeholder="e.g. How do I check my data balance?")

if st.button("Ask"):
    if query.strip():
        with st.spinner("Thinking..."):
            similar_docs = retrieve_similar_docs(query, docs, index, model)
            context = "\n\n".join(similar_docs)


            # --- RAG Prompt ---
            prompt = f"""
You are TeleNet AI, a professional telecom support assistant.
Use the given context to answer accurately and include a proactive suggestion.

Context:
{context}

User question: {query}

Format:
Answer: ...
Proactive Suggestion: ...
"""

            # --- 🔄 Ollama Local Llama 3 Response ---
            response = ollama.chat(
                model="llama3",
                messages=[{"role": "user", "content": prompt}]
            )

            answer = response["message"]["content"]

            # --- Save chat ---
            st.session_state.chat_history.append({"user": query, "bot": answer})
    else:
        st.warning("Please type something first.")

# --- Display Chat History ---
if st.session_state.chat_history:
    st.markdown("### 🗂 Chat History")
    for chat in st.session_state.chat_history[-5:]:
        st.markdown(f"<div class='user-bubble'>🧑‍💻 {chat['user']}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='bot-bubble'>🤖 {chat['bot']}</div>", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

# --- Clear Chat ---
if st.button("🧹 Clear Chat History"):
    st.session_state.chat_history = []
    st.success("Chat cleared successfully!")
