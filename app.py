# =========================
# app.py — Hybrid RAG Chatbot (Groq)
# =========================

import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# ---------- Load .env ----------
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found in .env")
    st.stop()

# ---------- LangChain Groq ----------
from langchain_groq import ChatGroq

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    groq_api_key=GROQ_API_KEY
)


# ---------- Local imports ----------
from ingest import load_and_chunk, build_vector_store
from retriever import build_bm25, hybrid_search

# ---------- Streamlit UI ----------
st.set_page_config(page_title="RAG Chatbot")
st.title("RAG Chatbot")
#st.caption("FAISS + BM25 + Groq (LLaMA 3)")

#st.success("Groq configured successfully ✅")

# ---------- Session State ----------
if "ready" not in st.session_state:
    st.session_state.ready = False
    st.session_state.vectorstore = None
    st.session_state.bm25 = None
    st.session_state.corpus = None

# ---------- File Upload ----------
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file and not st.session_state.ready:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        pdf_path = tmp.name

    with st.spinner("Processing document..."):
        chunks = load_and_chunk(pdf_path)
        vectorstore = build_vector_store(chunks)
        bm25, corpus = build_bm25(chunks)

    st.session_state.vectorstore = vectorstore
    st.session_state.bm25 = bm25
    st.session_state.corpus = corpus
    st.session_state.ready = True

    st.success(f"Document processed ({len(chunks)} chunks)")

# ---------- Chat ----------
if st.session_state.ready:
    st.divider()
    query = st.text_input("Ask a question about the document")

    if query:
        with st.spinner("Thinking..."):
            docs = hybrid_search(
                query=query,
                vectorstore=st.session_state.vectorstore,
                bm25=st.session_state.bm25,
                corpus=st.session_state.corpus,
                alpha=0.5,
                k=3
            )

            context = "\n\n".join([d.page_content for d in docs])

            prompt = f"""
You are a helpful assistant.
Answer ONLY using the context below.
If the answer is not present, say "I don't know".

Context:
{context}

Question:
{query}
"""

            response = llm.invoke(prompt)

        st.subheader("Answer")
        st.write(response.content)
