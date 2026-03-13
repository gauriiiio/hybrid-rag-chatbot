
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

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        pdf_path = tmp_file.name

    st.success("PDF uploaded successfully")

    # ---------- Ingest PDF ----------
    with st.spinner("Processing document..."):
        chunks = load_and_chunk(pdf_path)
        vectorstore = build_vector_store(chunks)
        bm25, corpus = build_bm25(chunks)

    st.success("Document processed. You can now ask questions.")

    # ---------- User Query ----------
    query = st.text_input("Ask a question about the document")

    if query:
        docs = hybrid_search(
            query,
            vectorstore,
            bm25,
            corpus
        )

        context = "\n\n".join([d.page_content for d in docs])

        prompt = f"""
You are a helpful assistant answering questions about a PDF document.

Use the following context to answer the question accurately.

The context may include:
- normal document text
- extracted tables
- detected graphs/charts/images

If a graph or chart is referenced:
- use any relevant nearby text or captions from the document
- if only graph detection is available and exact values are not visible, clearly state that the document contains a graph/chart and describe only what can be inferred from the available context
- do not invent exact values unless they are explicitly present in the context

Context:
{context}

Question:
{query}
"""

        response = llm.invoke(prompt)

        st.subheader("Answer")
        st.write(response.content)