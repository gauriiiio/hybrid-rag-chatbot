

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

import camelot
import pdfplumber



def extract_tables(pdf_path: str):
    table_docs = []

    try:
        tables = camelot.read_pdf(pdf_path, pages="all")

        for i, table in enumerate(tables):
            df = table.df

            # Convert table dataframe into readable text
            table_text = df.to_string(index=False)

            table_docs.append(
                Document(
                    page_content=f"Table {i+1}:\n{table_text}",
                    metadata={
                        "source": pdf_path,
                        "type": "table"
                    }
                )
            )

    except Exception as e:
        print(f"Table extraction failed: {e}")

    return table_docs


def extract_graphs(pdf_path: str):
    graph_docs = []

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                images = page.images

                if images:
                    # Add one chunk per page containing images/graphs
                    graph_docs.append(
                        Document(
                            page_content=(
                                f"Graph/Image detected on page {page_num + 1}. "
                                f"This page contains {len(images)} visual element(s), which may include "
                                f"charts, graphs, plots, or other visual data representations. "
                                f"If the user asks about trends, comparisons, increases, decreases, "
                                f"or visual summaries, consider that this page may contain relevant graph information."
                            ),
                            metadata={
                                "source": pdf_path,
                                "type": "graph",
                                "page": page_num + 1
                            }
                        )
                    )

    except Exception as e:
        print(f"Graph extraction failed: {e}")

    return graph_docs



def load_and_chunk(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    text_chunks = splitter.split_documents(documents)

    
    table_docs = extract_tables(pdf_path)


    graph_docs = extract_graphs(pdf_path)

    
    all_chunks = text_chunks + table_docs + graph_docs

    return all_chunks



def build_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)

    return vectorstore