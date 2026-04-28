from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.tools import create_retriever_tool
from .config import get_embeddings
import os

FAISS_INDEX_PATH = "faiss_index"  

def ingest_documents(urls: list[str]):
    loader = WebBaseLoader(urls)
    docs = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    splits = text_splitter.split_documents(docs)
    
    embeddings = get_embeddings()
    
    
    if os.path.exists(FAISS_INDEX_PATH):
        vectorstore = FAISS.load_local(
            FAISS_INDEX_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )
        vectorstore.add_documents(splits)  # add new docs to existing index
    else:
        vectorstore = FAISS.from_documents(
            documents=splits,
            embedding=embeddings
        )
    
    # Save to disk
    vectorstore.save_local(FAISS_INDEX_PATH)
    
    return vectorstore


def load_vectorstore():
    """Load existing vectorstore from disk."""
    embeddings = get_embeddings()
    
    if not os.path.exists(FAISS_INDEX_PATH):
        raise FileNotFoundError("No FAISS index found. Run ingest_documents() first.")
    
    return FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )


def get_retriever_tool(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    
    retriever_tool = create_retriever_tool(
        retriever,
        "retrieve_documents",
        "Search and retrieve relevant documents from the knowledge base. Input must be a plain text search string, for example: 'what is an AI agent'. Use this when you need external information to answer the question."
    )
    
    return retriever_tool