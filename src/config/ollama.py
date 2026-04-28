from langchain_ollama import ChatOllama, OllamaEmbeddings
from .settings import OLLAMA_BASE_URL, OLLAMA_LLM_MODEL, OLLAMA_EMBED_MODEL

def get_llm(model_name: str = None, temperature: float = 0):
    return ChatOllama(
        model=model_name or OLLAMA_LLM_MODEL,
        temperature=temperature,
        base_url=OLLAMA_BASE_URL
    )

def get_embeddings():
    return OllamaEmbeddings(
        model=OLLAMA_EMBED_MODEL,
        base_url=OLLAMA_BASE_URL
    )