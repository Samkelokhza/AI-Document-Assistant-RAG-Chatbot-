from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from typing import List
from config import (
    GEMINI_API_KEY, EMBEDDING_MODEL, CHROMA_DIR, COLLECTION_NAME
)


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GEMINI_API_KEY,
    )


def get_vectorstore() -> Chroma:
    """Open or create the persistent Chroma collection."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )


def add_documents(chunks: List[Document]) -> int:
    """Add chunks to the vector store. Returns count added."""
    if not chunks:
        return 0

    store = get_vectorstore()
    ids = [
        f"{c.metadata['source']}_p{c.metadata.get('page', 0)}_{i}"
        for i, c in enumerate(chunks)
    ]
    store.add_documents(documents=chunks, ids=ids)
    return len(chunks)


def search(query: str, k: int = 3) -> List[Document]:
    """Semantic search over stored chunks."""
    store = get_vectorstore()
    return store.similarity_search(query, k=k)


def list_sources() -> List[str]:
    """Unique source documents currently in the store."""
    store = get_vectorstore()
    results = store.get(include=["metadatas"])
    metadatas = results.get("metadatas") or []
    sources = {m.get("source", "unknown") for m in metadatas if m}
    return sorted(sources)


def clear_store() -> None:
    """Delete entire collection (for the Reset button)."""
    store = get_vectorstore()
    store.delete_collection()
