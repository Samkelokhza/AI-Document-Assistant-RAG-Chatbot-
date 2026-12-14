from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config import CHUNK_SIZE, CHUNK_OVERLAP


def load_pdf(file_path: str) -> List[Document]:
    """Extract text from a PDF with page metadata."""
    loader = PyPDFLoader(file_path)
    return loader.load()


def chunk_documents(docs: List[Document]) -> List[Document]:
    """Split documents into overlapping chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def process_pdf(file_path: str, source_name: str) -> List[Document]:
    """Full pipeline: extract -> chunk -> tag with source."""
    docs = load_pdf(file_path)
    # Filter out empty pages
    docs = [d for d in docs if d.page_content and d.page_content.strip()]
    chunks = chunk_documents(docs)
    for chunk in chunks:
        chunk.metadata["source"] = source_name
    return chunks
