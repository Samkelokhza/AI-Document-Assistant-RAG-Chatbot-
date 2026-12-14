import os
from dotenv import load_dotenv

load_dotenv()

# Gemini API Settings
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

# Models
LLM_MODEL = "gemini-3.8-flash"  
EMBEDDING_MODEL = "models/gemini-embedding-001"

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "pdf_docs"
TOP_K = 3
