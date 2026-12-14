# AI Document Assistant (RAG Chatbot)

An AI-powered document assistant that lets users upload PDF files and ask questions in natural language. Built with **Python, Streamlit, LangChain, ChromaDB, and Google Gemini**, the application uses **Retrieval-Augmented Generation (RAG)** to answer strictly from uploaded documents and provides source citations for every response.

---

## Features

- **Multi-PDF Upload & Indexing** — Upload one or multiple PDFs and process them in one click.
- **Semantic Search** — Finds relevant passages by meaning using vector embeddings.
- **Grounded Answers** — Responds strictly from uploaded documents to minimize hallucinations.
- **Streaming Responses** — Displays answers token-by-token for a fast, responsive experience.
- **Source Citations** — Shows the exact file, page, and snippet used to answer.
- **Multi-Turn Chat** — Remembers recent conversation history for follow-ups.
- **Persistent Vector Store** — Saves embeddings locally; no re-indexing on restart.
- **Document Management** — View indexed files or clear the knowledge base.

## Technologies

Python
Streamlit
LangChain
ChromaDB
Google Gemini
OpenAI Python SDK
PyPDF
python-dotenv
tiktoken
