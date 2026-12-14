# AI Document Assistant (RAG Chatbot)

An AI-powered document assistant that lets users upload PDF files and ask questions in natural language. Built with **Python, Streamlit, LangChain, ChromaDB, and Google Gemini**, the app uses **Retrieval-Augmented Generation (RAG)** to answer questions strictly from the uploaded documents and provides source citations for every answer.

---

## Features

- **Multi-PDF Upload & Indexing** — Upload one or multiple PDFs and process them in a single click.
- **Semantic Search** — Uses vector embeddings in ChromaDB to find relevant passages by meaning, not just keywords.
- **Grounded Answers** — Answers strictly from the uploaded documents to minimize hallucinations.
- **Streaming Responses** — Displays answers token-by-token for a fast, responsive user experience.
- **Source Citations** — Shows the exact file name, page number, and text snippet used to generate the answer.
- **Multi-Turn Chat** — Maintains conversation history for natural follow-up questions.
- **Persistent Vector Store** — Saves embeddings locally to disk so documents don't need re-indexing on restart.
- **Document Management** — View indexed files or clear the knowledge base with one click.

