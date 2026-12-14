from typing import List
from openai import OpenAI
from langchain_core.documents import Document
from vector_store import search
from config import GEMINI_API_KEY, OPENAI_BASE_URL, LLM_MODEL, TOP_K

client = OpenAI(
    api_key=GEMINI_API_KEY,
    base_url=OPENAI_BASE_URL,
)

SYSTEM_PROMPT = """You are a helpful assistant that answers questions \
strictly based on the provided document excerpts.

Rules:
1. Answer ONLY using information from the context below.
2. If the answer is not in the context, say "I couldn't find that in the \
uploaded documents."
3. Cite the source file name when you use information from it.
4. Be concise but complete."""


def build_context(docs: List[Document]) -> str:
    """Format retrieved chunks with source attribution."""
    parts = []
    for i, doc in enumerate(docs, 1):
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(f"[Excerpt {i} | {src} | page {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def stream_answer(question: str, history: list = None):
    """Yield answer tokens as they arrive, then yield final sources."""
    docs = search(question, k=TOP_K)

    if not docs:
        yield "No documents have been uploaded yet. Please upload a PDF first.", []
        return

    context = build_context(docs)
    user_prompt = f"""Context from uploaded documents:

{context}

Question: {question}

Answer using only the context above."""

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        for turn in history[-4:]:
            messages.append({"role": "user", "content": turn["question"]})
            messages.append({"role": "assistant", "content": turn["answer"]})
    messages.append({"role": "user", "content": user_prompt})

    stream = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0.1,
        max_tokens=500,
        stream=True,
    )

    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta, None

    sources = [
        {
            "file": d.metadata.get("source"),
            "page": d.metadata.get("page"),
            "snippet": d.page_content[:200] + "...",
        }
        for d in docs
    ]
    yield None, sources
