import os
import tempfile
import streamlit as st
from document_processor import process_pdf
from vector_store import add_documents, list_sources, clear_store
from rag_pipeline import stream_answer

st.set_page_config(page_title="PDF Knowledge Assistant", page_icon="📚", layout="wide")
st.title("Sam  AI Document Assistant")
st.caption("Upload PDFs and ask questions — powered by RAG + Gemini")

# --- Session state ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar: Upload & Manage ---
with st.sidebar:
    st.header(" Documents")

    uploaded_files = st.file_uploader(
        "Upload PDFs", type="pdf", accept_multiple_files=True
    )

    if st.button(" Process & Index", disabled=not uploaded_files):
        with st.spinner("Extracting, chunking, embedding..."):
            total = 0
            for uploaded in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = tmp.name
                try:
                    chunks = process_pdf(tmp_path, source_name=uploaded.name)
                    if not chunks:
                        st.warning(f"No text found in {uploaded.name}. It might be a scanned image PDF.")
                        continue
                    total += add_documents(chunks)
                finally:
                    os.unlink(tmp_path)

            if total > 0:
                st.success(f"Indexed {total} chunks from {len(uploaded_files)} file(s).")

    st.divider()
    st.subheader("Indexed files")
    sources = list_sources()
    if sources:
        for s in sources:
            st.write(f"• {s}")
    else:
        st.info("No documents indexed yet.")

    if st.button("Clear all documents"):
        clear_store()
        st.session_state.messages = []
        st.rerun()

# --- Main: Chat ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['file']}** (page {s['page']})")
                    st.caption(s["snippet"])

if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        history = [
            {"question": m["content"], "answer": st.session_state.messages[i + 1]["content"]}
            for i, m in enumerate(st.session_state.messages[:-1])
            if m["role"] == "user"
            and i + 1 < len(st.session_state.messages)
            and st.session_state.messages[i + 1]["role"] == "assistant"
        ]

        placeholder = st.empty()
        full_answer = ""
        final_sources = []

        for token, sources in stream_answer(prompt, history=history):
            if token:
                full_answer += token
                placeholder.markdown(full_answer + "▌")
            if sources is not None:
                final_sources = sources

        placeholder.markdown(full_answer)

        if final_sources:
            with st.expander("Sources"):
                for s in final_sources:
                    st.markdown(f"**{s['file']}** (page {s['page']})")
                    st.caption(s["snippet"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_answer,
        "sources": final_sources,
    })
