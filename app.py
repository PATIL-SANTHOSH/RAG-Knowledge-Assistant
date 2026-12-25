import streamlit as st
from src.pdf_loader import load_and_chunk_pdfs
from src.rag_engine import RAGEngine

st.set_page_config(page_title="RAG Knowledge Assistant", page_icon="📚", layout="wide")
st.title("📚 Multi-Document RAG Knowledge Assistant")
st.caption("Upload PDFs and ask questions—answers are grounded in your documents with source citations.")

# Initialize session state so the FAISS index and chat history persist across reruns
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar for PDF uploads and indexing
with st.sidebar:
    st.header("1. Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Process Documents", type="primary", disabled=not uploaded_files):
        with st.spinner("Extracting text, generating embeddings, and building FAISS index..."):
            chunks = load_and_chunk_pdfs(uploaded_files)
            if not chunks:
                st.error("No readable text found in the uploaded PDFs.")
            else:
                rag = RAGEngine()
                rag.build_index(chunks)
                st.session_state.rag_engine = rag
                st.session_state.messages = []
                st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} file(s)!")

    if st.session_state.rag_engine is not None:
        st.divider()
        if st.button("Clear Chat"):
            st.session_state.messages = []
            st.rerun()

# Display existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("View Retrieved Sources"):
                for i, src in enumerate(msg["sources"], start=1):
                    st.markdown(f"**{i}. {src['source']} — Page {src['page']}**")
                    st.caption(src["text"])

# Chat input box
if prompt := st.chat_input("Ask a question about your uploaded documents..."):
    if st.session_state.rag_engine is None:
        st.warning("Please upload and process at least one PDF in the sidebar first.")
    else:
        # Show user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate and show AI response
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer..."):
                answer, sources = st.session_state.rag_engine.answer_question(prompt)
                st.markdown(answer)
                with st.expander("View Retrieved Sources"):
                    for i, src in enumerate(sources, start=1):
                        st.markdown(f"**{i}. {src['source']} — Page {src['page']}**")
                        st.caption(src["text"])

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )