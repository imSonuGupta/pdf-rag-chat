import hashlib
import streamlit as st
from chunker import pdf_to_chunks
from vectorstore import build_vectorstore
from rag import answer_question, rewrite_question

st.title("Ask your PDFs (RAG)")

uploaded_files = st.file_uploader(
    "Upload one or more PDFs", type="pdf", accept_multiple_files=True
)

if uploaded_files:
    # One ID for the whole set of files
    combined = hashlib.md5()
    for f in uploaded_files:
        combined.update(f.getvalue())
    file_id = combined.hexdigest()

    # Rebuild the index and reset chat only when the set of files changes
    if st.session_state.get("file_id") != file_id:
        with st.spinner("Reading and indexing your PDFs..."):
            all_chunks = []
            for f in uploaded_files:
                all_chunks.extend(pdf_to_chunks(f, f.name))
            if not all_chunks:
                st.error(
                    "No readable text found. These PDFs may be scanned images. "
                    "Please upload a text-based PDF."
                )
                st.stop()
            st.session_state.db = build_vectorstore(
                all_chunks, collection=f"pdf_{file_id}", persist_dir=None
            )
            st.session_state.file_id = file_id
            st.session_state.n_chunks = len(all_chunks)
            st.session_state.messages = []

    st.success(
        f"Indexed {st.session_state.n_chunks} chunks from {len(uploaded_files)} PDF(s)"
    )

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.write(m["content"])
            if m.get("sources"):
                st.caption("Sources: " + ", ".join(m["sources"]))

    question = st.chat_input("Ask a question about your PDFs")

    if question:
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                standalone = rewrite_question(st.session_state.messages, question)
                answer, sources = answer_question(st.session_state.db, standalone)
            st.write(answer)
            st.caption("Sources: " + ", ".join(sources))

        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
