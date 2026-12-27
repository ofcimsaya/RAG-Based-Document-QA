"""Streamlit interface for Chat With Your Documents."""

import streamlit as st
from dotenv import load_dotenv

from document_processor import extract_text
from rag_pipeline import RAGPipeline

load_dotenv()

st.set_page_config(page_title="Document Q&A | RAG", page_icon="📚", layout="wide")
st.title("📚 Chat With Your Documents")
st.write(
    "Upload PDF or TXT files, build a searchable knowledge base, "
    "and ask questions grounded in your documents."
)

if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = None

uploaded_files = st.file_uploader(
    "Upload your documents",
    type=["pdf", "txt"],
    accept_multiple_files=True,
)

if st.button("Build knowledge base", type="primary", disabled=not uploaded_files):
    documents = []
    with st.spinner("Reading documents and creating embeddings..."):
        try:
            for uploaded_file in uploaded_files:
                text = extract_text(uploaded_file)
                if text.strip():
                    documents.append((uploaded_file.name, text))

            if not documents:
                st.error("No readable text found. Check that your files contain selectable text.")
            else:
                pipeline = RAGPipeline()
                chunk_count = pipeline.build_knowledge_base(documents)
                st.session_state.rag_pipeline = pipeline
                st.success(
                    f"Knowledge base ready: {len(documents)} document(s), "
                    f"{chunk_count} text chunk(s)."
                )
        except Exception as error:
            st.error(f"Could not build the knowledge base: {error}")

st.divider()
st.subheader("Ask a question")

question = st.text_input(
    "Your question",
    placeholder="Example: What are the main topics discussed in the document?",
)

if st.button("Get answer", disabled=not question.strip()):
    pipeline = st.session_state.rag_pipeline
    if pipeline is None:
        st.warning("Upload documents and build the knowledge base first.")
    else:
        with st.spinner("Searching documents and generating an answer..."):
            try:
                answer, sources = pipeline.answer(question)
                st.markdown("### Answer")
                st.write(answer)

                with st.expander("Retrieved document passages"):
                    for number, source in enumerate(sources, start=1):
                        st.markdown(
                            f"**{number}. {source['source']}** "
                            f"(similarity: {source['score']:.3f})"
                        )
                        st.write(source["text"])
                        st.divider()
            except Exception as error:
                st.error(f"Could not answer the question: {error}")

st.caption(
    "Educational RAG prototype. Answers are generated from retrieved passages; "
    "always verify important information against the original documents."
)
