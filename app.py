# app.py (Lines 1–100)

import streamlit as st
import os

from rag_pipeline import (
    create_vector_store_from_files,
    query_codebase
)

st.set_page_config(
    page_title="RAG Code Analyzer",
    layout="wide"
)

st.title("🧠 RAG-Based Code Analyzer (Groq)")


# -------------------------------------------------
# File uploader (MANUAL FILE SELECTION)
# -------------------------------------------------
uploaded_files = st.file_uploader(
    "📂 Upload code files",
    type=["py", "js", "java", "cpp"],
    accept_multiple_files=True
)


# -------------------------------------------------
# Index uploaded files
# -------------------------------------------------
if st.button("📦 Index Selected Files"):
    if not uploaded_files:
        st.error("Please upload at least one file.")
    else:
        with st.spinner("Indexing uploaded files..."):
            create_vector_store_from_files(uploaded_files)
        st.success("Files indexed successfully!")


# -------------------------------------------------
# Ask question
# -------------------------------------------------
question = st.text_area("Ask a question about the code:")


# -------------------------------------------------
# Analyze
# -------------------------------------------------
if st.button("Analyze"):
    if not os.path.exists("faiss_index"):
        st.error("Please index files first.")
    elif not question.strip():
        st.error("Please enter a question.")
    else:
        with st.spinner("Analyzing..."):
            answer = query_codebase(question)

        st.markdown("### ✅ Answer")
        st.write(answer)
