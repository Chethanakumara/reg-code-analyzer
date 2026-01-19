# rag_pipeline.py (Lines 1–140)

from langchain_text_splitters import RecursiveCharacterTextSplitter  # pyright: ignore
from langchain_community.vectorstores import FAISS  # pyright: ignore
from langchain_huggingface import HuggingFaceEmbeddings  # pyright: ignore

from config import FAISS_DIR
from groq_llm import get_groq_llm


# -------------------------------------------------
# Load manually uploaded files from Streamlit
# -------------------------------------------------
def load_uploaded_files(uploaded_files):
    """
    Reads content from manually uploaded files (Streamlit file_uploader)
    """
    texts = []

    for file in uploaded_files:
        content = file.read().decode("utf-8", errors="ignore")
        texts.append(content)

    return texts


# -------------------------------------------------
# Create FAISS vector store from uploaded files
# -------------------------------------------------
def create_vector_store_from_files(uploaded_files):
    texts = load_uploaded_files(uploaded_files)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_text("\n".join(texts))

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_texts(chunks, embeddings)
    vectorstore.save_local(FAISS_DIR)

    return vectorstore


# -------------------------------------------------
# Query indexed code using RAG + Groq
# -------------------------------------------------
def query_codebase(question):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.load_local(
        FAISS_DIR,
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # ✅ Correct LangChain API (NO get_relevant_documents)
    docs = retriever.invoke(question)

    context = "\n\n".join([doc.page_content for doc in docs])

    client = get_groq_llm()

    prompt = f"""
You are a senior software engineer.
Analyze the code and answer clearly.
Mention possible bugs, logic issues, and improvements.

Context:
{context}

Question:
{question}
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return response.choices[0].message.content
