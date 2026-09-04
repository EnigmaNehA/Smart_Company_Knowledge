import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env", override=True)

st.set_page_config(page_title="Smart Company Knowledge Assistant", page_icon="🏢", layout="wide")


def load_groq_api_key():
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except FileNotFoundError:
        pass
    return os.getenv("GROQ_API_KEY")


st.markdown(
    """
    <style>
    :root {
        --bg: #0f172a;
        --panel: rgba(15, 23, 42, 0.82);
        --card: rgba(17, 24, 39, 0.9);
        --primary: #8b5cf6;
        --secondary: #c084fc;
        --text: #f8fafc;
        --muted: #cbd5e1;
        --input: rgba(148, 163, 184, 0.12);
        --border: rgba(168, 85, 247, 0.35);
    }
    .stApp { background: linear-gradient(120deg, #0b1020 0%, #1a1037 40%, #120c2d 100%); color: var(--text); }
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    .hero { border: 1px solid var(--border); background: linear-gradient(135deg, rgba(139, 92, 246, 0.25), rgba(192, 132, 252, 0.12)); border-radius: 20px; padding: 2rem 1.5rem; box-shadow: 0 10px 30px rgba(76, 29, 149, 0.35); margin-bottom: 1.5rem; }
    h1 { color: #f5f3ff !important; letter-spacing: 0.03em; }
    .subheader, .stSubheader { color: #e9d5ff !important; }
    .stTextInput > div > div > input, .stTextArea > div > div > textarea { background: var(--input); border: 1px solid var(--border); color: var(--text); border-radius: 12px; }
    .stButton > button { background: linear-gradient(90deg, var(--primary), var(--secondary)); color: white; border: none; border-radius: 12px; font-weight: 700; padding: 0.7rem 1.2rem; box-shadow: 0 8px 25px rgba(139, 92, 246, 0.35); }
    .stButton > button:hover { filter: brightness(1.08); }
    .card { background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(168, 85, 247, 0.32); border-radius: 18px; padding: 1rem 1.1rem; margin-top: 1rem; }
    .footer { margin-top: 2rem; padding-top: 1rem; border-top: 1px solid rgba(196, 181, 253, 0.4); text-align: center; color: #ddd6fe; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_vectorstore():
    pdf_path = ROOT_DIR / "company_docs" / "Company_handbook.pdf"
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    loader = PyPDFLoader(str(pdf_path))
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)

    embedding = HuggingFaceBgeEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    return FAISS.from_documents(chunks, embedding)


@st.cache_resource
def get_llm():
    groq_api_key = load_groq_api_key()
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY is missing. Add it to your local .env or in Streamlit Cloud secrets.")

    return ChatGroq(
        groq_api_key=groq_api_key,
        model_name="openai/gpt-oss-20b",
        temperature=0.7,
    )


def ask_question(question: str):
    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    vectorstore = load_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    relevant_docs = retriever.invoke(question)

    context = "\n\n".join(doc.page_content for doc in relevant_docs)
    sources = []
    for doc in relevant_docs:
        page = int(doc.metadata.get("page", 0)) + 1
        source = doc.metadata.get("source", "Company_handbook.pdf")
        sources.append(f"{Path(source).name} | Page {page}")
    sources = list(dict.fromkeys(sources))

    prompt = f"""
You are a Smart Company Knowledge Assistant.

Rules:
1. Use only the provided context below.
2. If information is missing, say: "Information not found in company documents."
3. Do not invent facts.
4. Keep the answer concise, professional, and clear.

Context:
{context}

Question:
{question}

Answer:
"""

    response = get_llm().invoke(prompt)
    return response.content, sources


st.markdown(
    """
    <div class="hero">
        <h1>Smart Company Knowledge Assistant</h1>
        <p>Ask about policies, procedures, benefits, or company information from the handbook and get grounded answers instantly.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.form("question_form"):
    question = st.text_input("Your question", placeholder="For example: How many casual leaves are allowed per year?")
    submitted = st.form_submit_button("Ask the assistant")

if submitted:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        try:
            with st.spinner("Searching the company handbook..."):
                answer, sources = ask_question(question)
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader("Answer")
            st.write(answer)
            st.markdown('</div>', unsafe_allow_html=True)
            if sources:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.subheader("Sources")
                for source in sources:
                    st.write(f"- {source}")
                st.markdown('</div>', unsafe_allow_html=True)
        except Exception as exc:
            st.error(f"Unable to answer the question: {exc}")

st.markdown('<div class="footer">Made by Neha Nayak 💜</div>', unsafe_allow_html=True)
