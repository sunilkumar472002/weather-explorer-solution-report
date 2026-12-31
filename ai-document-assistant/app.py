import os
from typing import List, Dict

import numpy as np
import streamlit as st
from openai import OpenAI
from pypdf import PdfReader


st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📚",
    layout="wide",
)

st.markdown(
    """
    <style>
      .main {background: #f7f9fc;}
      .block-container {max-width: 1120px; padding-top: 2rem;}
      .hero {padding: 1.6rem 1.8rem; border-radius: 18px;
             background: linear-gradient(120deg,#101d3a,#2457a6); color: white;
             margin-bottom: 1.2rem;}
      .hero h1 {color:white; margin:0 0 .3rem 0;}
      .hero p {color:#dce8ff; margin:0;}
      .small-muted {color:#64748b; font-size:.9rem;}
      .source {background:white; border:1px solid #e2e8f0; padding:.8rem;
               border-radius:10px; margin:.4rem 0;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero"><h1>AI Document Assistant</h1>'
    '<p>Ask questions across your PDFs using retrieval-augmented generation (RAG).</p></div>',
    unsafe_allow_html=True,
)


def get_api_key() -> str:
    try:
        return st.secrets.get("OPENAI_API_KEY", "")
    except Exception:
        return os.getenv("OPENAI_API_KEY", "")


def extract_pages(files) -> List[Dict]:
    pages = []
    for uploaded in files:
        try:
            reader = PdfReader(uploaded)
            for page_no, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append({
                        "filename": uploaded.name,
                        "page": page_no,
                        "text": text,
                    })
        except Exception as exc:
            st.warning(f"Could not read {uploaded.name}: {exc}")
    return pages


def chunk_pages(pages: List[Dict], chunk_size: int = 1100, overlap: int = 180):
    chunks = []
    for item in pages:
        text = item["text"]
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                chunks.append({
                    "filename": item["filename"],
                    "page": item["page"],
                    "text": piece,
                })
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks


def embed_texts(client: OpenAI, texts: List[str]) -> np.ndarray:
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    vectors = [item.embedding for item in response.data]
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def retrieve(client: OpenAI, question: str, chunks: List[Dict], matrix: np.ndarray, top_k: int):
    query_matrix = embed_texts(client, [question])
    scores = matrix @ query_matrix[0]
    best = np.argsort(scores)[::-1][:top_k]
    return [(chunks[int(i)], float(scores[int(i)])) for i in best]


def answer_question(client: OpenAI, question: str, matches):
    context = "\n\n".join(
        f"[Source: {item['filename']}, page {item['page']}]\n{item['text']}"
        for item, _ in matches
    )
    instructions = (
        "Answer the user's question using only the supplied document context. "
        "If the context does not contain the answer, say that the documents do not "
        "provide enough information. Cite supporting sources using [filename, page N]. "
        "Do not invent facts."
    )
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.2,
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": f"DOCUMENT CONTEXT:\n{context}\n\nQUESTION: {question}"},
        ],
    )
    return response.choices[0].message.content or "No answer was returned."


with st.sidebar:
    st.header("Workspace")
    st.caption("Upload PDF files to create a temporary searchable knowledge base.")
    top_k = st.slider("Retrieved passages", min_value=2, max_value=8, value=4)
    st.divider()
    st.caption("Demo note: document text and embeddings remain in this app session.")

api_key = get_api_key()
if not api_key:
    st.info("Add OPENAI_API_KEY in Streamlit Secrets or as an environment variable to enable AI answers.")
    st.code('OPENAI_API_KEY = "your-openai-api-key"', language="toml")

uploaded_files = st.file_uploader(
    "Upload one or more PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_files:
    if not api_key:
        st.stop()

    if st.button("Process documents", type="primary", use_container_width=True):
        with st.spinner("Extracting text and building the searchable index..."):
            client = OpenAI(api_key=api_key)
            pages = extract_pages(uploaded_files)
            chunks = chunk_pages(pages)
            if not chunks:
                st.error("No readable text was found. Scanned PDFs need OCR before indexing.")
            else:
                texts = [item["text"] for item in chunks]
                matrix = embed_texts(client, texts)
                st.session_state["rag_chunks"] = chunks
                st.session_state["rag_matrix"] = matrix
                st.session_state["rag_file_names"] = [f.name for f in uploaded_files]
                st.success(f"Indexed {len(chunks)} passages from {len(uploaded_files)} PDF file(s).")

if "rag_chunks" in st.session_state:
    st.divider()
    st.subheader("Ask your documents")
    question = st.text_input(
        "Your question",
        placeholder="Example: What are the key project risks mentioned in these documents?",
    )
    if st.button("Ask AI", type="primary", disabled=not bool(question.strip())):
        with st.spinner("Retrieving relevant passages and generating an answer..."):
            client = OpenAI(api_key=api_key)
            matches = retrieve(
                client,
                question.strip(),
                st.session_state["rag_chunks"],
                st.session_state["rag_matrix"],
                top_k,
            )
            answer = answer_question(client, question.strip(), matches)
            st.session_state["last_answer"] = answer
            st.session_state["last_matches"] = matches

    if st.session_state.get("last_answer"):
        st.markdown("### Generated answer")
        st.write(st.session_state["last_answer"])
        st.markdown("### Retrieved evidence")
        for item, score in st.session_state.get("last_matches", []):
            st.markdown(
                f'<div class="source"><b>{item["filename"]}</b> · Page {item["page"]}'
                f'<br><span class="small-muted">Similarity: {score:.3f}</span>'
                f'<p>{item["text"][:700]}{"..." if len(item["text"]) > 700 else ""}</p></div>',
                unsafe_allow_html=True,
            )
else:
    st.markdown("### How it works")
    st.write("1. Upload PDF documents.")
    st.write("2. Extract text and split it into overlapping passages.")
    st.write("3. Create vector embeddings and retrieve the most relevant passages.")
    st.write("4. Generate an answer grounded in the retrieved passages, with source references.")

st.caption("Built as a portfolio demonstration of Python, FastAPI-style backend concepts, embeddings, retrieval, and LLM integration.")
