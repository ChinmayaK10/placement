"""
vector_store.py - Optional RAG vector store for placement roadmap documents.

Only used during final_analysis to retrieve role-specific roadmap content.
NOT used during profile collection — backend handles field collection flow.

Setup:
  1. Uncomment RAG deps in requirements.txt
  2. pip install -r requirements.txt
  3. Place PDF/TXT placement roadmap docs in docs/placement_docs/
  4. Call build_vector_store() once to index them
  5. Call retrieve_roadmap_context(target_role, weak_skills) during final analysis
"""

import os

# ── Optional import guard ─────────────────────────────────────────────────────
try:
    from langchain_community.vectorstores import FAISS
    from langchain_community.document_loaders import PyPDFLoader, TextLoader
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    print("[RAG] langchain-community / faiss-cpu not installed. RAG is disabled.")

DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "docs", "placement_docs")
INDEX_PATH = os.path.join(os.path.dirname(__file__), "..", "docs", "faiss_index")

_vector_store = None  # Singleton


def build_vector_store() -> bool:
    """
    Load all PDFs and TXTs from DOCS_DIR, chunk them, embed with
    HuggingFace MiniLM (free, local), and save FAISS index to INDEX_PATH.
    Returns True if successful.
    """
    global _vector_store

    if not RAG_AVAILABLE:
        print("[RAG] Dependencies not available. Skipping vector store build.")
        return False

    if not os.path.isdir(DOCS_DIR):
        print(f"[RAG] Docs directory not found: {DOCS_DIR}")
        return False

    documents = []
    for fname in os.listdir(DOCS_DIR):
        fpath = os.path.join(DOCS_DIR, fname)
        try:
            if fname.endswith(".pdf"):
                loader = PyPDFLoader(fpath)
            elif fname.endswith(".txt"):
                loader = TextLoader(fpath)
            else:
                continue
            documents.extend(loader.load())
            print(f"[RAG] Loaded: {fname}")
        except Exception as e:
            print(f"[RAG] Failed to load {fname}: {e}")

    if not documents:
        print("[RAG] No documents found to index.")
        return False

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    _vector_store = FAISS.from_documents(chunks, embeddings)
    _vector_store.save_local(INDEX_PATH)

    print(f"[RAG] Vector store built with {len(chunks)} chunks. Saved to {INDEX_PATH}")
    return True


def load_vector_store() -> bool:
    """Load an existing FAISS index from disk."""
    global _vector_store

    if not RAG_AVAILABLE:
        return False

    if not os.path.isdir(INDEX_PATH):
        print("[RAG] No existing index found. Run build_vector_store() first.")
        return False

    try:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        _vector_store = FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
        print("[RAG] Vector store loaded from disk.")
        return True
    except Exception as e:
        print(f"[RAG] Failed to load index: {e}")
        return False


def retrieve_roadmap_context(target_role: str, weak_skills: list[str], k: int = 4) -> str:
    """
    Retrieve the most relevant roadmap/FAQ chunks for the given role and weak skills.
    Returns a formatted string to inject into the final analysis prompt.
    Called ONLY during final_analysis — never during profile collection.
    """
    global _vector_store

    if not RAG_AVAILABLE or _vector_store is None:
        return ""

    query = f"Placement roadmap for {target_role}. Weak areas: {', '.join(weak_skills)}"

    try:
        docs = _vector_store.similarity_search(query, k=k)
        if not docs:
            return ""
        chunks = "\n\n---\n\n".join(d.page_content for d in docs)
        return f"[Roadmap Reference]\n{chunks}"
    except Exception as e:
        print(f"[RAG] Retrieval error: {e}")
        return ""
