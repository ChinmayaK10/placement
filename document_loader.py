"""
document_loader.py - Utility helpers for loading placement documents into RAG.
Wraps LangChain loaders with error handling and metadata tagging.
"""

import os
from typing import List

try:
    from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False


def load_documents_from_dir(directory: str) -> List:
    """
    Load all PDFs and TXTs from the given directory.
    Tags each Document with source metadata.
    """
    if not RAG_AVAILABLE:
        print("[DocLoader] RAG dependencies not installed.")
        return []

    if not os.path.isdir(directory):
        print(f"[DocLoader] Directory not found: {directory}")
        return []

    documents = []
    for fname in os.listdir(directory):
        fpath = os.path.join(directory, fname)
        try:
            if fname.endswith(".pdf"):
                loader = PyPDFLoader(fpath)
                docs = loader.load()
            elif fname.endswith(".txt"):
                loader = TextLoader(fpath, encoding="utf-8")
                docs = loader.load()
            else:
                continue  # Skip unsupported file types

            # Tag source
            for doc in docs:
                doc.metadata["source_file"] = fname

            documents.extend(docs)
            print(f"[DocLoader] Loaded {len(docs)} pages from: {fname}")

        except Exception as e:
            print(f"[DocLoader] Error loading {fname}: {e}")

    return documents


def chunk_documents(documents: List, chunk_size: int = 800, chunk_overlap: int = 100) -> List:
    """
    Split documents into overlapping chunks for embedding.
    """
    if not RAG_AVAILABLE or not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    chunks = splitter.split_documents(documents)
    print(f"[DocLoader] Split into {len(chunks)} chunks.")
    return chunks
