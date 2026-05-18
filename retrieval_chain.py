"""
retrieval_chain.py - LangChain retrieval chain for placement roadmap RAG.

Only invoked during final_analysis when:
  - vector store is loaded
  - target_role is known
  - RAG deps are installed

NOT involved in profile collection flow at all.
"""

try:
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnablePassthrough
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False

from vector_store import _vector_store, retrieve_roadmap_context


def get_rag_context_for_analysis(target_role: str, weak_skills: list[str]) -> str:
    """
    High-level helper: retrieve relevant roadmap chunks for the final analysis.
    Returns an empty string if RAG is not available or no docs are indexed.

    Usage in graph.py node_final_analysis:
        rag_context = get_rag_context_for_analysis(profile.target_role, weak_skills)
        analysis = generate_final_analysis(..., rag_context=rag_context)
    """
    if not RAG_AVAILABLE:
        return ""

    try:
        return retrieve_roadmap_context(
            target_role=target_role or "software engineering",
            weak_skills=weak_skills,
            k=4,
        )
    except Exception as e:
        print(f"[RAG Chain] Error retrieving context: {e}")
        return ""
