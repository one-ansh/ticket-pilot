"""
rag.py  –  Semantic retrieval over the local FAISS index.

KEY DESIGN: both the embeddings model and the vector store are loaded ONCE
at module import time (module-level singletons).  Subsequent calls to
`retrieve()` reuse the already-loaded objects, eliminating the slow
per-query reload that was the main performance bottleneck.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from config import EMBED_MODEL, FAISS_INDEX_DIR, TOP_K_RETRIEVAL


# ── Singletons ─────────────────────────────────────────────────────────────────
# @lru_cache(maxsize=1) means the function body runs exactly once per process.

@lru_cache(maxsize=1)
def _get_embeddings() -> HuggingFaceEmbeddings:
    """Load the sentence-transformer embedding model exactly once."""
    print("[rag] Loading embedding model (one-time) ...")
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


@lru_cache(maxsize=1)
def _get_store() -> FAISS:
    """Load the FAISS index from disk exactly once."""
    if not FAISS_INDEX_DIR.exists():
        sys.exit(
            f"[rag] FAISS index not found at {FAISS_INDEX_DIR}. "
            "Run `python ingest.py` first."
        )
    print("[rag] Loading FAISS index (one-time) ...")
    return FAISS.load_local(
        str(FAISS_INDEX_DIR),
        _get_embeddings(),
        allow_dangerous_deserialization=True,
    )


# ── Public API ─────────────────────────────────────────────────────────────────

def retrieve(query: str, k: int = TOP_K_RETRIEVAL) -> str:
    """
    Run semantic similarity search and return a concatenated context string
    suitable for injection into the LLM prompt.
    """
    store = _get_store()
    results = store.similarity_search(query, k=k)

    if not results:
        return ""

    chunks: List[str] = []
    for doc in results:
        meta = doc.metadata
        header = (
            f"[{meta.get('number', '?')}] "
            f"{meta.get('subject', '')} | "
            f"{meta.get('priority', '')} | "
            f"{meta.get('state', '')}"
        )
        chunks.append(f"{header}\n{doc.page_content}")

    return "\n\n---\n\n".join(chunks)


def retrieve_for_advisory(query: str, k: int = 6) -> list[dict]:
    """
    Run semantic similarity search and return raw ticket metadata dicts
    so the caller can build a resolution-focused context.
    Returns up to k results, each as a dict with ticket fields plus page_content.
    """
    store = _get_store()
    results = store.similarity_search(query, k=k)

    if not results:
        return []

    hits = []
    for doc in results:
        entry = dict(doc.metadata)
        entry["_text"] = doc.page_content
        hits.append(entry)
    return hits
