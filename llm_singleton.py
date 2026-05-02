"""
llm_singleton.py  –  Single source of truth for the local LLM instance.

CRITICAL FOR PERFORMANCE:
Ollama loads model weights into memory on first inference.  If ChatOllama is
instantiated inside every node call, the model is NOT guaranteed to stay warm
between calls.  By keeping one module-level instance returned via get_llm(),
we ensure weights are loaded once per process and every subsequent call is
fast (tokens/sec, not minutes).

Usage:
    from llm_singleton import get_llm
    llm = get_llm()
    response = llm.invoke(messages)
"""

from __future__ import annotations

from functools import lru_cache

from langchain_ollama import ChatOllama

from config import LLM_MODEL, OLLAMA_BASE_URL


@lru_cache(maxsize=1)
def get_llm() -> ChatOllama:
    """
    Return the singleton ChatOllama instance.
    lru_cache(maxsize=1) guarantees this function body runs exactly once
    regardless of how many modules call get_llm().
    """
    print(f"[llm] Initializing ChatOllama with model='{LLM_MODEL}' (one-time) ...")
    return ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.1,       # low temperature → consistent, factual answers
        num_predict=1024,      # max tokens in response
    )
