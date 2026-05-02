"""
config.py  –  Central configuration for Ticket Copilot.
All paths are resolved absolutely so the project works regardless of the
current working directory.
"""

from pathlib import Path

# ── Project layout ────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).resolve().parent
DATA_DIR        = BASE_DIR          # tickets.json lives at project root
TICKETS_JSON    = (BASE_DIR / "tickets.json").resolve()
FAISS_INDEX_DIR = (BASE_DIR / "faiss_index").resolve()

# ── Models ────────────────────────────────────────────────────────────────────
# Chat/instruct model served by local Ollama.
# Change to any model you have pulled, e.g. "mistral", "phi3", "gemma2".
LLM_MODEL   = "llama3.2"

# Local sentence-transformer for embeddings (downloaded once from HuggingFace,
# then cached in ~/.cache/huggingface by default).
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K_RETRIEVAL = 4          # chunks returned by FAISS similarity search

# ── Ollama server ─────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
