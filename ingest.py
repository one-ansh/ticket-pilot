"""
ingest.py  –  Build (or rebuild) the local FAISS vector index.

Run once before starting the app, and again whenever tickets.json changes:
    python ingest.py
"""

import json
import sys

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from config import EMBED_MODEL, FAISS_INDEX_DIR, TICKETS_JSON
from utils import normalize_ticket, ticket_to_text


def load_tickets() -> list[dict]:
    if not TICKETS_JSON.exists():
        sys.exit(f"[ingest] tickets.json not found at {TICKETS_JSON}. "
                 "Ensure tickets.json exists in the project root or run excel_to_json.py.")
    with open(TICKETS_JSON, encoding="utf-8") as f:
        return json.load(f)


def build_index() -> None:
    print(f"[ingest] Loading tickets from {TICKETS_JSON} ...")
    raw_tickets = load_tickets()

    docs = []
    for raw in raw_tickets:
        t = normalize_ticket(raw)
        text = ticket_to_text(t)
        if not text.strip():
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "number":           t["number"],
                    "subject":          t["subject"],
                    "partner_name":     t["partner_name"],
                    "state":            t["state"],
                    "priority":         t["priority"],
                    "assigned_to":      t["assigned_to"],
                    "assignment_group": t["assignment_group"],
                },
            )
        )

    print(f"[ingest] Embedding {len(docs)} tickets with '{EMBED_MODEL}' ...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    store = FAISS.from_documents(docs, embeddings)

    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    store.save_local(str(FAISS_INDEX_DIR))
    print(f"[ingest] DONE! FAISS index saved -> {FAISS_INDEX_DIR}")


if __name__ == "__main__":
    build_index()
