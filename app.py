"""
app.py  –  CLI entry point for Ticket Copilot.

Usage:
    python app.py

All heavy objects (embeddings, FAISS index, LLM) are loaded once on first
query and then reused.  Subsequent queries are fast.
"""

import json
import sys

# Trigger singleton construction for all heavy objects up-front so the user
# sees the "Loading …" messages at startup rather than mid-conversation.
print("=== Ticket Copilot ===")
print("Warming up models (first-time only, subsequent queries are fast) …\n")

from graph import app   # noqa: E402  — import triggers graph build
from rag import _get_embeddings, _get_store  # noqa: E402

# Pre-warm: load embeddings + FAISS now so the first query is not slow.
_get_embeddings()
_get_store()

print("\nReady. Type your question or 'exit' to quit.\n")
print("Example queries:")
print("  • show high priority tickets")
print("  • find ticket CS0626700")
print("  • summarize the resolution notes for the P2P ticket")
print("  • list closed tickets for Accenture")
print("  • what happened with the SSO issue?")
print("  • what is the most critical open ticket?")
print()


def run_query(query: str) -> str:
    result = app.invoke({"query": query})
    answer = result.get("answer", "")

    # Try to pretty-print if the model returned JSON
    try:
        parsed = json.loads(answer)
        return json.dumps(parsed, indent=2)
    except (json.JSONDecodeError, TypeError):
        return answer


def main():
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            sys.exit(0)

        if not query:
            continue
        if query.lower() in ("exit", "quit", "q"):
            print("Goodbye.")
            sys.exit(0)

        print("\nAssistant:")
        answer = run_query(query)
        print(answer)
        print()


if __name__ == "__main__":
    main()
