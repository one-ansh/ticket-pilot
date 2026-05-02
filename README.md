# Ticket Copilot — On-Prem Agentic RAG

A fully local, on-premise ticket assistant. No external API keys. No data leaves your machine.

---

## Architecture

```
User query
    ↓
app.py
    ↓
LangGraph router
    ├── tool node   → structured Python filter (priority / state / partner / ticket#)
    ├── rag node    → FAISS semantic search (work notes, comments, resolution)
    └── hybrid node → both
    ↓
answer node (prompt-gardened ChatOllama)
    ↓
Structured JSON response
```

---

## Quick Start

### 1 — Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2 — Pull and serve the local LLM

```bash
ollama pull llama3.2
ollama serve                        # keep this running in a separate terminal
```

### 3 — Prepare data

**Option A — use the bundled mock data (already ready):**
```bash
# data/tickets.json already exists — skip this step.
```

**Option B — convert your real Excel export:**
```bash
# Put your xlsx file at:  data/sn_customservice_case.xlsx
# Edit COLUMN_MAP in data/excel_to_json.py to match your column headers.
python data/excel_to_json.py
```

### 4 — Build the FAISS index

```bash
python ingest.py
```

This creates `faiss_index/` in the project root. Re-run whenever `tickets.json` changes.

### 5 — Run the assistant

```bash
python app.py
```

All models load **once** at startup. Subsequent queries are fast.

---

## Example Queries

| Type       | Query |
|------------|-------|
| Structured | `show high priority tickets` |
| Structured | `list open tickets for Deloitte` |
| Structured | `find ticket CS0671400` |
| Structured | `count closed tickets` |
| Structured | `what is the most critical ticket` |
| RAG        | `summarize the resolution notes for the P2P issue` |
| RAG        | `what happened with the SSO login problem` |
| RAG        | `explain the work notes for the audit trail ticket` |
| Hybrid     | `explain the high priority open tickets` |
| Hybrid     | `show critical tickets and explain what was done` |

---

## Swapping in Your Real Data

1. Export your ServiceNow (or other) ticket data as `.xlsx`
2. Place it at `data/sn_customservice_case.xlsx`
3. Open `data/excel_to_json.py` and update `COLUMN_MAP` to match your exact column headers
4. Run `python data/excel_to_json.py` → produces `data/tickets.json`
5. Run `python ingest.py` → rebuilds the FAISS index
6. Run `python app.py` → ready

---

## Performance: Why Queries Are Fast After the First One

The main cause of slow responses in local LLM setups is **reloading weights** on every call. This project prevents that with three patterns:

| Object | Pattern | File |
|--------|---------|------|
| Sentence-transformer embeddings | `@lru_cache(maxsize=1)` | `rag.py` |
| FAISS vector store | `@lru_cache(maxsize=1)` | `rag.py` |
| ChatOllama LLM | `@lru_cache(maxsize=1)` | `llm_singleton.py` |
| tickets.json data | `@lru_cache(maxsize=1)` | `tools.py` |

`app.py` also pre-warms embeddings and FAISS at startup so the very first query is not slow.

---

## File Reference

| File | Purpose |
|------|---------|
| `data/tickets.json` | Canonical ticket dataset (swap for real data) |
| `data/excel_to_json.py` | Excel → JSON converter |
| `config.py` | Paths, model names, constants |
| `utils.py` | HTML cleaning, normalization, ticket→text builder |
| `ingest.py` | Build FAISS index from tickets.json |
| `rag.py` | Load FAISS + semantic retrieval (singleton) |
| `tools.py` | Deterministic structured filtering (singleton data) |
| `llm_singleton.py` | ChatOllama singleton — loads weights once |
| `graph.py` | LangGraph state machine |
| `app.py` | CLI entry point |

---

## Changing the LLM

Edit `config.py`:

```python
LLM_MODEL = "mistral"       # or "phi3", "gemma2", "qwen2.5", etc.
```

Then `ollama pull <model>` and restart `app.py`.

---

## Troubleshooting

**`ModuleNotFoundError`** — activate your venv and re-run `pip install -r requirements.txt`

**`FAISS index not found`** — run `python ingest.py` first

**`Connection refused` / Ollama errors** — ensure `ollama serve` is running

**Still slow** — make sure you are not re-creating `ChatOllama` anywhere outside `llm_singleton.py`. Every new instance forces weight reload.

**Generic / hallucinated answers** — switch to a better instruct model: `ollama pull mistral` and update `LLM_MODEL` in `config.py`
