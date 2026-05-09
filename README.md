# Psychology RAG Assistant

This repo now exposes the original `psychology_rag_monolith.py` engine through a modular FastAPI project:

- `app/api` contains chat, ingest, eval, and health routes.
- `app/ingestion` contains dataset loaders for the provided book and Q&A JSONL files.
- `app/retrieval`, `app/generation`, `app/evaluation`, and `app/db` mirror the monolith's core components.
- `scripts` contains operational ingestion, eval, and reset commands.
- `frontend-widget` contains a small React widget that calls the `/chat` API.

## Quick Start

```bash
python -m pip install -e ".[dev]"
python scripts/reset_db.py --yes
python scripts/ingest_qa.py merged_cleaned_dataset_Q&A.jsonl
python scripts/ingest_books.py cleaned_books_dataset_Psychologybooks.jsonl
uvicorn app.main:app --reload
```

Open `http://localhost:8000` or call:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d "{\"query\":\"What helps with panic symptoms?\"}"
```

The scripts also accept the `.json` names you mentioned and will use the matching `.jsonl` file when present.

## Configuration

Copy `.env.example` to `.env` for Docker Compose or export the same variables in your shell. The default uses SQLite plus the deterministic hashing embedder, so it runs without external API keys. Set `EMBEDDING_PROVIDER=openai` or `GENERATOR_PROVIDER=openai` only when you want external model calls.

To run against your merged local Qwen checkpoint, set:

```bash
GENERATOR_PROVIDER=local_hf
LOCAL_HF_MODEL_PATH=./outputs/qwen2_5_7b_psychology_merged_16bit
LOCAL_HF_LOAD_IN_4BIT=true
```

## Tests

```bash
pytest
```
