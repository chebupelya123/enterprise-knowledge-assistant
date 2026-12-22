# Enterprise Knowledge Assistant

A document-grounded RAG assistant built with PostgreSQL/pgvector, a multilingual
embedding model, cross-encoder reranking, Gemini generation, LangGraph, MCP, and
FastAPI. The browser UI and API return source document names with each answer.

## Local setup

Use Python 3.14, copy `.env.example` to `.env`, and replace the database and LLM
settings with local values. Do not commit `.env`.

```powershell
Copy-Item .env.example .env
python -m pip install -e .
docker compose up -d db
python scripts/index_documents.py
knowledge-assistant-api
```

Open `http://127.0.0.1:8000`. The API is available at `POST /api/ask`, with
interactive schema documentation at `/docs`. In production, configure
`APP_ENV=production`, `DEBUG=false`, `API_BEARER_TOKEN`, a strong database
password, and `DOCUMENT_ALLOWED_SOURCES` before starting the application.

## MCP server

Run `knowledge-assistant-mcp` for a local stdio MCP server.
Tool descriptions and host configuration are in [docs/MCP.md](docs/MCP.md).

## Evaluation

`data/evaluation/qa_dataset.json` contains ten questions, relevant documents,
and reference answers. The fine-tuned model weights are excluded from Git due
to their size. Train or place the model under `models/reranker` before running
the comparison:

```powershell
python scripts/train_reranker.py
python scripts/evaluate_rag.py
```

The script compares local vector, hybrid, hybrid plus base reranker, and hybrid
plus fine-tuned reranker retrieval without requiring a running database. It
records Recall@5, MRR, NDCG@5, answer token F1, citation validity and relevance,
and latency in
`data/evaluation/reports/latest.json`. `generation_review.csv` is created for
human review. Generation evaluation calls the configured Gemini API. To evaluate
retrieval without an LLM call, pass `--skip-generation`.

Run the test suite with:

```powershell
python -m pytest -p no:cacheprovider tests/unit
```

## Security notes

The API uses an optional bearer token in development and requires it in
production. Production configuration also requires an explicit document source
allowlist. See [docs/SECURITY.md](docs/SECURITY.md) for the threat model,
remaining identity boundary, and deployment requirements.
