# RAG Knowledge Assistant

A Retrieval-Augmented Generation (RAG) pipeline that works as a "second brain" over a folder of PDFs: it ingests documents into a vector database and answers natural-language questions with cited sources (file + page).

## How it works

```
Ingestion   PDFs ─> pages (pypdf) ─> chunks (LangChain splitter) ─> embeddings (bge-small) ─> ChromaDB
Answering   question ─┬─> dense search (ChromaDB, cosine) ─┐
                      └─> BM25 keyword search ─────────────┴─> RRF fusion ─> top-k chunks ─> LLM ─> answer + [n] citations
```

- **Hybrid retrieval**: semantic search finds paraphrases; BM25 finds exact terms (model names, acronyms). Reciprocal Rank Fusion combines both rankings.
- **Grounded answers**: the LLM may only use the retrieved sources and must cite them; otherwise it answers "I don't know based on the documents."
- **Idempotent ingestion**: stable chunk IDs (file + page + offset) and upserts, so re-running never duplicates data; chunks of deleted PDFs are removed.
- **Provider-agnostic LLM**: any OpenAI-compatible API (OpenAI, Groq, a local model via Ollama or vLLM).

## Project structure

```
rag/
  config.py       settings (overridable via .env)
  components.py   EmbeddingManager, VectorStore (ChromaDB)
  ingest.py       ingestion pipeline: load -> chunk -> embed -> store   (CLI)
  retriever.py    dense, BM25 and hybrid (RRF) retrieval
  answer.py       answer generation with citations                      (CLI)
  api.py          FastAPI service: /health, /sources, /ingest, /search, /ask
scripts/
  ingest.sh       run ingestion
  ask.sh          ask a question
  serve.sh        start the API server
tests/            pipeline tests (fake embedder, no model download)
notebook/         original exploration notebooks
data/pdf/         your PDFs (local only, not tracked by git)
```

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                          # install dependencies
cp .env.example .env             # then add your API key and model name

cp ~/papers/*.pdf data/pdf/      # add your own PDFs (subfolders are fine)
scripts/ingest.sh                # index everything in data/pdf/
scripts/ask.sh "How is a steering vector computed?"
```

Without uv, use the pinned requirements file instead of `uv sync`:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirement.txt
```

`requirement.txt` is generated from `uv.lock`; after changing dependencies, regenerate it with
`uv export --frozen --no-dev --no-hashes --no-emit-project -o requirement.txt`.

Useful options:

```bash
scripts/ingest.sh --reset                     # rebuild the collection from scratch
scripts/ingest.sh --pdf-dir path/to/pdfs      # index another folder
scripts/ask.sh "question" --retrieve-only     # inspect retrieved chunks without calling the LLM
scripts/ask.sh "question" --top-k 8 --verbose
```

## API

Run the pipeline as a service: models and indexes load once, then every request reuses them.

```bash
scripts/serve.sh                 # http://127.0.0.1:8000, interactive docs at /docs
scripts/serve.sh --reload        # auto-restart on code changes (development)
```

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | status, chunk and document counts, LLM configured, ingestion running |
| GET | `/sources` | indexed documents |
| POST | `/ingest` | re-index `data/pdf/` in the background (poll `/health`) |
| POST | `/search` | top-k chunks for a query, no LLM |
| POST | `/ask` | answer with numbered citations |

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/search -H "Content-Type: application/json" -d '{"query": "steering vector", "top_k": 3}'
curl -s -X POST localhost:8000/ask    -H "Content-Type: application/json" -d '{"question": "How is a steering vector computed?"}'
```

The server listens on `127.0.0.1` only, because the API has no authentication yet.

## Your documents

The repository ships **without documents**: PDFs in `data/pdf/` are git-ignored, so the corpus stays on your machine and nothing copyrighted or private is published. Put any PDFs there (subfolders are searched too) and run `scripts/ingest.sh`.

- Adding or replacing PDFs: run `scripts/ingest.sh` again. Unchanged chunks are overwritten, not duplicated.
- Deleting PDFs: the next ingestion removes their chunks from the vector store automatically.
- Scanned PDFs without a text layer are skipped (no OCR).

During development the pipeline was tested on 10 research papers about activation steering and multilingual LLMs (257 pages, 1,112 chunks).

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the module diagram, script connections and data flow.

## Tests

```bash
uv run pytest
```

## Roadmap

- [x] PDF ingestion, chunking, embeddings, ChromaDB storage
- [x] Hybrid retrieval (dense + BM25 + RRF)
- [x] LLM answering with citations
- [x] FastAPI service (`/health`, `/sources`, `/ingest`, `/search`, `/ask`)
- [ ] MCP server exposing the retriever as a tool
- [ ] Multi-agent extension: retrieval and research agents communicating over A2A
- [ ] n8n workflow for automatic ingestion
- [ ] Retrieval evaluation (hit rate, MRR) on a question set
