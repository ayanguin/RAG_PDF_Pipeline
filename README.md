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
scripts/
  ingest.sh       run ingestion
  ask.sh          ask a question
tests/            pipeline tests (fake embedder, no model download)
notebook/         original exploration notebooks
data/pdf/         put your PDFs here
```

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                          # install dependencies
cp .env.example .env             # then add your API key and model name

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
- [ ] FastAPI service (`/ingest`, `/search`, `/ask`)
- [ ] MCP server exposing the retriever as a tool
- [ ] Multi-agent extension: retrieval and research agents communicating over A2A
- [ ] n8n workflow for automatic ingestion
- [ ] Retrieval evaluation (hit rate, MRR) on a question set
