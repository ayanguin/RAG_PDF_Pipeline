# Architecture

How the repository is organised, how the shell scripts connect to the Python modules, and how data flows through ingestion and answering.

## Repository layout

```
RAG_PDF_Pipeline/
├── rag/                    Python package (all application code)
│   ├── config.py           settings, read from .env / environment
│   ├── components.py       EmbeddingManager, VectorStore (shared by both pipelines)
│   ├── ingest.py           ingestion pipeline + CLI entry point
│   ├── retriever.py        dense, BM25 and hybrid (RRF) retrieval
│   ├── answer.py           answer generation + CLI entry point
│   └── api.py              FastAPI service (loads models once, serves HTTP)
├── scripts/
│   ├── ingest.sh           runs `python -m rag.ingest`
│   ├── ask.sh              runs `python -m rag.answer`
│   └── serve.sh            runs `uvicorn rag.api:app`
├── tests/
│   └── test_pipeline.py    pipeline tests with a fake embedder (no model download)
├── data/
│   ├── pdf/                input PDFs (searched recursively, git-ignored)
│   └── vector_store/       ChromaDB files (generated, git-ignored)
├── notebook/               original exploration notebooks (not used by the pipeline)
├── .env.example            template for .env (API keys, model names, paths)
├── pyproject.toml          dependencies (uv)
├── requirement.txt         pinned dependencies for pip, exported from uv.lock
└── ARCHITECTURE.md         this file
```

## Scripts and modules

Each shell script `cd`s to the project root and runs one Python module (via `uv run` if available, else `python3`). Both pipelines share `config.py` and `components.py`.

```mermaid
flowchart LR
    subgraph scripts
        IS["scripts/ingest.sh"]
        AS["scripts/ask.sh"]
        SS["scripts/serve.sh"]
    end

    subgraph rag
        ING["ingest.py"]
        ANS["answer.py"]
        RET["retriever.py"]
        COMP["components.py<br/>EmbeddingManager, VectorStore"]
        CFG["config.py"]
        API["api.py<br/>FastAPI"]
    end

    IS --> ING
    AS --> ANS
    SS --> API
    API --> ING
    API --> ANS
    API --> RET
    ING --> COMP
    ANS --> RET
    ANS --> COMP
    RET --> COMP
    ING --> CFG
    ANS --> CFG
    COMP --> CFG

    PDF[("data/pdf/")] --> ING
    COMP <--> DB[("ChromaDB<br/>data/vector_store/")]
    ANS --> LLM["LLM API<br/>OpenAI-compatible"]
```

| Module | Responsibility | Used by |
|---|---|---|
| `config.py` | Paths, model names, chunk size, LLM endpoint; loads `.env` | all modules |
| `components.py` | `EmbeddingManager`: SentenceTransformer embeddings (normalised; query prefix for BGE). `VectorStore`: ChromaDB collection with cosine distance, stable chunk IDs, upsert, source sync | `ingest.py`, `retriever.py`, `answer.py` |
| `ingest.py` | `load_pdfs` → `split_documents` → `ingest` (embed + upsert + remove deleted files); CLI | `scripts/ingest.sh` |
| `retriever.py` | `DenseRetriever` (Chroma), `BM25Index` (keyword), `rrf_fuse`, `HybridRetriever` | `answer.py` |
| `answer.py` | `format_sources` (numbered context), `generate` (LLM call with citation prompt), `llm_client`; CLI | `scripts/ask.sh`, `api.py` |
| `api.py` | FastAPI app: loads store, embedder, `HybridRetriever` and LLM client once at startup; endpoints `/health`, `/sources`, `/ingest` (background, rebuilds BM25 afterwards), `/search`, `/ask` | `scripts/serve.sh` |

## Ingestion flow

`scripts/ingest.sh [--pdf-dir DIR] [--reset] [--verbose]`

```mermaid
sequenceDiagram
    participant SH as ingest.sh
    participant ING as ingest.py
    participant EMB as EmbeddingManager
    participant VS as VectorStore
    participant DB as ChromaDB

    SH->>ING: python -m rag.ingest
    ING->>VS: VectorStore(reset)
    VS->>DB: open or create collection (cosine)
    ING->>ING: load_pdfs (pypdf, one Document per page)
    ING->>VS: sources() vs. files on disk
    VS->>DB: delete chunks of removed PDFs
    ING->>ING: split_documents (1000 chars, 200 overlap, start_index)
    ING->>EMB: embed(chunks)
    EMB-->>ING: normalised vectors
    ING->>VS: upsert(chunks, vectors)
    VS->>DB: upsert with ID file_pPAGE_OFFSET
```

Re-running ingestion is safe: the chunk ID is derived from file name, page and character offset, so existing chunks are overwritten, never duplicated.

## Answering flow

`scripts/ask.sh "question" [--top-k 5] [--retrieve-only] [--verbose]`

```mermaid
sequenceDiagram
    participant SH as ask.sh
    participant ANS as answer.py
    participant HR as HybridRetriever
    participant DB as ChromaDB
    participant LLM as LLM API

    SH->>ANS: python -m rag.answer "question"
    ANS->>HR: retrieve(question, top_k)
    HR->>DB: dense search (query embedding, top 20)
    HR->>HR: BM25 keyword search (top 20)
    HR->>HR: Reciprocal Rank Fusion -> top k
    HR-->>ANS: chunks + metadata
    alt --retrieve-only
        ANS-->>SH: print chunks
    else
        ANS->>LLM: system prompt + numbered sources + question
        LLM-->>ANS: answer with [n] citations
        ANS-->>SH: answer + source list (file, page)
    end
```

If nothing is retrieved, `generate` returns "I don't know based on the documents." without calling the LLM; the system prompt asks for the same reply when the sources don't contain the answer.

## Stored data

Each chunk in the ChromaDB collection (`pdf_documents`):

| Field | Example | Notes |
|---|---|---|
| `id` | `benchmark.pdf_p3_1600` | `{source_file}_p{page}_{start_index}` |
| `document` | chunk text | up to `RAG_CHUNK_SIZE` characters |
| `embedding` | 384 floats | `BAAI/bge-small-en-v1.5`, normalised |
| `metadata.source_file` | `benchmark.pdf` | used for citations and deletion sync |
| `metadata.page` | `3` | 0-based page index |
| `metadata.page_label` | `4` | printed page number, shown in citations |
| `metadata.total_pages` | `38` | |
| `metadata.start_index` | `1600` | character offset of the chunk within its page |
| `metadata.content_length` | `987` | |

The BM25 index is built in memory from the same collection each time `ask.sh` runs, so the two retrievers always see the same chunks.

## Configuration

All settings live in `rag/config.py` and can be overridden in `.env` (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `RAG_PDF_DIR` | `data/pdf` | input folder |
| `RAG_VECTOR_DIR` | `data/vector_store` | ChromaDB location |
| `RAG_COLLECTION` | `pdf_documents` | collection name |
| `RAG_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | embedding model |
| `RAG_QUERY_PROMPT` | BGE query prefix | set to `""` for non-BGE models |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `1000` / `200` | chunking (characters) |
| `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_BASE_URL` | – | any OpenAI-compatible LLM (OpenAI, Groq, Ollama, vLLM) |

Changing the embedding model or chunk settings requires `scripts/ingest.sh --reset`, because vectors from different models can't be mixed.

## Planned extensions

The API and CLI are thin wrappers around the same functions, which can also be reused by:

- an MCP server exposing search and ask as tools
- retrieval and research agents communicating over A2A
- an n8n workflow that calls `/ingest` when new PDFs arrive
