"""HTTP API for the RAG pipeline.

Run:  scripts/serve.sh   then open http://127.0.0.1:8000/docs
"""

import logging
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag import config
from rag.answer import generate, llm_client
from rag.components import EmbeddingManager, VectorStore
from rag.ingest import ingest
from rag.retriever import HybridRetriever

log = logging.getLogger("rag.api")


# ---------- request / response schemas (validated automatically, shown in /docs) ----------

class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000, examples=["How is a steering vector computed?"])
    top_k: int = Field(5, ge=1, le=20)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, examples=["How is a steering vector computed?"])
    top_k: int = Field(5, ge=1, le=20)


class Hit(BaseModel):
    id: str
    file: str
    page: str
    score: float
    content: str


class Source(BaseModel):
    n: int
    file: str
    page: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


class Health(BaseModel):
    status: str
    chunks: int
    documents: int
    llm_configured: bool
    ingesting: bool


def _page(meta: dict[str, Any]) -> str:
    return str(meta.get("page_label") or meta.get("page", 0) + 1)


# ---------- app ----------

def create_app(
    store_factory: Callable[[], VectorStore] = VectorStore,
    embedder_factory: Callable[[], Any] = EmbeddingManager,
    llm_factory: Callable[[], Any] = llm_client,
) -> FastAPI:
    """Build the app. Factories are parameters so tests can pass fakes instead of real models."""
    state: dict[str, Any] = {}
    ingest_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load everything once at startup; every request reuses it.
        config.setup_logging()
        state["store"] = store_factory()
        state["embedder"] = embedder_factory()
        state["retriever"] = HybridRetriever(state["store"], state["embedder"])
        state["llm"] = llm_factory()
        log.info("API ready (%d chunks, LLM %s)", state["store"].collection.count(),
                 "configured" if state["llm"] else "not configured")
        yield

    app = FastAPI(
        title="RAG PDF Pipeline API",
        description="Hybrid retrieval (dense + BM25) and cited LLM answers over your PDFs.",
        version="0.3.0",
        lifespan=lifespan,
    )

    def run_ingest() -> None:
        with ingest_lock:
            try:
                ingest(config.PDF_DIR, state["store"], state["embedder"])
                # rebuild so BM25 sees the new chunks
                state["retriever"] = HybridRetriever(state["store"], state["embedder"])
            except Exception:  # background task: log instead of losing the error
                log.exception("Ingestion failed")

    @app.get("/health", response_model=Health, tags=["system"])
    def health() -> Health:
        store = state["store"]
        return Health(status="ok", chunks=store.collection.count(), documents=len(store.sources()),
                      llm_configured=state["llm"] is not None, ingesting=ingest_lock.locked())

    @app.get("/sources", response_model=list[str], tags=["documents"])
    def sources() -> list[str]:
        return sorted(state["store"].sources())

    @app.post("/ingest", status_code=202, tags=["documents"])
    def start_ingest(background: BackgroundTasks) -> dict[str, str]:
        """Re-index the PDF folder in the background. Poll /health until `ingesting` is false."""
        if ingest_lock.locked():
            raise HTTPException(409, "Ingestion already running")
        background.add_task(run_ingest)
        return {"status": "started", "pdf_dir": str(config.PDF_DIR)}

    @app.post("/search", response_model=list[Hit], tags=["query"])
    def search(req: SearchRequest) -> list[Hit]:
        """Retrieve the most relevant chunks (no LLM)."""
        hits = state["retriever"].retrieve(req.query, top_k=req.top_k)
        return [Hit(id=h["id"], file=h["metadata"]["source_file"], page=_page(h["metadata"]),
                    score=h["rrf_score"], content=h["content"]) for h in hits]

    @app.post("/ask", response_model=AskResponse, tags=["query"])
    def ask(req: AskRequest) -> AskResponse:
        """Answer a question from the documents, with numbered source citations."""
        if state["llm"] is None:
            raise HTTPException(503, "No LLM configured: set OPENAI_API_KEY and OPENAI_MODEL in .env")
        hits = state["retriever"].retrieve(req.question, top_k=req.top_k)
        try:
            result = generate(req.question, hits, state["llm"], config.LLM_MODEL)
        except Exception as e:  # e.g. Ollama not running, invalid API key
            log.exception("LLM request failed")
            raise HTTPException(502, f"LLM request failed: {e}") from e
        return AskResponse(answer=result["answer"],
                           sources=[Source(n=s["n"], file=s["file"], page=str(s["page"])) for s in result["sources"]])

    return app


app = create_app()
