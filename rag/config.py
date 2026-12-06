"""Central settings. Every value can be overridden in .env or the environment."""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

PDF_DIR = Path(os.getenv("RAG_PDF_DIR", ROOT / "data" / "pdf"))
VECTOR_DIR = Path(os.getenv("RAG_VECTOR_DIR", ROOT / "data" / "vector_store"))
COLLECTION = os.getenv("RAG_COLLECTION", "pdf_documents")

EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
# BGE v1.5 expects this prefix on queries only; set RAG_QUERY_PROMPT="" for models that don't.
QUERY_PROMPT = os.getenv("RAG_QUERY_PROMPT", "Represent this sentence for searching relevant passages: ")

CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))

# Any OpenAI-compatible endpoint: OpenAI (base URL unset), Groq, Ollama, vLLM, ...
LLM_BASE_URL = os.getenv("OPENAI_BASE_URL") or None
LLM_MODEL = os.getenv("OPENAI_MODEL", "")


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # hide per-request logs from model downloads
