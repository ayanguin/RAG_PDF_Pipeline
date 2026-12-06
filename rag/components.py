"""Shared building blocks used by both ingestion and querying: embeddings and the vector store."""

import logging
from pathlib import Path
from typing import Any

import chromadb
import numpy as np

from rag import config

log = logging.getLogger(__name__)


class EmbeddingManager:
    """Turns text into normalised embeddings with a SentenceTransformer model."""

    def __init__(self, model_name: str = config.EMBED_MODEL, query_prompt: str = config.QUERY_PROMPT):
        from sentence_transformers import SentenceTransformer  # heavy import, only when actually embedding

        log.info("Loading embedding model %s", model_name)
        self.model_name = model_name
        self.query_prompt = query_prompt or None
        self.model = SentenceTransformer(model_name)
        log.info("Embedding dimension: %d", self.model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        """Embed documents (is_query=False) or search queries (is_query=True, adds the query prompt)."""
        return self.model.encode(
            texts,
            prompt=self.query_prompt if is_query else None,
            normalize_embeddings=True,  # unit vectors -> cosine similarity is meaningful
            show_progress_bar=len(texts) > 1,
        )


class VectorStore:
    """Persistent ChromaDB collection using cosine distance and stable chunk IDs."""

    def __init__(self, persist_dir: Path = config.VECTOR_DIR, collection_name: str = config.COLLECTION,
                 reset: bool = False):
        persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection_name = collection_name
        if reset and collection_name in [c.name for c in self.client.list_collections()]:
            log.warning("Deleting collection %s", collection_name)
            self.client.delete_collection(collection_name)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "PDF document embeddings for RAG", "hnsw:space": "cosine"},
        )
        # get_or_create silently reuses an existing collection with its OLD distance metric
        space = (self.collection.metadata or {}).get("hnsw:space", "l2")
        if space != "cosine":
            raise RuntimeError(
                f"Collection '{collection_name}' uses '{space}' distance. Run ingestion with --reset once."
            )
        log.info("Vector store ready: %s (%d chunks)", collection_name, self.collection.count())

    @staticmethod
    def chunk_id(metadata: dict[str, Any]) -> str:
        # Same file + page + character offset -> same ID, so re-ingesting overwrites instead of duplicating.
        return f"{metadata['source_file']}_p{metadata['page']}_{metadata['start_index']}"

    def upsert(self, documents: list[Any], embeddings: np.ndarray) -> None:
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")
        if not documents:
            return
        batch = self.client.get_max_batch_size()
        for start in range(0, len(documents), batch):
            docs = documents[start:start + batch]
            self.collection.upsert(
                ids=[self.chunk_id(d.metadata) for d in docs],
                embeddings=embeddings[start:start + batch].tolist(),
                metadatas=[{**d.metadata, "content_length": len(d.page_content)} for d in docs],
                documents=[d.page_content for d in docs],
            )
        log.info("Upserted %d chunks (collection now %d)", len(documents), self.collection.count())

    def sources(self) -> set[str]:
        metas = self.collection.get(include=["metadatas"])["metadatas"]
        return {m["source_file"] for m in metas}

    def delete_source(self, source_file: str) -> None:
        self.collection.delete(where={"source_file": source_file})
        log.info("Removed chunks of deleted file %s", source_file)
