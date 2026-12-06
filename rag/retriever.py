"""Retrieval: dense search (Chroma), BM25 keyword search, and hybrid fusion with Reciprocal Rank Fusion."""

import logging
import re
from typing import Any

from rank_bm25 import BM25Okapi

from rag.components import EmbeddingManager, VectorStore

log = logging.getLogger(__name__)


def tokenize(text: str) -> list[str]:
    # lowercase word tokens; strips punctuation so "BERT," matches "bert"
    return re.findall(r"\w+", text.lower())


class DenseRetriever:
    """Semantic search over the Chroma collection."""

    def __init__(self, store: VectorStore, embedder: EmbeddingManager):
        self.store = store
        self.embedder = embedder

    def search(self, query: str, top_k: int = 20, score_threshold: float = 0.0) -> list[dict[str, Any]]:
        query_embedding = self.embedder.embed([query], is_query=True)[0]
        res = self.store.collection.query(query_embeddings=[query_embedding.tolist()], n_results=top_k)
        hits = []
        for doc_id, text, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            score = 1 - dist  # cosine distance -> cosine similarity
            if score >= score_threshold:
                hits.append({"id": doc_id, "content": text, "metadata": meta, "similarity_score": score})
        return hits


class BM25Index:
    """Keyword index over the chunks stored in the Chroma collection."""

    def __init__(self, store: VectorStore):
        data = store.collection.get(include=["documents", "metadatas"])
        self.ids, self.docs, self.metas = data["ids"], data["documents"], data["metadatas"]
        # shortcut: in-memory index rebuilt on start-up; persist it or use a DB with full-text search past ~100k chunks
        self.bm25 = BM25Okapi([tokenize(d) for d in self.docs]) if self.docs else None

    def search(self, query: str, top_k: int = 20) -> list[dict[str, Any]]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        best = scores.argsort()[::-1][:top_k]
        return [{"id": self.ids[i], "content": self.docs[i], "metadata": self.metas[i], "bm25_score": float(scores[i])}
                for i in best if scores[i] > 0]


def rrf_fuse(rankings: list[list[dict[str, Any]]], top_k: int, k: int = 60) -> list[dict[str, Any]]:
    """Reciprocal Rank Fusion: combine ranked lists by rank, ignoring their incomparable raw scores."""
    fused: dict[str, float] = {}
    docs: dict[str, dict[str, Any]] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            fused[doc["id"]] = fused.get(doc["id"], 0.0) + 1 / (k + rank + 1)
            docs.setdefault(doc["id"], doc)
    best = sorted(fused, key=fused.get, reverse=True)[:top_k]
    return [{**docs[i], "rrf_score": fused[i]} for i in best]


class HybridRetriever:
    """Dense + BM25 retrieval fused with RRF. This is what the answer step calls."""

    def __init__(self, store: VectorStore, embedder: EmbeddingManager):
        self.dense = DenseRetriever(store, embedder)
        self.bm25 = BM25Index(store)

    def retrieve(self, query: str, top_k: int = 5, candidates: int = 20) -> list[dict[str, Any]]:
        hits = rrf_fuse([self.dense.search(query, candidates), self.bm25.search(query, candidates)], top_k)
        log.info("Retrieved %d chunks for %r", len(hits), query)
        return hits
