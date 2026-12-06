"""Pipeline tests with a fake embedder, so they run fast without downloading a model."""

from types import SimpleNamespace

import numpy as np
from langchain_core.documents import Document

from rag.answer import NO_ANSWER, generate
from rag.components import VectorStore
from rag.ingest import ingest, split_documents
from rag.retriever import HybridRetriever, rrf_fuse


class FakeEmbedder:
    """Deterministic bag-of-letters embedding: similar texts get similar vectors."""

    def embed(self, texts, is_query=False):
        vecs = np.array([[t.lower().count(c) for c in "abcdefghijklmnopqrstuvwxyz"] for t in texts], float) + 1e-6
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def page(text, source="a.pdf", n=0):
    return Document(page_content=text, metadata={"source_file": source, "page": n, "page_label": str(n + 1)})


def test_split_adds_start_index():
    chunks = split_documents([page("word " * 600)], chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1 and all("start_index" in c.metadata for c in chunks)


def test_upsert_is_idempotent(tmp_path):
    store = VectorStore(tmp_path)
    chunks = split_documents([page("steering vectors " * 100), page("bm25 keyword search " * 80, n=1)], 200, 20)
    emb = FakeEmbedder().embed([c.page_content for c in chunks])
    store.upsert(chunks, emb)
    store.upsert(chunks, emb)  # second run must overwrite, not duplicate
    assert store.collection.count() == len(chunks)


def test_ingest_removes_deleted_files(tmp_path, monkeypatch):
    store = VectorStore(tmp_path / "db")
    store.upsert(split_documents([page("old paper text", source="old.pdf")]), FakeEmbedder().embed(["old paper text"]))
    monkeypatch.setattr("rag.ingest.load_pdfs", lambda _: [page("new paper about steering", source="new.pdf")])
    ingest(tmp_path, store, FakeEmbedder())
    assert store.sources() == {"new.pdf"}


def test_reset_recreates_cosine_collection(tmp_path):
    VectorStore(tmp_path).upsert(split_documents([page("hello world")]), FakeEmbedder().embed(["hello world"]))
    store = VectorStore(tmp_path, reset=True)
    assert store.collection.count() == 0 and store.collection.metadata["hnsw:space"] == "cosine"


def test_rrf_rewards_agreement():
    a = [{"id": "x"}, {"id": "y"}]
    b = [{"id": "y"}, {"id": "z"}]
    assert [d["id"] for d in rrf_fuse([a, b], top_k=3)][0] == "y"  # in both lists -> ranked first


def test_hybrid_finds_keyword_match(tmp_path):
    store = VectorStore(tmp_path)
    texts = ["activation steering adds a vector to the residual stream",
             "BM25 ranks documents by keyword overlap",
             "the weather in Trier is often rainy"]
    chunks = split_documents([page(t, n=i) for i, t in enumerate(texts)])
    store.upsert(chunks, FakeEmbedder().embed(texts))
    hits = HybridRetriever(store, FakeEmbedder()).retrieve("what is activation steering?", top_k=2)
    assert "steering" in hits[0]["content"]
    assert len({h["id"] for h in hits}) == len(hits)


def test_generate_cites_sources_and_handles_no_hits():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="It adds a vector [1]."))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    hit = {"content": "steering adds a vector", "metadata": {"source_file": "a.pdf", "page_label": "3"}}

    result = generate("what is steering?", [hit], client, "test-model")
    assert result["sources"] == [{"n": 1, "file": "a.pdf", "page": "3"}]
    assert "[1] (a.pdf, p. 3)" in calls[0]["messages"][1]["content"]

    assert generate("anything", [], client, "test-model")["answer"] == NO_ANSWER
    assert len(calls) == 1  # no LLM call when nothing was retrieved
