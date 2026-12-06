"""API tests: real FastAPI app, fake embedder and fake LLM (no model download, no API key)."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from rag.api import create_app
from rag.components import VectorStore
from rag.ingest import split_documents
from tests.test_pipeline import FakeEmbedder, page

TEXTS = ["activation steering adds a vector to the residual stream",
         "BM25 ranks documents by keyword overlap"]


def fake_llm(answer="Steering adds a vector [1]."):
    create = lambda **kwargs: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


@pytest.fixture
def store(tmp_path):
    s = VectorStore(tmp_path)
    chunks = split_documents([page(t, source="paper.pdf", n=i) for i, t in enumerate(TEXTS)])
    s.upsert(chunks, FakeEmbedder().embed(TEXTS))
    return s


def client(store, llm=fake_llm):
    return TestClient(create_app(lambda: store, FakeEmbedder, llm))


def test_health_and_sources(store):
    with client(store) as c:
        body = c.get("/health").json()
        assert body["chunks"] == 2 and body["documents"] == 1 and body["llm_configured"]
        assert c.get("/sources").json() == ["paper.pdf"]


def test_search_returns_ranked_hits(store):
    with client(store) as c:
        hits = c.post("/search", json={"query": "what is activation steering?", "top_k": 1}).json()
        assert len(hits) == 1 and "steering" in hits[0]["content"] and hits[0]["file"] == "paper.pdf"


def test_ask_returns_answer_with_sources(store):
    with client(store) as c:
        body = c.post("/ask", json={"question": "what is steering?"}).json()
        assert body["answer"].endswith("[1].") and body["sources"][0]["file"] == "paper.pdf"


def test_ask_without_llm_is_503(store):
    with client(store, llm=lambda: None) as c:
        assert c.post("/ask", json={"question": "anything"}).status_code == 503


def test_invalid_input_is_422(store):
    with client(store) as c:
        assert c.post("/search", json={"query": ""}).status_code == 422
        assert c.post("/ask", json={"question": "x", "top_k": 99}).status_code == 422


def test_ingest_runs_in_background_and_refreshes_bm25(store, monkeypatch):
    def fake_ingest(pdf_dir, s, embedder):
        text = "LayerNavigator selects intervention layers"
        s.upsert(split_documents([page(text, source="new.pdf")]), embedder.embed([text]))

    monkeypatch.setattr("rag.api.ingest", fake_ingest)
    with client(store) as c:
        assert c.post("/ingest").status_code == 202
        assert c.get("/health").json()["documents"] == 2
        hits = c.post("/search", json={"query": "LayerNavigator", "top_k": 1}).json()
        assert hits[0]["file"] == "new.pdf"  # found by the rebuilt BM25 index
