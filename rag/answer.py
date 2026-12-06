"""Answer generation: hybrid retrieval + an OpenAI-compatible LLM, with numbered source citations.

Usage:
    python -m rag.answer "your question" [--top-k 5] [--retrieve-only] [--verbose]
"""

import argparse
import logging
import os
import sys
from typing import Any

from rag import config
from rag.components import EmbeddingManager, VectorStore
from rag.retriever import HybridRetriever

log = logging.getLogger("rag.answer")

NO_ANSWER = "I don't know based on the documents."
SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered sources provided. "
    "Cite sources inline like [1] or [2][3]. "
    f'If the sources do not contain the answer, reply exactly: "{NO_ANSWER}"'
)


def format_sources(hits: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    """Number the retrieved chunks and build the context block for the prompt."""
    sources, blocks = [], []
    for n, hit in enumerate(hits, 1):
        meta = hit["metadata"]
        page = meta.get("page_label") or meta.get("page", 0) + 1
        sources.append({"n": n, "file": meta["source_file"], "page": page})
        blocks.append(f"[{n}] ({meta['source_file']}, p. {page})\n{hit['content']}")
    return sources, "\n\n".join(blocks)


def generate(query: str, hits: list[dict[str, Any]], client: Any, model: str) -> dict[str, Any]:
    """Ask the LLM to answer from the retrieved chunks only."""
    if not hits:
        return {"answer": NO_ANSWER, "sources": []}
    sources, context = format_sources(hits)
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Sources:\n\n{context}\n\nQuestion: {query}"},
        ],
    )
    return {"answer": resp.choices[0].message.content.strip(), "sources": sources}


def llm_client() -> Any | None:
    """OpenAI-compatible client from .env, or None if no LLM is configured."""
    if not config.LLM_MODEL or not os.getenv("OPENAI_API_KEY"):
        return None
    from openai import OpenAI  # imported lazily so retrieval-only use needs no LLM setup

    return OpenAI(base_url=config.LLM_BASE_URL)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask a question over the ingested PDFs.")
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--retrieve-only", action="store_true", help="show retrieved chunks, skip the LLM")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    config.setup_logging(args.verbose)

    store = VectorStore()
    if store.collection.count() == 0:
        log.error("Vector store is empty. Run scripts/ingest.sh first.")
        return 1
    hits = HybridRetriever(store, EmbeddingManager()).retrieve(args.question, top_k=args.top_k)

    if args.retrieve_only:
        for n, h in enumerate(hits, 1):
            print(f"[{n}] {h['rrf_score']:.4f}  {h['metadata']['source_file']} p.{h['metadata'].get('page_label')}")
            print(f"    {h['content'][:200]!r}")
        return 0

    client = llm_client()
    if client is None:
        log.error("Set OPENAI_API_KEY and OPENAI_MODEL in .env (see .env.example).")
        return 1

    result = generate(args.question, hits, client, config.LLM_MODEL)
    print(f"\n{result['answer']}\n")
    for s in result["sources"]:
        print(f"[{s['n']}] {s['file']}, p. {s['page']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
