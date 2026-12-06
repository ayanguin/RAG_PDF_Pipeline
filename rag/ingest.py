"""Ingestion pipeline: load PDFs -> split into chunks -> embed -> store in ChromaDB.

Usage:
    python -m rag.ingest [--pdf-dir DIR] [--reset] [--verbose]
"""

import argparse
import logging
import sys
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from rag import config
from rag.components import EmbeddingManager, VectorStore

log = logging.getLogger("rag.ingest")


def load_pdfs(pdf_dir: Path) -> list[Document]:
    """Load every PDF under pdf_dir as one Document per page."""
    pdf_files = sorted(pdf_dir.glob("**/*.pdf"))
    log.info("Found %d PDF files in %s", len(pdf_files), pdf_dir)

    pages: list[Document] = []
    for pdf_file in pdf_files:
        try:
            reader = PdfReader(pdf_file)
            labels = reader.page_labels
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if not text.strip():
                    continue  # scanned/empty page: nothing to index
                pages.append(Document(
                    page_content=text,
                    metadata={
                        "source_file": pdf_file.name,
                        "page": i,
                        "page_label": labels[i] if i < len(labels) else str(i + 1),
                        "total_pages": len(reader.pages),
                    },
                ))
            log.info("  loaded %s (%d pages)", pdf_file.name, len(reader.pages))
        except Exception as e:  # one broken PDF must not stop the whole run
            log.error("  failed to load %s: %s", pdf_file.name, e)
    return pages


def split_documents(pages: list[Document], chunk_size: int = config.CHUNK_SIZE,
                    chunk_overlap: int = config.CHUNK_OVERLAP) -> list[Document]:
    """Split pages into overlapping chunks; start_index is needed for stable chunk IDs."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.split_documents(pages)
    log.info("Split %d pages into %d chunks", len(pages), len(chunks))
    return chunks


def ingest(pdf_dir: Path, store: VectorStore, embedder: EmbeddingManager) -> int:
    """Sync the vector store with pdf_dir. Returns the number of chunks upserted."""
    pages = load_pdfs(pdf_dir)
    on_disk = {p.metadata["source_file"] for p in pages}
    for gone in store.sources() - on_disk:
        store.delete_source(gone)

    chunks = split_documents(pages)
    embeddings = embedder.embed([c.page_content for c in chunks])
    store.upsert(chunks, embeddings)
    return len(chunks)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest PDFs into the vector store.")
    parser.add_argument("--pdf-dir", type=Path, default=config.PDF_DIR, help="folder with PDFs")
    parser.add_argument("--reset", action="store_true", help="delete the collection before ingesting")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    config.setup_logging(args.verbose)

    if not args.pdf_dir.is_dir():
        log.error("PDF folder not found: %s", args.pdf_dir)
        return 1

    embedder = EmbeddingManager()  # load the model first, so a failure here can't leave a reset (empty) store
    store = VectorStore(reset=args.reset)
    n = ingest(args.pdf_dir, store, embedder)
    log.info("Done: %d chunks from %s, %d in store", n, args.pdf_dir, store.collection.count())
    return 0


if __name__ == "__main__":
    sys.exit(main())
