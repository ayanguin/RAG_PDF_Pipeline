#!/usr/bin/env bash
# Ingest all PDFs into the vector store.
# Usage: scripts/ingest.sh [--pdf-dir DIR] [--reset] [--verbose]
set -euo pipefail

cd "$(dirname "$0")/.."   # run from the project root, wherever the script is called from

if command -v uv >/dev/null 2>&1; then
    exec uv run python -m rag.ingest "$@"
else
    exec python3 -m rag.ingest "$@"
fi
