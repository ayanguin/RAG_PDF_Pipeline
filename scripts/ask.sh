#!/usr/bin/env bash
# Ask a question over the ingested PDFs.
# Usage: scripts/ask.sh "your question" [--top-k 5] [--retrieve-only] [--verbose]
set -euo pipefail

if [ $# -eq 0 ]; then
    echo "Usage: $0 \"your question\" [--top-k N] [--retrieve-only] [--verbose]" >&2
    exit 1
fi

cd "$(dirname "$0")/.."   # run from the project root, wherever the script is called from

if command -v uv >/dev/null 2>&1; then
    exec uv run python -m rag.answer "$@"
else
    exec python3 -m rag.answer "$@"
fi
