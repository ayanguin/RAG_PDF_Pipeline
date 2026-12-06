#!/usr/bin/env bash
# Start the RAG API. Docs: http://127.0.0.1:8000/docs
# Usage: scripts/serve.sh [--reload]     (HOST / PORT env vars override the defaults)
set -euo pipefail

cd "$(dirname "$0")/.."   # run from the project root, wherever the script is called from

# 127.0.0.1 = only this machine can connect; the API has no login yet, so don't expose it publicly.
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

if command -v uv >/dev/null 2>&1; then
    exec uv run uvicorn rag.api:app --host "$HOST" --port "$PORT" "$@"
else
    exec python3 -m uvicorn rag.api:app --host "$HOST" --port "$PORT" "$@"
fi
