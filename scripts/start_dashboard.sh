#!/usr/bin/env bash
set -euo pipefail

PORT="${PORT:-8765}"
HOST="${HOST:-127.0.0.1}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_BIN="${PY_BIN:-python3}"

cd "$REPO_ROOT/py"
echo "Starting SpireNet Training Dashboard on http://${HOST}:${PORT} ..."
exec "$PY_BIN" -B -m spire.web_dashboard --host "$HOST" --port "$PORT" --repo "$REPO_ROOT" "$@"
