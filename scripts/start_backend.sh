#!/usr/bin/env bash
set -euo pipefail

# Start the FastAPI backend with access to the Velmora ML engine.
# Usage: ./scripts/start_backend.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR/backend"

# Ensure Python can import the top-level velmora package
export PYTHONPATH="${PYTHONPATH:-}:.."

uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

