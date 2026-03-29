#!/usr/bin/env bash
set -euo pipefail

# Start the Next.js analytics dashboard.
# Usage: ./scripts/start_frontend.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR/frontend"

# Point the frontend at the local backend by default
export NEXT_PUBLIC_API_URL="${NEXT_PUBLIC_API_URL:-http://localhost:8000}"

npm install
npm run dev

