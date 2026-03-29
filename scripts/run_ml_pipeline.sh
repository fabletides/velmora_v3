#!/usr/bin/env bash
set -euo pipefail

# Run the Velmora Phase 1 data + ML pipeline.
# Usage: ./scripts/run_ml_pipeline.sh [--mode seed|full|train|metrics|backtest|all]

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR/velmora"

export PYTHONPATH="${PYTHONPATH:-}:$ROOT_DIR"

python main_pipeline.py "${@:-"--mode all"}"

