#!/usr/bin/env bash
# One-command local candidate training & evaluation, with no automatic promotion.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -x .venv/bin/python ]] || { echo 'First run setup_mac.sh' >&2; exit 2; }
source .venv/bin/activate
python -m pytest -q tests/test_v02_upgrade.py
RUN_ID="${RX_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
export RX_RUN_ID="$RUN_ID"
bash scripts/train_v02.sh
ADAPTER="runtime/adapters/qwen3-4b-v02-${RUN_ID}"
[[ -f "$ADAPTER/adapters.safetensors" ]] || { echo "Adapter missing: $ADAPTER" >&2; exit 3; }
bash scripts/eval_v02.sh "$ADAPTER"
echo "Completed experiment. Candidate adapter: $ADAPTER"
echo 'Not automatically promoted; inspect reports before choosing it for normal chat.'
