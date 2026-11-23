#!/usr/bin/env bash
# Comparable generation baseline vs adapted model on identical held-out samples.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -x .venv/bin/python ]] || { echo 'First run bash scripts/setup_mac.sh' >&2; exit 2; }
source .venv/bin/activate
ADAPTER="${1:?Usage: bash scripts/eval_adapter.sh runtime/adapters/qwen3-4b-RUN_ID [DATASET]}"
DATA="${2:-data/eval_smoke.json}"
[[ -f "$ADAPTER/adapters.safetensors" ]] || { echo 'Missing trained adapter file.' >&2; exit 2; }
[[ -f "$DATA" ]] || { echo 'Dataset not found.' >&2; exit 2; }
mkdir -p reports
ID="$(basename "$ADAPTER")"
BASE="reports/${ID}-base.json"
TUNED="reports/${ID}-tuned.json"
revolution-x bench --model mlx-community/Qwen3-4B-Instruct-2507-4bit --data "$DATA" --temperature 0 --max-tokens 64 --output "$BASE"
revolution-x bench --model mlx-community/Qwen3-4B-Instruct-2507-4bit --adapter "$ADAPTER" --data "$DATA" --temperature 0 --max-tokens 64 --output "$TUNED"
python scripts/compare_eval.py "$BASE" "$TUNED"
