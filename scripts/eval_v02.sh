#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -x .venv/bin/python ]] || { echo 'Run setup_mac.sh first' >&2; exit 2; }
source .venv/bin/activate
ADAPTER="${1:?Pass adapter path: runtime/adapters/qwen3-4b-v02-RUNID}"
[[ -f "$ADAPTER/adapters.safetensors" ]] || { echo "Missing: $ADAPTER/adapters.safetensors" >&2; exit 2; }
[[ -f data/lora_v02/heldout_qa.json ]] || { echo 'First generate: python scripts/build_v02_data.py' >&2; exit 2; }
mkdir -p reports
RUN_ID="$(basename "$ADAPTER")"
for TYPE in heldout smoke; do
  if [[ "$TYPE" == heldout ]]; then FILE=data/lora_v02/heldout_qa.json; else FILE=data/eval_smoke.json; fi
  [[ -f "$FILE" ]] || { echo "Missing: $FILE" >&2; exit 2; }
  BASE="reports/${RUN_ID}-${TYPE}-base.json"; TUNED="reports/${RUN_ID}-${TYPE}-tuned.json"
  [[ ! -e "$BASE" && ! -e "$TUNED" ]] || { echo 'Reports already exist, refusing overwrite' >&2; exit 2; }
  revolution-x bench --model mlx-community/Qwen3-4B-Instruct-2507-4bit --data "$FILE" --temperature 0 --max-tokens 128 --output "$BASE"
  revolution-x bench --model mlx-community/Qwen3-4B-Instruct-2507-4bit --adapter "$ADAPTER" --data "$FILE" --temperature 0 --max-tokens 128 --output "$TUNED"
done
python scripts/score_v02.py "reports/${RUN_ID}-heldout-base.json" "reports/${RUN_ID}-heldout-tuned.json" "reports/${RUN_ID}-smoke-base.json" "reports/${RUN_ID}-smoke-tuned.json"
