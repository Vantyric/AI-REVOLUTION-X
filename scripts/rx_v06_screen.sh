#!/usr/bin/env bash
# Run from the repository root. Existing complete reports are retained.
set -euo pipefail
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
model=${1:?Provide the local model snapshot}
py=${RX_PYTHON:-python3}
checkpoint=${2:-}
name=${3:-base}
directory=reports/v06/$name
args=()
if [[ -n "$checkpoint" ]]; then
  args+=(--checkpoint "$checkpoint")
fi
for suite in \
  intent=data/lora_v06/valid_qa.json \
  python=data/lora_v04_pilot/valid_qa.json \
  retention=data/lora_v03_pilot/valid_qa.json \
  smoke=data/eval_smoke.json; do
  if [[ ! -e "$directory/${suite%%=*}.json" ]]; then
    args+=(--suite "$suite")
  fi
done
if [[ " ${args[*]} " == *' --suite '* ]]; then
  "$py" -u scripts/rx_v06_eval.py --model "$model" --output "$directory" "${args[@]}"
fi
