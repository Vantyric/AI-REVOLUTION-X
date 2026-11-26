#!/usr/bin/env bash
# Run after screening. Uses the fixed v0.6 recipe and freezes exactly one candidate.
set -euo pipefail
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
model=${1:?Provide the local model snapshot}
py=${RX_PYTHON:-python3}
final=data/lora_v06/test_qa.json
selection=reports/v06/selection.json
decision=reports/v06/decision.json
args=()
for seed in 606 607; do
  for step in 0000020 0000040; do
    args+=(--candidate "reports/v06/$seed-$step=runtime/adapters/v06-seed-$seed/${step}_adapters.safetensors")
  done
done
if [[ ! -e "$selection" ]]; then
  "$py" scripts/rx_v06_select.py select --base reports/v06/base --final-data "$final" --output "$selection" "${args[@]}"
fi
checkpoint=$("$py" -c 'import json, sys; s = json.load(open(sys.argv[1])); print((s["chosen"] or {}).get("checkpoint", ""))' "$selection")
if [[ -z "$checkpoint" ]]; then
  echo 'No development candidate passed. Final evaluation stays reserved.'
  exit 0
fi
if [[ ! -e reports/v06/final-base/final.json ]]; then
  "$py" -u scripts/rx_v06_eval.py --model "$model" --output reports/v06/final-base \
    --suite "final=$final" --selection "$selection"
fi
if [[ ! -e reports/v06/final-tuned/final.json ]]; then
  "$py" -u scripts/rx_v06_eval.py --model "$model" --output reports/v06/final-tuned \
    --suite "final=$final" --selection "$selection" --checkpoint "$checkpoint"
fi
if [[ ! -e "$decision" ]]; then
  "$py" scripts/rx_v06_select.py confirm --base reports/v06/final-base --tuned reports/v06/final-tuned \
    --selection "$selection" --output "$decision"
fi
cat "$decision"
