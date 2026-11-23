#!/usr/bin/env bash
# Explicit, supervised, local adapter experiment; never overwrites earlier adapters.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -x .venv/bin/python ]] || { echo 'Run bash scripts/setup_mac.sh first' >&2; exit 2; }
source .venv/bin/activate
python scripts/build_v02_data.py --output data/lora_v02
python scripts/validate_lora_data.py --dir data/lora_v02
python - <<'PY'
from revolution_x.doctor import inventory
r=inventory(); ram=r.get('unified_memory_bytes'); free=r['disk_for_project_bytes']['free']
print(f'Apple Silicon preflight RAM: {ram/2**30:.1f} GiB; free disk: {free/2**30:.1f} GiB' if ram is not None else 'RAM unknown')
if ram is None or ram < 24*2**30: raise SystemExit('BLOCK: memory must be verified at >=24 GiB for this v0.2 recipe')
if free < 15*2**30: raise SystemExit('BLOCK: need >=15 GiB free disk')
PY
command -v mlx_lm.lora >/dev/null || { echo 'mlx_lm.lora missing' >&2; exit 2; }
RUN_ID="${RX_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
[[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || { echo 'Invalid RX_RUN_ID' >&2; exit 2; }
OUTPUT="runtime/adapters/qwen3-4b-v02-${RUN_ID}"
[[ ! -e "$OUTPUT" ]] || { echo "Won't overwrite: $OUTPUT" >&2; exit 2; }
mkdir -p "$OUTPUT" reports
ITER="${RX_V02_ITERS:-160}"
[[ "$ITER" =~ ^[0-9]+$ ]] && ((ITER >= 10 && ITER <= 500)) || { echo 'Iterations must be 10..500' >&2; exit 2; }
CMD=(mlx_lm.lora --model mlx-community/Qwen3-4B-Instruct-2507-4bit \
    --train --data data/lora_v02 --fine-tune-type lora --mask-prompt \
    --iters "$ITER" --batch-size 1 --num-layers 4 --max-seq-length 384 \
    --grad-checkpoint --learning-rate 5e-6 --steps-per-report 10 \
    --steps-per-eval 20 --save-every 20 --adapter-path "$OUTPUT")
printf '%q ' "${CMD[@]}" > "$OUTPUT/run_command.txt"; printf '\n' >> "$OUTPUT/run_command.txt"
printf '{"run_id":"%s","status":"started","data":"data/lora_v02","promoted":false}\n' "$RUN_ID" > "$OUTPUT/experiment.json"
echo "Training NEW candidate (old adapters untouched): $OUTPUT"
set +e
"${CMD[@]}" 2>&1 | tee "reports/v02-train-${RUN_ID}.log"
status=${PIPESTATUS[0]}
set -e
((status == 0)) || { echo "Training process failed with status $status" >&2; exit "$status"; }
[[ -f "$OUTPUT/adapters.safetensors" ]] || { echo 'Training did not produce adapters.safetensors' >&2; exit 3; }
echo "NEW CANDIDATE saved, NOT VALIDATED: $OUTPUT"
echo "Next run: bash scripts/eval_v02.sh $OUTPUT"
