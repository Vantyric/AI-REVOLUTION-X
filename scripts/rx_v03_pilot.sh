#!/usr/bin/env bash
# Low-risk candidate trial, NOT a claim of superior model intelligence.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || { echo 'Apple Silicon macOS required' >&2; exit 2; }
[[ -x .venv/bin/python ]] || { echo 'Missing .venv; use the existing project setup' >&2; exit 2; }
source .venv/bin/activate
python scripts/rx_v03_prepare.py
python scripts/validate_lora_data.py --dir data/lora_v03_pilot
python - <<'PY'
from revolution_x.doctor import inventory
r=inventory(); ram=r.get('unified_memory_bytes'); disk=r['disk_for_project_bytes']['free']
if ram is None or ram < 24*2**30: raise SystemExit('Blocked: requires verified 24 GiB unified RAM')
if disk < 12*2**30: raise SystemExit('Blocked: requires 12 GiB free disk')
print('Preflight passed; proceeding with 10-step experimental candidate')
PY
command -v mlx_lm.lora >/dev/null || { echo 'mlx_lm.lora missing' >&2; exit 2; }
ID="${RX_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
[[ "$ID" =~ ^[A-Za-z0-9._-]+$ ]] || { echo 'Invalid run ID' >&2; exit 2; }
OUT="runtime/adapters/qwen3-v03-pilot-$ID"
[[ ! -e "$OUT" ]] || { echo "Refuse overwrite: $OUT" >&2; exit 2; }
mkdir -p "$OUT" reports
MODEL=mlx-community/Qwen3-4B-Instruct-2507-4bit
CMD=(mlx_lm.lora --model "$MODEL" --train --data data/lora_v03_pilot \
 --fine-tune-type lora --mask-prompt --iters 10 --batch-size 1 --num-layers 4 \
 --max-seq-length 384 --grad-checkpoint --learning-rate 1e-6 \
 --steps-per-report 5 --steps-per-eval 5 --save-every 5 --adapter-path "$OUT")
printf '%q ' "${CMD[@]}" > "$OUT/run_command.txt"; printf '\n' >> "$OUT/run_command.txt"
echo "Training 10 steps ONLY: $OUT"
"${CMD[@]}" 2>&1 | tee "reports/v03-train-$ID.log"
[[ -f "$OUT/adapters.safetensors" ]] || { echo 'No saved adapter file' >&2; exit 3; }
# Validation only; the untouched TEST split is reserved for a later gate.
BASE="reports/v03-$ID-validation-base.json"
TUNED="reports/v03-$ID-validation-tuned.json"
SMOKE_BASE="reports/v03-$ID-smoke-base.json"
SMOKE_TUNED="reports/v03-$ID-smoke-tuned.json"
for file in "$BASE" "$TUNED" "$SMOKE_BASE" "$SMOKE_TUNED"; do
 [[ ! -e "$file" ]] || { echo "Refuse overwrite: $file" >&2; exit 2; }
done
revolution-x bench --model "$MODEL" --data data/lora_v03_pilot/valid_qa.json --temperature 0 --max-tokens 128 --output "$BASE"
revolution-x bench --model "$MODEL" --adapter "$OUT" --data data/lora_v03_pilot/valid_qa.json --temperature 0 --max-tokens 128 --output "$TUNED"
revolution-x bench --model "$MODEL" --data data/eval_smoke.json --temperature 0 --max-tokens 128 --output "$SMOKE_BASE"
revolution-x bench --model "$MODEL" --adapter "$OUT" --data data/eval_smoke.json --temperature 0 --max-tokens 128 --output "$SMOKE_TUNED"
python - "$BASE" "$TUNED" "$SMOKE_BASE" "$SMOKE_TUNED" "reports/v03-$ID-summary.json" <<'PY'
import json,sys
from pathlib import Path
base,tuned,smoke_base,smoke_tuned=[json.loads(Path(s).read_text()) for s in sys.argv[1:5]]
for a,b in ((base,tuned),(smoke_base,smoke_tuned)):
    if (a.get('model_id') != b.get('model_id') or
        a.get('dataset_sha256') != b.get('dataset_sha256') or
        [(x['id'],x['expected']) for x in a['items']] != [(x['id'],x['expected']) for x in b['items']]):
        raise SystemExit('Not a comparable test!')
    for key in ('temperature','max_tokens'):
        if a.get('metadata',{}).get(key)!=b.get('metadata',{}).get(key):
            raise SystemExit('Generation parameters differ')
invalid=lambda xs:sum((not x['predicted'].strip()) or ('<tool_call>' in x['predicted']) or ('</tool_call>' in x['predicted']) for x in xs)
regressions=sum(a['correct'] and not b['correct'] for a,b in zip(base['items'],tuned['items']))
smoke_regressions=sum(a['correct'] and not b['correct'] for a,b in zip(smoke_base['items'],smoke_tuned['items']))
passes=(tuned['accuracy'] >= base['accuracy']+0.02 and smoke_regressions==0
        and invalid(tuned['items'])==0 and invalid(smoke_tuned['items'])==0)
obj={'n':len(base['items']), 'validation_base_accuracy':base['accuracy'],
     'validation_candidate_accuracy':tuned['accuracy'], 'validation_regressions':regressions,
     'candidate_empty_or_tool_markup':invalid(tuned['items']),
     'smoke_base_accuracy':smoke_base['accuracy'], 'smoke_candidate_accuracy':smoke_tuned['accuracy'],
     'smoke_regressions':smoke_regressions, 'passes_validation_screen':passes,
     'promoted':False,'warning':'Synthetic validation only. General performance is unproven; test set remains reserved.'}
p=Path(sys.argv[5]);p.write_text(json.dumps(obj,indent=2)+'\n')
print('SUMMARY:',p)
print(json.dumps(obj,indent=2))
PY
echo 'Done; NO candidate automatically promoted. Preserve all prior adapters.'
