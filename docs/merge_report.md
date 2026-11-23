# AI REVOLUTION X — evidence-based merge record

Source A: `/mnt/data/AI-REVOLUTION-X` — existing richer editable source package. Source B: prior `ai-revolution-x-v0.1(1).zip` retrieved from the user's Library; archive was extracted to a separate temporary merge-input folder. **No original ZIP bytes were modified and no other projects were touched.**

| Archive component | Existing component | Merge resolution |
|---|---|---|
| `scripts/doctor.py` | `src/revolution_x/doctor.py` | Retained more comprehensive machine report and existing RAM/disk training guard; no redundant doctor script. |
| `scripts/chat.sh` | `src/revolution_x/cli.py` + `llm.py` | Retained multi-command Python chat, adapter path support and optional SQLite memory; same model. |
| `scripts/train_demo.sh` | `scripts/train_adapter.sh` | Retained MLX QLoRA training, added selectable data, unique run paths, no overwrite and adapter-state evidence. |
| `scripts/evaluate.py` | `src/revolution_x/eval.py` | Ported robust numeric parser and JSONL test support; retained model+settings+dataset-hash comparison. |
| `scripts/build_demo_data.py` | `scripts/prepare_lora_data.py` | Preserved Arabic-language generator behavior in new `scripts/prepare_arabic_data.py`, split as separate 80/20/20 chat data, without duplicating English generator. |
| `tests/test_pipeline.py` | empty tests dir | Integrated archived split/answer checks and added CPU runtime, memory, evaluation and Scratch tests. |
| ZIP setup and README | Mac setup script, missing README | One setup path: `scripts/setup_mac.sh` with no `.venv` overwrites. Wrote unified docs. |
| ZIP contained no Scratch model | existing `scratch.py` | Kept fully and added causal masking tests. |

## Non-claims and limitations

No model weights or Mac GPU were available to this Linux container, so Qwen3-4B loading and genuine 4B QLoRA training require local validation. Adaptation creates *new adapter weights* while base pretrained weights stay frozen. Scratch trains *newly initialized weights* and has its own checkpoint. Both demo datasets are deliberately tiny and insufficient to prove model improvement.

## Baseline and reproducibility gates

1. `revolution-x doctor` on Mac — actual memory/disk report.
2. `revolution-x bench` base model, save results on untouched test data.
3. `scripts/train_adapter.sh` — creates new adapter (not guaranteed quality gain).
4. `scripts/eval_adapter.sh` — base vs adapter with consistent model ID, dataset bytes, temperature and token budget.
5. Keep failed runs and their logs; never substitute claimed results for measured output.

## External compatibility evidence

- MLX model repo: https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit
- MLX-LM training parameters and chat datasets: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md
- Dependency release pin: https://pypi.org/project/mlx-lm/0.32.2/
