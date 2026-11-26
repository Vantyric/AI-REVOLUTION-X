# AI REVOLUTION X — local research v0.8

The local v0.8 program includes verified mixed-domain data, resumable LoRA,
base-distribution preservation, a qualified local teacher, preference-learning
feasibility, shared-depth Scratch and explicit cache diagnostics. Generation
scores and operational adoption decisions are recorded separately.

See the [v0.8 research protocol](docs/v08_protocol.md),
[reproduction guide](docs/v08_reproduction.md),
[research ledger](docs/v08_research_ledger.md), and [Arabic overview](README_AR.md).
Previous [v0.7 reproduction and serving approval](docs/v07_protocol.md) is preserved.

## v0.6

`revolution-x-serve` serves the bundled chat UI and a text API. The portable
backend loads a local Transformers model on CPU or CUDA. The MLX backend uses
Apple Silicon. See [reproduction and deployment](docs/v06_reproduction.md) and
[التشغيل بالعربي](docs/v06_start_ar.md). The [model card](docs/v06_model_card.md)
identifies the bounded routing task and base model.

See the [v0.5 protocol](docs/v05_protocol.md) before training: the new audited path
corrects chat supervision and excludes padding targets. The base remains active;
all adapters are experimental until independent tests justify a change.

A real, local-first language-model engineering repository for **Apple Silicon**, with three distinct tracks:

1. **Qwen3-4B-Instruct-2507-4bit** from MLX Community: open-weight baseline, not our pretrained base weights.
2. **REVOLUTION-X adapters**: actual LoRA/QLoRA weight updates on that base, versioned per run, evaluated against the untouched baseline.
3. **REVOLUTION-X Scratch**: our own small byte-level causal Transformer trained from randomly initialized weights. It is *not* a ready chat model.

The quick-check-only model is `mlx-community/Qwen2.5-0.5B-Instruct-4bit`.

## 1. Prerequisites and safe setup (on your own Mac)

Apple Silicon macOS, internet access for pip/model downloads, Python >=3.11, and adequate RAM/SSD are required. This repository does not know the RAM installed in your Mac until you run the hardware check locally. No `sudo`, no destructive disk changes, and no external API keys are used. First run downloads model weights from Hugging Face. Expect several GB of model files, plus temporary cache; leave substantial free storage.

```bash
cd ~/AI-REVOLUTION-X                  # or the directory where you extracted the ZIP
bash scripts/setup_mac.sh
source .venv/bin/activate
revolution-x doctor --output reports/mac_hardware.json
revolution-x ask --prompt 'عرّف نفسك باختصار'
revolution-x chat
```

Setup deliberately refuses to overwrite a preexisting `.venv` folder; activate it manually and update dependencies only after inspecting it. To test a small model without downloading 4B weights:

```bash
revolution-x ask --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --prompt 'Hi'
```

Run the included small held-out baseline (8 deliberately easy QA questions):

```bash
revolution-x bench --output reports/qa_base.json
```

## 2. Fine-tune actual adapter weights on the Mac

The script uses `mlx_lm.lora` in QLoRA mode (LoRA training on a 4-bit quantized model). It trains adapter weights, **not the frozen 4B base weights**. Full fine-tuning is a separate high-memory engineering task. Default run: synthetic English arithmetic, 60 iterations, batch 1, 4 LoRA-modified layers, context 256. The demo is to validate machinery, not to claim higher intelligence.

```bash
source .venv/bin/activate
bash scripts/train_adapter.sh
# Use the unique path printed by the script, e.g.:
bash scripts/eval_adapter.sh runtime/adapters/qwen3-4b-YYYYMMDDTHHMMSSZ
```

The training script blocks below 16 GiB unified RAM, and below 24 GiB unless you explicitly set `RX_ALLOW_LOW_MEMORY_LORA=1`. These are conservative admission guards, **not** a claim that 24 GiB always succeeds. It also requires >=12 GiB free disk. Monitor Memory Pressure and swap on macOS during training.

To train on the *separate archived Arabic demo* (not merged into English train data):

```bash
python scripts/prepare_arabic_data.py --output data/lora_arithmetic_ar
RX_LORA_DATA=data/lora_arithmetic_ar bash scripts/train_adapter.sh
# IMPORTANT: evaluate against its untouched test split, not train examples
bash scripts/eval_adapter.sh runtime/adapters/qwen3-4b-YOUR_RUN_ID data/lora_arithmetic_ar/test.jsonl
```

For baseline/adapter apples-to-apples measurement, `scripts/eval_adapter.sh` generates paired reports and refuses to compare mismatching model IDs, datasets or decoding settings. The generated files in `runtime/adapters/` are not included in version control. Adapter existence by itself is not evidence of improvement. **Never use these tiny demo questions to claim GPT/Claude/Gemini parity.**

## 3. Independently train REVOLUTION-X Scratch (CPU/MPS)

PyTorch version with causal masking, train/valid/test, checkpointing, resumable optimizer and RNG, and a model architecture configurable by hidden width, head count, depth, and context:

```bash
source .venv/bin/activate
python -m revolution_x.scratch train --steps 80 --device auto \
  --output runtime/scratch-v0.1.pt --report reports/scratch_train.json
python -m revolution_x.scratch sample --checkpoint runtime/scratch-v0.1.pt --prompt '12+7='
```

A **CPU-trained 21,728-parameter toy checkpoint** from a real 150-step training run is also bundled as `artifacts/revolution_x_scratch_cpu_demo_v0.1.pt` (see `docs/verification_2026-11-23.md`). You can sample it immediately with `python -m revolution_x.scratch sample --checkpoint artifacts/revolution_x_scratch_cpu_demo_v0.1.pt --prompt "12+7="`. The `Scratch` corpus is synthetic byte-level addition. The sampled output was nonsense, so it is **not** an arithmetic-capable model yet.

## 4. Memory (opt-in, entirely local)

```bash
revolution-x remember 'My favorite programming language is Python'
revolution-x recall Python
revolution-x chat --use-memory
```

Memory is explicit, searchable SQLite. It is NOT long-context fine-tuning or online modification of model weights. `revolution-x forget ID` deletes one stored note.

## 5. Engineering tests

```bash
source .venv/bin/activate
python -m pytest -q
python -m compileall -q src scripts tests
```

On machines without MLX, CPU-only unit tests (especially `Scratch`) can execute, but **Qwen inference, Apple memory load, and real LoRA training have NOT been tested there**. The hardware report describes the executing machine only; do not mistake Linux container measurements for the Mac's measurements.

## 6. Directory map

```text
AI-REVOLUTION-X/
  src/revolution_x/    # model runtime, evaluation, local memory, Scratch, doctor
  scripts/             # Mac install, QLoRA training, compare, Arabic demo converter
  configs/             # canonical model IDs and defaults
  data/                # independent synthetic QA/chat demo datasets + provenance
  tests/               # Python test suite
  docs/                # merge decisions + real CPU test report
  artifacts/           # one tiny CPU-trained scratch proof checkpoint
  reports/             # reports generated only by actual runs (ignored in Git)
  runtime/             # local adapters, scratch checkpoints, memory DB (ignored)
  pyproject.toml
```

## Model and licensing

- The project code is MIT. External base model Qwen3-4B-Instruct-2507 and MLX conversion are Apache-2.0; preserve their notices when redistributing.
- Model: https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit
- MLX LoRA docs: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md
- Software stack `mlx-lm[train]==0.32.2`; non-Mac CPUs can run PyTorch Scratch tests using the optional `scratch` extra.
- No API calls to GPT/Claude/Gemini; fair comparisons need fixed test samples, same data access/budgets, disclosed model versions, and measured uncertainty.

Local 4B and 9B inference and real LoRA updates have been measured on Apple M4 Pro with 24 GiB unified memory. Full external Linux/CUDA acceptance is deferred. Exact per-run data, weights and resource fingerprints accompany the research reports.
# Historical v0.5 research

The production model remains the unmodified Qwen base. No adapter is automatically
accepted. [The v0.5 protocol](docs/v05_protocol.md) documents the
measured template and padding-mask defects in the installed MLX-LM 0.32.2 path.
Use `scripts/rx_v08_train.py` and [the v0.8 protocol](docs/v08_protocol.md) for new
controlled trials. The familiar `scripts/train_adapter.sh` entry now uses this
audited trainer. Historical versioned scripts remain available for reproduction.

