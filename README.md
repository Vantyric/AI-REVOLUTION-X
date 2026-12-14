# AI REVOLUTION-X · RX Genesis Cognition 1.9

**Final experimental research release.** Owner-led active development has ended. Researchers and community forks are welcome. This compact model makes frequent mistakes even on simple requests. The independent path runs entirely on CPU without a remote service, reference model or credentials.

**إصدار بحثي تجريبي نهائي.** انتهى التطوير النشط من المالك. المشروع متاح للبحث والتفريع. النموذج المستقل صغير ويخطئ حتى في أسئلة بسيطة، ويعمل محلياً دون حساب أو مرجع خارجي.

[Release](https://github.com/Vantyric/AI-REVOLUTION-X/releases/tag/v1.9-final) · [Research / البحث](docs/v19/REVOLUTION-X-V19-HANDOVER.md) · [Model](MODEL-CARD.md) · [Install](INSTALLATION.md) · [Restore](RESTORE.md)

Use a fresh checkout on Apple Silicon with Python 3.12 and a free port 8742. The install step downloads PyTorch. Both inference checkpoints are bundled. Subsequent independent use is offline.

استخدم مجلداً جديداً على جهاز Apple Silicon مع Python 3.12. يحتاج التثبيت إلى الإنترنت لجلب المكتبات. الوزنان مرفقان ويمكن فصل الشبكة بعد التثبيت.

    git clone --branch v1.9-final https://github.com/Vantyric/AI-REVOLUTION-X.git rx19
    cd rx19
    ./install-cognition.sh
    .venv/bin/python cognition/server.py

Open http://localhost:8742 and stop the foreground process with Ctrl+C. Alternatively on macOS double-click RX-GENESIS-COGNITION-WEB.command after installation. Stop that background instance with `launchctl remove local.revolution-x.cognition19.$UID`.

افتح الرابط المحلي وأوقف الخادم الأمامي بالضغط على Ctrl+C. يمكن تشغيل المشغّل بالنقر المزدوج بدلاً من تشغيل الخادم اليدوي. لا تشغّل نسختين على المنفذ نفسه.
Cognition 1.9 · 1,001,440 parameters · seed 1901 · step 5120. Character Transformer with three 176-wide blocks, four heads, tied embeddings, 256 positions. 16/29 exact on **selection** paraphrases. No claim of general reasoning or superiority to protected PRIME. See docs/v19 for failures. The optional intent network has 98,744 parameters and calls ordinary integer arithmetic. It can misroute negated requests.

النموذج مستقل من الصفر. طابقت إجاباته 16 من 29 صياغة استُعملت لاختيار الوزن، وهذا لا يثبت التعميم. لا يحل محل PRIME. الحساب في وضع الأدوات برمجي وقد يُستدعى في طلب منفي. لا تعتمد على الإجابات في قرارات مهمة.
Independent streams generated characters. Each turn stands alone. Tools tries an integer operation before generation. Research shows the predicted intent and an uncalibrated score. Learning offers one isolated 80-step digit classifier trial per process with consent. Use even or high. Trials stay under runtime/sessions and are never loaded automatically. Synergy and Reference need explicit confirmation. Reference requires a separately licensed compatible small local Qwen3 safetensors directory in RX_REFERENCE and optional Transformers. This path is unverified in the public build. The historical MLX downloads are separate. Do not expose this single-user service to a network.

اختر Independent للتوليد، أو Tools لتجربة 81 + 9، أو Research لفحص النية. الرسائل مستقلة وقد لا يولد النموذج نصاً مفيداً. اكتب «طور نفسك» لعرض خيار اختبار الزوجية ثم وافق فقط إذا أردت تدريب مصنّف صغير معزول. لا تتغير أوزان المحادثة. المرجع اختياري وغير مرفق. الزر يوقف استقبال البث وقد تُكمل العمليات القصيرة عملها قبل كشف الانقطاع.


---

## Legacy archive

# AI REVOLUTION X

A local-first AI research project for reproducible model training, Arabic
evaluation and resource-aware inference. The 1.0 Research Preview uses the
pinned Qwen3-4B-Instruct-2507 4-bit foundation, includes optional document
retrieval, and keeps research adapters and independent Scratch experiments
under separate acceptance rules.

[Quick start](QUICKSTART.md) · [العربية](README.ar.md) · [Installation](INSTALLATION.md) ·
[API](API_REFERENCE.md) · [Measured research](docs/v10_research_report_en.md) ·
[Restoration](RESTORATION.md)

## v0.9 research history

A local model engineering lab with actual LoRA weight updates, an independent
Scratch decoder, measured inference experiments and a guarded chat/API product.
The operational foundation remains Qwen3-4B-Instruct-2507-4bit. Research adapters
require independent evidence before adoption. No public deployment is claimed.

v0.9 expands verified mixed-domain data, repairs Unicode JSONL ingestion and
bounded code grading, tests generation-based retention controls, measures
Scratch objectives and scale, and prepares lossless MLX-to-PEFT research export.
See the [measured report](docs/v09_research_report_en.md),
[Arabic report](docs/v09_measured_ar.md), [protocol](docs/v09_protocol.md),
[reproduction guide](docs/v09_reproduction.md), [architecture](ARCHITECTURE.md),
and [research evidence registry](docs/measurements/v09/registry.json).

The [v0.8 protocol](docs/v08_protocol.md),
[reproduction guide](docs/v08_reproduction.md) and
[research ledger](docs/v08_research_ledger.md) remain available.
Previous [v0.7 serving approval](docs/v07_protocol.md) is preserved.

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

The launcher uses the audited assistant-only MLX trainer with LoRA on a 4-bit quantized model. It trains adapter weights, **not the frozen 4B base weights**. Full fine-tuning is a separate high-memory engineering task. Default demonstration: synthetic English arithmetic, 60 updates, one sequence per update, 4 Q/V LoRA-modified layers, maximum sequence length 512. The demo is to validate machinery, not to claim higher intelligence.

```bash
source .venv/bin/activate
bash scripts/train_adapter.sh
# Use the unique path printed by the script, e.g.:
bash scripts/eval_adapter.sh runtime/adapters/qwen3-4b-YYYYMMDDTHHMMSSZ
```

The audited trainer requires at least 6 GiB reclaimable memory before loading, caps the MLX allocator at 12 GiB and stops for low reclaimable memory, excessive swap growth, process RSS, nonfinite loss or repeated validation regression. These are resource guards, not a guarantee that every 24 GiB machine can run every workload. Independent generation gates determine weight acceptance.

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

