# RX 1.9 · REPRODUCIBILITY

Run from the repository root after installation. Use a different output directory for each invocation. The budget is total processed positions including masked inputs.

شغّل من جذر المشروع بعد التثبيت. استعمل وجهة جديدة في كل مرة. الميزانية الكلية تشمل مواضع السؤال التي لا تدخل في الخسارة.

    .venv/bin/python cognition/check.py
    .venv/bin/python cognition/benchmark.py
    .venv/bin/python cognition/replay.py replay-demo
    .venv/bin/python cognition/train.py stage-one 5242880
    .venv/bin/python cognition/train.py stage-two 10485760 stage-one/2560.pt
    mkdir gate-demo
    .venv/bin/python cognition/skills.py gate-demo

Use only trusted checkpoints. The inference export contains no optimizer. The replay test compares a four-step run with a two-step continuation, including random state. See scripts/rx_v19_*.py for lab recipes. Historical scripts and tests may require private research banks, previous runtimes or MLX. Use cognition/ for the self-contained public experiment. The legacy 1.0 wheel does not install this research track.

استعمل نقاط حفظ موثوقة فقط. وزن الاستدلال لا يحتوي على المحسّن. يقارن اختبار الاستئناف المسارين مع العشوائية. التجارب التاريخية قد تحتاج مدخلات خاصة، بينما مسار cognition مستقل عن الأرشيف.
Cognition 1.9 · 1,001,440 parameters · seed 1901 · step 5120. Character Transformer with three 176-wide blocks, four heads, tied embeddings, 256 positions. 16/29 exact on **selection** paraphrases. No claim of general reasoning or superiority to protected PRIME. See docs/v19 for failures. The optional intent network has 98,744 parameters and calls ordinary integer arithmetic. It can misroute negated requests.

النموذج مستقل من الصفر. طابقت إجاباته 16 من 29 صياغة استُعملت لاختيار الوزن، وهذا لا يثبت التعميم. لا يحل محل PRIME. الحساب في وضع الأدوات برمجي وقد يُستدعى في طلب منفي. لا تعتمد على الإجابات في قرارات مهمة.


---

## Legacy archive

# v0.9 reproduction

Start from `caf7fee83c1aad41c1535c3f3525df8300af9ff2`, preserved by
`safety/pre-v09-caf7fee`. Source, training weights, optimizer/RNG state and
evidence have separate local review archives with SHA-256 manifests.
Use [v0.9 reproduction](docs/v09_reproduction.md),
[fixed protocol](docs/v09_protocol.md) and the final delivery receipt.
The independent Scratch run reproduces the recorded seed-909 tensors exactly
on the measured CPU stack. A tiny CPU Qwen3 model loads the PEFT export and
verifies projection equivalence; full Linux/CUDA execution is deferred.

# Reproducibility

The v0.8 starting point is Git commit 8dbc90c, protected by
safety/pre-v08-8dbc90c. Older bdeb0ca and c35e12e remain in history.

Use docs/v08_protocol.md for the frozen gates and docs/v08_reproduction.md for
local execution. Experiment reports include source, model, data, dependency,
checkpoint and resource fingerprints. Preserve both the JSON registry and the
per-request generation journals when reviewing a result.

SFT compares two independent seeds. Preservation ablation and the curriculum
arm retain explicit optimizer budgets. Curriculum ordering changes the sampled
token count and is reported with that count. Distillation changes only verified
training responses. DPO is a small feasibility trial. A successful loss curve
must still pass generation evaluation.

The final independent test requires a frozen candidate and a passed confirmation.
Historical v0.7 confirmation sets are exposed research artifacts. Public slices
can have upstream pretraining contamination and do not substitute for the local
gates. Family-group bootstrap controls correlation among synthetic variants.

The tested resume control is bitwise equal on the recorded Mac and software
versions. Cross-platform bitwise identity is unverified. Report any differences
when reproducing on different MLX kernels, hardware, templates or quantization.
