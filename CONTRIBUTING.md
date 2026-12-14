# RX 1.9 · CONTRIBUTING

Fork the final tag and include paired tests, license provenance and failures.

فرّع الوسم وأرفق الاختبارات ومصادر البيانات ونتائج الفشل.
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


---

## Legacy archive

# Contributing to REVOLUTION-X

Use Python 3.12 and run `python -m pytest -q` for changes to the full
research checkout. See [reproduction](docs/v06_reproduction.md) for dependencies.
For model experiments, record the base revision, dataset split hashes, seed,
training recipe, paired case outcomes and hardware. Keep confirmation sets out
of tuning. Record negative results as well as gains.
