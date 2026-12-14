# RX 1.9 · RESTORE

Use a fresh checkout on Apple Silicon with Python 3.12 and a free port 8742. The install step downloads PyTorch. Both inference checkpoints are bundled. Subsequent independent use is offline.

استخدم مجلداً جديداً على جهاز Apple Silicon مع Python 3.12. يحتاج التثبيت إلى الإنترنت لجلب المكتبات. الوزنان مرفقان ويمكن فصل الشبكة بعد التثبيت.

    git clone --branch v1.9-final https://github.com/Vantyric/AI-REVOLUTION-X.git rx19
    cd rx19
    ./install-cognition.sh
    .venv/bin/python cognition/server.py

Open http://localhost:8742 and stop the foreground process with Ctrl+C. Alternatively on macOS double-click RX-GENESIS-COGNITION-WEB.command after installation. Stop that background instance with `launchctl remove local.revolution-x.cognition19.$UID`.

افتح الرابط المحلي وأوقف الخادم الأمامي بالضغط على Ctrl+C. يمكن تشغيل المشغّل بالنقر المزدوج بدلاً من تشغيل الخادم اليدوي. لا تشغّل نسختين على المنفذ نفسه.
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
