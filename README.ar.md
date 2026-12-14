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
Independent streams generated characters. Each turn stands alone. Tools tries an integer operation before generation. Research shows the predicted intent and an uncalibrated score. Learning offers one isolated 80-step digit classifier trial per process with consent. Use even or high. Trials stay under runtime/sessions and are never loaded automatically. Synergy and Reference need explicit confirmation. Reference requires a separately licensed compatible small local Qwen3 safetensors directory in RX_REFERENCE and optional Transformers. This path is unverified in the public build. The historical MLX downloads are separate. Do not expose this single-user service to a network.

اختر Independent للتوليد، أو Tools لتجربة 81 + 9، أو Research لفحص النية. الرسائل مستقلة وقد لا يولد النموذج نصاً مفيداً. اكتب «طور نفسك» لعرض خيار اختبار الزوجية ثم وافق فقط إذا أردت تدريب مصنّف صغير معزول. لا تتغير أوزان المحادثة. المرجع اختياري وغير مرفق. الزر يوقف استقبال البث وقد تُكمل العمليات القصيرة عملها قبل كشف الانقطاع.


---

## Legacy archive

# REVOLUTION-X بالعربية

التشغيل المحلي يشمل المحادثة والحاسبة والاسترجاع من ملفات نصية يحددها
المشغّل. مسار Scratch مستقل عن أوزان الأساس. تجد شرح تثبيت النموذج،
وتجارب الأوزان، وقرارات القبول في الروابط التالية.

- [دليل المشروع بالعربية](README_AR.md)
- [البدء السريع](QUICKSTART.md)
- [تقرير نتائج v1.0](docs/v10_measured_ar.md)
- [التثبيت والتحقق من الأوزان](INSTALLATION.md)
