from pathlib import Path
import json
P=Path('runtime/v19')
pub=P/'public'
c=json.load((P/'selected.json').open())
head="""# AI REVOLUTION-X · RX Genesis Cognition 1.9

**Final experimental research release.** Owner-led active development has ended. Researchers and community forks are welcome. This compact model makes frequent mistakes even on simple requests. The independent path runs entirely on CPU without a remote service, reference model or credentials.

**إصدار بحثي تجريبي نهائي.** انتهى التطوير النشط من المالك. المشروع متاح للبحث والتفريع. النموذج المستقل صغير ويخطئ حتى في أسئلة بسيطة، ويعمل محلياً دون حساب أو مرجع خارجي.

[Release](https://github.com/Vantyric/AI-REVOLUTION-X/releases/tag/v1.9-final) · [Research / البحث](docs/v19/REVOLUTION-X-V19-HANDOVER.md) · [Model](MODEL-CARD.md) · [Install](INSTALLATION.md) · [Restore](RESTORE.md)

"""
quick="""Use a fresh checkout on Apple Silicon with Python 3.12 and a free port 8742. The install step downloads PyTorch. Both inference checkpoints are bundled. Subsequent independent use is offline.

استخدم مجلداً جديداً على جهاز Apple Silicon مع Python 3.12. يحتاج التثبيت إلى الإنترنت لجلب المكتبات. الوزنان مرفقان ويمكن فصل الشبكة بعد التثبيت.

    git clone --branch v1.9-final https://github.com/Vantyric/AI-REVOLUTION-X.git rx19
    cd rx19
    ./install-cognition.sh
    .venv/bin/python cognition/server.py

Open http://localhost:8742 and stop the foreground process with Ctrl+C. Alternatively on macOS double-click RX-GENESIS-COGNITION-WEB.command after installation. Stop that background instance with `launchctl remove local.revolution-x.cognition19.$UID`.

افتح الرابط المحلي وأوقف الخادم الأمامي بالضغط على Ctrl+C. يمكن تشغيل المشغّل بالنقر المزدوج بدلاً من تشغيل الخادم اليدوي. لا تشغّل نسختين على المنفذ نفسه.
"""
model=f"""Cognition 1.9 · {c['params']:,} parameters · seed {c['seed']} · step {c['step']}. Character Transformer with three 176-wide blocks, four heads, tied embeddings, 256 positions. {c['hits']}/29 exact on **selection** paraphrases. No claim of general reasoning or superiority to protected PRIME. See docs/v19 for failures. The optional intent network has 98,744 parameters and calls ordinary integer arithmetic. It can misroute negated requests.

النموذج مستقل من الصفر. طابقت إجاباته {c['hits']} من 29 صياغة استُعملت لاختيار الوزن، وهذا لا يثبت التعميم. لا يحل محل PRIME. الحساب في وضع الأدوات برمجي وقد يُستدعى في طلب منفي. لا تعتمد على الإجابات في قرارات مهمة.
"""
use="""Independent streams generated characters. Each turn stands alone. Tools tries an integer operation before generation. Research shows the predicted intent and an uncalibrated score. Learning offers one isolated 80-step digit classifier trial per process with consent. Use even or high. Trials stay under runtime/sessions and are never loaded automatically. Synergy and Reference need explicit confirmation. Reference requires a separately licensed compatible small local Qwen3 safetensors directory in RX_REFERENCE and optional Transformers. This path is unverified in the public build. The historical MLX downloads are separate. Do not expose this single-user service to a network.

اختر Independent للتوليد، أو Tools لتجربة 81 + 9، أو Research لفحص النية. الرسائل مستقلة وقد لا يولد النموذج نصاً مفيداً. اكتب «طور نفسك» لعرض خيار اختبار الزوجية ثم وافق فقط إذا أردت تدريب مصنّف صغير معزول. لا تتغير أوزان المحادثة. المرجع اختياري وغير مرفق. الزر يوقف استقبال البث وقد تُكمل العمليات القصيرة عملها قبل كشف الانقطاع.
"""
train="""Run from the repository root after installation. Use a different output directory for each invocation. The budget is total processed positions including masked inputs.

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
"""
data="""MIT applies to the original software, authored synthetic examples and the two new original weight exports only within their respective scope. 1,801 training pairs, 29 development pairs. Do not treat repeated topic variants or repeated number patterns as independent human trials. No third-party model weights, Wikimedia dumps or private banks in this training set. See THIRD_PARTY_NOTICES.md. For optional historical MLX comparison snapshots review configs/reference-revisions.json and each source license before using scripts/fetch_reference_models.py with huggingface_hub. This downloads several GB and checks shard hashes.

ترخيص MIT للأعمال الأصلية والوزنين الجديدين من بياناتنا فقط. لا يُنقل هذا الترخيص إلى Qwen أو مصادر الغير. المجموعة اصطناعية محدودة ومتقاربة الصياغات. لا تحتاج أي تنزيل لنماذج خارجية لتشغيل المسار المستقل.
"""
secure="""Keep the server on loopback. Do not proxy to LAN or paste sensitive data. Verify the release SHA-256 list before running code. Report issues privately via GitHub security reporting if enabled and never post secrets or private examples.

أبقِ الخادم محلياً وتحقق من البصمات قبل التنفيذ. لا تشارك الأسرار أو بيانات الاختبار الخاصة في البلاغات.
"""
pages={'README':head+quick+model+use,'README.ar':head+quick+use,'README_AR':head+quick+use,'INSTALLATION':quick,'USER-GUIDE':use+quick,'DEVELOPER-GUIDE':train+secure,'ARCHITECTURE':model+use,'MODEL-CARD':model+data,'DATA-CARD':data,'CONTRIBUTING':'Fork the final tag and include paired tests, license provenance and failures.\n\nفرّع الوسم وأرفق الاختبارات ومصادر البيانات ونتائج الفشل.\n'+train,'SECURITY':secure,'REPRODUCIBILITY':train+model,'RESTORE':quick+train,'CHANGELOG':'Final 1.9 adds original standalone weights, local streaming, optional routing, a learning lab and reproducible research tables.\n\nأضيف التوليد المستقل والبث والتوجيه الاختياري ومختبر التعلم وتقارير التجارب.\n'+model}
for name,body in pages.items():
 f=pub/(name+'.md')
 old=f.read_text() if f.exists()else ''
 if '## Legacy archive' in old:old=old.split('## Legacy archive\n\n')[-1]
 elif old.startswith('# RX 1.9 ·'):old=''
 f.write_text((''if name.startswith('README')else '# RX 1.9 · '+name+'\n\n')+body+('\n\n---\n\n## Legacy archive\n\n'+old if old else ''))
f=pub/'NOTICE'
if 'Cognition 1.9' not in f.read_text():f.write_text(f.read_text()+'\nCognition 1.9 original cognition.pt and operations.pt are released under MIT. Mixed-source research checkpoints are excluded.\n')
