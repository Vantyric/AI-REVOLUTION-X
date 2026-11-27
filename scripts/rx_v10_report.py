"""Render bilingual v1.0 research records from paired local outcomes."""
import json
from pathlib import Path
from statistics import median

from revolution_x.research import paired_comparison

REPORTS = Path("reports/v10")
ROOT = Path("runtime/v10")
DOMAINS = ("debug", "trace", "math", "logic", "iraqi", "instructions")

def read(path):
    return json.loads(Path(path).read_text())

def table(headers, rows):
    return ("| " + " | ".join(headers) + " |\n| " + " | ".join("---" for _ in headers) + " |\n" +
            "".join("| " + " | ".join(map(str, row)) + " |\n" for row in rows))

def percent(interval):
    return ", ".join(f"{v * 100:+.2f}" for v in interval)

def render():
    baseline = read(REPORTS / "base-development.json")
    rows = []
    for name in ("base", "mean", "project", "small", "four", "nine"):
        path = REPORTS / f"{name}-development.json"
        if not path.is_file():
            continue
        report = read(path)
        domains = report["domains"]
        comparison = paired_comparison(baseline, report, seed=1010)
        rows.append([name, *[f"{domains[d]['correct']}/{domains[d]['n']}" for d in DOMAINS],
                     sum(d["correct"] for d in domains.values()), f"{report['generation_seconds']:.2f}",
                     f"{report['peak_mlx_bytes']/1e9:.3f}", percent(comparison["grouped_ci95"])])
    scores = table(["Model", "Debug", "Trace", "Math", "Logic", "Iraqi", "JSON", "Correct /72",
                    "Seconds", "MLX GB", "Paired CI pp vs base"], rows)
    train = []
    for name in ("mean", "project"):
        report = read(f"runtime/adapters/v10-{name}-1010/experiment.json")
        train.append([name, report["config"]["updates"], report["trainable_parameters"], report["sequence_tokens"],
                      f"{report['adapter_delta_l2']:.6f}", f"{report['median_gradient_cosine']:.5f}",
                      report["conflicts"], f"{report['validation_nll_before']:.3f} → {report['validation_nll_after']:.3f}",
                      f"{report['wall_seconds']:.2f}", f"{report['peak_mlx_bytes']/1e9:.3f}",
                      f"{report['min_reclaimable_bytes']/1e9:.3f}"])
    training = table(["Arm", "Steps", "Parameters", "Tokens", "L2", "Median cosine", "Conflicts",
                      "Val NLL", "Seconds", "MLX GB", "Min reclaimable GB"], train)
    retained = []
    for version, old in (("v08", Path("reports/v08/base-development.json")),
                         ("v09", Path("reports/v09/base-development-scored.json"))):
        base = read(old)
        for name in ("mean", "project"):
            path = REPORTS / f"{name}-retention-{version}.json"
            if path.is_file():
                report = read(path)
                retained.append([version, name, sum(d["correct"] for d in base["domains"].values()),
                                 sum(d["correct"] for d in report["domains"].values()),
                                 ", ".join(f"{d} {base['domains'][d]['correct']}→{v['correct']}"
                                           for d, v in report["domains"].items()
                                           if v["correct"] < base["domains"][d]["correct"]) or "—"])
    retention = table(["Prior suite", "Arm", "Base correct", "Tuned correct", "Regression"], retained)
    scratch = read(ROOT / "scratch/decision.json")
    scratch_table = table(["Arm", "Seed", "Weights", "Unseen inputs", "Unseen programs", "Longer inputs", "Train s"], [
        [r["architecture"], r["seed"], r["parameters"], *["/".join(map(str, r["scores"][key]))
         for key in ("instances", "new-composition", "new-length")], f"{r['training_seconds']:.2f}"]
        for r in scratch["runs"]])
    copied = read(ROOT / "scratch-boundary/decision.json")
    copy_table = table(["Seed", "Old copy", "Boundary copy", "Parameters", "Weight L2", "Train s", "Paired CI pp"], [
        [seed, r["baseline"]["correct"], r["candidate"]["correct"], r["parameters"], f"{r['weight_delta_l2']:.6f}",
         f"{r['training_seconds']:.2f}", percent(r["paired"]["grouped_ci95"])] for seed, r in copied["runs"].items()])
    retrieval = read(REPORTS / "retrieval-eval.json")
    latency = [median(r[k]["seconds"] for r in retrieval["cases"]) for k in ("plain", "documents")]
    batch = read(REPORTS / "native-batch.json")
    modes = [[r["mode"], r["correct"], f"{r['seconds']:.2f}", f"{r['requests_per_second']:.3f}",
              f"{r['peak_mlx_bytes']/1e9:.3f}"] for r in batch["modes"]]
    followup = REPORTS / "native-batch-bucketed.json"
    if followup.is_file():
        r = read(followup)
        modes.append(["length-bucketed batch4", r["correct"], f"{r['seconds']:.2f}", f"{r['requests_per_second']:.3f}",
                      f"{r['peak_mlx_bytes']/1e9:.3f}"])
    batch_table = table(["Mode", "Correct /32", "Wall seconds", "Requests/s", "MLX GB"], modes)
    confirm = read(REPORTS / "native-batch-confirm.json")
    dc = confirm["modes"]
    serial, batched = dc["serial"], dc["batch4"]
    confirmation = (f"{confirm['matches']}/{confirm['n']} exact visible-token matches | "
                    f"{serial['seconds']:.2f} → {batched['seconds']:.2f}s | "
                    f"{serial['peak_mlx_bytes']/1e9:.3f} → {batched['peak_mlx_bytes']/1e9:.3f} GB")
    common = f"""
### Qwen generation

{scores}
{retention}
{training}

### Scratch

{scratch_table}
{copy_table}

### Inference

{batch_table}
"""
    english = f"""# REVOLUTION-X 1.0 Research Preview candidate

The approved foundation is Qwen3-4B-Instruct-2507-4bit, pinned and SHA-256
verified. Two paired 48-step LoRA arms reached 25/72 on fresh development
against 22/72 for the untouched base, but both reduced traces from 1/12 to
0/12. A 4.17 percentage-point gain also misses the 5-point threshold.
Projection and ordinary averaging gave identical domain scores. The fixed
gate rejected both. v0.9 and v1.0 independent Qwen test sets stay sealed.

The new data adds 285 accepted authored rows to the v0.9 training snapshot
for 4,392 overall, with 24 validation, 72 development and two held-out sets
of 144. The debug scorer independently accepted 112 fixes and rejected their
broken counterparts within OS plus AST isolation. The evaluation uses
repeated task families with disjoint prompt instances and disjoint Iraqi
phrases. It has only 12 cases per domain and the debugging slice is again
at the base ceiling. Arabic labels remain synthetic.

Each arm uses the same 9,188 training sequence tokens, starting LoRA weights
and example plan. The projection follows the negative dot product idea
from [Gradient Surgery for Multi-Task Learning](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html).
Our one-sided variant protects the rehearsal direction in the raw combined
gradient. AdamW's transformation of that gradient and generated answers have
no preservation guarantee. Both arms hit 20/48 negative cosines and recorded
zero swap. A posthoc, deliberately limited audit finds 14 recoverable
baseline output-format cases and 9 for each adapter. This produces diagnostic
content counts of 36/72 and 34/72, with the original scores unchanged.

The 0.8B candidate was verified byte-for-byte after downloading
the pinned community conversion. Qwen3.5 has a different tokenizer vocabulary
from the current foundation (248,077 versus 151,669 including added tokens).
The standard same-token speculative route is inapplicable to this draft.
Foundation comparisons are small controlled diagnostic slices. The 9B scored
31/72 and the Qwen3.5-4B scored 29/72, both losing the reference's tracing hit.
The 0.8B scored 10/72 while using only 0.811 GB of peak MLX allocation.
These results and the previous retention risks do not support a new default.

Answer-only Transformer training improved exact output on unseen strings
in both Scratch seeds. It failed the longer sequences. A learned soft position
map then reached 384/384 on unseen programs and 228/384 on the initial long
slice. A further design uses explicit wrap, mirror, identity and destination
boundaries with 120 trainable parameters. Its learned weights reach 384/384
on a new 7–10-symbol set for both seeds against 228/384 for the frozen copy
control. This result relies on an explicit length and operation interface
and encoded geometric priors. It does not generalize to language. All arms
save weights, optimizer, RNG and the sample plan. A clean local copy of one
Scratch state reproduced the next stochastic update exactly.

Retrieval through the real model and API answered all 12 synthetic inventory
lookup requests with the correct document key, versus 0 without documents.
The correct source ranked first in all cases. Four documents carried a
synthetic attempted instruction; the exact marker appeared in zero answers.
This does not test general prompt-injection resistance. Median wall time was
{latency[0]:.3f}s without retrieval and {latency[1]:.3f}s with it, reflecting the
different output lengths. The successful path uses unchanged base weights.

Serial and mixed four-request batches returned identical visible tokens on
all 32 requests after aligning MLX's terminal stop-token conventions. The raw
0/32 comparison counted the terminal stop ID on the stream API only. Mixed
batches were slower with higher peak allocator usage. Native serial median
time to first token ranged 0.234–2.737 seconds over 79–1,135 median input tokens.
The length-bucketed follow-up was faster on those exposed cases. Its fresh
confirmation alternated run order across six blocks. The result was
{confirmation}. Both modes scored 0/24 against the strict number-only grader.
The match rate fails the activation gate. GB denotes
decimal MLX allocator bytes and is not full unified-memory residency.

{common}

### Validation and release scope

The installed 1.0.0rc1 wheel passed 113 CPU tests in the isolated review
environment. The real HTTP and MLX smoke verified the interface, calculator,
document answer and all 25 packaged source/web files. A real WebKit screenshot
was captured with the calculator result. Full external Linux/CUDA and Windows
verification remains unavailable. Public history preparation excludes reports,
private directives and old held-out payloads and removes operator paths and
personal author emails. The private commit history stays anchored at
`safety/pre-v10-f8ec218`.

The evidence supports stopping low-budget one-seed Qwen projection expansion
for this recipe. Fresh broader verified data and a less format-sensitive
protocol are needed before a new LoRA study. Higher Scratch parameter counts
were deferred while the main failure was extrapolation; explicit structure
proved more informative on this task. General language Scratch, larger data
quotas, new DPO/RL arms, extra open models and broad serving safety remain
unmeasured here. Publication and deletion status are in the delivery receipt.

[Measured Scratch and inference figures](measurements/v10/research-preview.pdf)

![Actual local UI](measurements/v10/local-interface.png)
"""
    arabic = f"""# تقرير REVOLUTION-X 1.0 Research Preview

بقي Qwen3-4B-Instruct-2507-4bit الأساس التشغيلي بعد التحقق من مراجعة
الأوزان وبصماتها. درّبت ذراعين LoRA من 48 تحديثاً لكل منهما، بالمثال
والتهيئة نفسيهما. سجّل كل منهما 25/72 مقابل 22/72 للأساس. تراجع تتبّع
الكود من 1/12 إلى 0/12، وكان المكسب العام 4.17 نقطة، دون الحدّ البالغ
5 نقاط. لم يتفوق إسقاط التدرج على المتوسط العادي في درجات أي مجال.
رُفض الاثنان وبقيت مجموعات الاختبار المستقلة للإصدارين مغلقة.

أضيفت 285 حالة مؤلفة إلى بيانات التدريب السابقة، فأصبح العدد 4,392.
تضم الجولة 24 مثال تحقق و72 تطويراً و144 للتأكيد و144 للاختبار النهائي.
تحقق المقيم المعزول من 112 إصلاحاً ورفض النسخ المعطوبة المقابلة. تتكرر
عائلات المسائل بين الأقسام وتختلف الحالات. انفصلت العبارات العراقية بين
الأقسام، وتسمياتها اصطناعية. بلغ الأساس سقف البرمجة 12/12 في هذه العينة
الضيقة، لذلك لا يمكن استخدامها لإثبات تحسن البرمجة.

بلغا 9,188 رمزاً في كل ذراع وتعارضت التدرجات في 20/48 تحديثاً لكليهما.
نفّذ الإسقاط حماية أحادية لاتجاه الاسترجاع على التدرج قبل AdamW، ولا
يضمن منع تراجع التوليد. انخفضت الخسارة في كليهما وبقي Swap صفراً.
وجد تشخيص التنسيق اللاحق 14 حالة مستعادة للأساس و9 لكل Adapter،
فتصبح أعداد المحتوى التشخيصية 36 و34 و34. لم تتغير درجات القبول.

في Scratch تحسّن Transformer بالإشراف على رموز الإجابة أمام نصوص لم
يرها بالبذرتين، لكنه أخفق عند زيادة الطول. حققت خرائط النسخ الأولى
384/384 على برامج جديدة و228/384 على الأطوال الجديدة في العينة الأولى.
بلغت النسخة ذات 120 معاملاً 384/384 مقابل 228/384 للبذرتين على عينة
جديدة بأطوال 7–10 رموز. تُعطى البنية طول المدخل ومعرّفات العمليات
ومزايا هندسية مسبقة وتتعلم خرائط المواضع. النتيجة تخص تحويل الرموز،
وتبقى الأوزان مستقلة عن Qwen. استعاد اختبار محلي نسخة من حالة Scratch
وأعاد خطوة محسن تالية مطابقة بالأوزان وRNG.

الاسترجاع من الوثائق رفع إجابات مفاتيح الجرد المؤلفة من 0/12 إلى 12/12،
مع إظهار مصدر كل جواب. لم يظهر مؤشر محاولة تغيير التعليمات في اختبار
المستندات الأربع. هذا قياس لنظام الاسترجاع على حالات محددة. وسيط زمن
الرد {latency[0]:.3f} ثانية دون وثائق و{latency[1]:.3f} معها، والأجوبة
ليست متساوية الطول.

تطابقت مخرجات الدفعات المختلطة مع التسلسل في 32/32 بعد توحيد حساب رمز
التوقف. أدى احتساب هذا الرمز من واجهة واحدة في القياس الخام إلى 0/32.
الدفعات المختلطة استغرقت وقتاً أطول واستهلكت ذاكرة أكبر. زمن أول رمز
وسيطاً للاستدلال التسلسلي 0.234–2.737 ثانية عبر أربع فئات سياق. لم يُفعل
مسار الدفعات تجريبياً بصورة افتراضية.

{common}

اجتازت Wheel 113 اختبار CPU في بيئة مراجعة مستقلة. تحقق فحص HTTP
فعلي من MLX والوثائق والحساب والملفات المعبأة، وطابقت 25 ملفاً المصدر.
أُخذت صورة فعلية للواجهة في WebKit. بقي اختبار Linux/CUDA وWindows
خارج الجهاز غير منفذ. كُشف وجود مسارات محلية واختبار قديم في Git،
فأُعدّ تاريخ مخصص للمشاركة باستبعاد المواد الخاصة وتعمية المسارات.
حُفظت نقطة الرجوع الأصلية \x60safety/pre-v10-f8ec218\x60.

على 24 طلباً عربياً جديداً مع موازنة ترتيب التنفيذ، تطابقت الرموز
في 22/24 فقط. انخفض الزمن من 37.84 إلى 35.49 ثانية وارتفعت الذروة
من 3.387 إلى 4.228 GB، وحقق الوضعان 0/24 وفق معيار الرقم وحده.
فشل شرط مطابقة الرموز، فبقي المسار غير مفعّل.

توقف توسيع إسقاط التدرج لهذه الوصفة بعد تساوي درجات الذراعين وبقاء
تراجعات. تتطلب دراسة أوزان تالية بيانات أوسع ومقياساً يميز المحتوى عن
الشكل. وُثقت تفاصيل البنية والفشل والوقت والذاكرة والبصمات في سجل الأدلة.
يوضح إيصال التسليم حالة GitHub وأي عمل متبقٍ.

[الرسوم البيانية للقياسات](measurements/v10/research-preview.pdf)

![الواجهة المحلية الفعلية](measurements/v10/local-interface.png)
"""
    return english, arabic

if __name__ == "__main__":
    en, ar = render()
    for name, report in (("v10_research_report_en.md", en), ("v10_measured_ar.md", ar)):
        Path("docs", name).write_text(report)
    print("Generated measured bilingual reports", flush=True)
