"""Render measured Arabic and English reports from completed local evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(Path(path).read_text())


def table(headers,rows):
    return ['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|']+[
        '| '+' | '.join(map(str,row))+' |' for row in rows]


def scores(report,domains):
    return [f"{report['domains'][domain]['correct']}/{report['domains'][domain]['n']}" if domain in report['domains'] else '—' for domain in domains]


def main(registry_path):
    registry=read(registry_path)
    reports=Path('reports/v08')
    selection=read(reports/'selection.json')
    public=[]
    model_names={'base':'Qwen3-4B','four':'Qwen3.5-4B','nine':'Qwen3.5-9B'}
    for label in ('base','four','nine'):
        report=read(reports/f'public-{label}-rescore.json')
        public.append([model_names[label],*scores(report,('gsm8k','bbh-explained','mmmlu-ar','mbpp-pure','ifeval-slice')),
                       f"{report['this_session_seconds']:.1f}",f"{report['peak_mlx_bytes']/1e9:.2f}",report['budget_exhausted']])
    development=[]
    domains=('arabic-math','code-trace','arabic-instruction','calc','direct','logic','iraqi-comprehension','python-code')
    for path in sorted(reports.glob('*-development.json')):
        development.append([path.stem.replace('-development',''),*scores(read(path),domains)])
    training=[]
    for experiment in registry['experiments']:
        training.append([experiment['experiment_id'],experiment['training_tokens'],experiment['trainable_parameters'],
            f"{experiment['weight_delta_l2']:.4f}",
            f"{experiment['validation_nll_before']:.3f} → {experiment['validation_nll_after']:.3f}",
            f"{experiment['resources']['wall_seconds']:.1f}",f"{experiment['resources']['peak_mlx_bytes']/1e9:.2f}"])
    cache=read(reports/'cache-diagnosis.json')
    precision=read(reports/'cache-precision.json')
    acceptance=read(reports/'cache-independent-acceptance.json') if (reports/'cache-independent-acceptance.json').exists() else None
    acceptance_ar=[];acceptance_en=[]
    if acceptance:
        hits=sum(group['token_matches'] for group in acceptance['groups'])
        acceptance_rows=[[group['prefix_tokens'],f"{group['token_matches']}/{group['n']}",
            f"{group['full_first_median']:.3f} → {group['cached_first_median']:.3f}",
            f"{group['full_total_median']:.3f} → {group['cached_total_median']:.3f}",
            f"{group['full_decode_tps_median']:.1f} → {group['cached_decode_tps_median']:.1f}",
            f"{group['setup_seconds']:.3f}",f"{group['cache_bytes']/1e6:.1f}"] for group in acceptance['groups']]
        valid=sum(group['full_correct'] for group in acceptance['groups'])
        acceptance_ar=['',f"اختبار Float32 المستقل أضاف {acceptance['n']} طلباً، وحقق تطابقاً رمزياً في {hits}/{acceptance['n']}. قرار بوابة الكاش: {acceptance['passes_cache_parity']}. أصاب المساران الإجابة المرجعية في {valid}/{acceptance['n']} فقط؛ التطابق لا يثبت جودة الجواب. تضم العينة 60 صيغة سؤال جديدة تُعاد عبر أربع مقدمات، وليست 240 مهارة مستقلة. المقارنة داخل حساب Float32 فقط؛ اختلافه عن مخرجات الدقة الأصلية غير مقاس. لم يُفعّل افتراضياً.",'']
        acceptance_ar+=table(['رموز المقدمة','تطابق الرموز','أول رمز كامل ثم كاش s','الإجابة كاملة ثم كاش s','رمز/s كامل ثم كاش','إنشاء s','الكاش MB'],acceptance_rows)
        acceptance_en=['',f"A preregistered independent Float32 cache suite adds {acceptance['n']} requests and matches {hits}/{acceptance['n']} token sequences. Cache-parity gate: {acceptance['passes_cache_parity']}. Both paths match the reference answer on only {valid}/{acceptance['n']}; parity does not establish high answer quality. Sixty fresh question variants are repeated across four prefixes, so these are not 240 independent skills. The comparison uses Float32 on both paths. Native-precision output equivalence remains unmeasured, and default activation remains disabled.",'']
        acceptance_en+=table(['Prefix tokens','Token parity','Full → cached TTFT s','Full → cached total s','Full → cached token/s','Setup s','Cache MB'],acceptance_rows)
    cache_rows=[[g['prefix_tokens'],f"{g['exact_match']}/{g['n']}",f"{g['full_correct']}/{g['n']}",
        f"{g['cached_correct']}/{g['n']}",f"{g['full_first_median']:.3f}",f"{g['cached_first_median']:.3f}",
        f"{g['setup_seconds']:.3f}",f"{g['cache_bytes']/1e6:.1f}"] for g in cache['groups']]
    scratch=read(reports/'architecture-lab.json')['runs']
    scratch_rows=[[r['architecture'],r['seed'],r['parameters'],r['training_tokens'],
                   f"{r['test_nll']:.4f}",f"{r['seconds']:.3f}"] for r in scratch]
    teacher=read('runtime/v08/distillation-v3/distillation-manifest.json')
    inference=read(reports/'inference-code-search.json')
    wheel=next(read(reports/name) for name in ('wheel-review-final.json','wheel-review-atomic.json','wheel-review.json') if (reports/name).exists())
    confirmation=read(reports/'confirmation-decision.json') if (reports/'confirmation-decision.json').exists() else None
    chosen=selection['chosen']
    if chosen:
        outcome=f"اختير المرشح {chosen['report']} من التطوير."
        outcome_en=f"Development selected `{chosen['report']}`."
    else:
        outcome='لم يجتز أي مرشح بوابة التطوير المحددة مسبقاً. بقيت مجموعتا التأكيد والاختبار الأخير محجوزتين.'
        outcome_en='No candidate passed the fixed development gate. Confirmation and final tests remain locked.'
    if confirmation:
        lo,hi=confirmation['grouped_ci95']
        outcome+=f" فرق التأكيد {confirmation['gain']*100:+.2f} نقطة مئوية وفاصل 95% [{lo*100:+.2f}، {hi*100:+.2f}]. الاجتياز {confirmation['passes_confirmation']}."
        outcome_en+=f" Confirmation changed accuracy by {confirmation['gain']*100:+.2f} percentage points, with a 95% grouped interval [{lo*100:+.2f}, {hi*100:+.2f}]. Confirmation pass status was {confirmation['passes_confirmation']}."
    ar=[
        '# REVOLUTION-X v0.8 — التقرير الهندسي المقاس','',
        'نتائج محلية بتاريخ 26 نوفمبر 2026 على Apple M4 Pro وذاكرة 24 GiB. نقطة الرجوع safety/pre-v08-8dbc90c تحفظ الإصدار السابق. الأوزان الأساسية التشغيلية Qwen3-4B-Instruct-2507-4bit.','',
        '## قرار الأوزان','',outcome,'',
        'تحتفظ ملفات كل تجربة ببياناتها وإعداداتها وبصمات الأوزان وحالة المحسن. لم يُدمج Adapter في الأساس. أي اعتماد تشغيلي يحتاج نتائج الاختبارات المستقلة والقدرات المحمية الواردة في البروتوكول.','',
        '## تدقيق البداية والبيانات','',
        'فُحصت بصمات 503 ملفات مشروع، وتطابقت 104 ملفات من إيصال v0.7 وثلاثة أجزاء أوزان للنموذجين الإضافيين. حُفظ التوجيه الشامل داخل docs/v08_directive_ar.md.','',
        'نسخة البيانات المعتمدة v08.3 تضم 1044 مثال تدريب، و47 للتحقق، و88 للتطوير، و231 للتأكيد في 55 مجموعة، و230 للاختبار الأخير في 55 مجموعة. رفض المصنع 311 مثالاً أو ترشيحاً في هذه الدفعة. تم توثيق مصادر GSM8K وMBPP وتراخيصها وإزالة التكرار الدقيق والتشابه اللفظي وفصل المجموعات.','',
        'تحققت آلية كسور مستقلة من معادلات 30 مسألة عربية و850 مثال GSM8K. اجتاز 38 مرجع Python اختبارات التنفيذ المقيّد، وأعيد التحقق من 30 مسار تتبع. أكبر سجل تدريب 417 رمزاً تحت حد 512. إجمالي الإشراف في مجموعة التدريب 82540 رمزاً. هذه أرقام المجموعة، ولكل تشغيل عدد رموز زاره فعلياً في الجدول.','',
        'العربية العراقية تضم أمثلة مؤلفة ذات تسميات يدوية بحثية. المراجعة المستقلة من متحدث أصلي ما زالت مطلوبة. كشف التشابه الدلالي العام غير منفذ. صحة الشرح اللغوي لا تثبت بمجرد صحة العدد الأخير.','',
        '## مقارنة الأساسات بعد إصلاح ميزانية التوليد','',
    ]
    ar+=table(['الأساس','GSM8K','BBH','MMMLU عربي','MBPP','IFEval','زمن المجموعة s','ذروة MLX GB','إجابات بلغت السقف'],public)
    ar+=['','نُفذت المقارنة على 156 حالة بسقف يصل إلى 1024 رمزاً وبالقالب الرسمي لكل نموذج مع تعطيل التفكير في بدائل Qwen3.5. ارتفعت نتيجة الأساس نفسه في GSM8K من 32/48 إلى 42/48 بعد تصحيح القياس. يجب نسبة هذا التغير إلى البروتوكول. المجموعات عينات محلية، وIFEval يستخدم قيوداً محلية محددة.','',
         'دُرست 14 فئة مرشحة في سجل الاكتشاف من 0.5B إلى 14B. يوجد قياس تشغيل محلي للنماذج الثلاثة في الجدول. توافق بقية المرشحين وملاءمتهم للذاكرة يحتاجان قياساً منفصلاً.','',
         '## التدريب والتغير الفعلي للأوزان','']
    ar+=table(['التجربة','رموز التسلسل المزارة','المعاملات المتدربة','تغير L2','NLL أولاً ثم أخيراً','الزمن s','ذروة GB'],training)
    ar+=['','رموز التدريب في الجدول تخص تسلسلات SFT أو أزواج DPO التي عولجت. لا تشمل كل تمريرات KL والتحقق المسبق. زمن التشغيل يشمل إعداد التجربة والتحقق. عدد خطوات المحسن وحده لا يمثل كلفة متساوية بين جميع الطرق. ضُبطت مقارنة حفظ المعرفة بتغيير معامل KL وحده، ومقارنة التدرج تغيّر ترتيب الصعوبة وعدد الرموز الفعلي.','',
         f"قبل المعلم المحلي {teacher['accepted']}/{teacher['tasks']} استجابة بعد التصحيح، واستبعد {teacher['rejected']}. تشمل الاستجابات المقبولة حلولاً برمجية مجتازة للاختبارات. نُفذ نقل الاستجابات كتبديلات داخل بيانات التدريب، ثم دُرّبت أوزان طالب حقيقية. بقيت جميع الاستجابات المرفوضة محفوظة.",'',
         'تجربة DPO قصيرة تستخدم تفضيلات من التدريب فقط. زارت هذه الجولة أول 20 زوجاً حسابياً. أزواج البرمجة أُعدت وتحققت، ويجب توثيق أي استعمال لاحق لها. المكافأة مشتقة من صحة الحساب أو الاختبارات، دون مكافأة لطول الجواب.','',
         'اختبرت مراحل لاحقة رفع معدل التعلم إلى 3e-5، وتخفيف Adapter خطياً، وتثبيت 137 موضعاً يتنبأ الأساس برمزها الصحيح، وتوسيع أهداف LoRA في الطبقات الأربع نفسها إلى جميع التحويلات الخطية المدعومة. استعادة نقطة مبكرة تعيد مسار الـ80 خطوة المخطط له حتى الخطوة 40 وتتحقق من التطابق البتي. تسجل ملفات القرار شروط التوسع والبذور المنفذة؛ لم تُنفذ بذرة ثانية لفرع فشل شرطه الأول.','',
         '## نتائج التطوير لجميع نقاط الحفظ','']
    ar+=table(['المرشح','رياضيات عربية','تتبع Python','تعليمات عربية','CALC','DIRECT','ترتيب منطقي','فهم عراقي','تنفيذ Python'],development)
    ar+=['','بوابة التطوير تتطلب خمس نقاط مئوية على الأقل مع حماية المجالات وحالات DIRECT. بوابة التأكيد تضيف حداً أدنى موجباً لفاصل ثقة زوجي مجمّع 95%. اختبارات المحتوى بعد إزالة وسوم التنسيق تشخيص لاحق منفصل ولا تدخل اختيار المرشح.','',
         'فُحص 23 مرشحاً على التطوير. ارتفع أفضل مرشح محافظ على المجالات من 48/88 إلى 50/88 فقط، وفاصل الفرق المجمع يشمل الصفر. حقق معدل 3e-5 نتيجة إجمالية 60/88، لكنه خفض الرياضيات العربية من 16/16 إلى 7/16 والفهم العراقي من 7/8 إلى 4/8، فرفض. أدى توسيع الأهداف إلى 56/88 مع بقاء خسارة الفهم العراقي، فرفض أيضاً.','',
         'في تشخيص المحتوى اللاحق، يحقق الأساس 11/16 في محتوى التعليمات العربية مقابل 0/16 بصيغتها الصارمة. يحقق فرع جميع الأهداف 12/16 محتوى و4/16 صيغة. لذلك لا يجوز تفسير كل تحسن في الدرجة الصارمة على أنه اكتساب معرفة أو استدلال جديد.','',
         '## الكاش والدقة العددية','']
    ar+=table(['رموز المقدمة','تطابق النص','صحيح كامل','صحيح بالكاش','أول رمز كامل s','أول رمز كاش s','إنشاء الكاش s','حجم الكاش MB'],cache_rows)
    ar+=['','على 120 طلباً تطابق النص في 113/120، واتفق حكم صحة الإجابة بين المسارين في 120/120. حافظت نسخة الكاش الأصلية على بصمتها وإزاحتها. تكرر المخرج الكامل بثبات في 16 فحصاً. كانت مطابقة KV 8-bit الرمزية 17/18 ضمن عينته الخاصة.','',
         f"على الحالات السبع المختارة للتشخيص، حقق المسار الأصلي {precision['runs'][0]['token_matches']}/7 تطابقاً رمزياً وFloat32 {precision['runs'][1]['token_matches']}/7. انخفض أكبر فرق Logits من {precision['runs'][0]['max_abs_logit_difference']:.6f} إلى {precision['runs'][1]['max_abs_logit_difference']:.6f}. هذه قرينة على أثر التقريب العددي بين مساري الحساب. الاختيار التشخيصي جاء من حالات اختلاف معروفة ويحتاج اختبار قبول مستقل قبل تفعيل إعداد جديد.",'',
         'عند قراءة سرعة الكاش، أضف كلفة الإنشاء موزعة على مرات الاستخدام. تبقى مساحة الكاش كلفة مقيمة. أرقام MLX وحجم RSS والذاكرة الموحدة مقاييس مختلفة. قياس الطاقة والحرارة غير متاح.','']
    ar+=acceptance_ar+['','## Scratch وTokenizer','']
    ar+=table(['المعمارية','البذرة','المعاملات','رموز التدريب','NLL الاختبار','زمن s'],scratch_rows)
    ar+=['','تستخدم المقارنة الرموز نفسها و240 تحديثاً وعمق حساب مقداره كتلتان لكل خطوة. مشاركة الطبقة عند العرض نفسه تقلل التخزين مع تراجع NLL. تقريب المعاملات بعرض 88 يضيف عمليات حسابية. بلغت دقة توليد أجوبة الجمع 0/100 لكل نقطة حفظ، لذلك يقتصر الاستنتاج على نمذجة البايتات والتكلفة. نجح Round-trip في كل عينات Byte وBPE وUnigram المقاسة.','',
         '## الاستدلال والأدوات والمنتج','',
         f"بميزانية 512 رمزاً لكل حالة برمجية، حقق الجواب المنفرد {inference['greedy_hidden']}/{inference['n']} على الاختبارات المحجوبة عن الاختيار. حقق أول مرشح عشوائي {inference['first_sample_hidden']}/{inference['n']} والاختيار من مرشحين {inference['selected_hidden']}/{inference['n']}. التغير يجمع أخذ العينات والاختبار الظاهر ومرورَي Prefill، ويجب نسبته إلى الاستدلال والنظام.",'',
         f"اجتازت Wheel مثبتة في بيئة Python معزولة على الماك {wheel['tests_passed']} اختباراً برمجياً، واجتاز اختبارا Metal فحص Loss الحقيقي بصورة منفصلة. اختُبر HTTP محلياً للواجهة والحالة والحاسبة وحد الطلبات. يُنسب جواب الحاسبة إلى الأداة. يقيد مخطط الأدوات صلاحيات الإدخال، ويُعاد طلب تنسيق النص مرة واحدة عند ظهور وسوم أدوات. كتابة النتائج ذرية وتحافظ على الملف السابق عند تعارض الكتابة.",'',
         'أصبح مدخل train_adapter.sh المعتاد يستخدم التدريب المدقق مع حفظ صيغة ملفات الـAdapter التي يتوقعها مدخل التقييم. أثبت تشغيل فعلي من خطوتين توافق المدخلين، وحقق الأساس والمعدل 8/8 في فحص التشغيل الصغير. هذا يثبت سلامة المسار البرمجي دون ادعاء تحسن في الذكاء.','',
         'اجتاز النموذج الحقيقي عبر Wheel وHTTP فحص الحساب 19 وفحص تنفيذ دالة triple. أعاد طلب شرح «دزلي الملف» رداً ينفي شيوعها عراقياً بدلاً من المعنى المرجعي المؤلف «أرسل لي الملف». سُجل هذا خطأ دلالياً نوعياً؛ نجاح حالة HTTP 200 لا يعني صحة اللغة. بقيت هذه الحالة خارج اختيار نقاط الحفظ.','',
         'بُنيت بطاقات النموذج والبيانات ووثائق التراخيص وإعادة الإنتاج والـAPI والأمان. تراخيص الكود MIT وAdapters Qwen المضافة Apache-2.0، مع حفظ نسب الأصول. ملفات Linux/CUDA جاهزة، واختبار النموذج الكامل مؤجل بطلب المستخدم. النشر الخارجي غير منفذ.','',
         '## الملفات والاستئناف','',
         'البيانات داخل runtime/v08، والأوزان ونقاط الحفظ داخل runtime/adapters/v08-*، ونتائج الحالات داخل reports/v08. سجل JSON/CSV والرسوم داخل docs/measurements/v08. الاستئناف من state.json يحفظ الإعدادات وبصمات البيانات والمصدر وحالة المحسن. اجتاز الضبط المرجعي مقارنة بتية مع تشغيل متصل.','',
         'الفرضيات غير المنفذة، ومراجعة العراقية البشرية، والتدقيق الشامل للاعتماديات، ومهام اللغات البرمجية الأخرى، والاختبار الخارجي، موثقة في LIMITATIONS.md وROADMAP.md. زيادة حجم البيانات والبحث الواسع تتبع نتائج المراحل المقاسة.','']
    Path('docs/v08_measured_ar.md').write_text('\n'.join(ar)+'\n')
    en=[
        '# REVOLUTION-X v0.8 — local adaptation and efficiency under 24 GiB','',
        '## Abstract','',
        'We report a local research iteration on Apple M4 Pro with 24 GiB unified memory. A verified mixed-domain factory supplies 1,044 training records and fresh validation, development, confirmation and final splits. Experiments include supervised low-rank adaptation, a coarsened preservation penalty, curriculum ordering, response distillation and a small preference-learning feasibility run. A corrected public generation budget raises the unchanged foundation’s GSM8K slice score from 32/48 to 42/48. Qwen3.5-9B reaches 43/48 while trading performance across domains and resources. Cache experiments distinguish state integrity, numerical differences and answer validity. Shared-depth Scratch models improve some token NLL measurements while generating zero exact addition answers in the measured task. '+outcome_en,'',
        '## Introduction and motivation','',
        'The project studies measured capability per local resource budget. Previous experiments demonstrated a routing improvement with a Python-tracing regression. The operational foundation remains Qwen3-4B-Instruct-2507-4bit until an independent gate establishes acceptable improvement. Evaluation, tools and trained weights receive distinct evidence.','',
        '## Related work','',
        'Low-rank adaptation supplies the trainable factors. Rank stabilization motivates explicit interpretation of the MLX scale multiplier. Preference learning uses a reference-relative DPO objective. Cross-layer sharing follows established parameter-sharing and recurrent-depth research. The local decoder experiment tests a small controlled configuration. Original sources are recorded in the research ledger. [LoRA](https://arxiv.org/abs/2106.09685), [rsLoRA](https://arxiv.org/abs/2312.03732), [DPO](https://arxiv.org/abs/2305.18290), [ALBERT](https://arxiv.org/abs/1909.11942), [recurrent depth](https://arxiv.org/abs/2502.05171).','',
        '## Hardware and software','',
        f"The recorded CPU is {registry['hardware']['cpu']} with {registry['hardware']['physical_memory_bytes']/2**30:.0f} GiB physical unified memory. Core package versions are "+', '.join(f'{key} {value}' for key,value in registry['versions'].items())+'. Metal experiments use a shared process lock. Allocator, RSS, reclaimable-memory and swap limits constrain runs. Energy and temperature were unavailable. Desktop CPU activity can affect short wall-time measurements.','',
        '## Data preparation and split controls','',
        'Data v08.3 contains 850 GSM8K training records with verified arithmetic annotations, 38 supported MBPP references and 156 authored records. The 47-case validation split measures assistant NLL. The 88-case development split selects settings. Confirmation contains 231 cases in 55 groups, and the final locked split contains 230 cases in 55 groups. Exact and lexical duplicate screening, source attribution, sensitive-pattern checks and group isolation are implemented. General semantic deduplication and native-speaker validation remain open.','',
        'Code instructions were separated from generic numeric-final instructions before SFT and development. A training-only teacher pilot exposed the conflict. Every rejected pilot and earlier dataset version remains archived locally. Arithmetic witnesses and restricted executable assertions validate the stated numeric/code targets. They do not establish the correctness of all natural-language explanations.','',
        '## Training strategy and experimental setup','',
        'The main SFT experiment updates four attention Q/V layer pairs at rank eight with direct scale eight, AdamW, clipping at norm one and gradient accumulation two. Learning rate decays by cosine scheduling. Two seeds measure variation. A matched zero-preservation arm isolates the coarsened KL coefficient. Curriculum scheduling uses explicit syntax/length proxies. Sequence tokens and optimizer budgets are both disclosed. The preservation penalty retains 32 base token bins and a residual bin at training-only prefixes. It constrains a limited next-token distribution.','',
        'Optimizer, adapter, RNG and configuration states are saved at completed boundaries. The tested interrupted/uninterrupted control produces identical final adapter bytes. Public model comparisons use official non-thinking templates and an equal 1,024-token ceiling for expanded tasks. Exhausted budgets are retained. Strict JSON and exact-format tasks also measure compliance.','',
        '## Public foundation results','']
    en+=table(['Model','GSM8K','BBH','Arabic MMMLU','MBPP','IFEval','Suite seconds','Peak MLX GB','Budget exhausted'],public)
    en+=['','These are local slices, with possible upstream pretraining contamination. IFEval covers a locally implemented constraint subset. Python execution is limited to the declared AST subset. Regrading stored public generations under the numeric/JSON audit changed zero public pass/fail results. The improved baseline measurement is attributable to protocol changes.','',
         '## Weight updates and costs','']
    en+=table(['Experiment','Sequence tokens','Trainable parameters','Adapter L2 delta','Validation NLL','Wall seconds','Peak MLX GB'],training)
    en+=['','Sequence-token counts exclude auxiliary preservation and validation forwards. Wall time includes experiment setup and validation. The registry records induced weight-update Frobenius norms, source/data/checkpoint hashes, software versions, RSS and swap observations. A changed tensor hash establishes a weight update. Generation evaluation establishes whether that update is useful.','',
         f"The local teacher accepted {teacher['accepted']} of {teacher['tasks']} outputs under the corrected instructions and strict verifier. Accepted responses substitute within the same training pool. Rejected responses remain available for review. The DPO feasibility run visits 20 arithmetic preference pairs from the training split. Its prepared programming pairs are outside this run’s visited prefix.",'',
         'Conditional refinements test a 3e-5 learning rate, linear adapter attenuation, 137 training-only correct-token preservation positions and all supported linear targets within the same four layers. Earlier-checkpoint recovery repeats the planned 80-step schedule through step 40 and checks byte equality before reusing prior evaluation. Decision records distinguish executed seeds from conditional replications that did not qualify.','',
         '## Development, ablations and statistical analysis','']
    en+=table(['Candidate','Arabic math','Python tracing','Arabic instructions','CALC','DIRECT','Ordering','Iraqi meaning','Python execution'],development)
    en+=['',outcome_en,'',
         'The fixed gate requires at least five percentage points, protected-domain accuracy and individual DIRECT preservation. Confirmation also requires a strictly positive lower bound from 10,000 paired group-bootstrap resamples. This avoids treating generated variants as independent observations. Small domain samples and the limited number of groups constrain detection of small effects. Post-hoc content extraction diagnoses formatting separately and cannot choose checkpoints.','',
         'Twenty-three development candidates were compared. The best protected-domain result is 50/88 versus 48/88, with a grouped difference interval including zero. The high-rate adapter reaches 60/88 while reducing Arabic math from 16/16 to 7/16 and Iraqi comprehension from 7/8 to 4/8. All-target adaptation reaches 56/88 with the same Iraqi regression. Both are rejected. Post-hoc Arabic instruction content is 11/16 for the base and 12/16 for all-target adaptation, compared with strict scores of 0/16 and 4/16. Strict-format gains are therefore not synonymous with new reasoning knowledge.','',
         '## Efficiency and cache analysis','']
    en+=table(['Prefix tokens','Exact parity','Full correct','Cached correct','Full TTFT s','Cached TTFT s','Setup s','Cache MB'],cache_rows)
    en+=['','Exact cache output parity is 113/120 and answer-validity status agrees on 120/120. The shared prefix has identical token IDs, its state hash and offsets remain intact after cloned use, and 16 repeated full generations are stable. On the seven selected mismatch cases, native computation reproduces zero token matches and Float32 floating tensors produce seven matches. Maximum logit difference falls from 0.75 to approximately 0.000209. The result supports a numerical explanation and requires an independently sampled acceptance suite. Cache setup, storage and repeated-use amortization belong to its cost. The cache remains opt-in.','',
         'The separate eight-bit KV slice reaches token parity on 17/18 cases. It has its own task/output configuration. The historical four-bit KV experiment uses a different slice and is reported separately. Efficiency normalization by nominal billions of parameters and peak allocator memory is descriptive. It does not define a universal intelligence metric.','']
    en+=acceptance_en+['','## Scratch architecture and tokenizers','']
    en+=table(['Architecture','Seed','Parameters','Training tokens','Test NLL','Seconds'],scratch_rows)
    en+=['','At fixed width and block count, sharing reduces stored parameters and worsens NLL. Increasing the shared width nearly matches the independent parameter count and improves NLL with more arithmetic work. Each checkpoint generates 0/100 exact held-out addition answers after three training demonstrations. The evidence supports a limited byte-language-model tradeoff. Byte/BPE/Unigram studies record exact round trips, compression and encoding cost on development text without changing any pretrained Qwen tokenizer.','',
         '## Inference-time and product engineering','',
         f"Under a 512-token output allowance, a single greedy response passes {inference['greedy_hidden']}/{inference['n']} hidden code tests. Two 256-token samples with visible-test selection pass {inference['selected_hidden']}/{inference['n']}; the first sample already passes {inference['first_sample_hidden']}/{inference['n']}. Two prefills, sampling and a verifier change the computation. This experiment establishes no isolated verifier gain or weight improvement.",'',
         'The API validates structured arithmetic permissions and attributes tool results. It retries malformed control-tag output once, enforces a bounded request rate and protects concurrent model work. Arabic note retrieval normalization and explicit deletion have regression coverage. A clean wheel installation, source-byte comparison, local HTTP checks and explicit Metal loss tests validate the product within the measured environment. Result publication is atomic and refuses replacement of existing evidence.','',
         'The familiar train_adapter.sh entry now delegates to audited supervision and preserves the expected root adapter filenames. A real two-update run followed by the normal evaluation entry returns 8/8 for both base and tuned smoke cases. This validates launcher interoperability and does not establish a capability gain.','',
         'A real foundation loaded through the installed wheel and loopback HTTP passes an authored arithmetic case and executable triple-function assertions with tools disabled. The Iraqi-expression request returns a qualitatively wrong denial of the phrase rather than the authored reference meaning, “send me the file.” This records a semantic failure alongside transport success. It is outside checkpoint selection and has no independent native-speaker certification.','',
         '## Failure analysis and limitations','',
         'Loss reductions frequently exceed generation gains. Short-answer instructions can provoke reasoning or final markers, so formatting and content diverge. Ambiguous numbered object labels sometimes trigger irrelevant periodic-table reasoning. Teacher errors and unsupported code syntax limit accepted distillation records. Small preferences and anchors have limited coverage. Synthetic families, incomplete human review, restricted code execution, desktop timing noise and exposed public questions constrain generalization. Cross-platform full-model Linux/CUDA and Windows execution remain unverified.','',
         '## Reproducibility and continuation','',
         'The starting commit 8dbc90c is protected by safety/pre-v08-8dbc90c. The source/data/weight/software fingerprints and per-case generations accompany the JSON/CSV registry. Restore the exact source commit and dependency versions before resuming optimizer states. The local review archives contain source and separately labeled experimental adapters with original model/data attribution. GitHub and Hugging Face publication require owner authorization. No hosted service is active.','',
         'Further scaling should follow independent improvements, richer verified programming tasks, native Iraqi review and matched compute controls. New training after a consumed confirmation requires a fresh confirmation. The prepared Linux/CUDA kit can establish full external acceptance when hardware becomes available.','']
    Path('docs/v08_research_report_en.md').write_text('\n'.join(en)+'\n')
    print('Wrote Arabic engineering and English research reports',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--registry',type=Path,required=True)
    main(parser.parse_args().registry)
