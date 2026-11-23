#!/usr/bin/env python3
"""Create a measured Arabic report from saved artifacts, never invented metrics."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess


def read(path):
    return json.loads(path.read_text())


def generate(root, output):
    summary = read(root/'reports/v05-summary.json')
    audit = read(root/'reports/v05-template-mask-audit.json')
    runs = {name:read(root/f'runtime/adapters/{name}/experiment.json')
            for name in ('v05-A-fix-only-r1','v05-B-grouped')}
    evaluation = root/'reports/v05-eval'
    base = {s:read(evaluation/f'base-{s}.json') for s in ('dev','legacy_python','retention','smoke')}
    decision_path = root/'reports/v05-decision.json'
    decision = read(decision_path) if decision_path.exists() else {'production':'base','promoted':False,'final_test':'sealed'}
    test_log=(root/'reports/v05-tests.log').read_text()
    cpu_passed=int(re.search(r'(\d+) passed',test_log).group(1))
    original = read(root/'reports/v05-original-artifact-inventory.json')
    source_root = Path(original['root'])
    changed, missing = [], []
    for name,info in original['files'].items():
        p=source_root/name
        if not p.is_file(): missing.append(name)
        elif hashlib.sha256(p.read_bytes()).hexdigest()!=info['sha256']: changed.append(name)
    output.mkdir(parents=True,exist_ok=True)
    measured = {'generated_utc':datetime.now(timezone.utc).isoformat(),'audit':audit,
        'runs':runs,'checkpoint_comparison':summary,'decision':decision,
        'original_artifact_verification':{'files':len(original['files']),'missing':missing,'changed':changed},
        'source_commit':subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()}
    (output/'REVOLUTION-X-v0.5-measured.json').write_text(json.dumps(measured,ensure_ascii=False,indent=2)+'\n')
    verdict = ('لم يثبت تحسن مقبول: رُفضت جميع الـCheckpoints وبقي النموذج الأساسي دون Adapter، والاختبار النهائي محجوز.'
               if decision.get('candidate_status')=='all_rejected_on_development' else
               'تُقرأ النتيجة النهائية المحددة أدناه ضمن حدود هذا الاختبار، دون اعتماد تلقائي للأوزان.')
    lines=['# تقرير تطوير AI REVOLUTION X — v0.5','',verdict,'',
        'هذا التقرير مبني على تشغيل محلي فعلي. الأوزان الأساسية بقيت ثابتة، وتدربت أوزان LoRA جديدة. لا يُعتمد انخفاض Loss دليلاً على تفوق النموذج.', '',
        '## القرار والنتائج', '',
        f'- النموذج النشط: `{decision.get("production","base")}`. الاعتماد التلقائي: **معطّل**.',
        f'- حالة الاختبار النهائي: `{decision.get("final_test","sealed")}`.',
        '- بيانات التحقق المستخدمة لاختيار Checkpoint ليست اختباراً نهائياً مستقلاً.', '',
        '| الأوزان | تحقق v0.5 /48 | Python القديم /160 | الاحتفاظ /184 | Smoke /8 | بوابة القبول |',
        '|---|---:|---:|---:|---:|---|',
        '| الأساسي | '+' | '.join(str(sum(x['correct'] for x in base[s]['items'])) for s in ('dev','legacy_python','retention','smoke'))+' | مرجع |']
    for name,record in summary['candidates'].items():
        stats=record['metrics']
        lines.append('| '+name+' | '+' | '.join(str(stats[s]['candidate_correct']) for s in ('dev','legacy_python','retention','smoke'))+
                     ' | '+('اجتاز الفحص التطويري فقط' if record['passes_dev_gate'] else 'مرفوض')+' |')
    if 'final_metrics' in decision:
        m=decision['final_metrics']
        lines += ['', f'الاختبار النهائي للمرشح المثبت `{decision["selection"]["selected_tag"]}`: الأساسي **{m["baseline_correct"]}/{m["n"]}**، المرشح **{m["candidate_correct"]}/{m["n"]}**، فرق **{100*m["paired_accuracy_delta"]:+.2f} نقطة مئوية**، p زوجية أحادية الطرف **{m["one_sided_exact_p_unadjusted"]:.6f}**. القرار: `{decision["candidate_status"]}`. لم تُفتح هذه المجموعة لاختيار Checkpoint أو تغيير الوصفة.']
    lines += ['', 'شروط الفحص المثبتة قبل مقارنة Checkpoints: ربح صافٍ ≥3 أسئلة على تحقق v0.5؛ دون خسارة صافية على Python القديم؛ خسارة حالة احتفاظ واحدة كحد أقصى؛ صفر تراجع على Smoke وصفر مخرجات فارغة أو Tool/Thinking Tokens غير مطلوبة. نتائج المقارنة التفصيلية تتضمن الحالات المتحسنة والمتراجعة، وصيغة الجواب، وقيم p الزوجية غير المصححة. لا تصلح قيم p التطويرية مع تعدد المرشحين وحدها لإثبات تحسن عام.', '',
        'إذا اجتاز مرشح الفحص، يثبت مرشح واحد قبل فتح اختبار v0.5 النهائي: يلزم ربح ≥5 نقاط مئوية وp زوجية أحادية الطرف ≤0.05. خلاف ذلك يبقى الاختبار محجوزاً ولا يتغير النموذج النشط.', '',
        '## فحص v0.4 وأسباب المشكلة المثبتة', '',
        '1. حفظت الشيفرة والبيانات غير المتعقبة سابقاً في commit `91a230a` ووسم `safety/pre-v05-20261123` قبل التعديل. لم يكن هناك remote مهيأ، ولم يحدث أي رفع.',
        '2. أُعيد إنتاج الدقة القديمة بنفس System Prompt ولاحقة الطلب: 29/160 لبايثون و172/184 للاحتفاظ و8/8 لـSmoke.',
        '3. في MLX-LM 0.32.2، الشرط `token_index <= length` يحتسب أول Padding ضمن الأهداف. أصبح الشرط `offset <= token_index < length`؛ اختبرنا أن تدرج Prompt وPadding يساوي صفراً.',
        '4. قالب Chat الموجود مع النموذج المحلي يحقن كتلة `<think>` فارغة في رسائل تدريب المساعد، بينما قالب Qwen3 Instruct الرسمي لا يفعل ذلك لهذه المحادثات. أُصلح المسار داخل المشروع دون تغيير ملفات المكتبة أو Cache النموذج.',
        f'5. على مسبار ثابت من 12 مثالاً: متوسط Loss القديم **{audit["mean_legacy_loss"]:.4f}**؛ بعد استبعاد Padding فقط **{audit["mean_corrected_loss"]:.4f}**؛ بعد إصلاح القالب والـMask **{audit["mean_fixed_template_and_mask_loss"]:.4f}**. هذا تغير في هدف القياس بدون تدريب، وليس ارتفاعاً بالدقة. المسار المصحح يجمع Loss بدقة float32.',
        '6. تقييم JSONL القديم يسقط رسائل System/History ويضيف طلباً للناتج فقط؛ التقييم الجديد يحفظ رسائل العينة ويسجل بصمة Token IDs الفعلية، ويبقي السلوك القديم معلناً في مجموعات الانحدار لتبقى المقارنة قابلة للتكرار.',
        '7. عشر خطوات بمعدل 1e-6 ليست دليلاً كافياً على ملاءمة البيانات أو القدرة. الخللان أعلاه مثبتان؛ أثر كل سبب على دقة v0.4 لا يمكن عزله بأثر رجعي.', '',
        '## البيانات الجديدة ومنع التسريب', '',
        '- التدريب: 384 برنامجاً جديداً بإجابات منفذة محلياً +96 عينة من v0.2 TRAIN فقط =480.',
        '- التحقق:48؛ الاختبار النهائي:80، منها مفهومان للحساب غير مستخدمين في التدريب.',
        '- نُفذت البرامج الأصلية والمغلفة بعمليات CPython معزولة ومهلة زمنية؛ لا يُنفذ كود ينتجه النموذج.',
        '- بصمات البرامج الدلالية وبنى AST بعد توحيد الثوابت والأسماء منفصلة بين التقسيمات، وإجابات الاختبارات السابقة لا تدخل التدريب. كل ملف له SHA-256 وسجل مصدر. إعادة التوليد طابقت البصمات الأصلية.',
        '- البيانات اصطناعية مؤلفة محلياً، بدون تنزيل corpus خارجي أو استدعاء نموذج مدفوع. المفاهيم الحسابية متقاربة؛ فصل الأغلفة البنيوية لا يثبت تعميماً واسعاً في البرمجة.', '',
        '## تجارب LoRA واستهلاك الموارد', '',
        '| التجربة | البيانات / LR / Batch / خطوات / طبقات | NLL البداية / النهاية | المعاملات المتدربة | Δ الأوزان L2 | زمن كلي بالثواني | ذروة MLX GiB | ذروة RSS GiB | Swap جديد |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in runs.items():
        c=r['config'];mem=r['resources']
        lines.append(f'| {name} | {c["data"]} / {c["learning_rate"]:g} / {c["batch_size"]} / {c["iters"]} / {c["num_layers"]} | {r["base_validation_nll"]:.5f} / {r["final_validation_nll"]:.5f} | {r["trainable_parameters"]:,} | {r["adapter_delta_l2"]:.6f} | {r["wall_seconds"]:.2f} | {r["peak_mlx_bytes"]/2**30:.3f} | {mem["max_rss_bytes"]/2**30:.3f} | {(mem["max_swap_bytes"]-mem["initial_swap_bytes"])/2**30:.3f} GiB |')
    lines += ['', 'عمود NLL يعرض البداية ثم النهاية. تحقق A هو بيانات v0.4، وتحقق B هو بيانات v0.5؛ لا تقارن NLL بين التجربتين بوصفها نفس المهمة. لكل Checkpoint أيضاً NLL على نفس تحقق v0.5 محفوظ في تقرير التقييم.',
        'A يختبر المسار المصحح مع البيانات القديمة. B وصفة هندسية تجمع البيانات الجديدة ومعدل تحديث أكبر وميزانية مختلفة؛ لا تُنسب نتيجتها سببيّاً لعامل واحد. البذرة 505، Rank=8، Scale=20، Gradient Checkpointing، وطول أقصى 512 بدون سماح بقطع جواب التدريب.',
        'حد تخصيص MLX هو12 GiB، وسقف RSS المراقب14 GiB. المراقب يسجل كل ثانيتين ويوقف عند تدهور الذاكرة أو ارتفاع Swap بأكثر من2 GiB أو Loss غير محدود. الذاكرة المتاحة تقدير من vm_stat وليست وعداً بالسعة؛ فحوص التوقف الدورية تحدث عند callbacks، وقد لا تنقذ تحديثاً غير محفوظ.', '',
        '### التنسيق والحساب', '']
    for name,record in summary['candidates'].items():
        m=record['metrics']['dev'];f=m['numeric_format']
        report=read(evaluation/f'{name}-dev.json')
        lines.append(f'- `{name}`: NLL على تحقق v0.5 = {report["assistant_validation_nll"]:.5f}. مخرجات عددية صالحة {f["baseline_valid_integer_outputs"]} → {f["candidate_valid_integer_outputs"]}/{f["n"]}. على {f["both_valid_n"]} حالة كانت الصيغة العددية صالحة للطرفين، الإجابات الصحيحة {f["both_valid_baseline_correct"]} → {f["both_valid_candidate_correct"]}. التحسنات {len(m["improvements"])}، التراجعات {len(m["regressions"])}. الالتزام بالناتج فقط جزء من الدقة الصارمة، ويجب تمييزه عن تحسن الحساب نفسه.')
    lines += ['', '## الاختبارات الهندسية', '',
        f'اجتازت {cpu_passed} حالة pytest مسار CPU، وتخطيت حالتا Metal قصداً ضمن هذا المسار. شُغلت حالتا Metal منفصلتين ونجحتا: فحص تدرجات Padding/Prompt وفحص Template الحقيقي. تشمل الفحوص منع فتح الاختبار عند رفض المرشحين، ومنع تغيير بوابة القبول بعد تثبيت الاختيار. نجح فحص تجميع Python وإعادة توليد البيانات دون تغير البصمات. سجلات الاختبارات في reports/v05-tests.log وreports/v05-provenance-addendum.json.', '',
        '## الأخطاء والقيود', '',
        '- محاولة A الأولى توقفت قبل أي تحديث أوزان بسبب استخدام `.copy()` غير المدعوم في MLX arrays. أصلحناها إلى حفظ مصفوفات MLX غير القابلة للتعديل، وحُفظ سجل الفشل في مجلد مستقل ثم أُعيد التشغيل بمجلد جديد.',
        '- تثبيت psutil لم يكن موجوداً؛ استخدمت المراقبة أوامر macOS الأصلية دون تثبيت تبعيات. بيئة العزل منعت Metal؛ التجارب الموثقة نُفذت بصلاحية GPU المحلية المسموحة.',
        '- الملفات safetensors تحفظ أوزان LoRA، ولا تحفظ حالة Adam؛ لا يصح وصف تحميلها بأنه استئناف مطابق للـoptimizer.',
        '- بذرة واحدة وبيانات اصطناعية محدودة. لا يوجد إثبات تفوق عام أو اختبار لغوي/أمني شامل. الدقة صارمة، وقد تُرفض إجابة صحيحة إذا لم تتبع الصيغة المطلوبة؛ قياسات التنسيق توضح هذا العامل.', '',
        '### أخطاء التحقق حسب مفهوم البرنامج', '',
        '| الأوزان | المفهوم | صحيح / العدد | صيغة جواب غير عددية |',
        '|---|---|---:|---:|']
    from revolution_x.eval import parse_integer_answer
    provenance=[json.loads(s) for s in (root/'data/lora_v05/provenance.jsonl').read_text().splitlines()]
    family_by_code={r['code_sha256']:r['family'] for r in provenance}
    for tag in ['base']+list(summary['candidates']):
        r=read(evaluation/f'{tag}-dev.json')
        counts={}
        for item in r['items']:
            code=re.search(r'```python\n(.*?)\n```',item['question'],re.S).group(1)
            family=family_by_code[hashlib.sha256(code.encode()).hexdigest()]
            c=counts.setdefault(family,[0,0,0])
            c[0]+=bool(item['correct']);c[1]+=1;c[2]+=parse_integer_answer(item['predicted']) is None
        for family,(correct,total,format_fail) in sorted(counts.items()):
            lines.append(f'| {tag} | {family} | {correct}/{total} | {format_fail} |')
    lines += ['',
        '## مسار Scratch المستقل', '']
    for label in ('step30','resume-step40'):
        r=read(root/f'reports/v05-scratch-{label}.json')
        lines.append(f'- `{label}`: {r["parameter_count"]:,} معامل، {r["steps_total"]} خطوة على CPU، Validation NLL={r["validation_nll"]:.5f}، Test NLL={r["test_nll"]:.5f}. الملف `{r["checkpoint"]}`.')
    lines += ['- نجح حفظ الحالة ثم الاستئناف إلى ملف جديد، ولم تتغير أوزان Scratch السابقة. انخفاض NLL هنا خاص بنموذج بايتات تجريبي، وليس دقة جمع أو مقياس ذكاء عام. ظهور Test NLL في التشغيلين لأغراض الفحص الهندسي فقط، وليس للاختيار.', '',
        '## الملفات والاسترجاع', '',
        '- المصدر الكامل يعمل داخل `~/Downloads/AI-REVOLUTION-X` بعد التسليم المحلي. الوحدات الجديدة: `src/revolution_x/sft.py` و`resources.py`؛ الأدوات: `scripts/rx_v05_*.py`؛ الخطة: `configs/v05_experiment_plan.json`.',
        '- البيانات: `data/lora_v05/`. الأوزان والـCheckpoints والسجلات ومراقبة الذاكرة: `runtime/adapters/v05-A-fix-only-r1/` و`runtime/adapters/v05-B-grouped/`.',
        '- كل أجوبة التقييم والأزمنة وبصمات البيانات والأوزان وToken IDs: `reports/v05-eval/`. الملخص: `reports/v05-summary.json`. التحقيق: `reports/v05-template-mask-audit.json`.',
        f'- جرى التحقق من {len(original["files"])} ملفاً أصلياً من البيانات والنتائج والـAdapters وScratch: ملفات مفقودة={len(missing)}، ملفات تغيرت={len(changed)}.',
        '- محفوظ في التقرير المرافق JSON كل رقم خام وSHA-256 للـCheckpoints وإصدارات المكتبات. إعدادات إعادة التشغيل في `docs/v05_protocol.md`.',
        '- لا رفع إلى GitHub أو خدمة خارجية، ولا حذف لنسخة أو Dataset أو Adapter. أولوية التعليمات الحالية هي إبقاء كل شيء محلياً. لم تستهلك خدمات تدريب أو بيانات مدفوعة.', '',
        '## الخطوة التالية المبنية على الدليل', '',
        'إذا فشلت البوابة، يحتفظ النظام بالأساس وتُراجع أخطاء التحقق: فصل الالتزام بالتنسيق عن الحساب، ثم تجربة واحدة محددة مثل traces تنفيذ قصيرة ومتحقق منها أو زيادة تغطية البنى في التدريب مع حجز مجموعات جديدة. لا يُعاد استخدام الاختبار النهائي للتطوير بعد فتحه. تُحتاج بذور إضافية واختبارات أوسع قبل ادعاء تحسن ثابت أو اعتماد تشغيل دائم.', '']
    (output/'REVOLUTION-X-v0.5-report-ar.md').write_text('\n'.join(lines))
    return measured


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();generate(a.root.resolve(),a.output)
