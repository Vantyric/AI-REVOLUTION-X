from pathlib import Path
import json
import re

repo=Path('.')
reports=repo/'reports/v07'

def load(path):
    return json.loads(path.read_text())


def cells(report,names):
    return [f"{report['domains'][d]['correct']}/{report['domains'][d]['n']}" if d in report['domains'] else '—' for d in names]


lines=['# REVOLUTION-X v0.7 · نتائج 26 نوفمبر 2026','',
       'أثبت المرشح تحسناً محدداً في التمييز بين طلب الحساب وذكر الأرقام داخل طلب آخر. رُفض اعتماده للمحادثة العامة بسبب تراجع تتبع Python. النموذج التشغيلي هو Qwen3-4B-Instruct-2507-4bit.','',
       '## الأوزان وتقييم التعميم','',
       'تدريب SFT مختلط من 409 أمثلة يشمل 160 مثال GSM8K من التدريب الرسمي، 119 حلاً برمجياً من تدريب MBPP، 80 مثال إعادة تشغيل للتوجيه، 32 مثالاً متقابلاً و18 مثالاً عربياً مؤلفاً. تجربتا البذرتين 707 و708 تشتركان بالإعدادات. تجربة التوطين تستبدل 64 مثالاً إنجليزياً بعمليات عربية ومواقف متقابلة عند نفس البذرة والميزانية.','',
       '| المجموعة | DIRECT | CALC | رياضيات عربية | تعليمات عربية | تتبع Python |','|---|---:|---:|---:|---:|---:|']
domains=('direct','calc','arabic-math','arabic-instruction','code-trace')
for label in ('base-dev','707-0000040-dev','707-0000080-dev','708-0000040-dev','708-0000080-dev',
              'localized-0000040-dev','localized-0000080-dev','base-test','tuned-test'):
    path=reports/f'{label}.json'
    if path.is_file():
        lines.append('| '+label+' | '+' | '.join(cells(load(path),domains))+' |')
decision=load(reports/'decision.json')
lo,hi=decision['grouped_ci95']
lines.extend(['',f"اختير Checkpoint البذرة 708 عند خطوة 80 من مجموعة التطوير قبل الاختبار. على {decision['n']} حالة ضمن {decision['groups']} سيناريو، كان الفرق الكلي {decision['gain']*100:+.2f} نقطة مئوية وفاصل الثقة الزوجي المُجمّع 95% من {lo*100:+.1f} إلى {hi*100:+.1f}. التحسن جاء من CALC وحافظ على DIRECT، لكن خسارة حالة تتبع واحدة تمنع الاعتماد. لا تكافئ هذه النتائج قدرة حسابية عامة.",'',
              '| التجربة | فقد التحقق أولاً ثم أخيراً | تغير L2 | ذروة MLX | زمن التدريب |','|---|---:|---:|---:|---:|'])
measured={}
for path in sorted((repo/'runtime/adapters').glob('v07-*/experiment.json')):
    r=load(path)
    measured[path.parent.name]={k:r[k] for k in ('status','base_validation_nll','final_validation_nll',
        'adapter_delta_l2','wall_seconds','peak_mlx_bytes','trainable_parameters','weights_actually_changed','resources','checkpoints')}
    if r['final_validation_nll'] is not None:
        lines.append(f"| {path.parent.name} | {r['base_validation_nll']:.3f} → {r['final_validation_nll']:.3f} | {r['adapter_delta_l2']:.5f} | {r['peak_mlx_bytes']/1e9:.2f} GB | {r['wall_seconds']:.1f} s |")
lines += ['', '## المجموعات العامة ومقارنة الأساسات', '',
          '| النموذج | GSM8K | MMMLU عربي | BBH استدلال | MBPP دوال مقيدة | IFEval | زمن مجموعة 112 | ذروة MLX لمجموعة 112 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
variants= {}
for variant in ('base','tuned','Qwen3.5-4B','Qwen3.5-9B'):
    public=reports/f'{variant}-public.json'
    if not public.exists():
        continue
    stats=variants[variant]={}
    report=load(public)
    stats['public']=report['domains']
    stats['time']=report['seconds']
    stats['peak_mlx_bytes']=report['peak_mlx_bytes']
    values=cells(report,('gsm8k','mmmlu-ar'))
    for name,domain in (('bbh-reasoning','bbh-explained'),('mbpp','mbpp-pure'),('ifeval','ifeval-slice')):
        f=reports/f'{variant}-{name}.json'
        if f.is_file():
            r=load(f)
            values+=cells(r,(domain,))
            stats[name]=r['domains']
        else:
            values+=['—']
    values += [f"{report['seconds']:.1f} s",f"{report['peak_mlx_bytes']/1e9:.2f} GB"]
    lines.append('| '+variant+' | '+' | '.join(values)+' |')
lines += ['', 'ميزانية BBH الأولية 8 رموز قطعت الشروح. رُفع الحد في بروتوكول منفصل ومطابق لكل نموذج مع طلب كتابة الخيار بعد Final. المقارنة العامة تستعمل القالب الأصلي لبدائل Qwen3.5 مع تعطيل التفكير، وتستعمل قالب Instruct الصريح للأساس. زمن المجموعة 112 يشمل بروتوكول BBH القصير. عينة MBPP تختبر دوال اجتازت مرجعياتها فعلياً في منفذ Python مقيّد، وقد يرفض حلولاً صحيحة خارج الجزء المدعوم. المجموعات العامة يمكن أن تكون ظهرت في التدريب المسبق.', '']
for variant in ('Qwen3.5-4B','Qwen3.5-9B'):
    if variant not in variants:
        lines.append(f'{variant} لا يملك نتيجة مكتملة في سجل هذه الدفعة. تبقى مقارنة النقل والترقية معلقة.')
if 'Qwen3.5-9B' in variants:
    lines += ['يبقى Qwen3-4B-Instruct-2507-4bit الأساس التشغيلي. حقق 9B أعلى نتيجة في عينة MMMLU العربية، واكتمل فحص LoRA القصير عليه. في GSM8K أجاب عدة مسائل بشرح استنفد ميزانية 256 رمزاً قبل كتابة النتيجة. تعكس الدرجة بروتوكول القياس بهذا السقف. قارن قابلية تدريب 4B و9B داخل كل نموذج، لأن أعداد الطبقات المدربة وحجم الدفعة وطول السياق تختلف بين التجربتين.', '']
    lines += ['اختبار تطوير تشخيصي من 40 حالة لكل أساس.', '',
              '| الأساس | DIRECT | CALC | رياضيات عربية | تعليمات عربية | تتبع Python |',
              '|---|---:|---:|---:|---:|---:|']
    dev_domains = ('direct', 'calc', 'arabic-math', 'arabic-instruction', 'code-trace')
    for name in ('base', 'Qwen3.5-4B', 'Qwen3.5-9B'):
        path = reports / f'{name}-dev.json'
        if path.is_file():
            lines.append('| ' + name + ' | ' + ' | '.join(cells(load(path), dev_domains)) + ' |')
    lines.append('')
for tag in ('base','tuned'):
    f=reports/f'{tag}-arithmetic-diagnostic.json'
    if f.is_file():
        lines.append(f"تشخيص الرياضيات العربية على أمثلة التطوير مع مساحة شرح أطول — {tag}: "
                     +cells(load(f),('arabic-math-explained',))[0]+'. لم يستخدم التشخيص لاختيار Checkpoint.')
latency = {}
for name in ('base','Qwen3.5-4B','Qwen3.5-9B'):
    f=reports/f'{name}-latency.json'
    if f.is_file():
        latency[name]=load(f)
if latency:
    lines += ['', 'زمن الاستدلال الدافئ على نفس 12 مطالبة نصية، بسقف 24 رمزاً لكل جواب.',
              '', '| الأساس | زمن أول رمز | الزمن الكامل | سرعة التوليد | عدد الرموز الناتجة | ذروة MLX الوسيطة |',
              '|---|---:|---:|---:|---:|---:|']
    for name,data in latency.items():
        m=data['median']
        lines.append(f"| {name} | {m['first_seconds']:.3f} s | {m['full_seconds']:.3f} s | "
                     f"{m['decode_tps']:.1f} رمز/ثانية | {m['emitted_tokens']:.0f} | {m['peak_mlx_bytes']/1e9:.2f} GB |")
    lines += ['', 'أنهت النماذج الإجابة بعد أعداد مختلفة من الرموز. قارن زمن أول رمز بين النماذج، واقرأ الزمن الكامل وسرعة التوليد مع عدد الرموز الناتجة.']
lines += ['','## كفاءة Metal والأدوات','',
          '| رموز المقدمة | أول رمز بلا كاش وبالكاش | زمن كامل بلا كاش وبالكاش | تطابق النص | تطابق KV 4-bit |',
          '|---:|---:|---:|---:|---:|']
cache={}
if (reports/'cache.json').is_file():
    cache=load(reports/'cache.json')
elif (reports/'cache.progress.jsonl').is_file():
    cache={'groups':[json.loads(r) for r in (reports/'cache.progress.jsonl').read_text().splitlines()]}
tool_rows=[]
for g in cache.get('groups',[]):
    a,b,q=[g['metrics'][method] for method in ('full','cached','kv4')]
    lines.append(f"| {g['prefix_tokens']} | {a['first_s']:.3f} / {b['first_s']:.3f} s | {a['total_s']:.3f} / {b['total_s']:.3f} s | {g['identical']}/{a['n']} | {g['kv4_identical']}/{q['n']} |")
    for row in g['rows']:
        if 'arithmetic' not in row:
            continue
        arith=row['arithmetic']
        match=re.search(r'(?:^|=)\s*([-+]?\d+)\.?\s*$',row['full']['text'])
        tool_rows.append(arith | {'numeric_correct':bool(match and match[1]==arith['expected'])})
if tool_rows:
    n=len(tool_rows)
    model=sum(r['model_exact'] for r in tool_rows)
    tool=sum(r['tool_exact'] for r in tool_rows)
    numeric=sum(r['numeric_correct'] for r in tool_rows)
    lines += ['', f'في {n} طلباً حسابياً صريحاً، طابق النموذج وحده الناتج النصي في {model}/{n} والأداة الحسابية في {tool}/{n}. عند السماح بصيغة المعادلة البسيطة المنتهية بالعدد، تطابق الناتج في {numeric}/{n} من أجوبة النموذج. طبقة النظام تنسب جواب الأداة بوضوح. نتائج الكاش الأسرع لم تحافظ على كل المخرجات، فلا يُفعّل تلقائياً.']
if cache.get('groups'):
    groups = cache['groups']
    matched = sum(g['identical'] for g in groups)
    total = sum(g['metrics']['full']['n'] for g in groups)
    q_matched = sum(g['kv4_identical'] for g in groups)
    q_total = sum(g['metrics']['kv4']['n'] for g in groups)
    largest = groups[-1]['metrics']
    lines += ['', f'إجمالي تطابق الكاش {matched}/{total}. تطابق KV 4-bit هو {q_matched}/{q_total}. '
              f'في أكبر مقدمة بلغ وسيط سرعة التوليد {largest["full"]["decode_tps"]:.1f} ثم {largest["cached"]["decode_tps"]:.1f} رمز/ثانية، '
              f'وذروة MLX الوسيطة {largest["full"]["peak_bytes"]/1e9:.3f} ثم {largest["cached"]["peak_bytes"]/1e9:.3f} GB.']
lines += ['', '## Scratch والمنتج', '',
          'Scratch مستقل على CPU. عند نحو 42–44 ألف معامل وبميزانية 92,160 رمزاً لكل تشغيل، سجّل GRU فقد اختبار 2.549 في البذرتين مقابل 2.633 و2.635 للـTransformer. احتاج 0.637–0.671 ثانية للتدريب مقابل 0.427–0.429 ثانية. هذا اختبار بيانات بايتات اصطناعية، ويظهر مقايضة في الزمن والفقد.',
          '',
          'اجتاز المنتج 88 اختباراً برمجياً في بيئة Wheel نظيفة، واختبارين إضافيين على Metal. اجتازت حزمة Wheel اختبار HTTP محلياً للواجهة وفحص الحالة والحاسبة. واجهة الويب والـAPI تشتركان في تحميل MLX من إعداد المشغّل فقط. يُتحقق من ملفات LoRA المطابقة لبصمات الأساس، ومن دليل اعتماد صريح للمحادثة. فحص Linux/CUDA جاهز للتشغيل على مضيف يملك CUDA. هذه البيئة Darwin دون Docker أو CUDA، لذلك لم يُنفذ اختبار Linux الكامل ولم تبدأ خدمة استضافة. النشر العام يحتاج موافقتك.',
          '',
          'استئناف البحث من التراجع المحدد في تتبّع Python واختبار اتباع التعليمات العربية. احجز مجموعة جديدة لأي تعديل بعد مشاهدة نتائج هذه الدفعة. في التشغيل، وفّر مضيف Linux/CUDA ونسخة Transformers كاملة قبل خطوة القبول.']
followup = {}
for trial in sorted((repo/'reports/v071').glob('*-dev.json')):
    followup[trial.stem]=load(trial)['domains']
if followup:
    lines += ['', '## الجولة اللاحقة للرياضيات والبرمجة', '',
              'تدريب جديد من الأساس يضم 276 مثالاً، منها 132 مسألة عربية محلولة، و12 إصلاح دالة بمحاولات سليمة ومعطوبة متحققة، و132 مثال إعادة تشغيل من التدريب السابق. لا يستعمل الاختبار المحجوز السابق لاختيار المرشحين. عينة التطوير الجديدة فيها 28 حالة، وعينة التأكيد الجديدة 56 حالة.',
              '', '| مرشح التطوير | الرياضيات العربية | تنفيذ الدالة |','|---|---:|---:|']
    for name,domains in followup.items():
        lines.append('| '+name+' | '+' | '.join(cells({'domains':domains},('arabic-math-explained','mbpp-pure')))+' |')
    for name in ('selection','selection-scaled','decision'):
        f=repo/'reports/v071'/f'{name}.json'
        if f.is_file():
            followup[name]=load(f)
    if 'decision' in followup:
        result=followup['decision']
        lo,hi=result['grouped_ci95']
        rows = []
        for name in ('base', 'tuned'):
            path = repo / 'reports/v071' / f'{name}-test.json'
            rows.append(cells(load(path), ('arabic-math-explained', 'mbpp-pure')))
        lines += ['', f'في التأكيد المستقل، تغيّرت الرياضيات العربية من {rows[0][0]} إلى {rows[1][0]}، وتنفيذ الدوال من {rows[0][1]} إلى {rows[1][1]}.']
        lines += ['',f"فرق التأكيد {result['gain']*100:+.2f} نقطة مئوية على {result['n']} حالة، وفاصل 95% [{lo*100:+.2f}، {hi*100:+.2f}]. اجتياز البوابة = {result['passes_confirm']}."]
    elif 'selection-scaled' in followup and followup['selection-scaled']['chosen'] is None:
        lines += ['', 'مقادير LoRA الكاملة والمخفضة لم تجتز بوابة التطوير. بقيت مجموعة التأكيد الجديدة محجوزة.']
    elif 'selection' in followup and followup['selection']['chosen'] is None:
        lines += ['', 'لم تجتز الأوزان الكاملة بوابة التطوير. فحص المقادير المخفضة منفصل.']
(repo/'docs/v07_measured_ar.md').write_text('\n'.join(lines)+'\n')
(reports/'compact-summary.json').write_text(json.dumps({'confirmation':decision,'training':measured,
    'public':variants,'latency':{k:v['median'] for k,v in latency.items()},'followup':followup,'cache_groups':[{'prefix_tokens':g['prefix_tokens'],'metrics':g['metrics'],
    'identical':g['identical'],'kv4_identical':g['kv4_identical']} for g in cache.get('groups',[])],
    'paired_tool_exact':{'n':len(tool_rows),'base':sum(r['model_exact'] for r in tool_rows),
    'tool':sum(r['tool_exact'] for r in tool_rows),'base_numeric_suffix':sum(r['numeric_correct'] for r in tool_rows)}},ensure_ascii=False,indent=2)+'\n')
