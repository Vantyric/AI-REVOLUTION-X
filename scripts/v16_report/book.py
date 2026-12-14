import json,csv,statistics as st,math,subprocess,itertools,collections
from pathlib import Path
from statistics import mean
P=Path('runtime/v16');D=P/'HANDOVER';R=P/'render'
def read(p):return json.loads(p.read_text())
def select(k):return [v for n,v in rs.items() if n.startswith(k+'-')]
def avg(k,fun):return mean(map(fun,select(k)))
def fmt(x):return f'{x:.2f}'
def score(k,a,sub='scores'):
    return avg(k,lambda r:100*r[sub][a].get('hits',r[sub][a].get('exact'))/r[sub][a]['n'])
def table(head,rows):
    return '\n\n|'+'|'.join(head.split())+'|\n|'+'|'.join(['---']*len(head.split()))+'|\n'+'\n'.join('|'+'|'.join(map(str,row))+'|' for row in rows)+'\n\n'
def fig(title,vals,cap=100):
    return '\n\n<figure dir="ltr"><figcaption>'+title+'</figcaption>'+''.join(f'<div class="bar"><b>{k}</b><span><i style="width:{100*v/cap:.2f}%"></i></span><strong>{v:.2f}</strong></div>' for k,v in vals)+'</figure>\n\n'
def md(name,s):(D/name).write_text(s.strip()+'\n')
def links(ids):return ' · '.join(f'[{i}](https://arxiv.org/abs/{i})' for i in ids.split())
pages={'AR':[],'EN':[]}
def pair(ar,en,t='',a='',e=''):
    for lang,s,tail in [('AR',ar,a),('EN',en,e)]:
        pages[lang].append('## '+s.strip()+'\n\n'+t+'\n\n'+tail.strip())
import hashlib,sys,platform,importlib.metadata as im
from statistics import median
import numpy as np
G=2**30
def js(n,data):(D/n).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(f):
    with Path(f).open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def lines(p):return [json.loads(x)for x in p.read_text().splitlines()]
def git(*a):return subprocess.check_output(['git',*a],text=True).strip()
def export(n,rows):
    with (D/n).open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sub(name):
    return [v for n,v in sorted(rs.items()) if n.startswith(name+'-')]
def items(k,field='rows',**kw):
    return [r for d in sub(k)for r in d[field]if all(r[a]==b for a,b in kw.items())]
def hits(rows,k='hits'):return sum(r[k] for r in rows)
def med(rows,k,scale=1):return fmt(scale*median(r[k] for r in rows))
def perc(x,n):return fmt(100*x/n)
def ratio(a,b):return str(a)+'/'+str(b)
def meanv(rows,k):return fmt(mean(r[k] for r in rows))
def ci(diff,group):
    g=np.asarray(group);d=np.asarray(diff)
    mat=np.asarray([[d[g==k].sum(),(g==k).sum()]for k in sorted(set(g))])
    b=mat[np.random.default_rng(17013).integers(0,len(mat),(10000,len(mat)))].sum(1)
    return ' … '.join(map(fmt,np.percentile(100*b[:,0]/b[:,1],[2.5,97.5])))
def cols(r):return [r['arm'],r['hits'],r['n']]
rs={f.parent.name:read(f) for f in sorted(P.glob('*/result.json')) if f.parent.name!='life-ewc-1607'}
jobs={f.stem:lines(f)for f in sorted(P.glob('job-*.jsonl'))}
T=sum(q[-1]['elapsed']for q in jobs.values())
head=git('rev-parse','HEAD');parent=git('rev-parse','safety/pre-v16-20261214')
branch=git('branch','--show-current')
pin=read(P/'candidate.json');name=pin['name']
assert sha(pin['path'])==pin['hash']
stats=read(P/'corpus/manifest.json')
manifest=dict(**stats,local_only=True,links=['https://huggingface.co/datasets/wikimedia/wikipedia','https://github.com/huggingface/tokenizers/blob/main/LICENSE','https://github.com/ml-explore/mlx-lm'],teacher_use='Qwen choices from synthetic questions only. Logits supplied to experimental student heads only. No weight redistribution.',models={})
for key in ['gemma','oss']:
    x=read(P/'corpus'/f'{key}-info.json')
    manifest['models'][key]=dict(id=x['id'],revision=x['sha'],card=x['cardData']['license'],downloaded_weights=False)
for k in ['4','9']:
    manifest['models'][k]=dict(id='mlx-community/'+read(P/f'http-{k}.json')['info']['qwen'],files=read(Path('configs/v15/reference-nine.json'))if k=='9'else read(Path('configs/v10/foundation-mlx.json'))['files'],license='Apache-2.0 per card',frozen=True)
manifest.update(splits='Natural text grouped by article, disjoint synthetic prompt strings, shared answers on rephrase, group holdout for 3 science concepts. Numerical pairs may recur across families. No protected or owner data.',posttraining='New authored code, arithmetic and label probes. Fresh generated fit, length and wording shifts. SHA per split.json in registry. No distribution claim.')
js('RX-DATA-AND-LICENSE-MANIFEST.json',manifest)
curves=[];end={};evaluation=rs['evaluation']['rows']
for path in sorted(P.glob('lm-*')):
    training=lines(path/'train.jsonl');series=lines(path/'curve.jsonl')
    assert len(training)==series[-1]['step']
    for row in series:
        t=row['step'];f=path/(str(t)+'.pt')
        assert row['targets']==t*2048 and sha(f)==row['sha256']
        ev=next((r for r in evaluation if r['step']==t and r['name']==path.name),{})
        curves.append(dict(name=path.name,params=row['params'],step=t,targets=t*2048,train_s=row['train_s'],eval_s=row['eval_s'],RSS_peak=row['peak'],last_batch_NLL=training[t-1]['nll'] if t else '',validation_NLL=row['valid']['nll'],held_BPB=row['held-doc']['bpb'],held_bytes=row['held-doc']['bytes'],exact_sample_EN_30=row['exact'],exact_full_90=ev.get('exact',''),languages=json.dumps(ev.get('lang',{})),sha256=row['sha256']))
        end[path.name]=curves[-1]
export('RX-INDEPENDENT-TRAINING-CURVES.csv',curves)
total=sum(r['targets']for r in end.values())
eff=sum(r['train_s'] for r in end.values())
main=[r for r in curves if r['name']==name]
def evalrow(n,t):return next(r for r in evaluation if r['name']==n and r['step']==t)
selected=evalrow(name,pin['step'])
audit=rs['audit']; arms={x['arm']:x['rows']for x in rs['chat']['arms']}
bank=[r for r in read(P/'bank.json')if r['split']!='calibrate']
assert [r['id'] for r in bank]==[r['id']for r in arms['prime']]
groups=[r['family']for r in bank]
def diff(i,j,gr=groups):return ci([int(a['hit'])-int(b['hit'])for a,b in zip(arms[i],arms[j])],gr)
chatstat=[[k,hits(a,'hit'),hits(a,'answered'),perc(hits(a,'hit'),hits(a,'answered')),hits(a,'external'),hits(a,'tool'),med(a,'seconds',1000)]for k,a in arms.items()]
bench=[]
for k,rows in arms.items():
    for group in ['all',*sorted(set(groups))]:
        r=[x for x in rows if group=='all'or x['family']==group]
        bench.append(dict(track='chat',arm=k,group=group,seed='',correct=hits(r,'hit'),n=len(r),answered=hits(r,'answered'),references=hits(r,'external'),tools=hits(r,'tool'),seconds=sum(x['seconds']for x in r),visits=''))
for d in sub('student'):
    for r in d['rows']:bench.append(dict(track='student',arm=r['arm'],group='reordered',seed=d['seed'],correct=r['hits'],n=r['n'],answered=r['n'],references=0,tools=0,seconds=r['seconds'],visits=r['visits']))
for row in bench:row['percent']=100*row['correct']/row['n']
export('RX-TEACHER-STUDENT-BENCHMARKS.csv',bench)
batches=rs['batches'];bb=batches['rows']
parallel=[dict(width=v['width'],sorted=v['order'],requests=len(v['answers']),exact=v['exact'],same_as_serial=sum(a==b for a,b in zip(v['answers'],bb[0]['answers'])),throughput=v['throughput'],total_s=v['time'],mean_wait_s=mean(v['wait']),median_first_s=median(v['first']),p50_s=v['p50'],p95_s=v['p95'])for v in bb]
export('RX-PARALLEL-BENCHMARKS.csv',parallel)
export('RX-HYPERPERCEPTION-BENCHMARKS.csv',[dict(seed=x['seed'],**r)for x in sub('read')for r in x['rows']])
sft=sub('sft')
straces=[]
for d in sft:
    f=P/d['name']
    a=read(f/'retention-0.json')['flags'];b=read(f/'retention-500.json')['flags']
    z=read(f/'new-500.json')['flags'];gr=[r['family']for r in read(f/'split.json')['new']]
    v=[d['name'][4:],d['targets'],d['final']['new']['hits'],d['final']['shift']['hits'],sum(b),sum(x>y for x,y in zip(a,b)),fmt(d['seconds'])]
    straces.append(v)
    d['lost']=v[-2];d['family_delta_interval_pp']=ci(z,gr)
assert [(r[2],r[4],r[5])for r in straces]==[(153,2,76),(144,1,77),(144,76,5),(137,79,4)]
cycles=[read(f)for f in sorted(P.glob('cycle-*/result.json'))]
live=read(P/'http-4.json');nine=read(P/'http-9.json')
manual=read(next(P.glob('interactive/*/result.json')))
prior=read(P/'web-check/browser.json');final=read(P/'web-final/browser.json')
stream=read(P/'web-final/stream.json')
assert not final['external'] and not prior['external'] and stream['cancelled'] and stream['reusable']
assert len(cycles)==12 and all(v['stable']and v['available']for v in cycles)
near=read(P/'corpus/valid.json')
flag=read(P/'evaluation'/f'{name}-2560.json')['hits']
assert sum(flag)==selected['exact']==78
vl=[r['family']for r in near]
paired=ci(flag,vl)
assert [r[1]for r in chatstat]==[15,13,46,66,24,55,67,68]

pair('أين وصل النموذج المستقل؟','How far did the independent model get?',
'',f"""RX GENESIS PRIME  /  1.6  /  14 DEC 2026

تسلّم بحثي محلي • فرع مستقل • لا اعتماد تشغيلي

### النتيجة القابلة لإعادة الاختبار
تعلّم مولّد جديد من الصفر إنتاج إجابات قصيرة بالعربية والعراقية والإنجليزية. انتقل من صفر إلى **78 من 90** على أسئلة قريبة من تدريبه. لم يحل أياً من **72** مسألة جديدة ذات إجابة محددة. يحتاج الباحث إلى التعامل معه كنموذج أولي محدود المعرفة.

### ما الذي تحسّن فعلاً؟
دُرّب {pin['params']:,} معامل على {pin['step']*2048:,} هدفاً رمزياً. لا توجد أوزان Qwen داخل PRIME. يستدعي وضع التعاون المرجع المحلي علناً عند الحاجة. لا يمرر الوضع المستقل أي سؤال إلى نموذج آخر.

### قرار الدورة
يعمل المرشح في واجهة البحث فقط. بقي الفرع السابق والأوزان التشغيلية كما هي. لم تُفتح بنوك التأكيد أو النهائي ولم تُستوف شروط الاعتماد. تشرح الصفحات التالية أين يساعد التدريب، وأين يفسر الحساب الخارجي النتيجة.""",f"""RX GENESIS PRIME  /  1.6  /  14 DEC 2026

Local research handover • experimental branch • no production approval

### Reproducible finding
A newly initialized generator learned short replies in Arabic, Iraqi Arabic and English. It moved from zero to **78 of 90** on near-training questions. It solved **none of 72** new exact-answer tasks. Treat this as a narrow prototype.

### What changed in the weights?
The selected run trained {pin['params']:,} parameters on {pin['step']*2048:,} token targets. PRIME contains no Qwen weights. Synergy discloses reference calls. Independent mode never routes to another model.

### Decision
The candidate is available in the research UI. The prior branch and operational weights remain intact. The confirmation and final banks stayed closed. The approval criteria remain unmet. This report separates generation, structural priors, verification and tool effects.""")
pair('ما الذي نُقارن به؟','What counts as a baseline?',table('Track Fit Held Interpretation',[
['LM','4,006','90','known topics / recombination'],['Concept','21 topics','3 × 15','new topic labels'],['Numbers','1 … 29','224','left operand 30 … 33'],['Prose','63 articles','8 articles','per-byte loss'],['Chat','24 calibration','108','exploratory mixed proxy'],['Transfer','2,160','360 + 360','length, then syntax'],['Teachers','96','32','same countries, new options']]),
"""في الإصدار 1.5 كان GENESIS Compact يقتصر على تحريك حالة في ثمانية مواضع. كان الامتناع خارج النطاق متوقعاً. تختلف عينات ذلك الإصدار ومقاييسه، لذلك لا نحسب فارق دقة بين الإصدارين. الضابط هنا تهيئة النموذج نفسه قبل التدريب.

لم تتغير نسخة الإصدار العام. تأكدنا من أدلة 1.5 قبل العمل واحتفظنا بوسم الرجوع. وسم الإصدار العام غير موجود في هذه النسخة المحلية. لا يُستنتج منه وضع GitHub حالياً.

تداخل المفاهيم متعمّد في اختبار إعادة الصياغة. يتكرر المعنى وجزء من الجواب حتى مع اختلاف نص السؤال. تشمل عينة المحادثة 12 طلباً مفتوحاً بمؤشر كلمة فقط.""",
"""The v1.5 Compact model manipulated eight positions and abstained elsewhere. Its samples and grading differ. The within-cycle baseline is the same newly initialized model. A cross-version percentage would be misleading.

Prior evidence was checked before work. The rollback tag remains. The public release tag is absent from this restored checkout. No inference about current GitHub status follows from that absence.

Rephrasing intentionally overlaps topics and target phrases. Twelve open questions have only a keyword proxy. Topic and numerical split labels refer to the authored QA generator. Articles may mention the same concepts or values.""")
pair('من أين جاءت البيانات؟','Data provenance and limits',
table('Split Rows BPE Bytes+markers',[[k,v['n'],v['bpe'],v['byte']]for k,v in stats['stats'].items()]),
"""صيغت محلياً أسئلة علمية وقصص قصيرة وأوامر ومحادثات وتمارين حساب وبايثون. اللهجة العراقية أمثلة مؤلفة دون تحكيم مستقل من متحدثين. لم تدخل محادثات المالك في التعلم.

استخدمنا مقتطفات من [ويكيبيديا](https://huggingface.co/datasets/wikimedia/wikipedia) بنسختي العربية والإنجليزية المبسطة من لقطة 20231101. عولجت بدايات المقالات حتى 4200 حرف مع ترشيح الطول والعناوين والتكرار. سجل المصدر ينسب النصوص للمساهمين ويتضمن روابط المقالات وتجزئات الملفات وشروط CC BY-SA 3.0 المذكورة في البطاقة. لم تُوزع البيانات أو الأوزان.

تعلّم [المرمّز](https://github.com/huggingface/tokenizers/blob/main/LICENSE) على التدريب فقط. نجحت 12 إعادة ترميز وعكس شاملتين للتشكيل والأرقام والنص النادر والشفرة. تمثّل أعداد الجدول مروراً واحداً مع علامتي بداية ونهاية لكل مستند.""",
"""Local examples cover science, conversations, tiny stories, arithmetic and Python. Iraqi Arabic is authored and lacks independent dialect review. Owner conversations were excluded.

[Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) 20231101 Arabic and Simple English rows supplied natural text. Extraction used at most the first 4,200 characters per article, length and URL filters, and deduplication. The manifest records contributor attribution, article links, file digests and CC BY-SA 3.0 as indicated on the card. No texts or weights were distributed.

The [tokenizer](https://github.com/huggingface/tokenizers/blob/main/LICENSE) saw training rows only. Twelve round trips passed for diacritics, Arabic digits, rare characters and code. Counts include two boundary markers per item. Numerical and role examples remain strongly templated.""")
pair('كيف يولّد PRIME النص؟','How PRIME generates text',table('Component Choice',[
['Vocabulary','768 byte BPE + BOS + EOS'],['Residual width / heads','176 / 4'],['Unique blocks / passes','3 / 2'],['FFN','528 GELU'],['Window / batch','128 / 16'],['Optimizer','AdamW 0.9, 0.98 · decay 0.02'],['Warmup / clip','32 steps / L2 1.0'],['Seed / device','1601 / CPU FP32']]),
"""تربط طبقة الإخراج وزنها بتمثيل المفردات. في كل كتلة تنتج بوابتان معاملين لكل موقع يوزنان خرج الانتباه والطبقة الأمامية. تمر الحالات مرتين عبر الكتل نفسها. يحد هذا من عدد المعاملات مقابل حساب إضافي.

دُرّب تسلسل النص الكامل بتوقع الرمز التالي، بما فيه السؤال وحدود المستندات. كررت العينة أسئلة غير حسابية محددة ثلاث مرات. السياق المعبأ قد يعبر حدود المستند. التجارب اللاحقة فقط تحجب خسارة السؤال.

فُحصت الرموز العربية والشفرة، وبقي ضعف التركيب العددي. المعمارية تعديل تجريبي محلي يستند إلى الانتباه والتكرار. لا دليل على أسبقية أو تفوق عام.""",
"""Output projection shares the token embedding. Two per-position sigmoid gates weight attention and feedforward residuals. The same three blocks run twice. Reusing parameters has a compute cost.

The next-token objective includes questions and document boundaries. Selected non-arithmetic QA rows appear three times per sampling pool. Packed attention can cross boundaries. Only later supervised runs mask the question.

A smaller parameter budget does not imply lower latency. This is a local recurrent attention variant. Neither global priority nor general superiority has been established.""")
pair('منحنى التعلّم وحدّ التعميم','The divergence between fit and transfer',
table('Step Targets s NLL BPB Full/90',[[r['step'],r['targets'],fmt(r['train_s']),f"{r['validation_NLL']:.3f}",f"{r['held_BPB']:.3f}",r['exact_full_90'] if r['exact_full_90']!='' else '—']for r in main]),
f"""اختير أدنى فقد تحقق ضمن PRIME مع BPE فقط. هبط الفقد إلى 0.043، لكن تكلفة ترميز النصوص المحجوبة ارتفعت من 2.151 إلى 2.885 بت لكل بايت بعد الخطوة 1024. زيادة الحجم أو تكرار النصوص نفسها لا تعالج هذا التباعد.

بلغت سرعة الحلقة المختارة {main[-1]['targets']/main[-1]['train_s']:,.0f} هدفاً في الثانية. أزمنة التدريب تستبعد التقييم والحفظ. تقيس NLL هنا إجابات التحقق ونهاياتها. عدد أهداف التدريب يشمل التكرار.

تشير الشرطة إلى غياب قياس المطابقة الكاملة. عينة المنحنى الأولية ذات 30 سؤالاً اختارت الإنجليزية فقط بسبب ترتيب الصفوف. أعدنا المقارنة على اللغات الثلاث في النقاط المبينة.""",
f"""Selection minimized validation NLL among BPE PRIME checkpoints. Answer NLL reached 0.043 while held-document cost rose from 2.151 to 2.885 bits per byte after step 1,024. This argues against more passes over the same corpus.

The selected loop processed {main[-1]['targets']/main[-1]['train_s']:,.0f} targets per second excluding evaluation and writes. Training targets count repeated exposure. Validation NLL scores answers and termination.

Dashes indicate missing full exact-match evaluations. The original 30-item stride sampled English only due to row order. Full multilingual rescoring at the indicated checkpoints corrects that limitation.""")
comparison=[]
for n,v in end.items():
    r=next(t for t in curves if t['name']==n and t['step']==1024)
    comparison.append([n[3:].replace('-bpe',''),r['params'],fmt(r['train_s']),r['exact_full_90'],fmt(r['held_BPB']),int(r['RSS_peak']/2**20)])
pair('هل فاز التصميم المتكرر؟','Did recurrence win?',table('Arm Params s EM/90 BPB MiB',comparison),
f"""تساوت الأهداف عند 2,097,152 لكل صف. يتسع سياق البايتات لنص أقصر، ويختلف مقام البايتات عند اقتطاع النص. تمثل الذاكرة ذروة العملية وقد تشمل نموذجاً سبق في العملية نفسها.

عند البذرة 1601 تفوق PRIME الصغير 51 مقابل 33. عند 1607 انعكس الترتيب إلى 45 مقابل 52. بميزانية نحو 11 ثانية يستطيع Transformer بلوغ 1024 خطوة ويبلغ PRIME الصغير 512 خطوة فقط، فيسجل 10 و9. هذه نقاط قريبة زمنياً دون استيفاء رياضي.

إجمالي التعرض للنماذج الثمانية {total:,} هدفاً في {eff:.1f} ثانية تدريب. المجموع عبر ضوابط مستقلة. لم يُدرّب نموذج بحجم 10 ملايين لأن زيادة الحجم إلى 3.52 مليون لم تثبت فائدة عند عدد الأهداف نفسه.""",
f"""Every row has 2,097,152 targets. Byte windows cover less text and truncation changes BPB denominators. RSS is a process high-water mark and may include a previous run.

At seed 1601 small PRIME scored 51 against 33. Seed 1607 reversed the ranking to 45 against 52. With roughly 11 seconds, the transformer reaches 1,024 steps while small PRIME reaches 512 with only 10 and 9 hits. These are near-time checkpoints without interpolation.

The eight training tracks consumed {total:,} targets across {eff:.1f} loop seconds. The 3.52M model provided insufficient evidence to justify a 10M trial on this corpus.""")
pair('أين يخطئ المولّد؟','What does the generator miss?',
fig('Selected checkpoint   /   exact match %',[('Arabic • near',100*28/30),('Iraqi • near',80),('English • near',100*26/30),('New concepts',0),('New numbers',1200/224),('New tasks',0)]),
f"""أجاب المولّد عن 28 و24 و26 من 30. شمل التحقق 63 إعادة صياغة و27 تركيباً مكانياً. من صفر إلى 78، بفارق 86.67 نقطة وفاصل استكشافي مقترن 95% قدره {paired} نقطة. استُخدم التحقق لاختيار الوزن وهذا يسبب تفاؤلاً في التقدير.

فشل في 45 صياغة لثلاثة مفاهيم محجوبة. في 224 حالة عددية جديدة سجّل 12 إجابة صحيحة كلها لباقي القسمة في بايثون. بقي الجمع والضرب والمقارنة وكتابة التعبير عند صفر.

استُخدم سحب مع الإرجاع 10,000 مرة ببذرة 17013 على مستوى عائلة المثال. تشمل عائلات المكان مجموعة كبيرة واحدة. الفواصل وصفية شديدة الحساسية لهذه البنية.""",
f"""Arabic, Iraqi and English exact counts were 28, 24 and 26 out of 30. Validation covered 63 paraphrases and 27 location recombinations. The change from zero to 78 is 86.67 points, exploratory 95% paired interval {paired}. Selection used the same set and can bias the estimate upwards.

Three withheld concepts failed across 45 variants. Of 224 numerical cases only 12 passed, all Python remainder questions. Addition, multiplication, comparison and expression writing scored zero.

Intervals resample paired families 10,000 times with seed 17013. Location is one large cluster. Sparse and unequal clusters limit inference.""")

pair('ما الذي تعلمته الأوزان الإضافية؟','Masked post-training and forgetting',
table('Arm Targets New Shift Old Lost s',straces),
"""بدأت أربع تجارب من النقطة 2560. لكل مرشح 500 خطوة AdamW بمعدل 0.0003 ودفعة 24. حُجبت خسارة السؤال والحشو ودُرّبت الإجابة ورمز النهاية. في ذراع المراجعة استُبدلت ثمانية أسئلة من كل دفعة بأمثلة قديمة من التدريب. عدد الخطوات متساوٍ وعدد الأهداف يختلف.

كانت البداية 0 من 360 عند إطالة القيم و5 من 360 عند تغيير الصياغة والطول معاً. يبيّن العمود الأخير قبل الزمن عدد الحالات القديمة التي فُقدت من أصل 78 صحيحة. أخفى صافي 79 أربع خسائر فعلية. لذلك عُزلت كل النماذج.

اشتُقت التجربة بعد معرفة نوع الإخفاقات في الاختبار المفتوح. البيانات الجديدة لا تقرأ تلك الأسئلة. هذه استطلاعات للمهارة، ولا يجوز اعتماد نتائجها كتأكيد مستقل.""",
"""Four forks start at step 2,560. Each used 500 AdamW steps, learning rate 0.0003 and batch 24. Prompt and padding losses were masked. Answer and EOS counted. Replay replaced eight items per batch with old training examples. Steps match, target counts differ.

Baseline was 0/360 for longer values and 5/360 for length plus wording shift. Lost counts previously correct examples that now fail. A final score of 79 masks four regressions. All four forks remain isolated.

This experiment followed inspection of failure types in the open probes. Its generator never reads those questions. The results are exploratory.""")
pair('ما الذي انتقل إلى قيم جديدة؟','Which skills transferred?',table('Seed/arm End Update Parity Python Bank/108',
[[d['name'][4:],*[d['final']['new']['by'][k]for k in ['end','update','parity','python']],next(v['hits']for v in audit['scores']if v['model']==d['name'] and v['set']=='bank')]for d in sft]),
"""في كل عمود مهاري 90 سؤالاً متوازنة لغوياً. استُخدمت سلاسل من ثلاثة أحرف قبل الحرف الأخير، ثم أربعة فخمسة. تشمل المهمات تحديد الرمز الثاني وتمييز الزوجي وقسمة بايثون الصحيحة. لم تنجح أي قسمة في النقل. نجحت بعض أمثلة الحرف الأخير والزوجية. تتشابه الأمثلة داخل العائلة.

في ذراع المراجعة وصلت نتيجة المصرف الأوسع إلى 17 من 108 مقابل 15 قبل التدريب. تغيير نقطتين فقط مع وجود خسائر يمنع اعتماد هذا المسار. تغيرت بذرة التحسين وبقي النموذج الأب والبيانات ثابتين.

الاختبار التالي يفصل أثر التكرار عن عدد الأهداف المثبتة. يثبّت عدد رموز الإجابة ثم يوزع مراجعة متنوعة ويقيس الخسائر بنداً بنداً.""",
"""Each skill column has 90 language-balanced cases. End-letter strings had three preceding letters, then four and five. Other tasks require returning a second code, recognizing parity and computing Python integer division. No division example transferred. Last-letter and parity tasks improved within a family.

Both replay forks scored 17/108 versus 15 before post-training. Two additional hits alongside old failures are insufficient for promotion. Optimization seeds changed while the parent and data stayed fixed.

Next, match answer-token exposure and vary only the amount and diversity of replay. Keep per-item regression accounting.""")
pair('ماذا أضاف التعاون مع المراجع؟','What did reference collaboration add?',
table('Arm Hit Ans Cond.% Ref Tool ms',chatstat),
f"""من أصل 108 طلبات، هناك 72 بإجابة محددة و24 بمطابقة عبارة و12 بمؤشر كلمة. نسبة الشرط تخص ما تمت الإجابة عنه. القيم الزمنية وسيط التقديرات الدافئة. المراجع لها تعليمات تنسيق إضافية وسقف 48 رمزاً بمرمزاتها. المقارنة تشغيلية وليست تماثلاً في الحوسبة.

أضافت الأدوات تسع إجابات حسابية، بفاصل مقترن {diff('tools','prime')} نقطة. لم يستخدم الموجّه المتعلم PRIME في أي من الطلبات المختبرة. ارتفع التعاون المتسلسل نقطتي اختبار فوق 9B بفاصل {diff('serial','q9')} نقطة. لا يحقق شرط الاعتماد.

الصفوف المركبة إعادة حساب على آثار مولدة فعلياً مع كلفة تقديرية، وليست قياساً حياً للخادم. النتيجة المفتوحة لا تقيس الطلاقة أو الاستدلال العام.""",
f"""Of 108 prompts, 72 use exact answers, 24 phrase matching and 12 keyword proxies. Cond. uses answered cases only. Time is median estimated warm milliseconds. References received extra formatting instructions. Each model had a limit of 48 of its own tokens. Compute was unequal.

Tools supplied nine arithmetic hits, paired interval {diff('tools','prime')} points. The fitted router never chose PRIME. Serial improved by two items over 9B, interval {diff('serial','q9')} points. Neither qualifies.

Combined arms replay measured generations and estimate cost. They are distinct from the live service. The open proxy cannot measure fluency or general reasoning.""")
pair('هل كان الفرق في المعرفة أم في التقييم؟','Where the benchmark can mislead',
table('Family n PRIME Tools 4B 9B Serial',[[k,groups.count(k),*[sum(r['hit']for r in arms[x]if r['family']==k)for x in ('prime','tools','q4','q9','serial')]]for k in sorted(set(groups))]),
"""كل أمثلة المنطق في هذا المصرف تسأل عن قسمة أعداد من الشكل 41 + 3j على ثلاثة. الجواب ثابت. كما تتطابق قيمة جواب البرمجة والتخطيط عبر كل زوج. لا يصح تفسيرهما كقدرتين مستقلتين. إعادة الصياغة تتطلب عبارة شبه مطابقة وقد ترفض أجوبة مرجعية سليمة.

لا يوجد تحكيم بشري مستقل للجودة. ينبغي موازنة الفئات، وفصل حلول العائلات وتقييم الشفرة بالتنفيذ المقيد، وتعمية هوية النماذج قبل المراجعة المقبلة.""",
"""Logic asks about divisibility of 41 + 3j by three, so all labels are identical. Program and trip-count questions also share the same numerical answer per pair. These are dependent probes. Phrase matching can reject valid reference paraphrases.

No independent human fluency judge was available. Balance labels, separate related task generators, test code with bounded execution, and blind model identity before the next review.""")
pair('هل أفاد التقطير؟','Did distillation help?',
table('Arm Hits/96 Train/288 ms/run',[[k,hits(items('student',arm=k)),hits(items('student',arm=k),'train'),med(items('student',arm=k),'seconds',1000)]for k in ['untrained','gold','hard','soft','shuffled','concept','concept-control']]),
"""أجاب كل مرجع عن 96 حالة تعليم و32 نقلاً باختيار أعلى احتمال بين أربعة أرقام. لكل بلد ست صياغات تعليمية وحالتان بتبديل الخيارات. اختبرنا تعلّم خريطة الاختيارات، والمعرفة عن البلدان نفسها متكررة.

تساوت التسميات المباشرة والصحيحة. تفوق ضابط الخلط على رأسي التعلم. أحرز تمثيل البلد 96 من 96 عبر البذور، وتعادل معه ضابط الهوية الصريحة. لا يظهر أثر خاص للمعلم. لم تُدمج رؤوس الطالب في المحادثة.

تتكرر أسئلة التقييم نفسها عبر البذور الثلاث. المقام 96 يعبّر عن عمليات قياس على 32 سؤالاً فريداً.""",
"""Both references solved 96 teaching examples and 32 reordered tests using probabilities restricted to four digit tokens. Six teaching examples and two transfer examples shared each country. The probe tests choice remapping.

Hard and gold supervision tied. Shuffled labels exceeded both trained heads. Concept encoding solved all cases, matching an explicit identity control. Teacher-specific benefit remains unsupported. These student heads are outside chat.

The denominator 96 reflects repeated evaluation of 32 unique questions across three seeds.""")
pair('كلفة كل مرجع وحدود الترخيص','Reference costs and license boundaries',
table('Local Check_s Load_s Teach_s Chat132_s Peak_GiB',[[k,*[fmt(rs['ref-'+k][c]) for c in ['check','load','teacher_s','warm']],fmt(rs['ref-'+k]['peak']/G)]for k in '49']),
"""تُحمّل نسخة [4B](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) أو [9B](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit) منفردة عبر [MLX-LM](https://github.com/ml-explore/mlx-lm). توثق البطاقتان Apache 2.0. تحققنا من الملفات قبل القياس. أرقام الذروة تخص MLX.

تختلف إشارة ترخيص [تحويل Gemma](https://huggingface.co/mlx-community/gemma-4-e2b-it-4bit) عن [المصدر](https://huggingface.co/google/gemma-4-E2B-it). حجم التحويل المقدر 3.31 GiB. يلزم حسم شروط النسخة المحددة قبل تنزيلها.

يقدّر حجم [تحويل GPT-OSS](https://huggingface.co/mlx-community/gpt-oss-20b-MXFP4-Q8) بنحو 11.25 GiB. لا يتبقى هامش مطمئن تحت 12 GiB. راجع [الناشر](https://openai.com/open-models/). اقتصر الفحص على التوافق الأولي والبيانات الوصفية. لم نحمّل أو نقس أداء أي منهما.""",
"""One frozen [4B](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) or [9B](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit) reference ran at a time under [MLX-LM](https://github.com/ml-explore/mlx-lm). Both cards indicate Apache 2.0. Files were verified before measurement. Peak refers to MLX.

The [Gemma conversion](https://huggingface.co/mlx-community/gemma-4-e2b-it-4bit) and [upstream](https://huggingface.co/google/gemma-4-E2B-it) differ in license metadata. Estimated footprint is 3.31 GiB. Resolve terms for the exact artifact before acquisition.

The [GPT-OSS conversion](https://huggingface.co/mlx-community/gpt-oss-20b-MXFP4-Q8) is about 11.25 GiB, leaving inadequate margin under 12 GiB. See [publisher](https://openai.com/open-models/). Only metadata and compatibility were screened for these two models. Neither was downloaded or run.""")
pair('الربط بين الكلمات والقيم','N13 • Binding roles to values',table('Input Normal Digits Depth Invert Noisy',
[[k,*[hits(items('role-'+k,shift=t))for t in ['normal','digits','depth','invert','noisy']]]for k in ['bag','whole','unplaced','placed']]),
"""ثلاث بذور، 384 مثالاً لكل حالة وبذرة. تتلقى شبكة التفاف محلية كلمات العملية والاسم والعدد ومعلومة الاسم المطلوب من نهاية السؤال. تتعلم معاملاً لكل موضع. لا تدخل إشارة الجمع أو الطرح الصحيحة سراً. يوفر المحلل مواقع الأرقام وقيمها العشرية.

تم التدريب على قيم 1 إلى 9 وعمق 3. ترفع التجربة الأطول العمق إلى 6. تتراوح الأرقام المنقولة بين 50 و999. يضاعف المقدار الكبير أخطاء صغيرة في المعامل. تتغير النتيجة جذرياً عند عكس الترتيب.

ضابط الكلمة المفردة يقص القيم الجديدة عند 9، وهو ضابط ضعيف عن قصد. أُصلح فشل تجميع الأطوال بين اللغات بالحشو من اليسار.""",
"""Three seeds contribute 384 examples each per column. A local convolution reads operation, name and number tokens. It compares each position with the queried final name to learn a coefficient. Correct signs are withheld. Numeric token locations and decimal magnitudes are supplied.

Training uses values 1–9 and depth three. Longer inputs use six terms. Transfer values range from 50 to 999. Large magnitudes amplify small coefficient errors. Reversing word order degrades binding.

The whole-number lookup clips larger values to nine, an intentionally weak control. Left padding fixed an initial multilingual batching failure.""")
combo=[[m,k,*[hits(items('combo-'+m,arm=k,shift=t))for t in ['normal','mixed','joint','joint-mixed']]]for m in ['normal','mixed']for k in ['float','quantized']]
pair('أثر التقريب وتنويع الترتيب','Separating order variation from rounding',
table('Training Readout Normal Mixed Long+large Both',combo),
"""تجربة متابعة من 480 حالة لكل بذرة وعمود. ثبّتنا 800 خطوة لكل نموذج، ودخلت أمثلة مختلطة الترتيب في التدريب الثاني. تضم حالة الضغط ست عمليات على قيم من 100 إلى 999 وكلمات معكوسة محلياً. أعيد استخدام مدخلات كل بذرة بين المقارنات.

حقق التدريب المختلط مع تقريب المعاملات إلى −1 أو 0 أو 1 نتيجة 1440 من 1440. أصاب الخرج المستمر ثلاث حالات فقط في العمود الأخير. يحمل فك الترميز معرفة صريحة بنطاق العمليات ويستخدم القيم الرقمية مباشرة. لا يجوز نسبة النتيجة إلى المولّد اللغوي.

الاختبار الحاسم التالي يتضمن معاملات كسرية وأفعالا جديدة ومجالات تستحيل فيها قاعدة التقريب الحالية.""",
"""Follow-up with 480 cases per seed per column and 800 updates per model. The second training distribution mixes local word orders. The joint test combines six terms, numbers from 100 to 999 and locally reversed word order. Arms share test inputs.

Mixed training plus projection onto −1, 0 or 1 solved 1,440/1,440. Continuous output solved three joint cases. Decoding supplies an operation prior and exact decimal values. This gain belongs to the combined mechanism. The language generator has no such score.

Next, include fractional coefficients, unfamiliar verbs and domains where this rounding rule is wrong.""")
bridgekeys=['bridge-bare','bridge-fixed','bridge-learned','bridge-joint','context-latent','context-ls','context-joint']
pair('لماذا لم تتحول المهارة إلى إجابة؟','N14 • When a latent skill fails to speak',
table('Arm Scalar/900 Phrase/900 Number Syntax',[[k,'—' if k=='bridge-bare' else hits(items(k,shift='pairs'),'value'),*[hits(items(k,shift=t))for t in ['pairs','number','syntax']]]for k in bridgekeys]),
"""مولد GRU صغير يتلقى معرف الفعل وقيمتين بحسب ترتيب الظهور. حُجبت أزواج مجموعها من مضاعفات ثلاثة عن التدريب. هذه مهمة فرعية بقالب محدود. لا يقرأ المولد هنا لغة حرة. خضعت المخرجات لتطابق لفظي كامل.

كانت قيمة المهارة المتعلمة صحيحة في 900 حالة، لكن العبارة فشلت في معظمها. بعد تصفير تمثيل الأعداد المباشر تحسن النقل عبر قناة المهارة. يظل عكس تركيب الجملة صعباً بسبب افتراض ترتيب الأعداد.

لا يُفسّر العمود العددي في الذراع المجردة كمهارة، فالخرج لا يستخدمه. تُستبعد هذه الوحدات من المحادثة العامة.""",
"""A small GRU sees a verb identity and two values in surface order. Training excludes pairs whose sum is divisible by three. This tightly constrained experiment uses exact phrase match. Its input is parsed.

The learned scalar was right on 900 held pairs while almost every phrase failed. Suppressing direct numeral embeddings improved transfer via the skill channel. Syntax shift still breaks the assumed argument order.

The bare arm ignores the diagnostic scalar. These submodules are excluded from general chat.""")

life=[]
for k in ['plain','replay','ogd','matched','rls','isolated','consolidate']:
    v=sub('life-'+k)
    life.append([k,*[fmt(100*mean(mean(d['hits'][a])for d in v)/512)for a in [7,15]],fmt(mean(sum(d['latency'])for d in v)*1000),round(mean(d['storage']for d in v)/1024)])
pair('حماية المهارات أثناء التعلّم','Retaining skills through sequential updates',
table('Method After8% After16% ms KiB',life),
"""تعلمت شبكة ذات 3280 معاملاً 16 دالة ثنائية على إحداثيين. تقيس النسبة متوسط دقة المهارات المكتسبة حتى تلك المرحلة على 512 نقطة لكل بذرة، بثلاث بذور. أحجام الملفات تشمل بيانات الاستئناف.

حافظت المربعات الصغرى التكرارية على جذع متعلم بعد المهارة الأولى. كلفتها تتضمن تحديث مصفوفة لكل رأس. تقترب المراجعة منها لكن يلزمها وصول إلى تسميات قديمة. ضابط العزل يحتفظ بنسخة لكل مهارة ويحمل الدرجة السابقة إلى المراحل التالية.

أنتجت عقوبة التجميع الأولية قيماً غير منتهية. عُزلت التجربة الفاشلة وأُبقيت ملفاتها. نُفذت نسخة مقيدة للتدرج. لا تكفي حماية اتجاه واحد لضمان حماية جميع الأمثلة.""",
"""A 3,280-parameter network learned 16 binary functions of two coordinates. Scores average acquired skills on 512 points per seed across three seeds. File sizes include resume data.

Recursive least squares freezes the trunk after skill one. Its cost includes covariance updates per head. Replay consumes previous labels. Isolation stores a separate specialist and carries forward its earlier score.

The initial consolidation penalty produced non-finite values. Failed state is quarantined and preserved. The revised arm clips gradients. Protecting one output tangent cannot ensure protection of every item.""")
pair('ما الذي يتغير عند الضغط على التعلّم؟','What the learning button changes',
table('Goal Before/1536 After/1536 Stable Trials',[[k,sum(r['before']for r in cycles if r['skill']==k),sum(r['after']for r in cycles if r['skill']==k),'3/3','3/3']for k in ['product','near','twice','hinge']]),
f"""دُرّب الجذع على 12 هدفاً. لكل دورة 1024 نقطة مولدة و512 نقطة اختبار، رأس من 49 معاملاً و240 تحديثاً بدفعة 128. شرط التجربة تحسن عن البداية و487 إصابة على الأقل وتطابق مخرجات المهارات القديمة المقاسة. حققته 12 دورة.

تجربة المتصفح الخاصة بعتبة الضرب انتقلت من {manual['before']} إلى {manual['after']} من 512. أعادت استخدام بذرة مخبرية، فلا تُعد تكراراً مستقلاً. استعمل زر التجربة ملف المرشح الذي نتج عن الدورة نفسها وفحص بصمته وقارن تنبؤه بالحساب.

يتطلب التدريب والتجربة موافقتين منفصلتين. دورة واحدة لكل تشغيل. لا يتغير مولّد النص أو المقيم. لا تُستخدم المحادثات للتدريب.""",
f"""The parent learned 12 objectives. Each cycle uses 1,024 synthetic points, a 512-point test, a 49-parameter head and 240 updates of batch 128. Trial availability requires improvement, at least 487 correct and identical measured logits for old skills. All 12 cycles passed.

The browser product-threshold test went from {manual['before']} to {manual['after']}/512. Its seed repeats a lab run. The trial loaded the new file from the same session, checked its digest and compared its prediction with arithmetic.

Training and trial each require consent. One cycle per launch. The generator and evaluator stay unchanged. Conversation data is excluded.""")
pair('هل يقلل التوقف المبكر الكلفة؟','Does early stopping help?',
table('Condition Rule Hits n MeanDepth Gate_ms Total_s',[[r['shift'],r['arm'],r['hits'],r['n'],fmt(r['depth']),fmt(r['gate']*1000),fmt(r['seconds'])]for r in rs['adaptive']['rows']]),
"""اختُبرت قاعدة استقرار الرمز الأول وقاعدة ثقة تتجاوز 0.9. القراران يثبتان العمق لبقية السلسلة. قد يستقر الرمز الأول ثم تحتاج الكلمات التالية مروراً إضافياً. خسر المساران أكثر من عشرين حالة نظيفة مقابل التكرار مرتين. بقي العمق ثابتاً في المحادثة.

تحذف حالة التشويش حرفاً في موضع معروف. لم تساعد زيادة الحساب على معرفة المفاهيم المحجوبة. الاختبار المقبل يقيس الخطر عند كل رمز مقابل الزمن الكلي.""",
"""One rule compares the first prediction across depths, another checks confidence above 0.9. Both commit the entire sequence to a single depth. Later tokens can require additional computation even when the first agrees. Each shortcut lost over twenty clean cases versus two passes. Chat keeps both passes.

The typo arm removes one character at a fixed position. More computation did not recover withheld concepts. Test per-token risk against total latency next.""")
pair('التمثيلات الداخلية وترتيب التدريب','Latent transitions and curriculum',
table('Channel FinalOnly TwoLabels AllLabels',[[k,*[hits(items('states',kind=k,sup=z))for z in ['last','two','all']]]for k in ['soft','hard','mixed']])+table('Order MeanCurve% End% ms',[[k,fmt(mean(mean(v['steps']) for v in items('order',mode=k))*100/4096),fmt(mean(v['steps'][-1]for v in items('order',mode=k))*100/4096),med(items('order',mode=k),'seconds',1000)]for k in ['random','error','delayed','diverse']]),
"""في شبكة تحولات من ست حالات وأربع عمليات، تعلمت المصفوفات على تسلسلات طولها أربعة واختُبرت على تسعة. المقام 1536. الإشراف الوسيط يقدم معلومة إضافية. لا يجوز وصفه باكتشاف تلقائي للخوارزمية.

أُعيد ترتيب 512 تحديثاً بكتل من ثمانية مع ثبات عدد الزيارات. تقيس الطريقة المؤجلة قيمة المثال بعد محاكاة ثلاثة تحديثات تالية. تستهلك أمثلة مساعدة وحساباً إضافياً. متوسط المنحنى يقيس 64 نقطة بعد التحديثات.""",
"""Six-state, four-operation matrices trained on length four and were evaluated on length nine. Denominator 1,536. Intermediate labels supply extra information. This does not establish spontaneous algorithm discovery.

A second probe reordered 512 updates in blocks of eight. Delayed utility simulates three future steps and uses additional support examples. The learning-curve average covers 64 observations at equal update counts. Compute differs.""")
pair('التخطيط والبحث بعد تبدل البيئة','Planning and search under changing dynamics',
table('Feedback Success/216 MeanSteps Errors',[[k,hits(items('worlds',mode=k),'success'),meanv(items('worlds',mode=k),'steps'),meanv(items('worlds',mode=k),'errors')] for k in ['static','recent','estimate']])+table('Search Right/150 Calls Median_us',[[k,hits(items('worlds','graphs',mode=k),'correct'),meanv(items('worlds','graphs',mode=k),'calls'),med(items('worlds','graphs',mode=k),'time',1e6)]for k in ['vector','bfs','dijkstra','astar','learned']]),
"""يتغير اتجاه المشغّل خمس مرات أثناء الوصول إلى ثلاث نقاط في 256 حركة. يكفي رد فعل قصير على اقتراب الهدف في هذا العالم أحادي البعد. لا يثبت ذلك تخطيطاً لغوياً طويل الأمد.

في الرسوم البيانية قورن طول الطريق بالمرجع. تختلف دلالة الاستدعاء بين توسعة طبقة وتوسعة عقدة. يجب قراءة الوقت والدقة معاً. لا تُنفذ هذه الخوارزميات افتراضياً في المحادثة.""",
"""The actuator reverses five times while pursuing three waypoints in at most 256 moves. Short outcome feedback suffices in this one-dimensional setting. This result cannot establish long-horizon language planning.

Graph search compares path length to a reference. A frontier call and a node expansion represent different work. Interpret time alongside correctness. These algorithms are outside automatic chat.""")
pair('اختبار الفرضيات وكلفة السؤال','Testing hypotheses and query cost',
table('Policy Hits/7200 MeanCost Time_ms',[[k,hits(items('strict',mode=k)),meanv(items('strict',mode=k),'cost'),med(items('strict',mode=k),'time',1000)]for k in ['uniform','random','split','cost']])+table('Verifier Pass/1080 Abstain',[[k,hits(items('check',mode=k),'hit'),hits(items('check',mode=k),'abstain')]for k in ['vote','one','check','extra']]),
"""خمسة أسئلة لكل قانون. حُصرت الفهارس دون 80 بعدما أمكن أن يلامس الاستعلام الأول حد التقييم في الوصفة القديمة. أُبقيت النتائج القديمة خارج المقارنة. فضاء المرشحين لا يحتوي القانون الدوري وجزءاً من معاملات الاختبار. أخفى أخذ عينة كل 8 أو 16 خطوة تغيرات دورية بفترة 8.

تتضمن تجربة التحقق تناقضات نصية وسلاسل منطقية ومقاطع جبرية مصطنعة. عُدّ الامتناع صحيحاً عند التعارض. الفحص الإضافي يفترض خطية الدالة الصحيحة، ولهذا يصبح مثالياً في هذا التوزيع فقط.""",
"""Five queries per law. A former query could touch evaluation index 80. Corrected indices stay below 80. Earlier data is excluded. The candidate class omits periodic laws and some coefficients. Sampling every eight or sixteen steps missed intermediate changes at period eight.

Synthetic candidates include text conflicts, logic chains and algebraic snippets. Abstention is correct for conflicting evidence. The extra check presumes a linear target. It can succeed perfectly on this constructed distribution.""")
assert combo[-1][-1]==1440 and combo[-2][-1]==3
assert all(max(x['indices'])<80 for x in items('strict'))
pair('نقل التمثيلات والسمات المضللة','Transfer and misleading features',
table('ImageFit N15 N60 N150',[[m,*[hits(items('cross',mode=m,n=n))for n in [15,60,150]]]for m in ['scratch','prior','symbol']])+table('Diverse Penalty Correct/9984',[[str(d),p,hits(items('cross','causal',diverse=d,penalty=p))]for d in [False,True]for p in [0,1]]),
"""تُقرأ صور مولّدة محلياً من 16×16 بكسل لثلاث فئات. يتغير الشكل من ممتلئ إلى حدود. مجموع الاختبار 900 لكل عمود. المسار الرمزي يحوي إشارة مشتقة من الفئة، والمقارنة اللازمة هي نقل مباشر من الصور مع تثبيت تسميات المصدر.

في تجربة منفصلة يتبدل اتجاه أربع سمات مرتبطة بالهدف. تستعمل العقوبة أزواجاً مولّدة تحت تدخل معروف. يُعطى النموذج وصولاً إلى هذا التدخل أثناء التدريب. لا نعدّه اكتشافاً سببياً من المشاهدة أو دليلاً على فهم الصور العامة.""",
"""Locally generated 16×16 images span three classes, shifting from filled to outline shapes. There are 900 tests per column. Symbol codes contain a class-derived signal. Direct image transfer with the same labels is the relevant control.

In a separate synthetic environment four correlated features reverse. A penalty uses paired interventions known at training time. The environment grants this access. Neither causal identification from observation nor general vision is demonstrated.""")
pair('التوازي ومشاركة السياق','Batching and prefix reuse',
table('Width Sort Correct Same req/s p95_ms',[[r['width'],int(r['sorted']),r['exact'],r['same_as_serial'],fmt(r['throughput']),fmt(1000*r['p95_s'])]for r in parallel]),
f"""عينة ثابتة من 16 طلباً. تقيس Same تطابق النص مع المسار التسلسلي. عند إلغاء طلب واحد بقيت {batches['cancel_same']} من 15 إجابة أخرى مطابقة. قمم الإنتاجية قياسات مرور واحد قد تتغير مع الحمل. لا يتيح خادم الواجهة تزامناً غير مقيد.

في اختبار البادئة القصيرة كان وسيط 5 قياسات للتنفيذ المباشر {batches['reuse'][0]['ms']:.2f} مللي ثانية، ولمشاركة الذاكرة الصريحة {batches['reuse'][1]['ms']:.2f} وللمفتاح المطابق {batches['reuse'][2]['ms']:.2f}. تطابقت قرارات الرمز التالي الـ12. بقيت المشاركة أبطأ ولم تُفعّل.""",
f"""A fixed set of 16 requests. Same counts outputs equal to serial. Cancelling one request preserved {batches['cancel_same']} of the other 15. Throughput is a single pass. The web service serializes model access.

For short prefixes the five-run medians were {batches['reuse'][0]['ms']:.2f} ms without sharing, {batches['reuse'][1]['ms']:.2f} with explicit reuse and {batches['reuse'][2]['ms']:.2f} with an exact key. All 12 next-token decisions agreed. Reuse remained slower and stays disabled.""")
readtab=[]
for n in [1,10,100,1000]:
    for k in ['serial','index','compressed']:
        rows=items('read',arm=k,n=n)
        readtab.append([n,k,ratio(hits(rows,'correct'),len(rows)),*[med(rows,j,1e6)for j in ['build','first','warm']]])
pair('القراءة والاحتفاظ بالدليل','Retrieval and retention of evidence',table('Items Mode Exact Build First Warm',readtab),
"""الأزمنة بالميكروثانية. يتضمن الطلب الأول تكلفة البناء. تقيس القراءة الساخنة وسيط التكرارات التالية. تتكرر مواقع البداية والوسط والنهاية عند عنصر واحد. تحتفظ النسخة المضغوطة بأحدث السجلات المتعارضة ومواقعها.

أُعطيت خريطة المرادفات يدوياً. تتضمن النصوص شذرات برمجية غير منفذة، وحقول الإصدار والقيمة مقدمة صراحة. هذه مقارنة استرجاع وفهرسة. يلزم اختبار مرادفات جديدة وفقرات حرة وقيم مستنتجة لقياس فهم المعنى.""",
"""Times are microseconds. First includes build cost. Warm uses medians of subsequent queries. At one item the three locations coincide. Compression keeps tied latest revisions and their evidence positions.

Supplied aliases handle topic variations. Code snippets are inert. Revision and value fields are explicit. A semantic reading claim requires unseen paraphrases, free paragraphs and inferred values.""")

webtable=[]
for k in ['near','bank']:
    rows=live[k];answered=[r for r in rows if r['answered']]
    webtable.append([k,len(rows),len(answered),hits(rows,'hit'),perc(hits(rows,'hit'),len(answered)),med(answered,'ttft',1000),med(answered,'tps')])
pair('ما الذي سيشاهده المستخدم؟','What the owner will actually see',
table('HTTP n Answer Hit Cond.% TTFT_ms tok/s',webtable),
"""يفتح الخادم الوضع المستقل. فحص المفردات الأول امتنع عن كامل المصرف الأوسع. وسعناه ليسمح بإعادة صياغة قصيرة لموضوع معروف. هذه معايرة بعد مشاهدة النتائج. الأرقام المعروضة إعادة اختبار حي على المنفذ المحلي. 13 من 108 تعني 12.04% من الكل. الثقة العالية ليست ضماناً للصحة.

يضيف وضع الأدوات الحساب المحدد، ويحوّل Synergy الأسئلة الخارجة عن النطاق إلى Qwen. يختار Reference المرجع مباشرة. تبقى ذاكرة الصفحة منفصلة بين المحادثات. يستخدم PRIME ما يتسع من آخر تبادلين في نافذة 128 رمزاً، ويولد حتى 64. الأسئلة الطويلة قد تُرفض.

يُظهر كل رد المحرّك والقياسات. تظل نتائج المختبر منفصلة. لا توجد أوامر خارجية مفتوحة للمستخدم، ويقتصر الخادم على 127.0.0.1.""",
"""The initial vocabulary filter abstained on the entire broad probe. It now accepts short paraphrases about learned topics. This change followed inspection. HTTP rescoring is exploratory. The broad score is 13/108 or 12.04% of all prompts. Confidence can be high on wrong answers.

Independent is the initial mode. Tools adds checked arithmetic. Synergy sends unsupported prompts to Qwen. Reference runs Qwen directly. Page-local sessions remain separate. PRIME fits up to two recent exchanges into 128 tokens and generates up to 64. Long requests may abstain.

Engine and measurements appear per reply. Laboratory actions remain separate. No general command interface is exposed. The listener binds only to 127.0.0.1.""")
assert [r[2:4]for r in webtable]==[[90,78],[23,13]]
test=(P/'pytest-final.log').read_text().splitlines()[-1]
pair('اختبار الواجهة والمخاطر المتبقية','Browser verification and residual risk',
table('Check Result',[
['Repository',test],['Browser + learning',len(prior['checks'])],['Final browser',len(final['checks'])],['Remote page requests',len(final['external'])],['Cancellation events',len(stream['events'])],['No session / wrong origin / host','403 / 403 / 403'],['4B follow-up','failed twice'],['9B follow-up','passed once']]),
"""نجاح اختبار الواجهة يعني وصول الرد من المسار المتوقع. في سؤال متابعة عن الاسم العربي للمشتري أخطأ المرجع 4B قبل تثبيت إعدادات التوليد وبعدها. أجاب 9B إجابة صحيحة مرة. حالة واحدة لا تكفي لتغيير المرجع الافتراضي.

صُحح اختبار كان يختار زر الجلسة بترتيب خاطئ. اختُبر الإلغاء أثناء البث ثم إرسال طلب ناجح. أُعيد تشغيل الخدمة لإتاحة دورة تعلم للمالك. يوجد فحص للملفات والجلسة والمنشأ. لا تمثل هذه الفحوص تدقيقاً أمنياً شاملاً.

تُمنع اتصالات الصفحة الخارجية. سُجلت القياسات دون سر الجلسة. تجنب تمرير نصوص حساسة إلى أدوات المتصفح أو سجلات الطرف الثالث.""",
"""Browser assertions check transport and routing. In an Arabic follow-up about Jupiter, 4B failed before and after deterministic decoding. 9B succeeded once. This cannot justify changing the default reference.

A session-selection test was corrected. Cancellation was observed while streaming, followed by a successful new request. The service was restarted to free a learning cycle for the owner. Digests, session and origin checks are in place. This is a scoped verification.

External page requests were blocked and counted. Session secrets are excluded from evidence. Browser extensions and third-party logs are outside these tests.""")
samples=[s for job in jobs.values()for s in job]
peak=max(v['RSS_peak']for v in curves)/G
pair('ميزانية التنفيذ والحفظ','Resource ledger and recovery',
table('Measurement Value',[
['Monitored jobs',len(jobs)],['Sum of job seconds',fmt(T)],['LM loop seconds',fmt(eff)],['LM process peak GiB',fmt(peak)],['Reclaimable min GiB',fmt(min(s['host_available_bytes']for s in samples)/G)],['Swap max GiB',fmt(max(s['host_swap_used_bytes']for s in samples)/G)],['Free min GiB',fmt(min(s['disk']for s in samples)/G)],['Cycle ceiling s',21600]]),
"""جهاز M4 Pro بذاكرة 24 GiB. استعمل التدريب اللغوي PyTorch على المعالج، بثلاثة خيوط. عملت المراجع عبر Metal بقفل واحد وميزانية MLX قدرها 12 GiB وكاش 2 GiB. يقيس الجدول عينات المراقبة، وقد تتغير الموارد بين العينات. لا تُجمع ذروة MLX مع ذروة العملية.

مجموع الأزمنة يشمل الوظائف الفاشلة والمراقبة. يستثني زمن كتابة الشفرة والمتصفح غير المسجل كوظيفة وبقاء الخدمة. لم نقس الكهرباء أو حرارة الشرائح مباشرة.

أُعيد تحميل الخطوة 32 وحالة المحسن والعشوائية وأُعيد بناء ترتيب البيانات. تطابقت خسارة الخطوة 33 ومعيار تدرجها تماماً. هذا اختبار خطوة واحدة.""",
"""M4 Pro, 24 GiB. PyTorch language training used three CPU threads. MLX references used a single Metal lock, 12 GiB allocation limit and 2 GiB cache. Host values are samples. Peaks can occur between them. MLX and process peaks overlap.

Job seconds include failed monitored jobs. Coding, unmonitored browser work and persistent serving are excluded. Power and die temperature were not measured.

Restoring step 32 with optimizer, random state and sampler replay exactly reproduced step 33 loss and gradient norm. This checks one step only.""")
systems=[
('Elastic Brain','adaptive','gate lost accuracy','Tested'),
('Knowledge Shield','life','RLS 96.90% at 16','Signal'),
('Error Evolution','order','delayed vs error curriculum','Tested'),
('Neural Language','states, lm','short multilingual generation','Signal'),
('Skill Fusion','bridge, context','scalar bottleneck helped','Signal'),
('Causal Intelligence','cross','paired intervention supplied','Tested'),
('Dual Learning','life','frozen basis + RLS','Signal'),
('Self-Evolution','cycle','12/12 lab-gate passes','Signal'),
('Hyperspeed','batches, curves','short cache slower','Tested'),
('Infinite Memory','read','bounded revision index','Tested'),
('World Simulation','worlds','feedback 216/216','Signal'),
('Universal Transfer','cross','class-derived prior','Tested'),
('Truth Engine','check','known linear class','Tested'),
('Scientific Discovery','strict','incomplete candidate pool','Tested'),
('Collective Intelligence','check','constructed alternatives','Tested'),
('Cognitive Resilience','adaptive, combo','mixed order transfer','Signal'),
('Semantic Compiler','role, combo','constrained numeric binding','Signal'),
('Deep Search','worlds','small graph controls','Tested'),
('Active Inquiry','strict','adaptive query cost','Signal'),
('Curriculum Architect','order','fixed visit counts','Tested'),
('Intelligence Distillation','student','hard tied gold','Tested'),
('Unified Perception','cross','16×16 shape transfer','Tested'),
('Long-Horizon Intelligence','worlds','three targets in 256 moves','Tested'),
('Neural Tool Intelligence','chat','all learned calls used Qwen','Tested'),
('Parallel Intelligence','batches','shared model, single pass','Signal'),
('Hyperperception','read','aliases provided','Tested'),
('Intelligence Synergy','chat, ref, student','serial 68 vs 66 /108','Tested')]
systemrows=[]
for i,(n,k,e,s) in enumerate(systems,1):
    systemrows.append([i,n,k,s,'lab' if i==8 else 'partial' if i in (4,13,25,26,27) else 'off'])
for start in [0,14]:
    pair('حالة المنظومات من '+str(start+1)+' إلى '+str(min(27,start+14)),f'System status • {start+1}–{min(27,start+14)}',
       table('ID System Evidence Stage UI',systemrows[start:start+14]),
       'المرحلة تقدير محافظ لأعلى دليل في النسخة الجديدة. تعني المشاركة الجزئية أن الواجهة تتيح مكوّناً محدوداً من المسار، وقد يكون من إصدار أسبق. لا يوجد اعتماد أو تأكيد مستقل.',
       'Stage describes the strongest defensible new evidence. Partial UI coverage includes bounded tools inherited from earlier versions. No track has independent confirmation or approval.')
stages=['Design','Prototype','Fit','Tested','Signal','Replicated','Confirmed','Integrated','Approved']
def status(i,s):
    return ['yes','yes','n/a' if i in (9,10,11,13,14,15,18,19,23,25,26)else 'yes','yes','yes'if s=='Signal'else 'mixed','no','no',systemrows[i-1][-1],'no']
md('RX-27-SYSTEMS-STATUS.md','# RX 1.6 • حالة المنظومات\n\nحالة كل محور في هذه الدورة. تشير n/a إلى ضابط خوارزمي أو إعادة استعمال أوزان. التكرارات ببذور مختلفة لا تعادل تأكيداً على مصرفين. partial تعني وجود جزء محدود في الواجهة. lab يعني مختبراً معزولاً فقط.'+table('ID System '+' '.join(stages),[[i,n,*status(i,s)]for i,(n,k,e,s)in enumerate(systems,1)])+table('ID Evidence Observation',[[i,k,e]for i,(n,k,e,s)in enumerate(systems,1)]))
ods=[
('H1','Adaptive State Evolution','adaptive','First-token gate loses late information','Recheck at each token at fixed total latency'),
('H2','Knowledge Geometry','life-ogd','One projected tangent vs norm-matched','Match historical Jacobian rank under fixed bytes'),
('H3','Cognitive Compression','read','Keep newest ties under supplied aliases','Test deletion of rare counterexamples'),
('H4','Reversible Learning','cycle','Parent preserved, heads isolated','Invert shared updates and measure drift'),
('H5','Emergent Operations','states','Intermediate supervision matters','Hide labels with unseen composite operators'),
('H6','Dynamic Intelligence Allocation','chat','Learned dispatch still reference-dependent','Fit a budgeted router on a new calibration partition'),
('N1','Shared Sparse Knowledge','shared','49 active updates on frozen features','Compare equal-storage sparse and dense trunks'),
('N2','Semantic Equivalence Reuse','read','Equivalence table supplied','Hold out aliases and paraphrases'),
('N3','Parallel Associative Computation','batches','Shared weights, separate queues','Check long-tail contention across repeats'),
('N4','Adaptive Knowledge Factorization','life-rls','Practical factorization proxy only','Choose rank by validation under a byte budget'),
('N5','Evidence-Guided Parallel Reduction','check','Verifier helps constructed candidate lists','Test independent erroneous candidates'),
('N6','Learning Cost Frontier','lm','Token ranking differs at equal time','Three independent wall-clock jobs per design'),
('N7','Power Extension with Change-point Probes','strict','Incomplete law library limits extrapolation','Introduce unseen powers and stochastic changes'),
('N8','Periodic Endpoint Aliasing','strict','Stride 8 and 16 miss period 8','Random offsets and true mid-trajectory change'),
('N9','Universal Operator','states','Finite transition tensor only','Estimate transfer across novel cardinalities'),
('N10','Cognitive Graph','batches','Exact prefix graph slower here','Compare realistic prefix lengths and memory'),
('N11','Evidence Preservation','read','Tied revisions retained','Adversarial contradictory free text'),
('N12','Functional Learning','order','Delayed utility with extra support','Match FLOPs and hide future labels'),
('N13','RX Compositional Binding','combo','Mixed + rounding 1440/1440, continuous 3','Fractional coefficients and unseen verbs'),
('N14','RX Learned Skill-to-Language Bridge','context','Suppressed bypass, LS 473/900','Inject skill into full PRIME, ablate parser')]
hyp=[dict(id=i,name=n,evidence=k,observation=e,next=f,scope='bounded direct' if i in ('H1','H2','N13','N14','N8')else 'partial proxy',approved=False,confirmed=False)for i,n,k,e,f in ods]
js('RX-NOVEL-HYPOTHESES.json',hyp)
for off in [0,10]:
    pair('مختبر الفرضيات • '+str(off+1)+'–'+str(off+10),'Discovery lab • '+str(off+1)+'–'+str(off+10),
        table('ID Hypothesis Evidence Limitation',[[i,n,k,e]for i,n,k,e,f in ods[off:off+10]]),
        'الفهرس يشمل الفرضيات القديمة والفرضيتين الجديدتين. يمثل كل سطر اختباراً مقيداً أو تقريباً لجزء من الفكرة. لا نعتبر هذه التجارب برهاناً رياضياً أو اكتشافاً عالمياً.',
        'Each row is a bounded test or a proxy for part of the hypothesis. Names are local research identifiers. None is a theorem or a claim of global novelty.')
md('RX-ODL-DISCOVERY-REPORT.md','# RX ODL • مصفوفة الأدلة والاختبارات الفاصلة\n\nالرموز أسماء بحثية محلية. دلالة الإشارة محصورة في العينة والشروط الموضحة. تستند بعض الفرضيات إلى ضوابط جزئية فقط.'+table('ID Hypothesis Experiment Evidence Falsification',ods)+'\n\n'+'\n\n'.join(pages['AR'][13:24]))

def q95(a,k):return fmt(1000*np.quantile([r[k]for r in a],.95))
pair('زمن الرمز الأول وكلفة التبديل','First token and switching overhead',
 table('Warm TTFT50_ms TTFT95_ms P50_ms P95_ms Sum_s',[[k,med(a,'ttft',1000),q95(a,'ttft'),med(a,'seconds',1000),q95(a,'seconds'),fmt(sum(r['seconds']for r in a))]for k,a in arms.items()]),
 f"""الزمن المرصود يخص الإعداد الدافئ. تمثل صفوف الدمج إعادة حساب بالاستفادة من زمن كل مكوّن محفوظ. يستخدم المسار المتسلسل اتفاق نتيجتين نصياً، وقد يشغّل الثالث عند الاختلاف. لم تُحمّل المراجع معاً.

استغرق تحرير ذاكرة 4B و9B نحو {rs['ref-4']['unload']:.3f} و{rs['ref-9']['unload']:.3f} ثانية على الترتيب. مجموع تحرير 4B وفحص وتحميل 9B يساوي {rs['ref-4']['unload']+rs['ref-9']['check']+rs['ref-9']['load']:.2f} ثانية كتقدير جزئي للتبديل يستثني بدء العملية. لم نقس تبديلهما أثناء الطلب.

وصل أول رمز 9B البارد عبر الواجهة في {nine['ref']['ttft']:.2f} ثانية. لا ينبغي مقارنة ذلك بمعدل التوليد الدافئ. توقيت أدوات الحساب هنا لا يشمل الواجهة.""",
 f"""Warm traces provide the component times. Composite rows are estimates. Serial checks agreement of two strings and can consult a third model. Both references were never resident together.

Releasing 4B and 9B took {rs['ref-4']['unload']:.3f} and {rs['ref-9']['unload']:.3f} seconds. Summing 4B release with 9B verification and load gives {rs['ref-4']['unload']+rs['ref-9']['check']+rs['ref-9']['load']:.2f} seconds as a partial switching estimate excluding process startup. No in-request switch was timed.

Cold 9B web TTFT was {nine['ref']['ttft']:.2f} seconds. Warm decoding rates use a different boundary. Arithmetic timings here exclude the UI.""")
pair('الخطوة التالية قبل 20 ديسمبر','Priorities before 20 December',
table('Priority Pilot Stop/advance',[
['P0','Balance 12 fresh families','No shared generators'],['P0','Matched-target replay','Zero old-item loss'],['P1','Fractional role stress','Beat primitive controls'],['P1','Bridge inside PRIME','Ablate parser & bypass'],['P2','Retrieval with paraphrases','Retain conflicts'],['P2','Long prefixes × 5 runs','Latency and quality']]),
"""ابدأ من النقطة 1024 كضابط لتعميم النصوص، ومن 2560 كضابط للسؤال والجواب. لا تستعمل المصرف المفتوح لضبط النتيجة مجدداً. اجمع دروساً مرخصة بأجوبة متعددة مع ضبط اللهجة. جرب أولاً 65536 هدفاً جديداً لكل ذراع في عملية واحدة في كل مرة.

أوقف التوسعة عند تدهور النصوص أو خسارة أي حالة محمية. يتطلب الاعتماد خمس نقاط مئوية، وعدم خسارة DIRECT أو القدرات المحمية، وسلامة الأجوبة وحداً أدنى موجباً في مصرفين مستقلين وتكراراً وموافقة المالك.

لم تُقدّم قواعد رسمية للمسابقة. الاستعداد التشغيلي للعرض متاح، وأهلية المشاركة غير محسومة. الموعدان المطلوبان 20 و25 ديسمبر 2026 هدفان للتجهيز والحدث.""",
"""Use step 1,024 as a prose control and 2,560 as a QA control. Retire the open bank from tuning. Acquire licensed multi-answer lessons with dialect review. Begin with 65,536 new targets per arm, one process at a time.

Stop expansion for prose degradation or protected losses. Approval requires five points, zero protected or DIRECT losses, answer safety, positive lower paired bounds on two independent banks, replication and owner consent.

Official competition rules were unavailable. The prototype can be demonstrated locally. Eligibility is unresolved. December 20 and 25, 2026 are the owner's readiness and event targets.""")
pair('كيف تُختبر الفرضيات علمياً؟','Designing the next decisive test',
f"""[TinyStories](https://arxiv.org/abs/2305.07759)  ·  [Length generalization](https://arxiv.org/abs/2306.15400)  ·  [Mamba](https://arxiv.org/abs/2312.00752)  ·  [DreamCoder](https://arxiv.org/abs/2006.08381)""",
"""توجّه هذه الأوراق تصميم ضوابط محتملة. لم نستورد بياناتها أو ندّعِ تنفيذ معمارية Mamba أو نظام DreamCoder. نختبر التدرج في صعوبة القصص، وفصل طول الأعداد عن ترتيب الأدوار، وانتقاء حالة متكررة، وكلفة إعادة استخدام عملية مكتسبة.

للاستطلاع الجديد اسحب 48 عائلة مستقلة مع ثمانية أمثلة متوازنة لكل عائلة. احتسب فرق النجاح المتوسط لكل عائلة وانحرافه ثم قدّر الحجم المطلوب لكل مصرف بمحاكاة القدرة عند حد التحسن الأدنى. لا تستعمل تقدير 673 القديم دون تحديث.

تُقاس جودة الإجابات المفتوحة بتعمية عشوائية وتحكيم ثنائي للدقة والترابط والالتزام، ثم تحليل الخلاف. أعِد التكرار على بذور تهيئة جديدة ومصادر مستقلة. لا تصل بيانات التحكيم إلى التدريب.""",
"""These papers motivate possible controls. No data from them was imported and neither Mamba nor DreamCoder was implemented. Test story complexity, independent manipulation of digit length and role ordering, selective state updates and cost of operation reuse.

Start a pilot with 48 independently designed families of eight balanced cases. Estimate the variance of mean paired family differences. Simulate power at the minimum meaningful gain before sizing either confirmation bank. The earlier 673-family estimate needs a new variance estimate.

Open questions need randomized blind double review of factual accuracy, coherence and instruction adherence with disagreement analysis. Replicate using new initialization seeds and independent sources. Keep judgments out of training.""")
bt=chr(96)
pair('دليل الاستلام والاستئناف','Handover and resumption',
 f"""### Git

{bt}{branch}{bt}

{bt}{head}{bt}

### PRIME

{bt}{pin['path']}{bt}

{bt}{pin['hash']}{bt}

### HTTP

[localhost:8742](http://localhost:8742)  ·  {bt}RX-GENESIS-PRIME-WEB.command{bt}""",
"""ابدأ بملف RESUME.md. يسجّل RX-EXPERIMENT-REGISTRY.json أوامر الوظائف والملفات والنتائج والبذور والتكلفة. يحدّد SHA256SUMS.txt بصمات وثائق التسليم. تحوي حزمة التسليم تقارير وأدلة مشتقة فقط. يلزم حفظ ملفات التشغيل المحلية لاستعادة التجارب.

لم يُنشر شيء ولم نغيّر مستودعات GitHub. النسخة المستقلة صالحة لتجربة محدودة. يبقى المرجع خياراً منفصلاً للمحادثة العامة.""",
"""Begin with RESUME.md. RX-EXPERIMENT-REGISTRY.json lists job commands, files, results, seeds and costs. SHA256SUMS.txt covers the handover documents. The bundle contains documentation and derived evidence. Keep local runtime files to recover experiments.

No publication or GitHub modification took place. Independent mode is a bounded demonstration. Reference remains available separately for general chat.""")
def sections(ids):return '\n\n'.join(pages['AR'][i]for i in ids)
md('RX-INDEPENDENT-LANGUAGE-MODEL.md',sections([0,1,2,3,4,5,6,7,8,18,25]))
md('RX-GENESIS-PRIME-ARCHITECTURE.md',sections([3,5,13,14,15,16,18,19,23]))
md('RX-INTELLIGENCE-SYNERGY-REPORT.md',sections([9,10,11,12,32,25,26])+'\n\nRouter details\n\nRidge penalty 0.5 on 24 calibration rows. Fixed uses verified arithmetic then 4B. Learned compares predicted utility of PRIME, 4B and 9B. Serial prioritizes arithmetic then uses PRIME and 4B, with 9B on disagreement. All composite benchmark arms are trace replays. Live Synergy uses topic checks, a bounded tool and one reference. Parallel teachers and simultaneous all-model runs were excluded by the single Metal policy.')
md('RX-SELF-EVOLUTION-REPORT.md',sections([7,8,16,17,19])+table('Goal Seed Before After Stable Trial',[[r['skill'],r['seed'],r['before'],r['after'],r['stable'],r['available']]for r in cycles]))
md('RX-CHAT-INTEGRATION-STATUS.md',sections([25,26,32])+table('Mode Independent Reference Tools',[['Independent','PRIME','never','off'],['Tools','PRIME','never','verified arithmetic'],['Synergy','when supported','fallback','verified arithmetic'],['Reference','off','explicit','off']]))
md('RX-WEB-RUNTIME-VERIFICATION.md',sections([25,26,27])+'\n\n'+table('Stage Cases External Exceptions',[[n,len(d['checks']),len(d['external']),len(d['exceptions'])]for n,d in [('learning',prior),('final',final)]])+'\n\n'+table('Engine Measurements',[[x['engine'],x['measurements'].replace('\n',' ')]for x in final['checks']])+f"\n\nLoopback 127.0.0.1 only. Local cancellation after {len(stream['events'])} visible changes, then a successful second request. Trial stored under runtime/v16/interactive. Session credentials excluded. Browser checks verify expected routing and selected content, not linguistic accuracy. Security probes rejected invalid sessions, origins and hosts. Independent tests replace reference loading with a failing stub.")
md('RX-ABLATION-STUDIES.md',sections([5,7,8,11,13,14,15,16,18,19,21,22,23]))
md('RX-FAILURE-ANALYSIS.md',sections([4,6,7,8,10,11,13,15,16,18,21,26])+"""

## الملفات المعزولة
- bind-placed-1601 توقّف قبل اكتمال النتيجة بسبب أطوال غير متوافقة. بقيت الوصفة، واستخدمت البدائل role-* حشواً موحّداً.
- life-ewc-1607 احتوى قيماً غير منتهية وتعذر اكتمال كتابة JSON. عُزل الملف ونقطة الحفظ. يُستبعد مسار ewc كله من متوسط المقارنة.
- laws-* تجارب أولية سمحت بالحد 80. اعتمدنا strict-* مكانها.
- لا يمثل حقل targets في bridge-* مجموع التعرض. يشير إلى عناصر الإشراف غير المحشوة في مجموعة واحدة. context-* يسجل التعرض الفعلي.
- أُصلح اختيار الجلسة في اختبار المتصفح. خطأ متابعة اسم الكوكب باقٍ في المرجع الأصغر.
- لا تقيس اختبارات موضوعات التدريب نطاق المحادثة العامة. الرؤوس المرشحة ليست أوزاناً تشغيلية.""")
md('RX-COMPETITION-READINESS.md',sections([0,6,9,25,26,33,34])+"\n\nالقرار الحالي عرض تجريبي مستقل مع الإفصاح عن مرشح المفردات. لا يُقدّم وضع Synergy على أنه مستقل. لا تسجيل أو نشر أو تسليم إلى جهة المسابقة. يلزم نص القواعد وحقوق توزيع البيانات والأوزان وفحص بيئة الاستضافة.")
md('RX-MATHEMATICAL-FORMULATIONS.md',r"""# RX mathematical notes • v1.6

## Independent model
Let E denote the tied embedding. Start with h = E[x] + p. Two repeated passes through three blocks reuse the same weights. With u = LN(h) and (g,r) = sigmoid(Wu+b), update h' = h + g · Attention(u), then h'' = h' + r · FFN(LN(h')). Four causal heads use scaled dot products. Logits are LN(h) Eᵀ. GRU and single-pass ungated attention serve as controls.

L = −Σ mᵢ log p(xᵢ | x₍<ᵢ₎) / Σ mᵢ. Packed LM training scores every target. Answer-only SFT masks prompt and padding, including EOS as a scored target. BPB = summed NLL / (scored UTF-8 bytes × ln 2). The scored byte count excludes EOS, while loss includes termination where visible. Truncation affects cross-tokenizer comparability.

AdamW uses lr(t) = 0.0025 min(t/32, √(200/max(t,200))). Gradient norm cap 1. Sequential elapsed time excludes checkpoint evaluation. n(t) = 16 × 128 × t.

## N13
For query entity q, learn aᵢ = MLP([Conv(eᵢ₋₂…eᵢ), e_q]). Decimal reconstruction vᵢ = Σ dᵢⱼ pⱼ with p initialized as (1,10,100). The sum Σ aᵢ vᵢ is regressed to the result. If |aᵢ−aᵢ*| ≤ ε and magnitudes are exact, absolute output error is at most ε Σ |vᵢ|. Small local coefficient errors can destroy exact match. For ternary true coefficients, rounding is exact only when each error is strictly below 0.5. The projection control also uses observed numeric magnitudes, changing two components. The plain post-hoc arm isolates the latter.

## N14
For observed verb v and parsed magnitudes x, let z = wᵥᵀx and cⱼ ∝ exp(−(z−j)²). A GRU decodes from a learned projection of the verb, numerals and c. Removing direct numeral embeddings tests a bypass. Direct supervision adds 0.1 MSE. The held-pair split excludes sums divisible by three from training. The syntax shift reverses surface order.

## Preservation
One tangent u of an old logit gives g' = g − u (gᵀu)/(uᵀu + 10⁻⁹). The matched control rescales g to the same norm. This protects only a first-order directional derivative. For RLS use K = Pz/(1+zᵀPz), w' = w+K(y−zᵀw), P' = P−KzᵀP and P₀ = 1000I on fixed learned features. Consolidation uses a diagonal sum of squared terminal minibatch gradients as a proxy, without an exact Fisher claim.

## Calibration and uncertainty
W = (XᵀX + 0.5 I)⁻¹ XᵀY fits per-arm correctness. Use argmax(XW) on separate exploration rows. A 95% interval resamples whole family indices with replacement 10,000 times, keeping paired outcomes and total row weights. Empty replies count as misses except explicit task-specific abstention labels. Coverage = answered / requested. Conditional accuracy = hits / answered. Gaps are percentage points. Family count and dependence restrict inference.
""")

plan=[
['P0','متوسط','تصحيح توزيع الإجابات','48 عائلة × 8','ثبات الإجابة يجعل اختصاراً ممكناً','اختلاف المولدات وتوازن الفئات قبل أي تحسين'],
['P0','متوسط','دروس متعددة الإجابات','ذراعان × 65,536 هدفاً','انحراف BPB وتكرار الأجوبة','خفض BPB عن 2.151 مع حماية الإجابات السابقة'],
['P0','متوسط','مراجعة متساوية الأهداف','3 بذور × ذراعين','تخفي المحصلة خسائر فردية','صفر فقد مع زيادة ≥5 نقاط في نطاق مسبق'],
['P1','مرتفع','ربط قيم كسرية','3 بذور × 480','التقريب يعرف الأبجدية','تفوق على ضابط حسابي عند تغيير المجال'],
['P1','مرتفع','ربط PRIME بحالة مهارية','رأس مجمد وآخر مشترك','مسار الأعداد المباشر يتجاوز المهارة','تحسن في صيغ غير مرئية يختفي عند خلط الحالة'],
['P1','متوسط','تغيير العمق لكل رمز','3 ميزانيات','ثبات الرمز الأول مضلل','سرعة أعلى دون فقد محمي'],
['P2','متوسط','استرجاع أدلة غير منظمة','1 إلى 1000 نص','المرادفات يدوية','تغطية تناقضات أعلى بوقت يشمل البناء'],
['P2','مرتفع','حالة انتقائية مقابل التكرار','حجم وزمن متساويان','انقلاب النتيجة مع البذرة','حد موجب مستقل عبر بذور ومصادر'],
['P2','متوسط','تعليم مرجعي','بلدان جديدة وضابط خلط','غياب ميزة للمعلم','تجاوز الذهب والخلط دون معرف جاهز'],
['P3','مرتفع','نقل خارج الجهاز','بيئة منفصلة مصرح بها','لا يوجد مضيف مؤهل حالياً','تطابق التنسيق والمقاييس وحدود الذاكرة']]
md('REVOLUTION-X-NEXT-DEVELOPMENT-PLAN.md',sections([33,34])+table('أولوية جهد تجربة ميزانية خطر معيار',plan)+"""
### الترتيب المقترح
ابدأ باستطلاع التباين وإصلاح الإجابات الثابتة ثم اضبط ميزانية رموز الإجابة قبل أي ضبط إضافي. فرصة نقل المهارات بالقوالب القريبة متوسطة، والدليل على نقلها إلى صياغات جديدة ضعيف. لا توسع عدد المعاملات قبل توسيع المصادر وتحسن خسارة النصوص. الاختبارات طويلة الأجل تحتاج أصولاً ذات ترخيص واضح ومراجعة لهجية ونص قواعد المسابقة.

### التجميد
سجّل تجزئة الوصفة والمجموعات وحجم العينة وعائلات DIRECT وقرار التوقف قبل إنشاء مصرفي التأكيد. افصل فريق تقييم الإجابة المفتوحة عن اختيار النماذج. ارفض أي مكسب يعتمد على استرجاع مفتاح الإجابة أو استدعاء غير معلن للمرجع. الشروط المقترحة هنا لا تغيّر شروط اعتماد المالك.""")
def env():
    out={'python':sys.version.split()[0],'machine':platform.machine(),'OS':platform.mac_ver()[0]}
    for key in ['torch','mlx','mlx-lm','tokenizers','numpy','transformers','pillow','pytest']:
        try:out[key]=im.version(key)
        except im.PackageNotFoundError:out[key]='unavailable'
    return out
meta=env()
changed=git('diff','--name-status',parent,head).splitlines()
files=[p for p in P.rglob('*') if p.is_file() and not {'render','HANDOVER','__pycache__'}.intersection(p.parts)and p.suffix in ['.pt','.npz','.npy','.json','.jsonl','.png']]
files+=list(Path('scripts').glob('rx_v16_*.py'))+list(Path('scripts/prime_ui').glob('*'))+[Path('scripts/prime_web.py'),Path('RX-GENESIS-PRIME-WEB.command'),P/'pytest.log',P/'pytest-final.log',Path('tests/test_prime.py'),*Path('tests').glob('prime*.mjs'),*Path('scripts/v16_report').glob('*.*')]
digests={str(x):sha(x)for x in sorted(set(files)) if x.is_file()}
assert all(x['sha256']==digests[str(P/'corpus'/x['name'])]for x in stats['sources'])
assert all(x['sha256']==digests[str(P/'corpus'/(k+'.json'))]for k,x in stats['stats'].items())
assert all(row['hash']==digests[str(f.parent/'candidate.pt')] for f,row in zip(sorted(P.glob('cycle-*/result.json')),cycles))
assert all(v['weights']==digests[str(P/v['name']/'last.pt')]for v in sft)
for d in sft:
    for key in ['new','shift','retention']:
        for phase,t in [('baseline',0),('final',500)]:
            assert sum(read(P/d['name']/f'{key}-{t}.json')['flags'])==d[phase][key]['hits']
for v in evaluation:
    assert sum(read(P/'evaluation'/f"{v['name']}-{v['step']}.json")['hits'])==v['exact']
for k in '49':
    assert [v['correct'] for v in lines(P/f'ref-{k}/chat.jsonl') if v['id']in {r['id']for r in bank}]==[r['hit']for r in arms['q'+k]]
assert [v['flags']for v in audit['scores'] if v['step']=='2560'and v['set']=='bank'][0]==[v['hit']for v in arms['prime']]
excluded={'life-ewc-1607':'Nonfinite state and incomplete JSON. Never load.','life-ewc-1601':'Earlier unconstrained arm excluded from aggregates.','bind-placed-1601':'Batch shape error; recipe only.','laws-*':'Possible boundary collision. Superseded by strict-*.'}
versions={n:dict(command=h[0]['command'],git=h[0]['git'],seconds=h[-1]['elapsed'],returncode=h[-1]['rc'],min_available=min(r['host_available_bytes']for r in h),max_swap=max(r['host_swap_used_bytes']for r in h))for n,h in sorted(jobs.items())}
assert sorted(n for n,v in versions.items()if v['returncode'])==['job-binding','job-skills']
summary=dict(head=head,parent=parent,branch=branch,rollback='safety/pre-v16-20261214',environment=meta,changes=changed,files=digests,checkpoint=pin,monitored_s=T,commands=versions,excluded=excluded,results=rs,language=curves,cycles=cycles,ui_learning=manual,web_metrics=live,web9=nine,tests=test,bootstrap=dict(seed=17013,reps=10000,unit='paired family',near=paired,serial_vs_9=diff('serial','q9'),tools_vs_prime=diff('tools','prime')),approved=False,limitations=['No sealed bank used','Short shared templates','Model exposure differs from unique training data','Supplied aliases and synthetic candidate lists','No external hosting, publishing, or competition authorization','Interactive trial excluded from replication counts'])
js('RX-EXPERIMENT-REGISTRY.json',summary)
startcmd='./RX-GENESIS-PRIME-WEB.command'
stopcmd='launchctl remove "local.revolution-x.prime16.$UID"'
fence=bt*3
resume=f"""# استئناف RX GENESIS PRIME

آخر نقطة صالحة في هذه الدورة هي {bt}{pin['path']}{bt}. يبقى اختيارها خاصاً باختبار المحادثة القصيرة. نقطة 1024 هي المقارن النصي. لا تضع أياً من نقاط SFT في مسار التشغيل.

{fence}text
{Path.cwd()}
{branch}
{head}
safety/pre-v16-20261214  {parent}
safety/pre-v15-20261214  {git('rev-parse','safety/pre-v15-20261214')}
candidate SHA-256  {pin['hash']}
tokenizer SHA-256  {pin['tokenizer']}
{fence}

### التحقق المحلي دون تدريب

{fence}sh
cd "{Path.cwd()}"
git status --short --branch
git rev-parse HEAD
shasum -a 256 {pin['path']} runtime/v16/corpus/tok.json
(cd runtime/v16/HANDOVER && shasum -a 256 -c SHA256SUMS.txt)
.venv/bin/python -m pytest -q
{fence}

### التشغيل

{fence}sh
{startcmd}
{fence}

يفتح [الرابط المحلي](http://localhost:8742) ويعيد استعمال الخدمة المتوافقة إن كانت موجودة. للتبديل أو إعادة التشغيل أوقف الخدمة بعد انتهاء الطلبات ثم اختر أمراً واحداً. لا تشغّل مرجعين معاً.

{fence}sh
{stopcmd}
{fence}

- إعادة التشغيل الافتراضية عبر {bt}{startcmd}{bt}.
- تشغيل المرجع الأكبر بعد الإيقاف عبر {bt}{startcmd} --reference-9{bt}. كلاهما يبدآن بوضع PRIME المستقل.
- تظل ملفات v1.5 محفوظة. يلزم إيقاف الخادم الحالي قبل استعمال {bt}./RX-CONVERGENCE-WEB.command{bt} على المنفذ نفسه.
- لا تتطلب إعادة التشغيل سحب أي وزن من الشبكة ما دامت الأصول المحلية متاحة.

### استعادة التدريب

تمت بالفعل متابعة التدريب من 32 إلى 1024 ثم 2560. تحتوي ملفات pt على weights وopt وrng وconfig وstep وseed وتجزئة المرمّز. يعيد المحمّل ترتيب عينات المصدر حتمياً بتجاوز 16 نافذة لكل خطوة. أُعيد احتساب خسارة الخطوة 33 ومعيار التدرج من النقطة 32. تحفظ مسارات sft-* أيضاً حالة sampler في last.pt، ولا توجد أداة متابعة عامة مفعّلة لكل مسار بحثي.

المثال التالي للباحث بعد اعتماد وصفة جديدة فقط. لا تنفذه على النسخة الحية. في نسخة تجارب محلية مستقلة تتضمن الكود والبيانات والمجلد الخاص بالنموذج وسجلّه حتى 2560، افحص البصمات وموارد الجهاز أولاً. يضيف هذا المثال 32 خطوة في النسخة التجريبية ويترك النقاط السابقة بحالها. لم يُنفّذ هذا التمديد.

{fence}sh
.venv/bin/python scripts/rx_v16_common.py continuation2592a prime.py prime:176:3:bpe:1601:2592:2560
{fence}

لإعادة الإنتاج من الصفر استعمل فرع هذه اللقطة في مجلد تجارب نظيف مع البيئة ونسخة متحققة من runtime/v16/corpus دون أي مجلد lm سابق. أعد استخدام ملف tok.json الأصلي. لا تنفذ وصفات الفشل القديمة. استعمل أسماء وظائف جديدة. هذا مثال كامل لإعادة توليد المرشح وحده.

{fence}sh
.venv/bin/python scripts/rx_v16_common.py replay32 prime.py prime:176:3:bpe:1601:32:0
.venv/bin/python scripts/rx_v16_common.py replay1024 prime.py prime:176:3:bpe:1601:1024:32
.venv/bin/python scripts/rx_v16_common.py replay2560 prime.py prime:176:3:bpe:1601:2560:1024
{fence}

راجع حقل commands في السجل لبقية الأذرع. يلزم bank.json وtutors.json من rx_v16_probes.py. الترتيب للقياس الكامل هو البيانات ثم النماذج الضابطة والمرشح ثم المرجعان بالتتابع ثم eval.py all chat policy ثم transfer.py ثم audit.py. تحتاج المقارنة المرجعية إلى الأصول المحلية المعتمدة من الإصدارات السابقة. ملفات الواجهة تعتمد أيضاً على أدلة v1.4 وv1.5. لا تغيّر تجزئة التشغيل لتمرير وزن آخر.

لا تفتح ملفات life-ewc-1607 أو تحاول متابعة حالتها. لم يُجرَ نشر أو تنظيف. لا يحتوي ZIP على الأوزان أو بيئة Python أو الأرشيف الخاص، ولا يمكن استعادة الأوزان منه وحده.

### البيئة

""" + table('Package Version',meta.items())
md('RESUME.md',resume)
md('REVOLUTION-X-HANDOVER.md',sections([0,1,4,6,7,9,10,13,14,15,16,17,25,26,27,33,34])+'\n\n'+resume+'\n\n## تغييرات الفرع\n\n'+fence+'\n'+'\n'.join(changed)+'\n'+fence+'\n\n'+(D/'RX-27-SYSTEMS-STATUS.md').read_text()+'\n\n'+(D/'REVOLUTION-X-NEXT-DEVELOPMENT-PLAN.md').read_text())
md('REVOLUTION-X-V16-MASTER-RESEARCH-REPORT.md','# AI REVOLUTION-X v1.6 • RX GENESIS PRIME\n\n'+sections(range(len(pages['AR'])))+'\n\n'+resume+'\n\n'+(D/'RX-MATHEMATICAL-FORMULATIONS.md').read_text()+'\n\n'+table('Job s rc',[[k,fmt(v['seconds']),v['returncode']]for k,v in versions.items()]))
for lang,arr in pages.items():(R/(lang+'.json')).write_text(json.dumps(arr,ensure_ascii=False))
print('pages',len(pages['AR']),len(digests),meta)
